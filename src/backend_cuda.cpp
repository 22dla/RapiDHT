/*
 * Project: RapiDHT
 * File: src/backend_cuda.cpp
 * Brief: The CUDA backend: dense matrices through cuBLAS, plus the kernels.
 */

#include <rapidht/transform.h>
#include <rapidht/utilities.h>

#include "internal/device_array.h"
#include "internal/impl.h"
#include "internal/integer_offset.h"
#include "internal/kernels.h"
#include "internal/support.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cufft.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <type_traits>

namespace RapiDHT {

template <typename T>
void HartleyTransform<T>::DHT1DCuda(T* hostData)
{
    PROFILE_FUNCTION();

    // Buffers live in Impl and are allocated once, not on every call; the
    // staging one on the first host-path call.
    auto& staging = _impl->Staging(Width());
    staging.Upload(hostData, Width());
    DHT1DOnDevice(staging.Data(), _impl->scratchB.Data());
    staging.Download(hostData, Width());
}

template <typename T>
void HartleyTransform<T>::DHT1DOnDevice(T* deviceInOut, T* deviceScratch)
{
    PROFILE_FUNCTION();

    VectorMatrixMultiplication(_impl->transformMatrices[static_cast<size_t>(Direction::Y)].Data(),
        deviceInOut, deviceScratch, Width());

    // The multiply cannot write in place, so the answer lands in the scratch
    // buffer and has to come back to satisfy this method's contract.
    RAPIDHT_CUDA_CHECK(cudaMemcpy(deviceInOut, deviceScratch, Width() * sizeof(T), cudaMemcpyDeviceToDevice));
}

template <typename T>
void HartleyTransform<T>::DHT2DCuda(T* hostData, bool separable)
{
    PROFILE_FUNCTION();

    const size_t sliceSize = Width() * Height();

    auto& staging = _impl->Staging(sliceSize);
    staging.Upload(hostData, sliceSize);
    DHT2DOnDevice(staging.Data(), _impl->scratchB.Data(), separable);
    staging.Download(hostData, sliceSize);
}

template <typename T>
void HartleyTransform<T>::DHT2DOnDevice(T* deviceInOut, T* deviceScratch, bool separable)
{
    PROFILE_FUNCTION();

    const size_t sliceSize = Width() * Height();

    // The slice is Height() rows of Width() elements, so the first pass runs
    // along the fast axis and must use the Width()-sized matrix -- that is
    // Direction::Y, per InitializeHartleyMatrix in the constructor.
    //
    // These two were the other way round, which made the inner dimension of
    // the multiply disagree with the size of the matrix: on any non-square
    // extent the kernel read past the end of the transform matrix, which is
    // why 8x4 and 16x8 produced stable garbage while 4x4 happened to work.
    MatrixMultiplication(deviceInOut, _impl->transformMatrices[static_cast<size_t>(Direction::Y)].Data(),
        deviceScratch, Height(), Width(), Width());
    MatrixTranspose(deviceScratch, deviceInOut, Height(), Width());

    MatrixMultiplication(deviceInOut, _impl->transformMatrices[static_cast<size_t>(Direction::X)].Data(),
        deviceScratch, Width(), Height(), Height());
    MatrixTranspose(deviceScratch, deviceInOut, Width(), Height());

    // The separable transform ends here, already in deviceInOut. Synchronise
    // so that both variants return with the device idle, as the Bracewell
    // path below does.
    if (separable) {
        RAPIDHT_CUDA_CHECK(cudaDeviceSynchronize());
        return;
    }

    // Without this the GPU produced the separable transform while the CPU
    // produced the true multidimensional one: the two backends computed
    // different functions for every extent except 1D.
    BracewellTransform2D(deviceInOut, deviceScratch, static_cast<int>(Width()), static_cast<int>(Height()));

    // The correction reads mirrored points and so cannot write in place; bring
    // the answer back to satisfy this method's contract.
    RAPIDHT_CUDA_CHECK(cudaMemcpy(deviceInOut, deviceScratch, sliceSize * sizeof(T), cudaMemcpyDeviceToDevice));
}

namespace {
template <typename T>
struct CublasGemmStridedBatched;

template <>
struct CublasGemmStridedBatched<float> {
    static cublasStatus_t call(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int m,
        int n, int k, const float* alpha, const float* A, int lda, long long int strideA,
        const float* B, int ldb, long long int strideB, const float* beta, float* C, int ldc,
        long long int strideC, int batchCount)
    {
        return cublasSgemmStridedBatched(handle, transa, transb, m, n, k, alpha, A, lda, strideA, B, ldb, strideB,
            beta, C, ldc, strideC, batchCount);
    }
};

template <>
struct CublasGemmStridedBatched<double> {
    static cublasStatus_t call(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int m,
        int n, int k, const double* alpha, const double* A, int lda, long long int strideA,
        const double* B, int ldb, long long int strideB, const double* beta, double* C,
        int ldc, long long int strideC, int batchCount)
    {
        return cublasDgemmStridedBatched(handle, transa, transb, m, n, k, alpha, A, lda, strideA, B, ldb, strideB,
            beta, C, ldc, strideC, batchCount);
    }
};

} // namespace

template <typename T>
void HartleyTransform<T>::DHT3DCuda(T* hostData, bool separable)
{
    PROFILE_FUNCTION();

    const size_t totalSize = Width() * Height() * Depth();

    auto& staging = _impl->Staging(totalSize);
    staging.Upload(hostData, totalSize);
    DHT3DOnDevice(staging.Data(), _impl->scratchB.Data(), separable);
    staging.Download(hostData, totalSize);
}

template <typename T>
void HartleyTransform<T>::DHT3DOnDevice(T* deviceInOut, T* deviceScratch, bool separable)
{
    PROFILE_FUNCTION();

    const int W = static_cast<int>(Width());
    const int H = static_cast<int>(Height());
    const int D = static_cast<int>(Depth());
    const long long plane = static_cast<long long>(W) * H;

    cublasHandle_t handle = _impl->cublas->Get();
    const T alpha = 1.0;
    const T beta = 0.0;

    /*
     * No transposes. The volume is stored x fastest, idx = x + W*(y + H*z),
     * which cuBLAS already reads as column-major, and each cas matrix is
     * symmetric, so every axis is one multiply on the data as it lies:
     *
     *   X:  C_W * [W x HD]              one GEMM
     *   Y:  [W x H] * C_H, per z-slice  D batches, stride W*H
     *   Z:  [WH x D] * C_D              one GEMM
     *
     * This used to transpose the volume around each multiply -- four
     * transposes and two Y/Z swaps, each a full pass over memory. At 512^3
     * they took about 10 of the 58 ms, which went on data movement alone.
     *
     * Direction::Y holds the Width()-sized matrix and Direction::X the
     * Height()-sized one, per the constructor.
     */

    // Along X: deviceInOut -> deviceScratch.
    RAPIDHT_CUBLAS_CHECK(CublasGemmStridedBatched<T>::call(handle, CUBLAS_OP_N, CUBLAS_OP_N, W, H * D, W,
        &alpha, _impl->transformMatrices[(size_t)Direction::Y].Data(), W, 0, deviceInOut, W, 0, &beta,
        deviceScratch, W, 0, 1));

    // Along Y: deviceScratch -> deviceInOut, one W x H slice per batch.
    RAPIDHT_CUBLAS_CHECK(CublasGemmStridedBatched<T>::call(handle, CUBLAS_OP_N, CUBLAS_OP_N, W, H, H, &alpha,
        deviceScratch, W, plane, _impl->transformMatrices[(size_t)Direction::X].Data(), H, 0, &beta,
        deviceInOut, W, plane, D));

    // Along Z: deviceInOut -> deviceScratch.
    RAPIDHT_CUBLAS_CHECK(CublasGemmStridedBatched<T>::call(handle, CUBLAS_OP_N, CUBLAS_OP_N, W * H, D, D,
        &alpha, deviceInOut, W * H, 0, _impl->transformMatrices[(size_t)Direction::Z].Data(), D, 0, &beta,
        deviceScratch, W * H, 0, 1));

    // Three out-of-place multiplies leave the separable spectrum in the
    // scratch buffer, so without the correction it has to be copied back --
    // one plain pass over the volume in place of the Bracewell kernel's
    // four-point gather.
    if (separable) {
        RAPIDHT_CUDA_CHECK(cudaMemcpy(deviceInOut, deviceScratch,
            static_cast<size_t>(plane) * static_cast<size_t>(D) * sizeof(T), cudaMemcpyDeviceToDevice));
        RAPIDHT_CUDA_CHECK(cudaDeviceSynchronize());
        return;
    }

    // The correction reads mirrored points and cannot share its input and
    // output buffer, which conveniently lands the result in deviceInOut, as
    // this method promises. It synchronises the device on return.
    BracewellTransform3D(deviceScratch, deviceInOut, W, H, D);
}

namespace {

/*
 * RAPIDHT_TRACE_KERNELS=1 makes the factored path time each of its kernels
 * with CUDA events and print one line per call to stderr. It exists because
 * the profiler is not always usable (nsys from the Ubuntu archive ships
 * without its report importer); the events cost nothing when it is unset.
 */
class KernelTrace {
public:
    KernelTrace()
    {
        const char* flag = std::getenv("RAPIDHT_TRACE_KERNELS");
        _enabled = (flag != nullptr && flag[0] != '\0' && flag[0] != '0');
    }
    ~KernelTrace()
    {
        // Only the events that were created: destroying a null handle fails
        // with cudaErrorInvalidResourceHandle, and an ignored failure still
        // becomes the pending error that the next cudaGetLastError reports --
        // which is how this first showed up, as a "failed" kernel launch.
        for (int i = 0; i < _count; ++i) {
            cudaEventDestroy(_events[i]);
        }
    }
    KernelTrace(const KernelTrace&) = delete;
    KernelTrace& operator=(const KernelTrace&) = delete;

    /// Marks the end of the previous phase and the start of the next, `name`.
    void Mark(const char* name)
    {
        if (!_enabled || _count >= kMax) {
            return;
        }
        RAPIDHT_CUDA_CHECK(cudaEventCreate(&_events[_count]));
        RAPIDHT_CUDA_CHECK(cudaEventRecord(_events[_count]));
        _names[_count] = name;
        ++_count;
    }

    /// Call after the last phase has been synchronised.
    void Print() const
    {
        if (!_enabled || _count < 2) {
            return;
        }
        std::fprintf(stderr, "[RapiDHT trace]");
        float total = 0.0f;
        for (int i = 0; i + 1 < _count; ++i) {
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, _events[i], _events[i + 1]);
            total += ms;
            std::fprintf(stderr, " %s %.3f ms,", _names[i], static_cast<double>(ms));
        }
        std::fprintf(stderr, " total %.3f ms\n", static_cast<double>(total));
    }

private:
    static constexpr int kMax = 8;
    bool _enabled = false;
    int _count = 0;
    cudaEvent_t _events[kMax] = {};
    const char* _names[kMax] = {};
};

} // namespace

template <typename T>
void HartleyTransform<T>::FactoredOnDevice(T* deviceData, bool separable)
{
    FactoredPasses(static_cast<const T*>(deviceData), deviceData, nullptr, separable);
}

/*
 * R-5: TIn = T is FactoredOnDevice, in place. For integer TIn the first
 * present pass reads `in` (FactoredAxisFrom, not in place) and every later one
 * runs in place on `deviceData`; at the end offset * N goes back into the zero
 * coefficient. The offset is resolved first, on the device (step 3.1): a
 * value is written where the kernels read it, a mean is reduced there. Where the first present pass is the fused last one (a 2D
 * transform of height 1) or no pass runs at all, the integers are converted
 * into deviceData first and the passes run as for float.
 */
template <typename T>
template <typename TIn>
void HartleyTransform<T>::FactoredPasses(
    const TIn* in, T* deviceData, const internal::IntegerOffset* policy, bool separable)
{
    PROFILE_FUNCTION();
    KernelTrace trace;
    constexpr bool kFromIntegers = !std::is_same<TIn, T>::value;
    bool inputRead = !kFromIntegers; // the integers are in deviceData now

    const size_t W = Width();
    const size_t H = (Height() == 0 ? 1 : Height());
    const size_t D = (Depth() == 0 ? 1 : Depth());

    // The integer offset, on the device where the kernels read it.
    const T* offset = nullptr;
    bool returnOffset = false;
    if constexpr (kFromIntegers) {
        using Kind = internal::IntegerOffset::Kind;
        internal::DeviceArray<unsigned long long>& slots = _impl->integerOffset;
        if (slots.Size() < 3) {
            slots.Resize(3);
            const unsigned long long zero[3] = { 0, 0, 0 };
            slots.Upload(zero, 3); // also waits for the allocation on its stream
        }
        T* slot = reinterpret_cast<T*>(slots.Data() + 1);
        offset = slot;
        const internal::IntegerOffset none;
        const internal::IntegerOffset& p = policy != nullptr ? *policy : none;
        if (p.kind == Kind::Mean || p.kind == Kind::SampledMean) {
            trace.Mark("mean");
            const size_t step = p.kind == Kind::Mean ? 1 : (p.step == 0 ? 1 : p.step);
            IntegerMeanOffset(in, W, H * D, step, slots.Data(), slot);
            returnOffset = true;
        } else {
            const double value = p.kind == Kind::Value ? p.value : 0.0;
            SetIntegerOffset(slot, value);
            returnOffset = value != 0.0;
        }
    } else {
        (void)policy;
    }

    // The geometry of Series1D: per axis, the stride along a line, the lane
    // axis that neighbouring lines run along, and the remaining axis.
    struct Geometry {
        Direction axis;
        size_t axisStride, laneStride, laneLength, otherStride, otherLength;
    };
    // The fastest axis goes last (R-4 step 3.1): the separable transform does
    // not depend on the order, and with x last the Bracewell combination can
    // be folded into that pass -- the mirror in x lies inside each line, so a
    // block needs only the four lines (y, z), (-y, z), (y, -z), (-y, -z).
    const Geometry passes[] = {
        { Direction::Z, W * H, 1, W, W, H },
        { Direction::X, W, 1, W, W * H, D },
        { Direction::Y, 1, W, H, W * H, D }, // along the fastest axis
    };
    // Named by memory layout, not by the historical Direction names: "x" is
    // the fastest axis (Width), "z" the slowest.
    const char* const passNames[] = { "axis-z(depth)", "axis-y(height)", "axis-x(width)" };
    int passIndex = 0;
    bool bracewellDone = false;

    for (const Geometry& g : passes) {
        const char* passName = passNames[passIndex++];
        const size_t a = static_cast<size_t>(g.axis);
        const internal::FactoredSplit& split = _impl->factoredSplit[a];
        if (split.n <= 1) {
            continue; // absent axis (1D, 2D) or length 1
        }
        trace.Mark(passName);
        const size_t n1 = split.n1;
        const size_t n2 = split.n2;
        const size_t pairs = (n1 / 2 == 0 ? 1 : n1 / 2);
        const T* t = _impl->factoredTables[a].Data();

        FactoredAxisTables<T> tables;
        tables.c1 = t;
        tables.c2 = tables.c1 + n1 * n1;
        tables.cHalf = tables.c2 + n2 * n2;
        tables.twC = tables.cHalf + n2 * n2;
        tables.twD = tables.twC + pairs * n2;
        tables.n = static_cast<int>(split.n);
        tables.n1 = static_cast<int>(n1);
        tables.n2 = static_cast<int>(n2);

        // The x pass of a true 2D or 3D transform takes the Bracewell
        // combination along (R-4 step 3.3): its groups of four mirror lines
        // hold every term, which saves a whole pass over the volume.
        const bool last = &g == &passes[std::size(passes) - 1];
        if constexpr (kFromIntegers) {
            if (!inputRead) {
                inputRead = true;
                if (!(last && !separable && Height() > 0)) {
                    FactoredAxisFrom(in, deviceData, offset, tables, g.axisStride, g.laneStride, g.laneLength,
                        g.otherStride, g.otherLength);
                    continue;
                }
                ConvertFromIntegers(in, deviceData, offset, W * H * D);
            }
        }
        if (last && !separable && Height() > 0 && FactoredLastAxisBracewell(deviceData, tables, H, D)) {
            bracewellDone = true;
            continue;
        }
        FactoredAxis(deviceData, tables, g.axisStride, g.laneStride, g.laneLength, g.otherStride, g.otherLength);
    }
    if constexpr (kFromIntegers) {
        if (!inputRead) {
            ConvertFromIntegers(in, deviceData, offset, W * H * D); // every axis of length 1
        }
    } else {
        (void)in;
    }

    if (!separable && !bracewellDone) {
        trace.Mark("bracewell");
        if (Depth() > 0) {
            BracewellInPlace3D(deviceData, static_cast<int>(W), static_cast<int>(H), static_cast<int>(D));
        } else if (Height() > 0) {
            BracewellInPlace2D(deviceData, static_cast<int>(W), static_cast<int>(H));
        }
    }
    if constexpr (kFromIntegers) {
        if (returnOffset) {
            trace.Mark("offset");
            AddOffsetToFirst(deviceData, offset, static_cast<double>(W * H * D));
        }
    } else {
        (void)returnOffset;
    }
    trace.Mark("end");
    // Every other device path returns with the device idle; so does this one,
    // and a kernel fault surfaces here rather than at some later call.
    RAPIDHT_CUDA_CHECK(cudaDeviceSynchronize());
    trace.Print();
}

/*
 * R-6 step 1.2: circular convolution on the device. z and y passes of the
 * separable transform, the fused x pass (FactoredConvolveX: transform,
 * product, transform), y and z again -- five passes where forward, product
 * and inverse took seven. The axes are named by memory layout, as in
 * FactoredPasses (Direction::Y is the fastest axis there).
 */
template <typename T>
void HartleyTransform<T>::FactoredConvolvePasses(
    T* data, const T* spectrum, bool pair, const T* prepared, bool prepareOnly)
{
    PROFILE_FUNCTION();
    const size_t W = Width();
    const size_t H = (Height() == 0 ? 1 : Height());
    const size_t D = (Depth() == 0 ? 1 : Depth());

    if (_mode == Modes::GPUFFT) {
        // B-710: no passes to share or fuse here. The transform (separable for
        // an even kernel, true for any), the product, the transform again; a
        // bank's "prepared" field is the field itself.
        if (prepareOnly) {
            return;
        }
        if (prepared != nullptr) {
            RAPIDHT_CUDA_CHECK(cudaMemcpy(data, prepared, W * H * D * sizeof(T), cudaMemcpyDeviceToDevice));
        }
        FftOnDevice(data, !pair);
        ConvolutionProduct(data, spectrum, W, H, D, pair);
        FftOnDevice(data, !pair);
        return;
    }

    KernelTrace trace;
    struct Geometry {
        Direction axis;
        size_t axisStride, laneStride, laneLength, otherStride, otherLength;
    };
    const Geometry zPass { Direction::Z, W * H, 1, W, W, H };
    const Geometry yPass { Direction::X, W, 1, W, W * H, D };
    const Geometry xPass { Direction::Y, 1, W, H, W * H, D };

    auto present = [&](Direction axis) { return _impl->factoredSplit[static_cast<size_t>(axis)].n > 1; };
    auto tablesOf = [&](Direction axis) {
        const size_t a = static_cast<size_t>(axis);
        const internal::FactoredSplit& split = _impl->factoredSplit[a];
        const size_t n1 = split.n1;
        const size_t n2 = split.n2;
        const size_t pairs = (n1 / 2 == 0 ? 1 : n1 / 2);
        FactoredAxisTables<T> tables;
        tables.c1 = _impl->factoredTables[a].Data();
        tables.c2 = tables.c1 + n1 * n1;
        tables.cHalf = tables.c2 + n2 * n2;
        tables.twC = tables.cHalf + n2 * n2;
        tables.twD = tables.twC + pairs * n2;
        tables.n = static_cast<int>(split.n);
        tables.n1 = static_cast<int>(n1);
        tables.n2 = static_cast<int>(n2);
        return tables;
    };
    auto run = [&](const Geometry& g, const char* name) {
        if (present(g.axis)) {
            trace.Mark(name);
            FactoredAxis(data, tablesOf(g.axis), g.axisStride, g.laneStride, g.laneLength, g.otherStride,
                g.otherLength);
        }
    };

    if (prepared != nullptr) {
        RAPIDHT_CUDA_CHECK(cudaMemcpy(data, prepared, W * H * D * sizeof(T), cudaMemcpyDeviceToDevice));
    } else {
        run(zPass, "axis-z(depth)");
        run(yPass, "axis-y(height)");
    }
    if (prepareOnly) {
        trace.Mark("end");
        RAPIDHT_CUDA_CHECK(cudaDeviceSynchronize());
        trace.Print();
        return;
    }

    trace.Mark("convolve-x");
    if (present(xPass.axis) && FactoredConvolveX(data, spectrum, tablesOf(xPass.axis), H, D, pair)) {
        run(yPass, "axis-y(height)");
        run(zPass, "axis-z(depth)");
        trace.Mark("end");
        RAPIDHT_CUDA_CHECK(cudaDeviceSynchronize());
        trace.Print();
        return;
    }

    // No fused pass: finish the forward transform (x, and B for any kernel),
    // the product over the whole spectrum, the transform again.
    run(xPass, "axis-x(width)");
    if (pair) {
        trace.Mark("bracewell");
        if (Depth() > 0) {
            BracewellInPlace3D(data, static_cast<int>(W), static_cast<int>(H), static_cast<int>(D));
        } else if (Height() > 0) {
            BracewellInPlace2D(data, static_cast<int>(W), static_cast<int>(H));
        }
    }
    trace.Mark("product");
    ConvolutionProduct(data, spectrum, W, H, D, pair);
    trace.Mark("end");
    RAPIDHT_CUDA_CHECK(cudaDeviceSynchronize());
    trace.Print();
    FactoredOnDevice(data, !pair);
}

template <typename T>
void HartleyTransform<T>::FactoredOnHost(T* hostData, bool separable)
{
    const size_t total = Width() * (Height() == 0 ? 1 : Height()) * (Depth() == 0 ? 1 : Depth());
    auto& staging = _impl->Staging(total);
    staging.Upload(hostData, total);
    FactoredOnDevice(staging.Data(), separable);
    staging.Download(hostData, total);
}

/* ------------------------------ Modes::GPUFFT ----------------------------- */

/*
 * B-105. cuFFT computes the real-to-complex transform into a half spectrum
 * (out of place: an in-place R2C would need the input padded to W/2 + 1
 * complex values per line, which the caller's layout is not), and one pass
 * turns it into the Hartley transform in the caller's buffer. The separable
 * transform is that one with the Bracewell pass applied once more, since the
 * Bracewell combination B is an involution and H = B S.
 */
template <typename T>
void HartleyTransform<T>::InitializeFft()
{
    const size_t W = Width();
    const size_t H = (Height() == 0 ? 1 : Height());
    const size_t D = (Depth() == 0 ? 1 : Depth());
    constexpr size_t kMaxInt = 2147483647u;
    if (W > kMaxInt || H > kMaxInt || D > kMaxInt) {
        throw std::invalid_argument("Modes::GPUFFT: an extent exceeds what cuFFT takes.");
    }
    constexpr cufftType kType = std::is_same<T, float>::value ? CUFFT_R2C : CUFFT_D2Z;
    _impl->fftPlan = std::make_unique<internal::CufftPlan>();
    cufftHandle handle = 0;
    if (Height() == 0) {
        RAPIDHT_CUFFT_CHECK(cufftPlan1d(&handle, static_cast<int>(W), kType, 1));
    } else if (Depth() == 0) {
        RAPIDHT_CUFFT_CHECK(cufftPlan2d(&handle, static_cast<int>(H), static_cast<int>(W), kType));
    } else {
        RAPIDHT_CUFFT_CHECK(
            cufftPlan3d(&handle, static_cast<int>(D), static_cast<int>(H), static_cast<int>(W), kType));
    }
    *_impl->fftPlan->Create() = handle;
    _impl->fftSpectrum.Resize(2 * (W / 2 + 1) * H * D);
}

template <typename T>
void HartleyTransform<T>::FftOnDevice(T* deviceData, bool separable)
{
    PROFILE_FUNCTION();
    const int W = static_cast<int>(Width());
    const int H = static_cast<int>(Height() == 0 ? 1 : Height());
    const int D = static_cast<int>(Depth() == 0 ? 1 : Depth());
    T* spectrum = _impl->fftSpectrum.Data();
    // cuFFT wants its input aligned as its complex type (8 bytes in float, 16 in
    // double; CUFFT_INVALID_VALUE otherwise). A view into the middle of a tensor --
    // a batch of volumes of odd length -- may not be: read it from an aligned copy.
    // The Hartley and Bracewell passes write element by element, into the view itself.
    T* input = deviceData;
    if (reinterpret_cast<std::uintptr_t>(deviceData) % (2 * sizeof(T)) != 0) {
        const size_t total = static_cast<size_t>(W) * H * D;
        input = _impl->Staging(total).Data();
        RAPIDHT_CUDA_CHECK(cudaMemcpy(input, deviceData, total * sizeof(T), cudaMemcpyDeviceToDevice));
    }
    if constexpr (std::is_same<T, float>::value) {
        RAPIDHT_CUFFT_CHECK(cufftExecR2C(_impl->fftPlan->Get(), reinterpret_cast<cufftReal*>(input),
            reinterpret_cast<cufftComplex*>(spectrum)));
    } else {
        RAPIDHT_CUFFT_CHECK(cufftExecD2Z(_impl->fftPlan->Get(), reinterpret_cast<cufftDoubleReal*>(input),
            reinterpret_cast<cufftDoubleComplex*>(spectrum)));
    }
    SpectrumToHartley(static_cast<const T*>(spectrum), deviceData, W, H, D);
    if (separable && Height() > 0) {
        if (Depth() == 0) {
            BracewellInPlace2D(deviceData, W, H);
        } else {
            BracewellInPlace3D(deviceData, W, H, D);
        }
    }
    RAPIDHT_CUDA_CHECK(cudaDeviceSynchronize());
}

template <typename T>
void HartleyTransform<T>::FftOnHost(T* hostData, bool separable)
{
    const size_t total = Width() * (Height() == 0 ? 1 : Height()) * (Depth() == 0 ? 1 : Depth());
    auto& staging = _impl->Staging(total);
    staging.Upload(hostData, total);
    FftOnDevice(staging.Data(), separable);
    staging.Download(hostData, total);
}

// Explicit instantiation is per translation unit: it only reaches members
// whose definition is visible here, so each backend file instantiates its
// own.
template void HartleyTransform<double>::DHT1DCuda(double*);
template void HartleyTransform<double>::DHT1DOnDevice(double*, double*);
template void HartleyTransform<double>::DHT2DCuda(double*, bool);
template void HartleyTransform<double>::DHT2DOnDevice(double*, double*, bool);
template void HartleyTransform<double>::DHT3DCuda(double*, bool);
template void HartleyTransform<double>::DHT3DOnDevice(double*, double*, bool);
template void HartleyTransform<double>::FactoredOnDevice(double*, bool);
template void HartleyTransform<double>::FactoredOnHost(double*, bool);
template void HartleyTransform<double>::InitializeFft();
template void HartleyTransform<double>::FftOnDevice(double*, bool);
template void HartleyTransform<double>::FftOnHost(double*, bool);
template void HartleyTransform<double>::FactoredConvolvePasses(double*, const double*, bool, const double*, bool);
template void HartleyTransform<float>::DHT1DCuda(float*);
template void HartleyTransform<float>::DHT1DOnDevice(float*, float*);
template void HartleyTransform<float>::DHT2DCuda(float*, bool);
template void HartleyTransform<float>::DHT2DOnDevice(float*, float*, bool);
template void HartleyTransform<float>::DHT3DCuda(float*, bool);
template void HartleyTransform<float>::DHT3DOnDevice(float*, float*, bool);
template void HartleyTransform<float>::FactoredOnDevice(float*, bool);
template void HartleyTransform<float>::FactoredOnHost(float*, bool);
template void HartleyTransform<float>::InitializeFft();
template void HartleyTransform<float>::FftOnDevice(float*, bool);
template void HartleyTransform<float>::FftOnHost(float*, bool);
template void HartleyTransform<float>::FactoredConvolvePasses(float*, const float*, bool, const float*, bool);
/*
 * R-5 step 4.2: the inverse of an integer volume. The offset goes into the
 * device slot first -- a value, or rint(H(0) / N), the rounded mean of the
 * volume being restored, for the mean policies -- and out of H(0); then the
 * passes of FactoredPasses in place, the last one (x with Bracewell) writing
 * ToIntegerSaturated(x, 1/N, offset) to `out`. Where the fused pass does not
 * apply (double, short x, 1D, separable) the passes and the Bracewell pass
 * run as usual and a kernel converts the whole volume.
 */
template <typename T>
template <typename TOut>
void HartleyTransform<T>::FactoredInversePasses(
    T* data, TOut* out, const internal::IntegerOffset& policy, size_t* saturated, bool separable)
{
    PROFILE_FUNCTION();
    KernelTrace trace;
    using Kind = internal::IntegerOffset::Kind;

    const size_t W = Width();
    const size_t H = (Height() == 0 ? 1 : Height());
    const size_t D = (Depth() == 0 ? 1 : Depth());
    const double count = static_cast<double>(W * H * D);
    const T scale = static_cast<T>(1.0 / count);

    internal::DeviceArray<unsigned long long>& slots = _impl->integerOffset;
    if (slots.Size() < 3) {
        slots.Resize(3);
        const unsigned long long zero[3] = { 0, 0, 0 };
        slots.Upload(zero, 3); // also waits for the allocation on its stream
    }
    T* offset = reinterpret_cast<T*>(slots.Data() + 1);
    unsigned long long* clamped = slots.Data() + 2;
    RAPIDHT_CUDA_CHECK(cudaMemsetAsync(clamped, 0, sizeof(unsigned long long)));
    trace.Mark("offset");
    if (policy.kind == Kind::Mean || policy.kind == Kind::SampledMean) {
        MeanFromFirst(data, count, offset);
        SubtractOffsetFromFirst(data, offset, count);
    } else {
        const double value = policy.kind == Kind::Value ? policy.value : 0.0;
        SetIntegerOffset(offset, value);
        if (value != 0.0) {
            SubtractOffsetFromFirst(data, offset, count);
        }
    }

    struct Geometry {
        Direction axis;
        size_t axisStride, laneStride, laneLength, otherStride, otherLength;
    };
    const Geometry passes[] = {
        { Direction::Z, W * H, 1, W, W, H },
        { Direction::X, W, 1, W, W * H, D },
        { Direction::Y, 1, W, H, W * H, D },
    };
    const char* const passNames[] = { "axis-z(depth)", "axis-y(height)", "axis-x(width)" };
    int passIndex = 0;
    bool written = false;
    for (const Geometry& g : passes) {
        const char* passName = passNames[passIndex++];
        const size_t a = static_cast<size_t>(g.axis);
        const internal::FactoredSplit& split = _impl->factoredSplit[a];
        if (split.n <= 1) {
            continue;
        }
        trace.Mark(passName);
        const size_t n1 = split.n1;
        const size_t n2 = split.n2;
        const size_t pairs = (n1 / 2 == 0 ? 1 : n1 / 2);
        const T* t = _impl->factoredTables[a].Data();
        FactoredAxisTables<T> tables;
        tables.c1 = t;
        tables.c2 = tables.c1 + n1 * n1;
        tables.cHalf = tables.c2 + n2 * n2;
        tables.twC = tables.cHalf + n2 * n2;
        tables.twD = tables.twC + pairs * n2;
        tables.n = static_cast<int>(split.n);
        tables.n1 = static_cast<int>(n1);
        tables.n2 = static_cast<int>(n2);
        const bool last = &g == &passes[std::size(passes) - 1];
        if (last && !separable && Height() > 0
            && FactoredLastAxisBracewellTo(data, out, scale, offset, clamped, tables, H, D)) {
            written = true;
            continue;
        }
        FactoredAxis(data, tables, g.axisStride, g.laneStride, g.laneLength, g.otherStride, g.otherLength);
    }
    if (!written) {
        if (!separable) {
            trace.Mark("bracewell");
            if (Depth() > 0) {
                BracewellInPlace3D(data, static_cast<int>(W), static_cast<int>(H), static_cast<int>(D));
            } else if (Height() > 0) {
                BracewellInPlace2D(data, static_cast<int>(W), static_cast<int>(H));
            }
        }
        trace.Mark("convert");
        ConvertToIntegers(static_cast<const T*>(data), out, W * H * D, scale, static_cast<const T*>(offset), clamped);
    }
    trace.Mark("end");
    RAPIDHT_CUDA_CHECK(cudaDeviceSynchronize());
    trace.Print();
    if (saturated != nullptr) {
        unsigned long long host = 0;
        RAPIDHT_CUDA_CHECK(cudaMemcpy(&host, clamped, sizeof(host), cudaMemcpyDeviceToHost));
        *saturated = static_cast<size_t>(host);
    }
}

template void HartleyTransform<float>::FactoredPasses<std::uint8_t>(const std::uint8_t*, float*, const internal::IntegerOffset*, bool);
template void HartleyTransform<float>::FactoredPasses<std::uint16_t>(const std::uint16_t*, float*, const internal::IntegerOffset*, bool);
template void HartleyTransform<double>::FactoredPasses<std::uint8_t>(const std::uint8_t*, double*, const internal::IntegerOffset*, bool);
template void HartleyTransform<double>::FactoredPasses<std::uint16_t>(const std::uint16_t*, double*, const internal::IntegerOffset*, bool);
template void HartleyTransform<float>::FactoredInversePasses<std::uint8_t>(
    float*, std::uint8_t*, const internal::IntegerOffset&, size_t*, bool);
template void HartleyTransform<float>::FactoredInversePasses<std::uint16_t>(
    float*, std::uint16_t*, const internal::IntegerOffset&, size_t*, bool);
template void HartleyTransform<double>::FactoredInversePasses<std::uint8_t>(
    double*, std::uint8_t*, const internal::IntegerOffset&, size_t*, bool);
template void HartleyTransform<double>::FactoredInversePasses<std::uint16_t>(
    double*, std::uint16_t*, const internal::IntegerOffset&, size_t*, bool);

} // namespace RapiDHT
