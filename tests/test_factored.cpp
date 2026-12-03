/*
 * Project: RapiDHT
 * File: tests/test_factored.cpp
 * Brief: R-4 -- the factored DHT steps against the O(N^2) definition.
 *
 * The CUDA kernel of R-4 runs these steps on a shared-memory tile; the host
 * reference here runs them on the same layout. Pinning the reference to the
 * definition first means a wrong device result can only be the kernel's own
 * fault, not the algebra's.
 */

#include "internal/factored.h"
#include "internal/integer_convert.h"

#include <rapidht/convolution.h>
#include <rapidht/device_volume.h>
#include <rapidht/transform.h>
#ifdef RAPIDHT_WITH_CUDA
#include <cuda_runtime.h>

#include "internal/device_access.h"
#endif

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "test_support.h"

using namespace RapiDHT;
using namespace RapiDHT::internal;
using namespace rapidht_test;

namespace {

/// Runs the factored steps on `lanes` copies-with-variation of a signal and
/// returns each line's result, so that a lane mix-up shows as a mismatch.
template <typename T>
std::vector<std::vector<double>> FactoredLines(size_t n, size_t lanes)
{
    const auto tables = MakeFactoredTables<T>(n);
    std::vector<T> tile(n * lanes), work(n * lanes);
    for (size_t l = 0; l < lanes; ++l) {
        const auto signal = MakeSignal(n + l); // a different signal per lane
        for (size_t i = 0; i < n; ++i) {
            tile[i * lanes + l] = static_cast<T>(signal[i + l]);
        }
    }
    FactoredDhtLanes(tile.data(), work.data(), lanes, tables);

    std::vector<std::vector<double>> out(lanes, std::vector<double>(n));
    for (size_t l = 0; l < lanes; ++l) {
        for (size_t i = 0; i < n; ++i) {
            out[l][i] = static_cast<double>(tile[i * lanes + l]);
        }
    }
    return out;
}

template <typename T>
void ExpectLinesMatchDefinition(double tolerance)
{
    for (size_t n = 1; n <= 1024; n <<= 1) {
        for (const size_t lanes : { size_t { 1 }, size_t { 3 } }) {
            SCOPED_TRACE("n " + std::to_string(n) + ", lanes " + std::to_string(lanes));
            const auto lines = FactoredLines<T>(n, lanes);
            for (size_t l = 0; l < lanes; ++l) {
                const auto signal = MakeSignal(n + l);
                const std::vector<double> input(signal.begin() + static_cast<long>(l), signal.end());
                ExpectClose(lines[l], ReferenceDht(input, Dims::Of(n, 0, 0)), tolerance);
            }
        }
    }
}

/// Integers of type TIn over its full range, different per lane, from a
/// fixed formula (Knuth's multiplicative hash): no two lanes alike.
template <typename TIn>
std::vector<TIn> IntegerLines(size_t n, size_t lanes)
{
    std::vector<TIn> in(n * lanes);
    for (size_t i = 0; i < n; ++i) {
        for (size_t l = 0; l < lanes; ++l) {
            const uint32_t h = static_cast<uint32_t>((i * 7 + l * 131 + 1) * 2654435761u);
            in[i * lanes + l] = static_cast<TIn>(h >> (32 - 8 * sizeof(TIn)));
        }
    }
    return in;
}

/// Offsets of R-5: none, half the range, and an arbitrary one.
template <typename TIn>
std::vector<double> IntegerOffsets()
{
    return sizeof(TIn) == 1 ? std::vector<double> { 0.0, 128.0, 77.0 } : std::vector<double> { 0.0, 32768.0, 12345.0 };
}

/// R-5 step 2.1: FactoredDhtLanesFrom against the definition of the DHT of
/// (x - offset), line by line.
template <typename TIn, typename T>
void ExpectIntegerLinesMatchDefinition(double tolerance)
{
    constexpr size_t lanes = 3;
    for (size_t n = 1; n <= 1024; n <<= 1) {
        const auto tables = MakeFactoredTables<T>(n);
        const auto in = IntegerLines<TIn>(n, lanes);
        for (const double offset : IntegerOffsets<TIn>()) {
            SCOPED_TRACE("n " + std::to_string(n) + ", offset " + std::to_string(offset));
            std::vector<T> tile(n * lanes), work(n * lanes);
            FactoredDhtLanesFrom(in.data(), static_cast<T>(offset), tile.data(), work.data(), lanes, tables);
            for (size_t l = 0; l < lanes; ++l) {
                std::vector<double> line(n), got(n);
                for (size_t i = 0; i < n; ++i) {
                    line[i] = static_cast<double>(in[i * lanes + l]) - offset;
                    got[i] = static_cast<double>(tile[i * lanes + l]);
                }
                ExpectClose(got, ReferenceDht(line, Dims::Of(n, 0, 0)), tolerance);
            }
        }
    }
}

/// Rule 9 of docs/R5_PLAN.md: reading the integers in step 1 is the float path
/// on a pre-converted input, bit for bit.
template <typename TIn, typename T>
void ExpectIntegerLinesBitIdenticalToConverted()
{
    constexpr size_t lanes = 5;
    for (size_t n = 1; n <= 1024; n <<= 1) {
        const auto tables = MakeFactoredTables<T>(n);
        const auto in = IntegerLines<TIn>(n, lanes);
        for (const double offset : IntegerOffsets<TIn>()) {
            SCOPED_TRACE("n " + std::to_string(n) + ", offset " + std::to_string(offset));
            std::vector<T> fromIntegers(n * lanes), converted(n * lanes), work(n * lanes);
            FactoredDhtLanesFrom(in.data(), static_cast<T>(offset), fromIntegers.data(), work.data(), lanes, tables);
            for (size_t i = 0; i < n * lanes; ++i) {
                converted[i] = static_cast<T>(in[i]) - static_cast<T>(offset);
            }
            FactoredDhtLanes(converted.data(), work.data(), lanes, tables);
            ASSERT_EQ(0, std::memcmp(fromIntegers.data(), converted.data(), n * lanes * sizeof(T)));
        }
    }
}

} // namespace

TEST(Factored, IntegerLinesMatchDefinition_Double)
{
    ExpectIntegerLinesMatchDefinition<uint8_t, double>(1e-11);
    ExpectIntegerLinesMatchDefinition<uint16_t, double>(1e-11);
}

TEST(Factored, IntegerLinesMatchDefinition_Float)
{
    ExpectIntegerLinesMatchDefinition<uint8_t, float>(2e-5);
    ExpectIntegerLinesMatchDefinition<uint16_t, float>(2e-5);
}

TEST(Factored, IntegerLinesAreBitIdenticalToConvertedInput)
{
    ExpectIntegerLinesBitIdenticalToConverted<uint8_t, float>();
    ExpectIntegerLinesBitIdenticalToConverted<uint16_t, float>();
    ExpectIntegerLinesBitIdenticalToConverted<uint8_t, double>();
    ExpectIntegerLinesBitIdenticalToConverted<uint16_t, double>();
}

TEST(Factored, SplitsIntoBalancedPowersOfTwo)
{
    EXPECT_EQ(SplitLength(1).n1, 1u);
    EXPECT_EQ(SplitLength(2).n1, 2u);
    EXPECT_EQ(SplitLength(8).n1, 4u);
    EXPECT_EQ(SplitLength(512).n1, 32u);
    EXPECT_EQ(SplitLength(512).n2, 16u);
    EXPECT_EQ(SplitLength(1024).n1, 32u);
    EXPECT_THROW(SplitLength(12), std::invalid_argument);
    EXPECT_THROW(SplitLength(0), std::invalid_argument);
}

TEST(Factored, LinesMatchDefinition_Double)
{
    ExpectLinesMatchDefinition<double>(1e-11);
}

TEST(Factored, LinesMatchDefinition_Float)
{
    ExpectLinesMatchDefinition<float>(2e-5);
}

// The whole 3D path the kernel will take: the factored steps along each axis
// (the separable transform), then the Bracewell correction, against the true
// 3D definition. Non-cubic, with every axis split differently.
TEST(Factored, TrueThreeDimensionalTransformMatchesDefinition)
{
    const size_t W = 16, H = 8, D = 32;
    const Dims dims = Dims::Of(W, H, D);
    const auto input = MakeSignal(dims.Total());
    std::vector<double> v = input;

    const size_t extents[3] = { W, H, D };
    const size_t strides[3] = { 1, W, W * H };
    for (int axis = 0; axis < 3; ++axis) {
        const size_t n = extents[axis];
        const auto tables = MakeFactoredTables<double>(n);
        std::vector<double> tile(n), work(n);
        for (size_t base = 0; base < dims.Total(); ++base) {
            // A line starts wherever this axis's coordinate is zero.
            if ((base / strides[axis]) % n != 0) {
                continue;
            }
            for (size_t i = 0; i < n; ++i) {
                tile[i] = v[base + i * strides[axis]];
            }
            FactoredDhtLanes(tile.data(), work.data(), 1, tables);
            for (size_t i = 0; i < n; ++i) {
                v[base + i * strides[axis]] = tile[i];
            }
        }
    }

    auto mirror = [](size_t i, size_t n) { return i == 0 ? 0 : n - i; };
    std::vector<double> truth(dims.Total());
    for (size_t k = 0; k < D; ++k) {
        for (size_t j = 0; j < H; ++j) {
            for (size_t i = 0; i < W; ++i) {
                const size_t im = mirror(i, W), jm = mirror(j, H), km = mirror(k, D);
                truth[dims.Index(i, j, k)] = 0.5
                                           * (v[dims.Index(im, j, k)] + v[dims.Index(i, jm, k)]
                                               + v[dims.Index(i, j, km)] - v[dims.Index(im, jm, km)]);
            }
        }
    }
    ExpectClose(truth, ReferenceDht(input, dims), 1e-10);
}

namespace {

/// The factored DHT along one axis of v, line by line, in T.
template <typename T>
void FactoredAlongAxis(std::vector<T>& v, const Dims& dims, int axis)
{
    const size_t extents[3] = { dims.width, dims.height, dims.depth };
    const size_t strides[3] = { 1, dims.width, dims.width * dims.height };
    const size_t n = extents[axis];
    if (n <= 1) {
        return;
    }
    const auto tables = MakeFactoredTables<T>(n);
    std::vector<T> tile(n), work(n);
    for (size_t base = 0; base < dims.Total(); ++base) {
        if ((base / strides[axis]) % n != 0) {
            continue;
        }
        for (size_t i = 0; i < n; ++i) {
            tile[i] = v[base + i * strides[axis]];
        }
        FactoredDhtLanes(tile.data(), work.data(), 1, tables);
        for (size_t i = 0; i < n; ++i) {
            v[base + i * strides[axis]] = tile[i];
        }
    }
}

/// The path the fused last pass will take on the GPU: z, then y, then x by
/// groups of four mirror lines with the Bracewell combination folded in.
/// Every (y, z) belongs to exactly one group, (y, z) with y <= H/2, z <= D/2.
template <typename T>
std::vector<double> FusedTransform(const std::vector<double>& input, const Dims& dims)
{
    std::vector<T> v(input.begin(), input.end());
    FactoredAlongAxis(v, dims, 2);
    FactoredAlongAxis(v, dims, 1);

    const size_t W = dims.width, H = dims.height, D = dims.depth;
    const auto tables = MakeFactoredTables<T>(W);
    std::vector<T> tile(4 * W), work(4 * W);
    for (size_t z = 0; z <= D / 2; ++z) {
        for (size_t y = 0; y <= H / 2; ++y) {
            const size_t my = (H - y) % H, mz = (D - z) % D;
            const size_t rows[4] = { W * (y + H * z), W * (my + H * z), W * (y + H * mz), W * (my + H * mz) };
            for (size_t i = 0; i < W; ++i) {
                for (size_t l = 0; l < 4; ++l) {
                    tile[i * 4 + l] = v[rows[l] + i];
                }
            }
            FactoredDhtBracewellGroup(tile.data(), work.data(), tables);
            for (size_t i = 0; i < W; ++i) {
                for (size_t l = 0; l < 4; ++l) {
                    v[rows[l] + i] = tile[i * 4 + l];
                }
            }
        }
    }
    return std::vector<double>(v.begin(), v.end());
}

template <typename T>
void ExpectFusedMatchesDefinition(double tolerance)
{
    // Non-cubic, every axis split differently; then the shapes where a mirror
    // group degenerates: H = 2 (every y is its own mirror), D = 2, the 2D case
    // (D = 1, groups of two lines) and W = 2 (shortest line).
    const Dims shapes[] = {
        Dims::Of(16, 8, 32),
        Dims::Of(32, 4, 8),
        Dims::Of(8, 2, 16),
        Dims::Of(16, 16, 2),
        Dims::Of(32, 16, 0),
        Dims::Of(64, 2, 0),
        Dims::Of(2, 8, 4),
    };
    for (const Dims& dims : shapes) {
        SCOPED_TRACE(std::to_string(dims.width) + "x" + std::to_string(dims.height) + "x"
                     + std::to_string(dims.depth));
        const auto input = MakeSignal(dims.Total());
        ExpectClose(FusedTransform<T>(input, dims), ReferenceDht(input, dims), tolerance);
    }
}

} // namespace

TEST(Factored, FusedBracewellGroupMatchesDefinition_Double)
{
    ExpectFusedMatchesDefinition<double>(1e-11);
}

TEST(Factored, FusedBracewellGroupMatchesDefinition_Float)
{
    ExpectFusedMatchesDefinition<float>(2e-5);
}

TEST(Factored, ToIntegerSaturatedRoundsAndClamps)
{
    // R-5 step 4.1: to nearest with ties to even, clamped to the type, each
    // clamped value (and NaN) counted.
    size_t saturated = 0;
    EXPECT_EQ((ToIntegerSaturated<uint8_t>(2.5f, 1.0f, 0.0f, saturated)), 2);
    EXPECT_EQ((ToIntegerSaturated<uint8_t>(3.5f, 1.0f, 0.0f, saturated)), 4);
    EXPECT_EQ((ToIntegerSaturated<uint8_t>(-0.4f, 1.0f, 0.0f, saturated)), 0);
    EXPECT_EQ((ToIntegerSaturated<uint8_t>(255.4f, 1.0f, 0.0f, saturated)), 255);
    EXPECT_EQ((ToIntegerSaturated<uint16_t>(1000.0, 0.5, 100.0, saturated)), 600);
    EXPECT_EQ(saturated, 0u);
    EXPECT_EQ((ToIntegerSaturated<uint8_t>(-0.6f, 1.0f, 0.0f, saturated)), 0);
    EXPECT_EQ((ToIntegerSaturated<uint8_t>(255.6f, 1.0f, 0.0f, saturated)), 255);
    EXPECT_EQ((ToIntegerSaturated<uint16_t>(65535.6, 1.0, 0.0, saturated)), 65535);
    EXPECT_EQ((ToIntegerSaturated<uint16_t>(std::nan(""), 1.0, 0.0, saturated)), 0);
    EXPECT_EQ(saturated, 4u);
}

namespace {

/*
 * R-5 step 4.1: the inverse of an integer volume on the host, the way the
 * device will run it: offset * N out of H(0) (in double), z and y in place,
 * then x by groups of mirror lines with the Bracewell combination and the
 * conversion to TOut folded in (FactoredDhtBracewellGroupTo); a 1D line is
 * converted after its one pass. Returns the integers; `saturated` counts the
 * clamped voxels, each once.
 */
template <typename T, typename TOut>
std::vector<TOut> InverseToIntegers(
    const std::vector<double>& spectrum, const Dims& dims, double offset, size_t& saturated)
{
    const size_t N = dims.Total();
    std::vector<T> v(spectrum.begin(), spectrum.end());
    v[0] = static_cast<T>(spectrum[0] - offset * static_cast<double>(N));
    const T scale = static_cast<T>(1.0 / static_cast<double>(N));
    const T off = static_cast<T>(offset);
    std::vector<TOut> out(N);
    saturated = 0;
    const size_t W = dims.width, H = dims.height, D = dims.depth;
    if (H <= 1 && D <= 1) {
        FactoredAlongAxis(v, dims, 0);
        for (size_t i = 0; i < N; ++i) {
            out[i] = ToIntegerSaturated<TOut>(v[i], scale, off, saturated);
        }
        return out;
    }
    FactoredAlongAxis(v, dims, 2);
    FactoredAlongAxis(v, dims, 1);
    const auto tables = MakeFactoredTables<T>(W);
    std::vector<T> tile(4 * W), work(4 * W);
    std::vector<TOut> group(4 * W);
    for (size_t z = 0; z <= D / 2; ++z) {
        for (size_t y = 0; y <= H / 2; ++y) {
            const size_t my = (H - y) % H, mz = (D - z) % D;
            const size_t rows[4] = { W * (y + H * z), W * (my + H * z), W * (y + H * mz), W * (my + H * mz) };
            for (size_t i = 0; i < W; ++i) {
                for (size_t l = 0; l < 4; ++l) {
                    tile[i * 4 + l] = v[rows[l] + i];
                }
            }
            // A lane is a copy when its mirror in y or z is the line itself.
            unsigned counted = 0;
            for (unsigned l = 0; l < 4; ++l) {
                const bool copyY = (l & 1u) && my == y;
                const bool copyZ = (l & 2u) && mz == z;
                counted |= (copyY || copyZ) ? 0u : (1u << l);
            }
            saturated += FactoredDhtBracewellGroupTo(
                tile.data(), work.data(), tables, scale, off, group.data(), counted);
            for (size_t i = 0; i < W; ++i) {
                for (size_t l = 0; l < 4; ++l) {
                    out[rows[l] + i] = group[i * 4 + l];
                }
            }
        }
    }
    return out;
}

/// Integers over the full range of TOut on `dims`, from a fixed formula.
template <typename TOut>
std::vector<double> IntegerVolume(const Dims& dims)
{
    std::vector<double> x(dims.Total());
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = static_cast<double>(static_cast<uint32_t>((i + 1) * 2654435761u) >> (32 - 8 * sizeof(TOut)));
    }
    return x;
}

/// The definition's spectrum of an integer volume, back through
/// InverseToIntegers: every voxel exactly, none clamped -- with no offset,
/// half the range, an arbitrary one and the rounded mean. Then a spectrum of
/// twice the volume: the voxels above the range clamp to its top, counted.
template <typename T, typename TOut>
void ExpectInverseToIntegersRestores()
{
    const Dims shapes[] = { Dims::Of(16, 8, 32), Dims::Of(32, 4, 8), Dims::Of(8, 2, 16), Dims::Of(16, 16, 2),
        Dims::Of(32, 16, 0), Dims::Of(64, 2, 0), Dims::Of(2, 8, 4), Dims::Of(256, 0, 0) };
    for (const Dims& dims : shapes) {
        SCOPED_TRACE(std::to_string(dims.width) + "x" + std::to_string(dims.height) + "x"
                     + std::to_string(dims.depth));
        const auto x = IntegerVolume<TOut>(dims);
        const auto spectrum = ReferenceDht(x, dims);
        double mean = 0.0;
        for (const double v : x) {
            mean += v;
        }
        mean = std::rint(mean / static_cast<double>(x.size()));
        for (const double offset : { 0.0, IntegerMaxOf<TOut>() / 2 + 0.5, 77.0, mean }) {
            SCOPED_TRACE("offset " + std::to_string(offset));
            size_t saturated = 0;
            const auto got = InverseToIntegers<T, TOut>(spectrum, dims, offset, saturated);
            EXPECT_EQ(saturated, 0u);
            ASSERT_EQ(std::vector<double>(got.begin(), got.end()), x);
        }
        std::vector<double> twice(spectrum);
        size_t above = 0;
        std::vector<double> expected(x.size());
        for (size_t i = 0; i < x.size(); ++i) {
            expected[i] = std::min(2.0 * x[i], IntegerMaxOf<TOut>());
            above += 2.0 * x[i] > IntegerMaxOf<TOut>() ? 1 : 0;
        }
        for (double& v : twice) {
            v *= 2.0;
        }
        size_t saturated = 0;
        const auto got = InverseToIntegers<T, TOut>(twice, dims, mean, saturated);
        EXPECT_EQ(saturated, above);
        ASSERT_EQ(std::vector<double>(got.begin(), got.end()), expected);
    }
}

} // namespace

TEST(Factored, InverseToIntegersRestoresInput_Float)
{
    ExpectInverseToIntegersRestores<float, uint8_t>();
    ExpectInverseToIntegersRestores<float, uint16_t>();
}

TEST(Factored, InverseToIntegersRestoresInput_Double)
{
    ExpectInverseToIntegersRestores<double, uint8_t>();
    ExpectInverseToIntegersRestores<double, uint16_t>();
}

#ifdef RAPIDHT_WITH_CUDA
namespace {

struct IntegerShape {
    size_t width, height, depth;
};

/*
 * R-5 step 2.3 on the device: the transform of an integer volume
 * (DeviceAccess::ForwardFromIntegers -- the first present pass reads the
 * integers, offset * N back into H(0)) against the float path on the same
 * values converted beforehand, with the same offset returned to H(0) the same
 * way. Same passes, same kernel variants, same arithmetic: bit for bit.
 */
template <typename TIn>
void ExpectIntegerInputMatchesConvertedFloat(const IntegerShape& s, double offset, bool separable)
{
    const size_t count = s.width * (s.height == 0 ? 1 : s.height) * (s.depth == 0 ? 1 : s.depth);
    std::vector<TIn> host(count);
    for (size_t i = 0; i < count; ++i) {
        host[i] = static_cast<TIn>(static_cast<uint32_t>((i + 1) * 2654435761u) >> (32 - 8 * sizeof(TIn)));
    }

    HartleyTransform<float> transform(s.width, s.height, s.depth, Modes::GPUFactored);
    TIn* in = nullptr;
    ASSERT_EQ(cudaMalloc(&in, count * sizeof(TIn)), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(in, host.data(), count * sizeof(TIn), cudaMemcpyHostToDevice), cudaSuccess);
    DeviceVolume<float> out(count);
    internal::DeviceAccess::ForwardFromIntegers(transform, in, out, offset, separable);
    std::vector<float> got(count);
    out.Download(got.data());
    // The input is read, never written.
    std::vector<TIn> after(count);
    ASSERT_EQ(cudaMemcpy(after.data(), in, count * sizeof(TIn), cudaMemcpyDeviceToHost), cudaSuccess);
    cudaFree(in);
    ASSERT_EQ(after, host);

    std::vector<float> expected(count);
    for (size_t i = 0; i < count; ++i) {
        expected[i] = static_cast<float>(host[i]) - static_cast<float>(offset);
    }
    DeviceVolume<float> viaFloat(count);
    viaFloat.Upload(expected.data());
    if (separable) {
        transform.ForwardSeparable(viaFloat);
    } else {
        transform.ForwardTransform(viaFloat);
    }
    viaFloat.Download(expected.data());
    if (offset != 0.0) {
        expected[0] = static_cast<float>(static_cast<double>(expected[0]) + offset * static_cast<double>(count));
    }
    ASSERT_EQ(got, expected);
}

} // namespace

TEST(Factored, IntegerInputMatchesConvertedFloat_GPU)
{
    SKIP_IF_NO_GPU();
    // Cubes on each kernel variant of z (128, 256 and 512 take different ones),
    // unequal axes, 2D and 1D (the first present pass is y, then x), a 2D
    // transform of height 1 (its first pass is the fused last one, so the
    // integers are converted first) and axes too short for the pipelined
    // kernel (converted first as well).
    const IntegerShape shapes[] = { { 128, 128, 128 }, { 32, 64, 256 }, { 64, 32, 512 }, { 512, 256, 0 },
        { 1024, 0, 0 }, { 64, 1, 0 }, { 8, 4, 16 } };
    for (const IntegerShape& s : shapes) {
        for (const bool separable : { false, true }) {
            if (separable && s.height == 0) {
                continue; // 1D has no separable variant
            }
            SCOPED_TRACE(std::to_string(s.width) + "x" + std::to_string(s.height) + "x" + std::to_string(s.depth)
                         + (separable ? ", separable" : ""));
            for (const double offset : { 0.0, 128.0, 77.0 }) {
                ExpectIntegerInputMatchesConvertedFloat<uint8_t>(s, offset, separable);
            }
            for (const double offset : { 0.0, 32768.0, 12345.0 }) {
                ExpectIntegerInputMatchesConvertedFloat<uint16_t>(s, offset, separable);
            }
        }
    }
}

TEST(Factored, IntegerInputAtBenchmarkSizes_GPU)
{
    SKIP_IF_NO_GPU();
    // The sizes the benchmark times: the first pass along z at 512^3 takes the
    // four-tile in-place kernel, which the shapes above do not reach.
    ExpectIntegerInputMatchesConvertedFloat<uint16_t>({ 256, 256, 256 }, 32768.0, false);
    ExpectIntegerInputMatchesConvertedFloat<uint16_t>({ 512, 512, 512 }, 25914.0, false);
    ExpectIntegerInputMatchesConvertedFloat<uint8_t>({ 512, 512, 512 }, 128.0, true);
}

TEST(Factored, IntegerInput2DAnd1D_GPU)
{
    SKIP_IF_NO_GPU();
    // R-5 step 2.6: in 2D the first present pass is y, in 1D the only one (x,
    // which the pipelined kernel cannot take -- one line -- so the integers are
    // converted first). 512^2-2048^2, unequal sides, 1D up to 2048 (the
    // longest axis GPUFactored takes).
    const IntegerShape shapes[] = { { 512, 512, 0 }, { 1024, 1024, 0 }, { 2048, 2048, 0 }, { 2048, 512, 0 },
        { 512, 2048, 0 }, { 512, 0, 0 }, { 1024, 0, 0 }, { 2048, 0, 0 } };
    for (const IntegerShape& s : shapes) {
        for (const bool separable : { false, true }) {
            if (separable && s.height == 0) {
                continue;
            }
            SCOPED_TRACE(std::to_string(s.width) + "x" + std::to_string(s.height) + (separable ? ", separable" : ""));
            ExpectIntegerInputMatchesConvertedFloat<uint8_t>(s, 128.0, separable);
            ExpectIntegerInputMatchesConvertedFloat<uint16_t>(s, 32768.0, separable);
            ExpectIntegerInputMatchesConvertedFloat<uint16_t>(s, 0.0, separable);
        }
    }
}

namespace {

/*
 * R-5 step 3.1: every offset policy against the same transform with the
 * offset the policy should give, computed on the host and passed as a value
 * -- bit for bit, so a mean reduced on the device is checked exactly -- and,
 * for the mean policies, H(0) against the exact sum of the input: within one
 * ulp of float of it (the centred sum is small, and offset * N is added in
 * double). Not for a value far from the mean: then the centred sum is large
 * and carries the float error of no offset at all (77 at 512^3 uint16 put
 * H(0) 2 ulp off).
 */
template <typename TIn>
void ExpectOffsetPolicies(const IntegerShape& s)
{
    using internal::IntegerOffset;
    const size_t H = s.height == 0 ? 1 : s.height;
    const size_t D = s.depth == 0 ? 1 : s.depth;
    const size_t count = s.width * H * D;
    std::vector<TIn> host(count);
    for (size_t i = 0; i < count; ++i) {
        // Values well above zero, as in a tomogram: the mean is far from it.
        const uint32_t r = static_cast<uint32_t>((i + 1) * 2654435761u) >> (32 - 8 * sizeof(TIn) + 2);
        host[i] = static_cast<TIn>(r + (1u << (8 * sizeof(TIn) - 1)));
    }
    double exact = 0.0;
    for (const TIn v : host) {
        exact += v;
    }
    auto sampledMean = [&](size_t step) {
        double sum = 0.0;
        size_t n = 0;
        for (size_t line = 0; line < H * D; line += step) {
            for (size_t x = 0; x < s.width; ++x) {
                sum += host[line * s.width + x];
            }
            n += s.width;
        }
        return std::rint(sum / static_cast<double>(n));
    };

    HartleyTransform<float> transform(s.width, s.height, s.depth, Modes::GPUFactored);
    TIn* in = nullptr;
    ASSERT_EQ(cudaMalloc(&in, count * sizeof(TIn)), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(in, host.data(), count * sizeof(TIn), cudaMemcpyHostToDevice), cudaSuccess);
    auto run = [&](const IntegerOffset& policy) {
        DeviceVolume<float> out(count);
        internal::DeviceAccess::ForwardFromIntegers(transform, in, out, policy);
        std::vector<float> got(count);
        out.Download(got.data());
        return got;
    };
    const std::pair<IntegerOffset, double> cases[] = {
        { IntegerOffset::NoOffset(), 0.0 },
        { IntegerOffset::Of(77.0), 77.0 },
        { IntegerOffset::MeanOfAll(), sampledMean(1) },
        { IntegerOffset::Default(), sampledMean(64) },
        { IntegerOffset::MeanOfEvery(7), sampledMean(7) },
    };
    for (const auto& [policy, offset] : cases) {
        SCOPED_TRACE("policy " + std::to_string(static_cast<int>(policy.kind)) + ", offset " + std::to_string(offset));
        const std::vector<float> got = run(policy);
        ASSERT_EQ(got, run(IntegerOffset::Of(offset)));
        if (policy.kind == IntegerOffset::Kind::Mean || policy.kind == IntegerOffset::Kind::SampledMean) {
            const float exactF = static_cast<float>(exact);
            EXPECT_GE(got[0], std::nextafter(exactF, -INFINITY));
            EXPECT_LE(got[0], std::nextafter(exactF, INFINITY));
        }
    }
    cudaFree(in);
}

} // namespace

TEST(Factored, IntegerOffsetPolicies_GPU)
{
    SKIP_IF_NO_GPU();
    // Each kernel variant of the first pass (128^3, 512^3 -- the wide uint16
    // read), unequal axes, 2D, 1D, and a width of 2, which the mean reads value
    // by value rather than by quads.
    const IntegerShape shapes[] = { { 128, 128, 128 }, { 512, 512, 512 }, { 64, 32, 16 }, { 512, 256, 0 },
        { 1024, 0, 0 }, { 2, 64, 64 } };
    for (const IntegerShape& s : shapes) {
        SCOPED_TRACE(std::to_string(s.width) + "x" + std::to_string(s.height) + "x" + std::to_string(s.depth));
        ExpectOffsetPolicies<uint8_t>(s);
        ExpectOffsetPolicies<uint16_t>(s);
    }
}

namespace {

/*
 * R-5 step 4.2: the inverse into integers on the device against the float
 * path on the same values -- the offset out of H(0) the same way (rint(H(0) /
 * N) for the mean policy, in double), the same passes (ForwardTransform or
 * ForwardSeparable), then ToIntegerSaturated on the host, the function the
 * kernel runs. Bit for bit, and the clamped count too. `gain` scales the
 * spectrum: 2 pushes voxels above the range, so the count is not zero.
 */
template <typename TOut>
void ExpectInverseMatchesHost(const IntegerShape& s, const internal::IntegerOffset& policy, bool separable, double gain)
{
    using internal::IntegerOffset;
    const size_t H = s.height == 0 ? 1 : s.height;
    const size_t D = s.depth == 0 ? 1 : s.depth;
    const size_t count = s.width * H * D;
    std::vector<float> spectrum(count);
    {
        // A realistic spectrum: the forward transform of integers of TOut.
        std::vector<TOut> host(count);
        for (size_t i = 0; i < count; ++i) {
            host[i] = static_cast<TOut>(static_cast<uint32_t>((i + 1) * 2654435761u) >> (32 - 8 * sizeof(TOut)));
        }
        HartleyTransform<float> forward(s.width, s.height, s.depth, Modes::GPUFactored);
        TOut* in = nullptr;
        ASSERT_EQ(cudaMalloc(&in, count * sizeof(TOut)), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(in, host.data(), count * sizeof(TOut), cudaMemcpyHostToDevice), cudaSuccess);
        DeviceVolume<float> out(count);
        internal::DeviceAccess::ForwardFromIntegers(forward, in, out, IntegerOffset::Default(), separable);
        cudaFree(in);
        out.Download(spectrum.data());
        for (float& v : spectrum) {
            v = static_cast<float>(v * gain);
        }
    }
    HartleyTransform<float> transform(s.width, s.height, s.depth, Modes::GPUFactored);

    // The device.
    DeviceVolume<float> work(count);
    work.Upload(spectrum.data());
    TOut* got = nullptr;
    ASSERT_EQ(cudaMalloc(&got, count * sizeof(TOut)), cudaSuccess);
    size_t saturated = 0;
    internal::DeviceAccess::InverseToIntegers(transform, work, got, policy, &saturated, separable);
    std::vector<TOut> device(count);
    ASSERT_EQ(cudaMemcpy(device.data(), got, count * sizeof(TOut), cudaMemcpyDeviceToHost), cudaSuccess);
    cudaFree(got);

    // The host, on the float path's values.
    const double n = static_cast<double>(count);
    float offset = 0.0f;
    if (policy.kind == IntegerOffset::Kind::Mean || policy.kind == IntegerOffset::Kind::SampledMean) {
        offset = static_cast<float>(std::rint(static_cast<double>(spectrum[0]) / n));
    } else if (policy.kind == IntegerOffset::Kind::Value) {
        offset = static_cast<float>(policy.value);
    }
    std::vector<float> centred = spectrum;
    if (offset != 0.0f) {
        centred[0] = static_cast<float>(static_cast<double>(centred[0]) - static_cast<double>(offset) * n);
    }
    DeviceVolume<float> viaFloat(count);
    viaFloat.Upload(centred.data());
    if (separable) {
        transform.ForwardSeparable(viaFloat);
    } else {
        transform.ForwardTransform(viaFloat);
    }
    viaFloat.Download(centred.data());
    const float scale = static_cast<float>(1.0 / n);
    size_t expectedSaturated = 0;
    std::vector<TOut> expected(count);
    for (size_t i = 0; i < count; ++i) {
        expected[i] = ToIntegerSaturated<TOut>(centred[i], scale, offset, expectedSaturated);
    }
    ASSERT_EQ(device, expected);
    EXPECT_EQ(saturated, expectedSaturated);
    if (gain > 1.0) {
        EXPECT_GT(saturated, 0u);
    }
}

} // namespace

TEST(Factored, IntegerInverseMatchesHost_GPU)
{
    SKIP_IF_NO_GPU();
    using internal::IntegerOffset;
    // The fused last pass in each variant (128^3 through the work buffer,
    // 512^3 in place), unequal axes, 2D, and the fallback with a conversion
    // kernel: 1D, axes too short for the fused pass, the separable inverse.
    const IntegerShape shapes[] = { { 128, 128, 128 }, { 512, 512, 512 }, { 64, 32, 16 }, { 512, 256, 0 },
        { 1024, 0, 0 }, { 8, 4, 16 } };
    for (const IntegerShape& s : shapes) {
        for (const bool separable : { false, true }) {
            if (separable && s.height == 0) {
                continue;
            }
            SCOPED_TRACE(std::to_string(s.width) + "x" + std::to_string(s.height) + "x" + std::to_string(s.depth)
                         + (separable ? ", separable" : ""));
            for (const IntegerOffset& policy : { IntegerOffset::MeanOfAll(), IntegerOffset::Of(77.0) }) {
                ExpectInverseMatchesHost<uint8_t>(s, policy, separable, 1.0);
                ExpectInverseMatchesHost<uint16_t>(s, policy, separable, 1.0);
            }
            ExpectInverseMatchesHost<uint8_t>(s, IntegerOffset::NoOffset(), separable, 2.0);
            ExpectInverseMatchesHost<uint16_t>(s, IntegerOffset::NoOffset(), separable, 2.0);
        }
    }
}

namespace {

/// Forward from integers with the default policy and back into integers
/// with the mean read off H(0): every voxel as it was, none clamped.
/// `tomogram`: a band of uint16 around 30000 with a smooth large structure
/// and noise, the case where the mean is far from zero; else white noise
/// over the full range.
template <typename TIn>
void ExpectRoundTripIsExact(size_t n, bool tomogram)
{
    using internal::IntegerOffset;
    const size_t count = n * n * n;
    std::vector<TIn> host(count);
    for (size_t i = 0; i < count; ++i) {
        const uint32_t h = static_cast<uint32_t>((i + 1) * 2654435761u);
        if (tomogram) {
            const size_t x = i % n, y = (i / n) % n, z = i / (n * n);
            const double r2 = (std::pow(double(x) / n - 0.5, 2) + std::pow(double(y) / n - 0.5, 2)) * 4.0;
            const double level = r2 < 1.0 ? 30000.0 + 2000.0 * std::sin(0.05 * double(z)) - 1500.0 * r2 : 1000.0;
            host[i] = static_cast<TIn>(level + static_cast<double>(h >> 22)); // + 0..1023 noise
        } else {
            host[i] = static_cast<TIn>(h >> (32 - 8 * sizeof(TIn)));
        }
    }
    HartleyTransform<float> transform(n, n, n, Modes::GPUFactored);
    DeviceVolume<float> spectrum(count);
    {
        TIn* in = nullptr;
        ASSERT_EQ(cudaMalloc(&in, count * sizeof(TIn)), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(in, host.data(), count * sizeof(TIn), cudaMemcpyHostToDevice), cudaSuccess);
        internal::DeviceAccess::ForwardFromIntegers(transform, in, spectrum, IntegerOffset::Default());
        cudaFree(in); // at 1024^3 uint16 the input, the spectrum and the output do not fit together
    }
    TIn* out = nullptr;
    ASSERT_EQ(cudaMalloc(&out, count * sizeof(TIn)), cudaSuccess);
    size_t saturated = 0;
    internal::DeviceAccess::InverseToIntegers(transform, spectrum, out, IntegerOffset::MeanOfAll(), &saturated);
    std::vector<TIn> back(count);
    ASSERT_EQ(cudaMemcpy(back.data(), out, count * sizeof(TIn), cudaMemcpyDeviceToHost), cudaSuccess);
    cudaFree(out);
    EXPECT_EQ(saturated, 0u);
    size_t differ = 0;
    for (size_t i = 0; i < count; ++i) {
        differ += back[i] != host[i] ? 1 : 0;
    }
    EXPECT_EQ(differ, 0u) << "of " << count << " voxels";
}

} // namespace

TEST(Factored, IntegerRoundTripIsExact_GPU)
{
    SKIP_IF_NO_GPU();
    // R-5 step 4.2, criterion C4: the whole round trip through the float
    // spectrum is lossless, 128^3-1024^3.
    for (const size_t n : { size_t { 128 }, size_t { 256 }, size_t { 512 }, size_t { 1024 } }) {
        SCOPED_TRACE(std::to_string(n) + "^3");
        ExpectRoundTripIsExact<uint8_t>(n, false);
        ExpectRoundTripIsExact<uint16_t>(n, false);
        ExpectRoundTripIsExact<uint16_t>(n, true);
    }
}

/*
 * B-601, part 3: DeviceVolume::Wrap -- a view of memory the caller owns (a
 * PyTorch or CuPy tensor) -- transforms and convolves in place, against the
 * O(N^2) definitions; the memory outlives the view.
 */
namespace {

template <typename T>
void ExpectWrappedMemoryWorksInPlace(size_t width, size_t height, size_t depth, double tolerance)
{
    const Dims dims = Dims::Of(width, height, depth);
    const size_t count = dims.Total();
    const auto signal = MakeSignal(count);
    std::vector<T> host(signal.begin(), signal.end());

    T* memory = nullptr;
    ASSERT_EQ(cudaMalloc(&memory, count * sizeof(T)), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(memory, host.data(), count * sizeof(T), cudaMemcpyHostToDevice), cudaSuccess);
    {
        DeviceVolume<T> view = DeviceVolume<T>::Wrap(memory, count);
        EXPECT_FALSE(view.OwnsMemory());
        EXPECT_EQ(view.Size(), count);

        HartleyTransform<T> transform(width, height, depth, Modes::GPUFactored);
        transform.ForwardTransform(view);
        std::vector<T> got(count);
        view.Download(got.data()); // the view's own copy path
        ExpectClose(std::vector<double>(got.begin(), got.end()), ReferenceDht(signal, dims), tolerance);

        transform.InverseTransform(view);
        // Moving a view moves the view, and the memory stays where it was.
        DeviceVolume<T> moved = std::move(view);
        moved.Download(got.data());
        ExpectClose(std::vector<double>(got.begin(), got.end()), signal, tolerance);

        const auto kernel = MakeConvolutionKernel(dims, false);
        const std::vector<T> kernelT(kernel.begin(), kernel.end());
        CircularConvolution<T> convolution(width, height, depth, Modes::GPUFactored);
        convolution.SetKernel(kernelT.data());
        convolution.Apply(moved);
    }
    // The views are gone; the memory is still the caller's, holding the result.
    std::vector<T> after(count);
    ASSERT_EQ(cudaMemcpy(after.data(), memory, count * sizeof(T), cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaFree(memory), cudaSuccess);
    ExpectClose(std::vector<double>(after.begin(), after.end()),
        ReferenceCircularConvolution(signal, MakeConvolutionKernel(dims, false), dims), tolerance);
}

} // namespace

TEST(Factored, WrappedDeviceMemoryTransformsAndConvolvesInPlace_GPU)
{
    SKIP_IF_NO_GPU();
    ExpectWrappedMemoryWorksInPlace<double>(16, 8, 32, 1e-12);
    ExpectWrappedMemoryWorksInPlace<float>(16, 8, 32, 2e-5);
    ExpectWrappedMemoryWorksInPlace<float>(64, 32, 0, 2e-5);
}

TEST(Factored, WrapRejectsWhatIsNotAlignedDeviceMemory_GPU)
{
    SKIP_IF_NO_GPU();
    constexpr size_t kCount = 16 * 8 * 4;
    float* memory = nullptr;
    ASSERT_EQ(cudaMalloc(&memory, kCount * sizeof(float)), cudaSuccess);
    std::vector<float> host(kCount);

    EXPECT_THROW(DeviceVolume<float>::Wrap(nullptr, kCount), std::invalid_argument);
    EXPECT_THROW(DeviceVolume<float>::Wrap(memory, 0), std::invalid_argument);
    EXPECT_THROW(DeviceVolume<float>::Wrap(host.data(), kCount), std::invalid_argument);
    EXPECT_THROW(DeviceVolume<float>::Wrap(reinterpret_cast<float*>(reinterpret_cast<char*>(memory) + 2), 8),
        std::invalid_argument); // not even aligned to float
    // 4 bytes off: a view is fine, and Modes::GPUFFT works on it; the factored kernels
    // need 16-byte alignment and say so (B-710).
    {
        std::vector<float> data(16 * 8 * 3, 1.0f); // fits after the 1-element offset
        ASSERT_EQ(cudaMemcpy(memory + 1, data.data(), data.size() * sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
        DeviceVolume<float> offset = DeviceVolume<float>::Wrap(memory + 1, 16 * 8 * 3);
        HartleyTransform<float> fft(16, 8, 3, Modes::GPUFFT);
        EXPECT_NO_THROW(fft.ForwardTransform(offset));
        std::vector<float> got(16 * 8 * 3);
        offset.Download(got.data());
        EXPECT_NEAR(got[0], 16.0f * 8 * 3, 1e-3); // the transform of ones: N at 0
        EXPECT_NEAR(got[5], 0.0f, 1e-3);
        DeviceVolume<float> offset2 = DeviceVolume<float>::Wrap(memory + 1, 16 * 8 * 2);
        HartleyTransform<float> factored(16, 8, 2, Modes::GPUFactored);
        EXPECT_THROW(factored.ForwardTransform(offset2), std::invalid_argument);
    }
    EXPECT_NO_THROW(DeviceVolume<float>::Wrap(memory + 4, kCount - 4)); // 16 bytes off: fine everywhere

    // A volume that was moved from has nothing to copy to or from (B-704).
    DeviceVolume<float> owned(kCount);
    DeviceVolume<float> taken = std::move(owned);
    EXPECT_EQ(owned.Size(), 0u);
    EXPECT_THROW(owned.Upload(host.data()), std::logic_error);
    EXPECT_THROW(owned.Download(host.data()), std::logic_error);
    EXPECT_NO_THROW(taken.Upload(host.data()));
    HartleyTransform<float> moved(16, 8, 4, Modes::GPUFactored);
    EXPECT_THROW(moved.ForwardTransform(owned), std::invalid_argument);

    // A view of the wrong size is refused by the transform, as an owned volume is.
    HartleyTransform<float> transform(16, 8, 4, Modes::GPUFactored);
    DeviceVolume<float> view = DeviceVolume<float>::Wrap(memory, kCount / 2);
    EXPECT_THROW(transform.ForwardTransform(view), std::invalid_argument);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess); // nothing left pending
    EXPECT_EQ(cudaFree(memory), cudaSuccess);
}
#endif
