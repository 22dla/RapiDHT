/*
 * Project: RapiDHT
 * File: python/rapidht_ext.cpp
 * Brief: nanobind bindings on numpy arrays: Minkowski functionals, densities, fields and
 *        the surface normal tensor; the Hartley transforms, the convolutions and the
 *        kernels in physical units (B-601, second part).
 *
 * Thin on purpose. Argument checking, dtype conversion and output allocation live in
 * python/rapidht/__init__.py; this file only maps arrays onto the C++ calls. A numpy
 * array of shape (n0, n1, n2) in C order is the C++ volume with width = n2,
 * height = n1, depth = n0 (the last axis is the fastest in both); (n0, n1) is
 * width = n1, height = n0, depth = 0, and (n0,) is width = n0. The extents arrive
 * here already in C++ order, (width, height, depth) with 0 for an absent axis.
 *
 * The transforms and the circular convolution also take arrays on a CUDA device (B-601,
 * third part): a PyTorch or CuPy tensor arrives through DLPack, DeviceVolume::Wrap makes
 * a view of its memory, and Modes::GPUFactored works on it in place. Leading axes beyond
 * the transform's are a batch: the volumes one after another in memory.
 */

// nanobind first: it includes Python.h, which must come before any standard header
// (it defines _POSIX_C_SOURCE and _XOPEN_SOURCE, and a standard header included earlier
// has already set them -- a redefinition warning, an error under -Werror).
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/vector.h>

#include <rapidht/config_flags.h>
#include <rapidht/convolution.h>
#include <rapidht/device_volume.h>
#include <rapidht/filters.h>
#include <rapidht/minkowski.h>
#include <rapidht/transform.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace nb = nanobind;
using namespace RapiDHT;

namespace {

using Volume = nb::ndarray<const uint8_t, nb::ndim<3>, nb::c_contig, nb::device::cpu>;
using Image = nb::ndarray<const uint8_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
template <typename T>
using Out = nb::ndarray<T, nb::c_contig, nb::device::cpu>;

struct Extent {
    size_t width, height, depth;
};

Extent ExtentOf(const Volume& v) { return { v.shape(2), v.shape(1), v.shape(0) }; }

template <typename T>
void CheckOut(const Out<T>& out, size_t expected, const char* caller)
{
    if (out.size() != expected) {
        throw std::invalid_argument(std::string(caller) + ": output has the wrong size.");
    }
}

EulerAdjacency Adjacency(bool kuhn) { return kuhn ? EulerAdjacency::Kuhn14 : EulerAdjacency::Cube26; }

nb::dict ToDict(const MinkowskiValues& m)
{
    nb::dict d;
    d["volume"] = m.volume;
    d["surface"] = m.surface;
    d["mean_curvature"] = m.meanCurvature;
    d["euler"] = m.euler;
    return d;
}

/// Any shape, C order, on the CPU: the arrays the transforms and convolutions take.
template <typename T>
using Array = nb::ndarray<T, nb::c_contig, nb::device::cpu>;
template <typename T>
using ConstArray = nb::ndarray<const T, nb::c_contig, nb::device::cpu>;
template <typename T>
using NumpyArray = nb::ndarray<nb::numpy, T>;

size_t AtLeastOne(size_t n) { return n == 0 ? size_t { 1 } : n; }

/*
 * The wrapped objects keep work buffers and build their device path on first use, and
 * their methods run without the GIL: one Python object called from several threads
 * raced (B-705; MinkowskiFields from 8 threads gave 79 wrong results of 80). Each method
 * call holds the mutex of its object -- from a pool, by the object's address, so the
 * wrapped classes need no member for it; two objects rarely share one.
 */
std::unique_lock<std::mutex> LockObject(const void* object)
{
    static std::array<std::mutex, 64> pool;
    return std::unique_lock<std::mutex>(pool[(reinterpret_cast<std::uintptr_t>(object) >> 4) % pool.size()]);
}

template <typename A>
void CheckSize(const A& a, size_t expected, const char* caller)
{
    if (a.size() != expected) {
        throw std::invalid_argument(std::string(caller) + ": the array has " + std::to_string(a.size())
                                    + " elements, expected " + std::to_string(expected) + ".");
    }
}

/// A numpy array that owns `values`, in numpy order (depth, height, width), absent axes left out.
template <typename T>
NumpyArray<T> ToNumpy(std::vector<T>&& values, size_t width, size_t height, size_t depth)
{
    std::vector<size_t> shape;
    if (depth != 0) {
        shape.push_back(depth);
    }
    if (height != 0) {
        shape.push_back(height);
    }
    shape.push_back(width);
    auto* heap = new std::vector<T>(std::move(values));
    nb::capsule owner(heap, [](void* p) noexcept { delete static_cast<std::vector<T>*>(p); });
    return NumpyArray<T>(heap->data(), shape.size(), shape.data(), owner);
}

/// The same on a CUDA device (DLPack: PyTorch, CuPy).
template <typename T>
using DeviceArray = nb::ndarray<T, nb::c_contig, nb::device::cuda>;

/// Calls f on each volume of `size` elements in an array of `total`: a batch along the
/// leading axes, which the Python side has checked against the transform's shape.
template <typename T, typename F>
void EachVolume(T* data, size_t total, size_t size, const char* caller, F&& f)
{
    if (total == 0 || total % size != 0) {
        throw std::invalid_argument(std::string(caller) + ": the array has " + std::to_string(total)
                                    + " elements, not a whole number of volumes of " + std::to_string(size) + ".");
    }
    for (size_t offset = 0; offset < total; offset += size) {
        f(data + offset);
    }
}

/// The same on the device: each volume through a view of the caller's memory.
template <typename T, typename F>
void EachDeviceVolume(T* data, size_t total, size_t size, const char* caller, F&& f)
{
    EachVolume(data, total, size, caller, [&](T* p) {
        DeviceVolume<T> view = DeviceVolume<T>::Wrap(p, size);
        f(view);
    });
}

/// The transforms of one shape: the CPU one and the device one, each made on first use.
/// The device mode: 0 the faster of the two, measured (FastestGpuMode), 1 GPUFactored,
/// 2 GPUFFT.
template <typename T>
struct Transform {
    size_t width, height, depth, size;
    int gpuChoice;
    std::unique_ptr<HartleyTransform<T>> cpu, gpu;
    Modes gpuMode = Modes::GPUFactored;

    Transform(size_t w, size_t h, size_t d, int choice):
        width(w), height(h), depth(d), size(w * AtLeastOne(h) * AtLeastOne(d)), gpuChoice(choice)
    {
    }

    HartleyTransform<T>& Cpu()
    {
        if (!cpu) {
            cpu = std::make_unique<HartleyTransform<T>>(width, height, depth, Modes::CPU);
        }
        return *cpu;
    }

    HartleyTransform<T>& Gpu()
    {
        if (!gpu) {
            gpuMode = gpuChoice == 1 ? Modes::GPUFactored
                    : gpuChoice == 2 ? Modes::GPUFFT
                                     : FastestGpuMode<T>(width, height, depth);
            gpu = std::make_unique<HartleyTransform<T>>(width, height, depth, gpuMode);
        }
        return *gpu;
    }
};

/// A circular convolution: the separable path for a kernel even along every axis, the
/// true transform for any other; on the CPU and on the device, each set up on first use.
template <typename T>
struct Circular {
    size_t width, height, depth, size;
    bool even;
    std::vector<T> kernel;
    std::unique_ptr<EvenKernelConvolution<T>> evenCpu, evenGpu;
    std::unique_ptr<CircularConvolution<T>> generalCpu, generalGpu;

    template <typename Even, typename General, typename Data>
    void Apply(Modes mode, std::unique_ptr<Even>& e, std::unique_ptr<General>& g, Data& data)
    {
        if (even) {
            if (!e) {
                e = std::make_unique<Even>(width, height, depth, mode);
                e->SetKernel(kernel.data(), 0.0);
            }
            e->Apply(data);
        } else {
            if (!g) {
                g = std::make_unique<General>(width, height, depth, mode);
                g->SetKernel(kernel.data());
            }
            g->Apply(data);
        }
    }

    void ApplyCpu(T* data) { Apply(Modes::CPU, evenCpu, generalCpu, data); }
    /// The factored path where it applies (powers of two up to 2048, fused passes), cuFFT
    /// elsewhere (any extent, B-710).
    Modes DeviceMode() const
    {
        for (size_t n : { width, height, depth }) {
            if (n != 0 && (n > 2048 || (n & (n - 1)) != 0)) {
                return Modes::GPUFFT;
            }
        }
        return Modes::GPUFactored;
    }

    void ApplyGpu(DeviceVolume<T>& data) { Apply(DeviceMode(), evenGpu, generalGpu, data); }
};

template <typename T>
void BindTyped(nb::module_& m, const char* suffix)
{
    const std::string sfx(suffix);
    const auto release = nb::call_guard<nb::gil_scoped_release>();

    using Tr = Transform<T>;
    nb::class_<Tr>(m, ("_Transform_" + sfx).c_str())
        .def(nb::init<size_t, size_t, size_t, int>())
        .def_prop_ro("gpu_mode",
            [](const Tr& t) -> const char* {
                if (!t.gpu) {
                    return nullptr;
                }
                return t.gpuMode == Modes::GPUFFT ? "fft" : "factored";
            })
        .def(
            "forward",
            [](Tr& t, Array<T> a) { const auto lock = LockObject(&t); EachVolume(a.data(), a.size(), t.size, "dht", [&](T* p) { t.Cpu().ForwardTransform(p); }); },
            release)
        .def(
            "inverse",
            [](Tr& t, Array<T> a) { const auto lock = LockObject(&t); EachVolume(a.data(), a.size(), t.size, "idht", [&](T* p) { t.Cpu().InverseTransform(p); }); },
            release)
        .def(
            "separable",
            [](Tr& t, Array<T> a) {
                const auto lock = LockObject(&t);
                EachVolume(a.data(), a.size(), t.size, "separable_dht", [&](T* p) { t.Cpu().ForwardSeparable(p); });
            },
            release)
        .def(
            "forward",
            [](Tr& t, DeviceArray<T> a) {
                const auto lock = LockObject(&t);
                EachDeviceVolume(a.data(), a.size(), t.size, "dht", [&](DeviceVolume<T>& v) { t.Gpu().ForwardTransform(v); });
            },
            release)
        .def(
            "inverse",
            [](Tr& t, DeviceArray<T> a) {
                const auto lock = LockObject(&t);
                EachDeviceVolume(a.data(), a.size(), t.size, "idht", [&](DeviceVolume<T>& v) { t.Gpu().InverseTransform(v); });
            },
            release)
        .def(
            "separable",
            [](Tr& t, DeviceArray<T> a) {
                const auto lock = LockObject(&t);
                EachDeviceVolume(
                    a.data(), a.size(), t.size, "separable_dht", [&](DeviceVolume<T>& v) { t.Gpu().ForwardSeparable(v); });
            },
            release);

    using Circ = Circular<T>;
    nb::class_<Circ>(m, ("_Circular_" + sfx).c_str())
        .def("__init__",
            [](Circ* self, size_t w, size_t h, size_t d, ConstArray<T> kernel) {
                // Everything that can throw before the placement new, which must not.
                Circ c { w, h, d, w * AtLeastOne(h) * AtLeastOne(d), false, {}, {}, {}, {}, {} };
                CheckSize(kernel, c.size, "CircularConvolution");
                c.even = IsEvenPerAxis(kernel.data(), w, h, d, 0.0);
                c.kernel.assign(kernel.data(), kernel.data() + kernel.size());
                new (self) Circ(std::move(c));
            })
        .def_prop_ro("separable", [](const Circ& c) { return c.even; })
        .def(
            "apply",
            [](Circ& c, Array<T> a) {
                const auto lock = LockObject(&c);
                EachVolume(a.data(), a.size(), c.size, "CircularConvolution", [&](T* p) { c.ApplyCpu(p); });
            },
            release)
        .def(
            "apply",
            [](Circ& c, DeviceArray<T> a) {
                const auto lock = LockObject(&c);
                EachDeviceVolume(
                    a.data(), a.size(), c.size, "CircularConvolution", [&](DeviceVolume<T>& v) { c.ApplyGpu(v); });
            },
            release);

    using Lin = LinearConvolution<T>;
    nb::class_<Lin>(m, ("_Linear_" + sfx).c_str())
        .def("__init__",
            [](Lin* self, size_t w, size_t h, size_t d, size_t kw, size_t kh, size_t kd, bool normalized,
                ConstArray<T> kernel) {
                Lin c(w, h, d, kw, kh, kd, normalized ? Edges::Normalized : Edges::Zero, Modes::CPU);
                CheckSize(kernel, c.KernelSize(), "LinearConvolution");
                c.SetKernel(kernel.data());
                new (self) Lin(std::move(c));
            })
        .def(
            "apply",
            [](Lin& c, ConstArray<T> a, Array<T> out) {
                const auto lock = LockObject(&c);
                CheckSize(a, c.Size(), "LinearConvolution");
                CheckSize(out, c.Size(), "LinearConvolution");
                c.Apply(a.data(), out.data());
            },
            release)
        .def(
            "apply_certainty",
            [](Lin& c, ConstArray<T> a, ConstArray<T> certainty, Array<T> out) {
                const auto lock = LockObject(&c);
                CheckSize(a, c.Size(), "LinearConvolution");
                CheckSize(certainty, c.Size(), "LinearConvolution");
                CheckSize(out, c.Size(), "LinearConvolution");
                c.Apply(a.data(), certainty.data(), out.data());
            },
            release)
        .def_prop_ro("padded", [](const Lin& c) {
            return std::array<size_t, 3> { c.PaddedWidth(), c.PaddedHeight(), c.PaddedDepth() };
        });

    m.def(("_gaussian_" + sfx).c_str(), [](int ndim, double sigma, double sx, double sy, double sz, double truncate) {
        CompactKernel<T> k = GaussianKernel<T>(ndim, sigma, Spacing { sx, sy, sz }, truncate);
        return ToNumpy(std::move(k.values), k.width, k.height, k.depth);
    });
    m.def(("_ball_" + sfx).c_str(), [](int ndim, double radius, double sx, double sy, double sz, bool normalise) {
        CompactKernel<T> k = BallKernel<T>(ndim, radius, Spacing { sx, sy, sz }, normalise);
        return ToNumpy(std::move(k.values), k.width, k.height, k.depth);
    });
    m.def(("_butterworth_" + sfx).c_str(),
        [](size_t w, size_t h, size_t d, double cutoff, int order, double sx, double sy, double sz) {
            return ToNumpy(ButterworthKernel<T>(w, h, d, cutoff, order, Spacing { sx, sy, sz }), w, h, d);
        });
    m.def(("_wrap_" + sfx).c_str(),
        [](ConstArray<T> kernel, size_t kw, size_t kh, size_t kd, size_t w, size_t h, size_t d) {
            CompactKernel<T> k { std::vector<T>(kernel.data(), kernel.data() + kernel.size()), kw, kh, kd };
            return ToNumpy(WrapKernel(k, w, h, d), w, h, d);
        });

    using Snt = SurfaceNormalTensor<T>;
    nb::class_<Snt>(m, ("_SurfaceTensor_" + sfx).c_str())
        .def("__init__",
            [](Snt* self, size_t w, size_t h, size_t d, double sigma, double sx, double sy, double sz) {
                new (self) Snt(w, h, d, sigma, Spacing { sx, sy, sz }, Modes::CPU);
            })
        .def(
            "compute",
            [](Snt& t, const Volume& v) {
                const auto lock = LockObject(&t);
                CheckSize(v, t.Size(), "SurfaceNormalTensor");
                const SurfaceTensor r = t.Compute(v.data());
                return std::array<double, 6> { r.xx, r.yy, r.zz, r.xy, r.xz, r.yz };
            },
            release)
        .def(
            "densities",
            [](Snt& t, const Volume& v, Out<T> out) {
                const auto lock = LockObject(&t);
                CheckSize(v, t.Size(), "SurfaceNormalTensor");
                CheckOut(out, 6 * t.Size(), "SurfaceNormalTensor");
                t.Densities(v.data(), out.data());
            },
            release);

    m.def((std::string("_densities_") + suffix).c_str(),
        [](const Volume& v, Out<T> out, bool voxel, bool kuhn) {
            const Extent e = ExtentOf(v);
            CheckOut(out, 4 * e.width * e.height * e.depth, "minkowski_densities");
            MinkowskiDensities<T>(v.data(), e.width, e.height, e.depth, out.data(),
                voxel ? DensityCentring::Voxel : DensityCentring::Vertex, Adjacency(kuhn));
        },
        nb::call_guard<nb::gil_scoped_release>());

    m.def((std::string("_window_") + suffix).c_str(),
        [](size_t n0, size_t n1, size_t n2, bool gaussian, double radius, Out<T> out) {
            CheckOut(out, n0 * n1 * n2, "make_window");
            const auto w
                = MakeWindow<T>(n2, n1, n0, gaussian ? WindowShape::Gaussian : WindowShape::Ball, radius);
            std::copy(w.begin(), w.end(), out.data());
        });

    m.def((std::string("_densities2d_") + suffix).c_str(),
        [](const Image& im, Out<T> out, bool voxel) {
            const size_t w = im.shape(1), h = im.shape(0);
            CheckOut(out, 3 * w * h, "minkowski_densities");
            MinkowskiDensities2D<T>(im.data(), w, h, out.data(), voxel ? DensityCentring::Voxel : DensityCentring::Vertex);
        },
        nb::call_guard<nb::gil_scoped_release>());

    using Fields = MinkowskiFields<T>;
    nb::class_<Fields>(m, (std::string("_MinkowskiFields_") + suffix).c_str())
        .def(
            "__init__",
            [](Fields* self, size_t n0, size_t n1, size_t n2, bool gaussian, const std::vector<double>& radii,
                bool mean, bool kuhn) {
                new (self) Fields(n2, n1, n0, gaussian ? WindowShape::Gaussian : WindowShape::Ball, radii,
                    mean ? WindowNormalisation::Mean : WindowNormalisation::Sum, Adjacency(kuhn));
            })
        .def(
            "compute",
            [](Fields& self, const Volume& v, Out<T> out) {
                const auto lock = LockObject(&self);
                const Extent e = ExtentOf(v);
                if (e.width * e.height * e.depth != self.Size()) {
                    throw std::invalid_argument("MinkowskiFields: the volume does not have the shape given at construction.");
                }
                CheckOut(out, self.FieldCount() * self.Size(), "MinkowskiFields");
                self.Compute(v.data(), out.data());
            },
            nb::call_guard<nb::gil_scoped_release>())
        .def(
            "compute",
            [](Fields& self, const Image& im, Out<T> out) {
                const auto lock = LockObject(&self);
                if (im.shape(0) * im.shape(1) != self.Size()) {
                    throw std::invalid_argument("MinkowskiFields: the image does not have the shape given at construction.");
                }
                CheckOut(out, self.FieldCount() * self.Size(), "MinkowskiFields");
                self.Compute(im.data(), out.data());
            },
            nb::call_guard<nb::gil_scoped_release>())
        .def("window_weight", &Fields::WindowWeight)
        .def_prop_ro("scale_count", &Fields::ScaleCount);
}

} // namespace

NB_MODULE(_rapidht, m)
{
    m.doc() = "RapiDHT core bindings; use the rapidht package, not this module.";

    m.def("gpu_available", [] { return kCudaEnabled && IsGpuAvailable(); });

    m.def("configuration_weights", [](unsigned n, bool kuhn) {
        const MinkowskiValues w = MinkowskiConfigurationWeights(n, Adjacency(kuhn));
        return std::vector<double> { w.volume, w.surface, w.meanCurvature, w.euler };
    });

    m.def("minkowski_functionals_2d", [](const Image& im, bool periodic) {
        MinkowskiValues2D r;
        {
            nb::gil_scoped_release release;
            r = MinkowskiFunctionals2D(im.data(), im.shape(1), im.shape(0),
                periodic ? MinkowskiBoundary::Periodic : MinkowskiBoundary::Empty);
        }
        nb::dict d;
        d["area"] = r.area;
        d["perimeter"] = r.perimeter;
        d["euler"] = r.euler;
        return d;
    });

    m.def(
        "minkowski_functionals",
        [](const Volume& v, bool periodic, bool kuhn) {
            const Extent e = ExtentOf(v);
            MinkowskiValues r;
            {
                nb::gil_scoped_release release;
                r = MinkowskiFunctionals(v.data(), e.width, e.height, e.depth,
                    periodic ? MinkowskiBoundary::Periodic : MinkowskiBoundary::Empty, Adjacency(kuhn));
            }
            return ToDict(r);
        });

    BindTyped<float>(m, "f32");
    BindTyped<double>(m, "f64");
}
