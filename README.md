<div align="center">

# RapiDHT

**Discrete Hartley Transform for 1D, 2D and 3D — on CPU and GPU**

[![CI](https://github.com/22dla/RapiDHT/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/22dla/RapiDHT/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C.svg)](https://en.cppreference.com/w/cpp/17)
[![CUDA](https://img.shields.io/badge/CUDA-optional-76B900.svg)](https://developer.nvidia.com/cuda-toolkit)

A C++17 library that computes the *true multidimensional* Hartley transform,
built for the 3D volumes that come out of core tomography.

</div>

---

## ⚡ Quick start

```bash
git clone https://github.com/22dla/RapiDHT.git && cd RapiDHT
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
ctest --test-dir build --output-on-failure
```

That is the CPU build — it needs no CUDA toolkit and no MPI.

```cpp
#include <rapidht/transform.h>
#include <vector>

using namespace RapiDHT;

std::vector<double> volume(256 * 256 * 256);
// ... fill it ...

HartleyTransform<double> ht(256, 256, 256, Modes::CPU);
ht.ForwardTransform(volume.data());
ht.InverseTransform(volume.data());   // back to where you started
```

For volumes on the GPU, keep the data on the card between operations:

```cpp
HartleyTransform<float> ht(512, 512, 512, Modes::GPU);
DeviceVolume<float> gpu(512ull * 512 * 512);

gpu.Upload(volume.data());     // once
ht.ForwardTransform(gpu);      // in place, no transfer
ht.InverseTransform(gpu);      // still no transfer
gpu.Download(volume.data());   // once
```

At 512³ the round trip across the bus costs about two and a half times the
transform, so this is not a micro-optimisation.

---

## ✨ What it does

| | |
| --- | --- |
| 🧊 **True multidimensional** | Not the separable product of 1D transforms — the per-axis passes are followed by the Bracewell correction, and the tests check this against a directly evaluated definition |
| 🖥️ **Five backends** | `CPU` (OpenMP butterflies), `GPUFactored` (CUDA, N = N₁·N₂ factorisation in shared memory, in place), `GPUFFT` (cuFFT R2C and a Hartley pass, any extents), `GPU` (CUDA, dense matrices through cuBLAS), `RFFT` (real FFT, 1D only); `FastestGpuMode` measures which GPU backend is faster for an extent |
| 📌 **Device-resident data** | `DeviceVolume` keeps a volume on the card so a pipeline pays for the transfer once |
| 🩻 **Integer tomograms** | `uint8` and `uint16` voxels in and out, read and written by the transform's own passes — no float copy of the input, two bytes a voxel across the bus |
| 🧩 **Optional everything** | CUDA and MPI are off by default; the public headers name no CUDA type, so consuming the library needs no toolkit |
| 🌐 **Distributed 3D** | `DistributedHartleyTransform` splits the volume into z slabs over MPI processes: two all-to-all exchanges, the Bracewell step without communication |
| 🌀 **Convolution** | Circular, through the Hartley convolution theorem, for any kernel or (cheaper) one even along every axis, on the CPU and on the device; linear, for a volume of any size, by zero padding — with zero edges or normalised convolution, optionally weighted by a certainty mask (`<rapidht/convolution.h>`); Gaussian, ball and Butterworth kernels in physical units on anisotropic voxels (`<rapidht/filters.h>`) |
| 🔷 **Minkowski functionals** | Volume, surface, mean curvature and Euler characteristic of binary volumes, their local densities, and their fields over a bank of ball or Gaussian windows (`<rapidht/minkowski.h>`), every scale for one forward transform per density; the surface normal tensor ∫ n⊗n dS of anisotropy, from the gradient of the smoothed body, globally and as density fields |
| 🎯 **Both precisions** | `float` and `double`; on consumer GPUs `float` is 26–38× faster |
| ✅ **Verified, not asserted** | 157 tests, including comparison against an `O(N²)` reference and analytically known transform pairs |

---

## 🩻 Integer tomograms

Tomographs write `uint8` or `uint16` voxels. The transform takes them as they
are: its first pass reads the integers and its last pass of the inverse writes
them, so there is no float copy of the input on the device and half the bytes
(uint16) or a quarter (uint8) cross the bus.

```cpp
#include <rapidht/transform.h>
#include <vector>

using namespace RapiDHT;

std::vector<uint16_t> voxels(512ull * 512 * 512);   // a tomogram
std::vector<float> spectrum(voxels.size());

HartleyTransform<float> ht(512, 512, 512, Modes::GPUFactored);
ht.ForwardTransform(voxels.data(), spectrum.data());   // uint16 in, float out
// ... work on the spectrum ...
size_t clamped = 0;
ht.InverseTransform(spectrum.data(), voxels.data(), IntegerOffset::MeanOfAll(), &clamped);
```

The same overloads take `DeviceVolume<uint16_t>` / `DeviceVolume<uint8_t>` on
`Modes::GPUFactored`; the host-pointer ones work on every mode (the CPU and
dense GPU backends convert on the host).

The transform works around an integer offset (`<rapidht/integer_offset.h>`):
it subtracts it as it reads the voxels and returns it to the zero frequency, so
a float spectrum of a uint16 volume around 30 000 keeps the accuracy of one
around zero. The default — the rounded mean of every 64th line — costs 0.2 %
of a 512³ transform. Forward with the default and back with `MeanOfAll()`
restores every voxel, 128³ to 1024³, white noise and real tomograms alike;
voxels that leave the type's range are clamped and counted.

Against cuFFT with load and store callbacks (its strongest variant on integer
input; RTX 3060 Ti, `uint16`):

| task | 256³–512³ | 1024 × 1024 × 512 |
| --- | ---: | ---: |
| spectrum of a tomogram, volume on the device | **0.94–0.96** | 1.24 |
| spectrum of a tomogram, from pinned host memory | 0.98 | 1.07 |
| Gaussian filter (forward, product, inverse into uint16) | 1.20–1.25 | 1.47 |
| radial power spectrum | 1.26–1.28 | 1.43 |

(time relative to cuFFT; below 1 is faster). The spectrum needs 800 MiB of
device memory at 512³ against 1 284 MiB, and from host memory it takes about
0.6 of the time of today's float path (convert on the host, copy floats). The filter and the power
spectrum lose to cuFFT, which needs no conversion to Hartley there; where the
time goes is in [docs/benchmarks.md](docs/benchmarks.md) (R-5).

---

## 🏗️ Architecture

A transform along one axis of a volume is a large batch of short 1D transforms.
The GPU backend exploits exactly that: the dense `cas` matrix is only `W × W`,
small enough to stay resident, and it is reused once per line — so the work
becomes a batched GEMM rather than the memory-bound matrix-vector product a
single long 1D transform degenerates into.

```
ForwardTransform
├── CPU          ─ per-axis FDHT1D (precomputed twiddles) ─ Bracewell correction
├── GPU          ─ per-axis GEMM (cuBLAS) ─ Bracewell correction
├── GPUFactored  ─ per axis N = N₁·N₂, two small multiplies in shared memory,
│                  in place ─ Bracewell fused into the last pass
├── GPUFFT       ─ cuFFT R2C into a half spectrum ─ Re(X) − Im(X) back in place
└── RFFT         ─ real FFT, then Re(X) − Im(X)                [1D only]
```

```
include/rapidht/    public headers — no CUDA type appears here
src/                implementation
    internal/       headers that are not installed
tests/              GoogleTest suites, registered individually with CTest
examples/           standalone demo programs
benchmarks/         Google Benchmark harness, FFTW and cuFFT baselines
docs/               benchmark report, figures, architecture diagram
```

The class and file structure is drawn in
[docs/architecture.uxf](docs/architecture.uxf) — open it in
[UMLet](https://www.umlet.com) or the UMLet extension for VS Code.

---

## 🔧 Building

### Requirements

**Always:** CMake 3.18+, a C++17 compiler with OpenMP, and the vendored
GoogleTest in `3dparty`.

**Only when the matching backend is enabled:** a CUDA Toolkit 11.2+ with an
NVIDIA driver, or an MPI implementation.

### Options

| Option | Default | What it does |
| --- | --- | --- |
| `RAPIDHT_WITH_CUDA` | `OFF` | Builds the GPU backend. With it off, `Modes::GPU` throws |
| `RAPIDHT_WITH_MPI` | `OFF` | Builds `DistributedHartleyTransform` (`<rapidht/distributed.h>`): the 3D transform of a volume split into z slabs across MPI processes; its tests run under `mpiexec` at 1–4 processes (preset `mpi`) |
| `RAPIDHT_BUILD_TESTS` | `ON` | Builds the test executables |
| `RAPIDHT_BUILD_BENCHMARKS` | `OFF` | Fetches Google Benchmark and builds the harness |
| `ENABLE_PROFILING` | `OFF` | Enables the `PROFILE_FUNCTION()` timer |
| `RAPIDHT_BUILD_PYTHON` | `OFF` | Builds the Python module; set by `pyproject.toml`, needs nanobind |

```bash
# with the GPU backend
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DRAPIDHT_WITH_CUDA=ON
```

Or use a preset, which saves retyping the options every time a build directory
is recreated — `cpu`, `cuda`, `bench` and `dev`:

```bash
cmake --preset bench && cmake --build --preset bench -j
```

`CMAKE_CUDA_ARCHITECTURES` defaults to `all-major`: one real architecture per
generation the toolkit supports, so the binary runs natively on any of them.
Pass `native` for a faster build targeting only the card in this machine —
that needs a GPU present at configure time, which is why it cannot be the
default.

> **Your host compiler has to be one `nvcc` accepts.** Each CUDA release caps
> the GCC version it will take: 12.4 stops at GCC 13, and Ubuntu's
> `nvidia-cuda-toolkit` package quietly ships its own `g++` of that version.
> Left alone, `nvcc` uses it, so `kernels.cu` gets built by one GCC and every
> `.cpp` by another — two ABIs in one binary. The build then fails at link with
> an undefined `__cxa_call_terminate`, and only in Release, since the reference
> lives in a cold section that `-O2` creates and `-O0` does not.
>
> This project therefore points `nvcc` at `CMAKE_CXX_COMPILER`, and builds
> everything with one compiler that `nvcc` accepts. If you name none, it finds
> one itself: when the default `c++` is too new for the toolkit, configuring
> tries the installed `g++-N` from newest down and uses the first `nvcc` takes,
> together with the matching `gcc-N`. The configure log says so:
>
> ```text
> -- RapiDHT: /usr/bin/nvcc rejects the default compiler /usr/bin/c++; building everything with /usr/bin/g++-13 instead
> ```
>
> So the plain `cuda`, `bench` and `dev` presets work as they are, in an IDE
> too. A compiler you name — `-DCMAKE_CXX_COMPILER`, the `CXX` environment
> variable, a preset, a toolchain file — is always used as given.
>
> If no installed GCC suits the toolkit, configuring stops and lists what it
> tried. Install one it accepts (`sudo apt install g++-13` for CUDA 12.4) and
> configure again from an empty build directory, or install a newer toolkit
> from NVIDIA's repository instead of the distribution package, which is what
> CI does.

Which backends were compiled in is recorded in the generated
`rapidht_config.h` and exposed as `RapiDHT::kCudaEnabled` and
`RapiDHT::kMpiEnabled`. Whether a device is actually *present* is a separate
question, answered by `RapiDHT::IsGpuAvailable()`.

### Distributed over MPI

Built with `-DRAPIDHT_WITH_MPI=ON` (preset `mpi`), the library also transforms
a 3D volume that no single process holds. Each process keeps whole xy planes
(a z slab); the transform runs x and y on them, exchanges the volume once so
that every process holds whole lines along z for some rows (rows paired with
their mirrors, so the Bracewell correction stays local), runs z and the
correction, and exchanges back. The spectrum ends up in the same slabs.

```cpp
#include <rapidht/distributed.h>

MPI_Init(&argc, &argv);
{
    RapiDHT::DistributedHartleyTransform<float> ht(512, 512, 512);   // MPI_COMM_WORLD
    std::vector<float> slab(ht.LocalSize());   // planes LocalDepthStart() .. + LocalDepth()
    // ... fill the slab ...
    ht.ForwardTransform(slab.data());          // collective, in place
}
MPI_Finalize();
```

Any number of processes works, with an uneven split and more processes than
planes. On one desktop (6 cores, 256³ float) six processes of one thread take
39 ms against 70 ms for `HartleyTransform` on six threads; the point, though,
is volumes larger than one machine's memory. `HartleyTransform` itself is
always local to its process.

### Python

The library is also a Python package, taking and returning numpy arrays: the
transforms, the convolutions, the kernels in physical units, the Minkowski
functionals and fields and the surface normal tensor. `pip` builds it through
CMake (scikit-build-core and nanobind are fetched automatically):

```bash
pip install .            # or, inside a uv project: uv pip install /path/to/RapiDHT
RAPIDHT_CUDA=1 pip install .            # with the GPU path (needs the CUDA toolkit)
pip install ".[test]" && pytest
```

Built with `RAPIDHT_CUDA=1`, the transforms and the circular convolution also
take arrays on a CUDA device — PyTorch or CuPy tensors, through DLPack — and
work on them where they are: nothing crosses the bus. `HartleyTransform`
picks the faster GPU backend for its shape on first use (`gpu_backend="auto"`;
`"factored"` needs no device memory beyond the data, `"fft"` takes any
extents). Leading axes
beyond the transform's shape are a batch:

```python
import numpy as np, torch, rapidht

rapidht.cuda_available()                            # built with CUDA and a device present
t = rapidht.HartleyTransform((64, 64, 64), dtype=np.float32)
x = torch.randn(8, 4, 64, 64, 64, device="cuda")     # batch, channels, volume
h = t.forward(x)                                     # a new tensor on cuda:0
t.inverse(h, inplace=True)                           # h is x again, no copy
conv = rapidht.CircularConvolution(kernel)           # kernel: numpy or a CUDA tensor
y = conv(x)                                          # five passes per volume on the GPU
```

The device path has no autograd (the DHT is its own adjoint, so a
`torch.autograd.Function` around it is a few lines). From C++ the same is
`DeviceVolume<T>::Wrap(pointer, count)`: a view of device memory someone else
owns.

```python
import numpy as np, rapidht

x = np.random.rand(64, 32, 16).astype(np.float32)
h = rapidht.dht(x)                          # true 3D DHT; rapidht.idht(h) gives x back
g = rapidht.gaussian_kernel(3, sigma=2.0, spacing=(2.5, 1.0, 1.0))      # slices 2.5 thick
smooth = rapidht.LinearConvolution(x.shape, g, edges="normalized")(x)   # any shape

solid = np.random.rand(64, 64, 64) < 0.4
rapidht.minkowski_functionals(solid)        # {'volume': ..., 'surface': ..., 'mean_curvature': ..., 'euler': ...}
rapidht.minkowski_functionals(solid[0])     # an image: {'area': ..., 'perimeter': ..., 'euler': ...}
fields = rapidht.MinkowskiFields(solid.shape, radii=(2, 4, 8))(solid)   # (4, 3, 64, 64, 64)
rapidht.surface_normal_tensor(solid, sigma=1.5)                         # 3 x 3, integral of n n dS
values, rotation, (psi, theta, phi) = rapidht.principal_axes(K)        # any symmetric 3 x 3 tensor
```

A numpy array of shape `(n0, n1, n2)` is the C++ volume with width `n2`,
height `n1`, depth `n0`, and spacings are given in the same numpy order.
Results are numpy arrays, so `torch.from_numpy` shares their memory. The
Python tests check the bindings against oracles written in numpy alone (cell
counting with array rolls, `np.fft` for the transforms and convolutions,
`np.fft.fftfreq` for the Butterworth response).

---

## 📊 Performance

At 512³ in single precision, with the volume resident on the device
(RTX 3060 Ti, 8 GB):

| | time | extra device memory |
| --- | ---: | ---: |
| CPU, 6 cores | 248 ms | — |
| GPU, dense matrices | 44 ms | 556 MiB |
| **GPU, factored** (`Modes::GPUFactored`) | **9.4 ms** | **32 MiB** |
| cuFFT R2C + conversion to Hartley | 10.7 ms | 1 028 MiB |
| cuFFT R2C alone (a Fourier half spectrum, not Hartley) | 8.0 ms | 1 028 MiB |

![RapiDHT against cuFFT by size](docs/images/r4-scaling.svg)

The factored GPU path computes the Hartley transform faster than cuFFT plus
its conversion on volumes from 128³ to 512³ (0.84–0.88 of its time), with
1/32 of its extra memory and a smaller rounding error. It transforms 1024³ in
place (142 ms), where cuFFT does not fit on the card. It is slower than cuFFT
at 64³ (1.6×) and on 2D images (1.6–2.3×), and slower than the bare R2C
transform everywhere.

In a convolution (forward, multiply, back) cuFFT needs no conversion. The
library's convolutions on `Modes::GPUFactored` (`CircularConvolution` for any
kernel, `EvenKernelConvolution`, `EvenKernelBank`) fuse the product into the x
pass and take five passes over the volume instead of seven: a 512³ convolution
takes 18.4 ms against 20.0 ms through cuFFT R2C + C2R (0.86–0.94 of cuFFT from
128³ to 512³), with half its memory (512 against 1 028 MiB). At
1024 × 1024 × 512 it is still 1.10 times slower.

`Modes::GPUFFT` is the other way round: cuFFT with the conversion inside the
library, as fast as the cuFFT baseline above, about one volume of extra memory,
and any extents, not only powers of two. It is the faster backend on small
volumes, on 2D images (1.4–2.3× at 512²–2048²) and in `double`, where a
GeForce runs FP64 at 1/64 of FP32 and cuFFT does half the arithmetic of the
factored kernels: 512³ in double takes 72 ms on the device against 442 ms on
six CPU cores. `FastestGpuMode<T>(w, h, d)` times both and returns the faster.
The full tables, the method
and the history
are in **[docs/benchmarks.md](docs/benchmarks.md)**.

---

## 🧪 Tests

```bash
ctest --test-dir build --output-on-failure
```

Cases needing a GPU skip themselves through `IsGpuAvailable()`, so the suite is
green on a machine with the toolkit and no card.

The suite checks the transform against a direct `O(N²)` evaluation of the
definition, and against pairs that hold analytically: an impulse maps to a
constant, a constant to a scaled impulse, applying the transform twice scales by
N, Parseval's identity, and linearity. Round-trip tests alone would pass for any
invertible operation, which is how three wrong-result bugs survived in the GPU
backend until this suite arrived.

---

## 📐 Conventions

The forward transform is **unnormalised**: applying it twice scales the input by
N, and `InverseTransform` is the forward transform followed by a `1/N` scaling.
`ForwardSeparable` is unnormalised too. Texts that put the `1/N` in the forward
transform instead (the author's dissertation, section 2.1, among them) differ
from this library by exactly that factor: their spectrum is ours divided by N.
The test `NormalisationIsOneOverNInInverseOnly` pins this down.

Data is stored **row-major with the first axis fastest**:
`index = i + Width·(j + Height·k)`.

Extents may be **any size** on the CPU backend and on `GPUFFT`: on the CPU an
axis that is not a power of two goes through Bluestein's chirp-z algorithm (a
complex FFT of a power of two M ≥ 2n − 1), which costs 3–3.6 times the next
power of two (120³ in 8.9 ms against 2.9 ms for 128³, six threads, float) — pad
when speed matters. `GPUFactored` and `RFFT` need powers of two and say so in
the constructor or the call. `height == 0` means a 1D transform, `depth == 0`
means 2D.

---

## 📄 License

MIT — see [LICENSE](LICENSE). Author: Evgeny A. Volkov.

The vendored GoogleTest in `3dparty/googletest` carries its own BSD-3-Clause
licence.
