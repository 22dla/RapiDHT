/*
 * Project: RapiDHT
 * File: src/internal/bluestein.h
 * Brief: B-005 -- the 1D Hartley transform of any length on the CPU, by
 *        Bluestein's chirp-z algorithm.
 *
 * The radix-2 butterflies of the CPU backend need a power of two. For any other
 * length n, write the DFT as a convolution (Bluestein 1970):
 *
 *     X(k) = sum_j x(j) e^{-2 pi i jk/n} = w(k) sum_j [x(j) w(j)] conj(w)(k - j),
 *     w(t) = e^{-i pi t^2 / n},
 *
 * since 2jk = j^2 + k^2 - (k - j)^2. The convolution is evaluated circularly on
 * a power of two M >= 2n - 1, with the kernel conj(w) wrapped (t and M - t), by
 * a radix-2 complex FFT; for real x the Hartley transform is H = Re X - Im X.
 * The kernel's spectrum is computed once, the chirp angles pi (t^2 mod 2n) / n
 * in double with the square reduced exactly, so long lines keep their accuracy.
 *
 * Lines are processed side by side as the CPU backend's batches hold them,
 * buffer[index * lanes + lane], with the arithmetic widened across the lanes.
 * Internal and not installed.
 */

#ifndef RAPIDHT_INTERNAL_BLUESTEIN_H
#define RAPIDHT_INTERNAL_BLUESTEIN_H

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

namespace RapiDHT {
namespace internal {

template <typename T>
class BluesteinPlan {
public:
    explicit BluesteinPlan(size_t n): _n(n)
    {
        if (n == 0) {
            throw std::invalid_argument("BluesteinPlan: the length must be positive.");
        }
        _m = 1;
        while (_m < 2 * n - 1) {
            _m <<= 1;
        }
        const double pi = std::acos(-1.0);

        // The FFT of length M: bit reversal and e^{-2 pi i j / M}, j < M / 2.
        _reverse.resize(_m);
        size_t bits = 0;
        while ((size_t { 1 } << bits) < _m) {
            ++bits;
        }
        for (size_t j = 0; j < _m; ++j) {
            size_t r = 0;
            for (size_t b = 0; b < bits; ++b) {
                r |= ((j >> b) & 1) << (bits - 1 - b);
            }
            _reverse[j] = r;
        }
        _cos.resize(_m / 2);
        _sin.resize(_m / 2);
        for (size_t j = 0; j < _m / 2; ++j) {
            const double a = 2.0 * pi * static_cast<double>(j) / static_cast<double>(_m);
            _cos[j] = static_cast<T>(std::cos(a));
            _sin[j] = static_cast<T>(std::sin(a));
        }

        // The chirp, and the kernel conj(w) wrapped onto M points. Computed in
        // double and transformed in double, then stored in T, divided by M so
        // that the inverse FFT needs no scaling of its own.
        _wr.resize(n);
        _wi.resize(n);
        std::vector<double> br(_m, 0.0), bi(_m, 0.0);
        const unsigned long long period = 2ull * n;
        for (size_t t = 0; t < n; ++t) {
            const unsigned long long tt = static_cast<unsigned long long>(t);
            const double a = pi * static_cast<double>((tt * tt) % period) / static_cast<double>(n);
            _wr[t] = static_cast<T>(std::cos(a));
            _wi[t] = static_cast<T>(-std::sin(a));
            br[t] = std::cos(a);
            bi[t] = std::sin(a);
            if (t != 0) {
                br[_m - t] = std::cos(a);
                bi[_m - t] = std::sin(a);
            }
        }
        FftDouble(br, bi);
        _br.resize(_m);
        _bi.resize(_m);
        for (size_t j = 0; j < _m; ++j) {
            _br[j] = static_cast<T>(br[j] / static_cast<double>(_m));
            _bi[j] = static_cast<T>(bi[j] / static_cast<double>(_m));
        }
    }

    size_t Length() const noexcept { return _n; }

    /// Elements of scratch that Lanes needs for `lanes` lines.
    size_t ScratchSize(size_t lanes) const noexcept { return 2 * _m * lanes; }

    /// The DHT of `lanes` lines of length n, buffer[index * lanes + lane], in place.
    void Lanes(T* buffer, size_t lanes, T* scratch) const
    {
        T* re = scratch;
        T* im = scratch + _m * lanes;
        for (size_t k = 0; k < _n; ++k) {
            const T c = _wr[k], s = _wi[k];
            const T* x = buffer + k * lanes;
            T* r = re + k * lanes;
            T* i = im + k * lanes;
            for (size_t l = 0; l < lanes; ++l) {
                r[l] = x[l] * c;
                i[l] = x[l] * s;
            }
        }
        for (size_t k = _n * lanes; k < _m * lanes; ++k) {
            re[k] = T(0);
            im[k] = T(0);
        }

        Fft(re, im, lanes, false);
        for (size_t k = 0; k < _m; ++k) {
            const T c = _br[k], s = _bi[k];
            T* r = re + k * lanes;
            T* i = im + k * lanes;
            for (size_t l = 0; l < lanes; ++l) {
                const T a = r[l], b = i[l];
                r[l] = a * c - b * s;
                i[l] = a * s + b * c;
            }
        }
        Fft(re, im, lanes, true);

        for (size_t k = 0; k < _n; ++k) {
            const T c = _wr[k], s = _wi[k];
            const T* r = re + k * lanes;
            const T* i = im + k * lanes;
            T* out = buffer + k * lanes;
            for (size_t l = 0; l < lanes; ++l) {
                const T xr = c * r[l] - s * i[l];
                const T xi = c * i[l] + s * r[l];
                out[l] = xr - xi;
            }
        }
    }

private:
    /// Radix-2 complex FFT of length M over the lanes, e^{-i} (forward) or
    /// e^{+i} (inverse, unscaled).
    void Fft(T* re, T* im, size_t lanes, bool inverse) const
    {
        for (size_t j = 1; j < _m; ++j) {
            const size_t r = _reverse[j];
            if (r > j) {
                for (size_t l = 0; l < lanes; ++l) {
                    std::swap(re[j * lanes + l], re[r * lanes + l]);
                    std::swap(im[j * lanes + l], im[r * lanes + l]);
                }
            }
        }
        const T sign = inverse ? T(1) : T(-1);
        for (size_t len = 2; len <= _m; len <<= 1) {
            const size_t half = len / 2;
            const size_t step = _m / len;
            for (size_t start = 0; start < _m; start += len) {
                for (size_t j = 0; j < half; ++j) {
                    const T c = _cos[j * step];
                    const T s = sign * _sin[j * step];
                    T* __restrict ur = re + (start + j) * lanes;
                    T* __restrict ui = im + (start + j) * lanes;
                    T* __restrict vr = re + (start + j + half) * lanes;
                    T* __restrict vi = im + (start + j + half) * lanes;
                    for (size_t l = 0; l < lanes; ++l) {
                        const T tr = vr[l] * c - vi[l] * s;
                        const T ti = vr[l] * s + vi[l] * c;
                        vr[l] = ur[l] - tr;
                        vi[l] = ui[l] - ti;
                        ur[l] = ur[l] + tr;
                        ui[l] = ui[l] + ti;
                    }
                }
            }
        }
    }

    /// The same, one line, in double: for the kernel's spectrum.
    void FftDouble(std::vector<double>& re, std::vector<double>& im) const
    {
        for (size_t j = 1; j < _m; ++j) {
            const size_t r = _reverse[j];
            if (r > j) {
                std::swap(re[j], re[r]);
                std::swap(im[j], im[r]);
            }
        }
        const double pi = std::acos(-1.0);
        for (size_t len = 2; len <= _m; len <<= 1) {
            const size_t half = len / 2;
            for (size_t start = 0; start < _m; start += len) {
                for (size_t j = 0; j < half; ++j) {
                    const double a = -2.0 * pi * static_cast<double>(j) / static_cast<double>(len);
                    const double c = std::cos(a), s = std::sin(a);
                    const double tr = re[start + j + half] * c - im[start + j + half] * s;
                    const double ti = re[start + j + half] * s + im[start + j + half] * c;
                    re[start + j + half] = re[start + j] - tr;
                    im[start + j + half] = im[start + j] - ti;
                    re[start + j] += tr;
                    im[start + j] += ti;
                }
            }
        }
    }

    size_t _n;
    size_t _m;
    std::vector<size_t> _reverse;
    std::vector<T> _cos, _sin; ///< e^{-2 pi i j / M} = cos - i sin
    std::vector<T> _wr, _wi; ///< the chirp w(t) = e^{-i pi t^2 / n}
    std::vector<T> _br, _bi; ///< FFT_M of the wrapped conj(w), divided by M
};

} // namespace internal
} // namespace RapiDHT

#endif // RAPIDHT_INTERNAL_BLUESTEIN_H
