/*
 * Project: RapiDHT
 * File: src/slab_transform.cpp
 * Brief: B-002 -- the passes, the packing and the Bracewell step of the
 *        distributed 3D transform (see internal/slab_transform.h).
 */

#include "internal/slab_transform.h"
#include "internal/support.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

namespace RapiDHT {
namespace internal {

std::vector<size_t> SlabLayout::Rows(int rank) const
{
    const size_t pairs = height / 2 + 1; // p = 0..H/2; for H = 1 just p = 0
    const size_t first = pairs * static_cast<size_t>(rank) / static_cast<size_t>(size);
    const size_t last = pairs * static_cast<size_t>(rank + 1) / static_cast<size_t>(size);
    std::vector<size_t> rows;
    for (size_t p = first; p < last; ++p) {
        rows.push_back(p);
        const size_t mirror = (height - p) % height;
        if (mirror != p) {
            rows.push_back(mirror);
        }
    }
    return rows;
}

template <typename T>
SlabTransform<T>::SlabTransform(size_t width, size_t height, size_t depth, int rank, int size):
    _layout { width, height, depth, size },
    _rank(rank),
    _planes(width, height, 0, Modes::CPU),
    _columns(width, depth, 0, Modes::CPU)
{
    if (!IsPowerOfTwo(width) || !IsPowerOfTwo(height) || !IsPowerOfTwo(depth)) {
        throw std::invalid_argument("The distributed transform needs every extent a power of two, got "
                                    + std::to_string(width) + " x " + std::to_string(height) + " x "
                                    + std::to_string(depth) + ".");
    }
    if (size < 1 || rank < 0 || rank >= size) {
        throw std::invalid_argument("The distributed transform: rank " + std::to_string(rank) + " of "
                                    + std::to_string(size) + ".");
    }
    _rows.resize(static_cast<size_t>(size));
    for (int s = 0; s < size; ++s) {
        _rows[static_cast<size_t>(s)] = _layout.Rows(s);
    }
    _localRow.assign(height, -1);
    const auto& mine = _rows[static_cast<size_t>(rank)];
    for (size_t i = 0; i < mine.size(); ++i) {
        _localRow[mine[i]] = static_cast<long long>(i);
    }
}

template <typename T>
void SlabTransform<T>::Run(T* slab, bool separable, T scale, const SlabExchange<T>& exchange)
{
    const size_t W = _layout.width;
    const size_t H = _layout.height;
    const size_t D = _layout.depth;
    const int size = _layout.size;
    const size_t nz = _layout.ZCount(_rank);
    const auto& mine = _rows[static_cast<size_t>(_rank)];
    const size_t ny = mine.size();
    if (slab == nullptr && nz > 0) {
        throw std::invalid_argument("The distributed transform: the slab is null.");
    }
    if (size == 1) {
        // The whole volume is here: the ordinary transform, without the copies
        // into pencils and back.
        if (!_whole) {
            _whole = std::make_unique<HartleyTransform<T>>(W, H, D, Modes::CPU);
        }
        if (separable) {
            _whole->ForwardSeparable(slab);
        } else {
            _whole->ForwardTransform(slab);
        }
        if (scale != T(1)) {
            const long long n = static_cast<long long>(W * H * D);
#pragma omp parallel for
            for (long long i = 0; i < n; ++i) {
                slab[i] *= scale;
            }
        }
        return;
    }

    // 1. x and y on every local plane.
    for (size_t z = 0; z < nz; ++z) {
        _planes.ForwardSeparable(slab + z * W * H);
    }

    // 2. Slabs to pencils: to rank s, my planes restricted to its rows, [z][yl][x].
    std::vector<size_t> sendCounts(static_cast<size_t>(size)), sendOffsets(static_cast<size_t>(size));
    std::vector<size_t> recvCounts(static_cast<size_t>(size)), recvOffsets(static_cast<size_t>(size));
    size_t sendTotal = 0, recvTotal = 0;
    for (int s = 0; s < size; ++s) {
        const size_t i = static_cast<size_t>(s);
        sendOffsets[i] = sendTotal;
        sendCounts[i] = nz * _rows[i].size() * W;
        sendTotal += sendCounts[i];
        recvOffsets[i] = recvTotal;
        recvCounts[i] = _layout.ZCount(s) * ny * W;
        recvTotal += recvCounts[i];
    }
    _send.resize(sendTotal);
    _recv.resize(recvTotal);
    for (int s = 0; s < size; ++s) {
        const auto& rows = _rows[static_cast<size_t>(s)];
        T* base = _send.data() + sendOffsets[static_cast<size_t>(s)];
#pragma omp parallel for
        for (long long z = 0; z < static_cast<long long>(nz); ++z) {
            T* out = base + static_cast<size_t>(z) * rows.size() * W;
            for (const size_t y : rows) {
                std::memcpy(out, slab + (static_cast<size_t>(z) * H + y) * W, W * sizeof(T));
                out += W;
            }
        }
    }
    exchange(_send.data(), sendCounts, sendOffsets, _recv.data(), recvCounts, recvOffsets);

    // Pencils, [yl][z][x]: from rank s, its planes for my rows.
    _pencils.resize(ny * D * W);
    for (int s = 0; s < size; ++s) {
        const T* base = _recv.data() + recvOffsets[static_cast<size_t>(s)];
        const size_t z0 = _layout.ZStart(s);
#pragma omp parallel for
        for (long long z = 0; z < static_cast<long long>(_layout.ZCount(s)); ++z) {
            const T* in = base + static_cast<size_t>(z) * ny * W;
            for (size_t yl = 0; yl < ny; ++yl) {
                std::memcpy(_pencils.data() + (yl * D + z0 + static_cast<size_t>(z)) * W, in, W * sizeof(T));
                in += W;
            }
        }
    }

    // 3. z: each row of pencils is a W x D image; the pass along its height.
    for (size_t yl = 0; yl < ny; ++yl) {
        _columns.Series1D(_pencils.data() + yl * D * W, Direction::X);
    }

    // 4. Bracewell, whole orbits on this rank.
    if (!separable) {
        Bracewell(_pencils.data());
    }

    // 5. Pencils back to slabs: to rank s, my rows for its planes, [yl][z][x].
    for (int s = 0; s < size; ++s) {
        const size_t i = static_cast<size_t>(s);
        std::swap(sendCounts[i], recvCounts[i]); // the first exchange in reverse
        std::swap(sendOffsets[i], recvOffsets[i]);
    }
    std::swap(sendTotal, recvTotal);
    _send.resize(sendTotal);
    _recv.resize(recvTotal);
    for (int s = 0; s < size; ++s) {
        T* base = _send.data() + sendOffsets[static_cast<size_t>(s)];
        const size_t z0 = _layout.ZStart(s);
        const size_t count = _layout.ZCount(s) * W;
#pragma omp parallel for
        for (long long yl = 0; yl < static_cast<long long>(ny); ++yl) {
            std::memcpy(base + static_cast<size_t>(yl) * count,
                _pencils.data() + (static_cast<size_t>(yl) * D + z0) * W, count * sizeof(T));
        }
    }
    exchange(_send.data(), sendCounts, sendOffsets, _recv.data(), recvCounts, recvOffsets);
    for (int s = 0; s < size; ++s) {
        const T* base = _recv.data() + recvOffsets[static_cast<size_t>(s)];
        const auto& rows = _rows[static_cast<size_t>(s)];
#pragma omp parallel for
        for (long long yl = 0; yl < static_cast<long long>(rows.size()); ++yl) {
            const T* in = base + static_cast<size_t>(yl) * nz * W;
            const size_t y = rows[static_cast<size_t>(yl)];
            for (size_t z = 0; z < nz; ++z) {
                T* row = slab + (z * H + y) * W;
                for (size_t x = 0; x < W; ++x) {
                    row[x] = in[x] * scale;
                }
                in += W;
            }
        }
    }
}

/*
 * The orbit of up to eight mirror points, as BracewellTransform3DCPU and the
 * device kernel compute it: with v_abc the value at (+-x, +-y, +-z) (a, b, c
 * set for the mirrored coordinate),
 *
 *     H(x, y, z) = (v_100 + v_010 + v_001 - v_111) / 2
 *
 * and the same with the roles permuted for the other seven. Every orbit is
 * visited once: x and z over [0, W/2] and [0, D/2], y over the local pairs.
 */
template <typename T>
void SlabTransform<T>::Bracewell(T* pencils) const
{
    const size_t W = _layout.width;
    const size_t H = _layout.height;
    const size_t D = _layout.depth;
    const T half = static_cast<T>(0.5);
    for (const size_t y : _rows[static_cast<size_t>(_rank)]) {
        const size_t ym = (H - y) % H;
        if (ym < y) {
            continue; // the pair was done from its smaller row
        }
        const size_t b0 = static_cast<size_t>(_localRow[y]);
        const size_t b1 = static_cast<size_t>(_localRow[ym]);
#pragma omp parallel for
        for (long long zi = 0; zi <= static_cast<long long>(D / 2); ++zi) {
            const size_t z = static_cast<size_t>(zi);
            const size_t zm = (D - z) % D;
            T* r00 = pencils + (b0 * D + z) * W;
            T* r10 = pencils + (b1 * D + z) * W;
            T* r01 = pencils + (b0 * D + zm) * W;
            T* r11 = pencils + (b1 * D + zm) * W;
            for (size_t x = 0; x <= W / 2; ++x) {
                const size_t xm = (W - x) % W;
                const T v000 = r00[x], v100 = r00[xm];
                const T v010 = r10[x], v110 = r10[xm];
                const T v001 = r01[x], v101 = r01[xm];
                const T v011 = r11[x], v111 = r11[xm];
                r00[x] = (v100 + v010 + v001 - v111) * half;
                r00[xm] = (v000 + v110 + v101 - v011) * half;
                r10[x] = (v110 + v000 + v011 - v101) * half;
                r10[xm] = (v010 + v100 + v111 - v001) * half;
                r01[x] = (v101 + v011 + v000 - v110) * half;
                r01[xm] = (v001 + v111 + v100 - v010) * half;
                r11[x] = (v111 + v001 + v010 - v100) * half;
                r11[xm] = (v011 + v101 + v110 - v000) * half;
            }
        }
    }
}

template class SlabTransform<float>;
template class SlabTransform<double>;

} // namespace internal
} // namespace RapiDHT
