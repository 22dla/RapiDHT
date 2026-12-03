/*
 * Project: RapiDHT
 * File: include/rapidht/device_volume.h
 * Brief: A volume that lives in device memory across several transforms.
 */

#ifndef RAPIDHT_DEVICE_VOLUME_H
#define RAPIDHT_DEVICE_VOLUME_H

#include <cstddef>
#include <memory>

namespace RapiDHT {

template <typename T>
class HartleyTransform;

/**
 * @brief A volume held in device memory, so that repeated transforms do not
 *        copy it across the bus every time.
 *
 * The host-pointer overloads of ForwardTransform and InverseTransform upload
 * the data, transform it and download it again on every call. For a 512^3
 * volume that round trip costs roughly three times as much as the transform
 * itself, which makes it the dominant cost of any pipeline that applies more
 * than one operation. Uploading once and transforming in place removes it.
 *
 * The type is deliberately opaque: it names no CUDA type, so consuming this
 * header still requires no CUDA toolkit. It owns its allocation and is
 * move-only, since device memory cannot be duplicated implicitly.
 *
 * T is float or double for the transforms, or std::uint8_t / std::uint16_t
 * for integer voxels (the integer overloads of HartleyTransform, which read
 * and write them without a floating-point copy).
 *
 * A volume either owns its allocation (the constructor) or is a view of
 * device memory that belongs to someone else (Wrap): a PyTorch or CuPy tensor,
 * another library's buffer. Moving a view moves the view; the memory stays
 * with its owner either way.
 *
 * Constructing one in a build without CUDA throws std::runtime_error.
 */
template <typename T>
class DeviceVolume {
public:
    /**
     * @brief Allocates room for `count` elements on the device.
     * @param count Number of elements, which must match the transform's extent.
     */
    explicit DeviceVolume(size_t count);

    /**
     * @brief A view of `count` elements of device memory the caller owns
     *        (B-601): transforms and convolutions work on it in place, with
     *        nothing copied and nothing allocated for the data.
     *
     * The memory must stay allocated while the view, or anything it is handed
     * to, uses it; the view never frees it. RapiDHT launches its kernels on
     * the legacy default stream and waits for the device before each call
     * returns. Memory written on another stream is safe too: Wrap waits for
     * all work already queued on the device, so a tensor another library has
     * just computed on its own stream is complete before the view exists.
     * Writes queued on another stream after Wrap are the caller's to order.
     *
     * @param device Device (or managed) memory on the current device, aligned
     *        to T. Modes::GPUFactored further needs it 16-byte aligned (its
     *        kernels read four elements at a time), as every cudaMalloc, PyTorch
     *        or CuPy allocation is but a view into the middle of one may not be;
     *        Modes::GPUFFT does not.
     * @param count Number of elements, which must match the transform's extent.
     * @throws std::invalid_argument If `device` is null, not aligned to T,
     *         host memory or memory of another device, or if `count` is zero.
     * @throws std::runtime_error In a build without CUDA.
     */
    static DeviceVolume Wrap(T* device, size_t count);

    ~DeviceVolume();
    DeviceVolume(const DeviceVolume&) = delete;
    DeviceVolume& operator=(const DeviceVolume&) = delete;
    DeviceVolume(DeviceVolume&&) noexcept;
    DeviceVolume& operator=(DeviceVolume&&) noexcept;

    /**
     * @brief Copies `count` elements from host memory onto the device.
     * @param host Source buffer, at least Size() elements long.
     * @throws std::logic_error On a volume that was moved from (Size() 0).
     */
    void Upload(const T* host);

    /**
     * @brief Copies the volume back from the device into host memory.
     * @param host Destination buffer, at least Size() elements long.
     * @throws std::logic_error On a volume that was moved from (Size() 0).
     */
    void Download(T* host) const;

    /// Number of elements the volume holds.
    size_t Size() const noexcept;

    /// False for a view made by Wrap, whose memory belongs to someone else.
    bool OwnsMemory() const noexcept;

private:
    template <typename>
    friend class HartleyTransform;

    /// Raw device pointer, for the transform to work on. Typed as void* so the
    /// header stays free of CUDA, and only ever handed to the implementation.
    void* DeviceData() const noexcept;

    struct Impl;
    explicit DeviceVolume(std::unique_ptr<Impl> impl) noexcept;
    std::unique_ptr<Impl> _impl;
};

} // namespace RapiDHT

#endif // RAPIDHT_DEVICE_VOLUME_H
