/*
 * Project: RapiDHT
 * File: src/device_volume.cpp
 * Brief: DeviceVolume, and the runtime device-presence check.
 */

#include <rapidht/config_flags.h>
#include <rapidht/device_volume.h>

#include "internal/impl.h"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>

namespace RapiDHT {

bool IsGpuAvailable() noexcept
{
#ifdef RAPIDHT_WITH_CUDA
    int count = 0;
    // Reports the failure through its return value rather than a sticky error,
    // so an absent or too-old driver just yields false.
    return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
#else
    return false;
#endif
}

/* ------------------------------ DeviceVolume ------------------------------ */

#ifndef RAPIDHT_WITH_CUDA
namespace {

[[noreturn]] void ThrowWithoutCuda()
{
    throw std::runtime_error(
        "RapiDHT was built without CUDA support (RAPIDHT_WITH_CUDA=OFF): "
        "DeviceVolume is unavailable. Reconfigure with -DRAPIDHT_WITH_CUDA=ON.");
}

} // namespace
#endif

template <typename T>
DeviceVolume<T>::DeviceVolume(size_t count)
{
#ifdef RAPIDHT_WITH_CUDA
    if (count == 0) {
        throw std::invalid_argument("DeviceVolume: size must be positive.");
    }
    _impl = std::make_unique<Impl>();
    _impl->storage = std::make_unique<internal::DeviceArray<T>>(count);
    _impl->data = _impl->storage->Data();
    _impl->count = count;
#else
    (void)count;
    ThrowWithoutCuda();
#endif
}

template <typename T>
DeviceVolume<T>::DeviceVolume(std::unique_ptr<Impl> impl) noexcept
    : _impl(std::move(impl))
{
}

template <typename T>
DeviceVolume<T> DeviceVolume<T>::Wrap(T* device, size_t count)
{
#ifdef RAPIDHT_WITH_CUDA
    if (device == nullptr) {
        throw std::invalid_argument("DeviceVolume::Wrap: the pointer is null.");
    }
    if (count == 0) {
        throw std::invalid_argument("DeviceVolume::Wrap: size must be positive.");
    }
    // Element alignment only: the factored kernels' 16 bytes (they load four elements
    // at a time) are checked by that mode itself, so cuFFT (Modes::GPUFFT) can work on
    // views into the middle of a tensor -- a batch of volumes not a power of two long.
    if (reinterpret_cast<std::uintptr_t>(device) % alignof(T) != 0) {
        throw std::invalid_argument("DeviceVolume::Wrap: the memory is not aligned to its element type.");
    }
    cudaPointerAttributes attributes {};
    if (cudaPointerGetAttributes(&attributes, device) != cudaSuccess) {
        (void)cudaGetLastError(); // not sticky, but leave nothing pending
        throw std::invalid_argument("DeviceVolume::Wrap: the pointer is not known to CUDA.");
    }
    if (attributes.type != cudaMemoryTypeDevice && attributes.type != cudaMemoryTypeManaged) {
        throw std::invalid_argument("DeviceVolume::Wrap: the pointer is not device memory.");
    }
    int current = 0;
    RAPIDHT_CUDA_CHECK(cudaGetDevice(&current));
    if (attributes.device != current) {
        throw std::invalid_argument("DeviceVolume::Wrap: the memory is on device " + std::to_string(attributes.device)
                                    + ", the current device is " + std::to_string(current) + ".");
    }
    // Whatever another library has queued on its own streams, done before we read.
    RAPIDHT_CUDA_CHECK(cudaDeviceSynchronize());

    auto impl = std::make_unique<Impl>();
    impl->data = device;
    impl->count = count;
    return DeviceVolume(std::move(impl));
#else
    (void)device;
    (void)count;
    ThrowWithoutCuda();
#endif
}

template <typename T>
DeviceVolume<T>::~DeviceVolume() = default;

template <typename T>
DeviceVolume<T>::DeviceVolume(DeviceVolume&&) noexcept = default;

template <typename T>
DeviceVolume<T>& DeviceVolume<T>::operator=(DeviceVolume&&) noexcept = default;

template <typename T>
void DeviceVolume<T>::Upload(const T* host)
{
#ifdef RAPIDHT_WITH_CUDA
    if (host == nullptr) {
        throw std::invalid_argument("DeviceVolume::Upload: host pointer is null.");
    }
    if (!_impl) {
        throw std::logic_error("DeviceVolume::Upload: the volume was moved from.");
    }
    if (_impl->storage) {
        _impl->storage->Upload(host, _impl->count);
    } else {
        RAPIDHT_CUDA_CHECK(cudaMemcpy(_impl->data, host, _impl->count * sizeof(T), cudaMemcpyHostToDevice));
    }
#else
    (void)host;
#endif
}

template <typename T>
void DeviceVolume<T>::Download(T* host) const
{
#ifdef RAPIDHT_WITH_CUDA
    if (host == nullptr) {
        throw std::invalid_argument("DeviceVolume::Download: host pointer is null.");
    }
    if (!_impl) {
        throw std::logic_error("DeviceVolume::Download: the volume was moved from.");
    }
    if (_impl->storage) {
        _impl->storage->Download(host, _impl->count);
    } else {
        RAPIDHT_CUDA_CHECK(cudaMemcpy(host, _impl->data, _impl->count * sizeof(T), cudaMemcpyDeviceToHost));
    }
#else
    (void)host;
#endif
}

template <typename T>
size_t DeviceVolume<T>::Size() const noexcept
{
#ifdef RAPIDHT_WITH_CUDA
    return _impl ? _impl->count : 0;
#else
    return 0;
#endif
}

template <typename T>
bool DeviceVolume<T>::OwnsMemory() const noexcept
{
#ifdef RAPIDHT_WITH_CUDA
    return _impl && _impl->storage;
#else
    return false;
#endif
}

template <typename T>
void* DeviceVolume<T>::DeviceData() const noexcept
{
#ifdef RAPIDHT_WITH_CUDA
    return _impl ? static_cast<void*>(_impl->data) : nullptr;
#else
    return nullptr;
#endif
}

template class DeviceVolume<float>;
template class DeviceVolume<double>;
template class DeviceVolume<std::uint8_t>; // R-5 step 6.1: integer voxels
template class DeviceVolume<std::uint16_t>;

} // namespace RapiDHT
