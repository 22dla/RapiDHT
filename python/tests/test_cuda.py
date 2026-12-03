"""The device path (B-601, third part): PyTorch tensors on a CUDA device against numpy oracles.

Skipped without torch or without a CUDA device; on a package built without CUDA only the
refusal is checked. The oracles are the ones of test_transforms.py: Re(F) - Im(F) of
np.fft.fftn for the DHT, products of np.fft spectra for the convolution.
"""

import numpy as np
import pytest

import rapidht

torch = pytest.importorskip("torch")

if not torch.cuda.is_available():
    pytest.skip("no CUDA device for torch", allow_module_level=True)

needs_gpu = pytest.mark.skipif(not rapidht.cuda_available(), reason="rapidht built without CUDA")

SHAPES = [(16,), (8, 4), (4, 16), (8, 4, 2), (2, 8, 16), (16, 8, 32)]
TOLERANCE = {torch.float32: 2e-6, torch.float64: 1e-12}


def numpy_dht(x, axes=None):
    f = np.fft.fftn(x, axes=axes)
    return f.real - f.imag


def numpy_separable_dht(x):
    for ax in range(x.ndim):
        x = numpy_dht(x, axes=(ax,))
    return x


def circular_convolve(a, k):
    return np.real(np.fft.ifftn(np.fft.fftn(a) * np.fft.fftn(k)))


def device_signal(shape, dtype=torch.float32, seed=0):
    x = np.random.default_rng(seed).standard_normal(shape)
    return torch.tensor(x, dtype=dtype, device="cuda")


def close(actual, expected, dtype):
    """actual (a CUDA tensor) against expected (numpy), relative to the largest value."""
    assert actual.is_cuda and actual.dtype == dtype
    a = actual.cpu().numpy().astype(np.float64)
    return np.abs(a - expected).max() <= TOLERANCE[dtype] * max(np.abs(expected).max(), 1.0)


@needs_gpu
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_device_transforms_match_numpy_fft(shape, dtype):
    x = device_signal(shape, dtype)
    before = x.clone()
    ref = x.cpu().numpy().astype(np.float64)
    assert close(rapidht.dht(x), numpy_dht(ref), dtype)
    assert close(rapidht.separable_dht(x), numpy_separable_dht(ref), dtype)
    assert close(rapidht.idht(rapidht.dht(x)), ref, dtype)
    assert torch.equal(x, before)  # each call returned a new tensor


@needs_gpu
@pytest.mark.parametrize("backend", ["factored", "fft", "auto"])
def test_every_gpu_backend_gives_the_transform(backend):
    shape = (16, 8, 32)
    t = rapidht.HartleyTransform(shape, dtype=np.float32, gpu_backend=backend)
    assert t.gpu_mode is None
    x = device_signal(shape)
    ref = x.cpu().numpy().astype(np.float64)
    assert close(t.forward(x), numpy_dht(ref), torch.float32)
    assert close(t.separable(x), numpy_separable_dht(ref), torch.float32)
    assert t.gpu_mode == (backend if backend != "auto" else t.gpu_mode)
    assert t.gpu_mode in ("factored", "fft")


@needs_gpu
@pytest.mark.parametrize("shape", [(12,), (10, 6), (12, 6, 10), (3, 5, 7)])
def test_device_extents_need_not_be_powers_of_two(shape):
    x = device_signal(shape, torch.float64)
    ref = x.cpu().numpy()
    assert close(rapidht.dht(x), numpy_dht(ref), torch.float64)
    assert close(rapidht.separable_dht(x), numpy_separable_dht(ref), torch.float64)
    assert close(rapidht.idht(rapidht.dht(x)), ref, torch.float64)
    with pytest.raises(ValueError):
        rapidht.HartleyTransform(shape, gpu_backend="factored").forward(x)


@needs_gpu
def test_leading_axes_are_a_batch_on_device_and_host():
    shape = (8, 4, 16)
    t = rapidht.HartleyTransform(shape, dtype=np.float32)
    x = device_signal((3, 2, *shape))
    h = t.forward(x)
    assert h.shape == x.shape
    ref = x.cpu().numpy().astype(np.float64)
    assert close(h, numpy_dht(ref, axes=(2, 3, 4)), torch.float32)
    # The CPU path takes the same batch.
    hc = t.forward(x.cpu().numpy())
    assert np.allclose(hc, h.cpu().numpy(), atol=2e-6 * np.abs(hc).max())
    with pytest.raises(ValueError):
        t.forward(device_signal((3, 8, 4, 8)))


@needs_gpu
def test_inplace_needs_no_copy_and_checks_its_operand():
    t = rapidht.HartleyTransform((16, 8, 32), dtype=np.float32)
    x = device_signal((16, 8, 32))
    ref = x.cpu().numpy().astype(np.float64)
    pointer = x.data_ptr()
    out = t.forward(x, inplace=True)
    assert out is x and x.data_ptr() == pointer
    assert close(x, numpy_dht(ref), torch.float32)
    t.inverse(x, inplace=True)
    assert close(x, ref, torch.float32)

    with pytest.raises(ValueError):
        t.forward(x.double(), inplace=True)  # wrong dtype
    with pytest.raises(ValueError):
        t.forward(device_signal((32, 8, 16)).permute(2, 1, 0), inplace=True)  # not contiguous
    # Not in place, a non-contiguous or other-dtype tensor is copied first.
    y = device_signal((32, 8, 16), torch.float64).permute(2, 1, 0)
    assert close(t.forward(y), numpy_dht(y.cpu().numpy()), torch.float32)
    # A view 4 bytes into an allocation: the factored kernels need 16 bytes and say so;
    # cuFFT takes it (B-710).
    view = torch.zeros(17, device="cuda")[1:]
    with pytest.raises(ValueError, match="aligned"):
        rapidht.HartleyTransform((16,), dtype=np.float32, gpu_backend="factored").forward(view, inplace=True)
    view.fill_(1.0)
    rapidht.HartleyTransform((16,), dtype=np.float32, gpu_backend="fft").forward(view, inplace=True)
    assert float(view[0]) == pytest.approx(16.0) and float(view[1:].abs().max()) < 1e-5


@needs_gpu
def test_tensors_that_require_grad_are_read_not_tracked():
    x = device_signal((8, 4, 16)).requires_grad_()
    h = rapidht.dht(x)
    assert not h.requires_grad
    assert close(h, numpy_dht(x.detach().cpu().numpy().astype(np.float64)), torch.float32)


@needs_gpu
@pytest.mark.parametrize("shape", [(16,), (8, 4), (8, 4, 2), (16, 8, 32)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_device_circular_convolution_matches_fft(shape, dtype):
    rng = np.random.default_rng(2)
    any_kernel = rng.standard_normal(shape)
    even_kernel = any_kernel.copy()
    for ax in range(len(shape)):
        even_kernel = even_kernel + np.flip(np.roll(even_kernel, -1, axis=ax), axis=ax)
    a = device_signal((2, *shape), dtype, seed=1)
    ref = a.cpu().numpy().astype(np.float64)
    np_dtype = np.float32 if dtype == torch.float32 else np.float64
    for kernel, separable in ((any_kernel, False), (even_kernel, True)):
        conv = rapidht.CircularConvolution(kernel, dtype=np_dtype)
        assert conv.separable == separable
        expected = np.stack([circular_convolve(v, kernel) for v in ref])
        assert close(conv(a), expected, dtype)
        # The kernel may be a CUDA tensor itself; in place works as for the transform.
        conv = rapidht.CircularConvolution(torch.tensor(kernel, dtype=dtype, device="cuda"))
        b = a.clone()
        conv(b, inplace=True)
        assert close(b, expected, dtype)


def test_package_without_cuda_refuses_device_tensors():
    if rapidht.cuda_available():
        pytest.skip("built with CUDA")
    with pytest.raises(RuntimeError, match="CUDA"):
        rapidht.dht(torch.zeros(16, device="cuda"))


@needs_gpu
@pytest.mark.parametrize("shape", [(12, 6, 10), (9, 7), (15,)])
def test_device_circular_convolution_on_any_extent(shape):
    # B-710: shapes the factored path cannot take go through cuFFT.
    rng = np.random.default_rng(6)
    kernel = rng.standard_normal(shape)
    a = device_signal((2, *shape), torch.float64, seed=2)
    expected = np.stack([circular_convolve(v, kernel) for v in a.cpu().numpy()])
    assert close(rapidht.CircularConvolution(kernel, dtype=np.float64)(a), expected, torch.float64)

