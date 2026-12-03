"""The Python bindings against oracles written in numpy alone.

- Global functionals: the cells of the union of closed cubes on the periodic lattice counted
  with array rolls, then Michielsen & De Raedt's formulas -- no configuration table.
- Fields: the library's densities convolved with a numpy-built window by np.fft.
"""

import numpy as np
import pytest

import rapidht


def random_volume(shape, p=0.45, seed=0):
    return np.random.default_rng(seed).random(shape) < p


def cell_count_functionals(x: np.ndarray) -> dict[str, float]:
    """Periodic: a cell of the lattice is present if any voxel containing it is."""
    x = x.astype(bool)

    def any_of(axes):
        acc = np.zeros_like(x)
        for k in range(1 << len(axes)):
            sub = tuple(ax for i, ax in enumerate(axes) if k >> i & 1)
            acc |= np.roll(x, -1, axis=sub) if sub else x
        return acc

    nc = x.sum()
    nf = sum(any_of((a,)).sum() for a in range(3))  # face between a voxel and its +a neighbour
    ne = sum(any_of(p).sum() for p in ((0, 1), (0, 2), (1, 2)))  # edge shared by 4 voxels
    nv = any_of((0, 1, 2)).sum()
    return {
        "volume": float(nc),
        "surface": float(-6 * nc + 2 * nf),
        "mean_curvature": float(np.pi * (3 * nc - 2 * nf + ne)),
        "euler": float(-nc + nf - ne + nv),
    }


def ball_window(shape, radius):
    d = [np.minimum(np.arange(n), n - np.arange(n)) for n in shape]
    z, y, x = np.meshgrid(*d, indexing="ij")
    return (z**2 + y**2 + x**2 <= radius**2).astype(float)


def fft_convolve(f, g):
    return np.real(np.fft.ifftn(np.fft.fftn(f) * np.fft.fftn(g)))


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("shape", [(8, 8, 8), (4, 8, 16), (6, 5, 7)])
def test_functionals_match_cell_count(shape, seed):
    x = random_volume(shape, p=0.2 + 0.2 * seed, seed=seed)
    got = rapidht.minkowski_functionals(x)
    want = cell_count_functionals(x)
    for k in rapidht.FUNCTIONALS:
        assert got[k] == pytest.approx(want[k], abs=1e-9), k


def test_known_bodies():
    n = 32
    c = np.indices((n, n, n)) + 0.5 - n / 2
    r = np.sqrt((c**2).sum(0))
    rho = np.sqrt(c[1] ** 2 + c[2] ** 2) - 9
    torus = rho**2 + c[0] ** 2 < 9
    shell = (r < 12) & (r > 6)
    box = np.zeros((n, n, n), bool)
    box[2:6, 3:10, 1:11] = True  # 4 x 7 x 10
    assert rapidht.minkowski_functionals(torus, "empty")["euler"] == pytest.approx(0)
    assert rapidht.minkowski_functionals(shell, "empty")["euler"] == pytest.approx(2)
    m = rapidht.minkowski_functionals(box, "empty")
    assert (m["volume"], m["surface"], m["euler"]) == pytest.approx((280, 276, 1))
    assert m["mean_curvature"] == pytest.approx(np.pi * 21)


def test_configuration_weights_match_thesis_columns():
    w = rapidht.configuration_weights()
    assert w.shape == (256, 4)
    assert w[1] * [8, 4, 8 / np.pi, 8] == pytest.approx([1, 3, 3, 1])  # one voxel
    assert w[105] * [8, 4, 8 / np.pi, 8] == pytest.approx([4, 12, -12, 4])  # tetrahedral four
    assert w[255] * [8, 4, 8 / np.pi, 8] == pytest.approx([8, 0, 0, 0])


@pytest.mark.parametrize("centring", ["voxel", "vertex"])
def test_densities_sum_to_functionals(centring):
    x = random_volume((8, 6, 10), seed=3)
    d = rapidht.minkowski_densities(x, centring=centring, dtype=np.float64)
    assert d.shape == (4, 8, 6, 10)
    g = rapidht.minkowski_functionals(x)
    assert d.sum(axis=(1, 2, 3)) == pytest.approx([g[k] for k in rapidht.FUNCTIONALS], abs=1e-9)


def test_voxel_densities_commute_with_inversion_and_transposition():
    x = random_volume((8, 8, 8), seed=5)
    d = rapidht.minkowski_densities(x, dtype=np.float64)
    inv = rapidht.minkowski_densities(np.flip(x), dtype=np.float64)
    np.testing.assert_allclose(inv, np.flip(d, axis=(1, 2, 3)), atol=1e-12)
    tr = rapidht.minkowski_densities(x.transpose(2, 0, 1), dtype=np.float64)
    np.testing.assert_allclose(tr, d.transpose(0, 3, 1, 2), atol=1e-12)


def test_window_matches_numpy():
    np.testing.assert_array_equal(rapidht.make_window((8, 16, 8), "ball", 3.2), ball_window((8, 16, 8), 3.2))
    shape, sigma = (16, 8, 8), 1.5
    g = rapidht.make_window(shape, "gaussian", sigma)
    # Separable sum over periodic images, per axis.
    axes = [
        np.exp(-((np.arange(n)[:, None] + n * np.arange(-5, 6)[None, :]) ** 2) / (2 * sigma**2)).sum(1) for n in shape
    ]
    np.testing.assert_allclose(g, np.einsum("i,j,k->ijk", *axes), rtol=1e-12)
    np.testing.assert_allclose(g, np.flip(np.roll(g, -1, axis=(0, 1, 2)), axis=(0, 1, 2)))  # even


@pytest.mark.parametrize("dtype,tol", [(np.float64, 1e-9), (np.float32, 2e-3)])
def test_fields_match_fft_convolution(dtype, tol):
    shape, radii = (16, 8, 8), (1.5, 2.5, 3.2)
    x = random_volume(shape, seed=7)
    d = rapidht.minkowski_densities(x, dtype=np.float64)
    for normalisation in ("sum", "mean"):
        mf = rapidht.MinkowskiFields(shape, radii, normalisation=normalisation, dtype=dtype)
        out = mf(x)
        assert out.shape == (4, 3, *shape) and out.dtype == dtype
        for s, r in enumerate(radii):
            w = ball_window(shape, r)
            for f in range(4):
                want = fft_convolve(d[f], w)
                if normalisation == "mean":
                    want /= w.sum()
                np.testing.assert_allclose(out[f, s], want, atol=tol * max(1.0, np.abs(want).max()))
        np.testing.assert_allclose(mf.window_weights, [ball_window(shape, r).sum() for r in radii])


def test_mean_volume_field_is_local_fraction_of_full_volume():
    mf = rapidht.MinkowskiFields((8, 8, 8), (1.0, 3.0), window="gaussian", dtype=np.float64)
    out = mf(np.ones((8, 8, 8), bool))
    np.testing.assert_allclose(out[0], 1.0, atol=1e-12)
    np.testing.assert_allclose(out[1:], 0.0, atol=1e-12)


def test_any_nonzero_is_foreground():
    x = random_volume((8, 8, 8), seed=1)
    a = rapidht.minkowski_functionals(x)
    b = rapidht.minkowski_functionals(np.where(x, 7, 0).astype(np.int32))
    assert a == b


def test_errors_are_python_exceptions():
    with pytest.raises(ValueError):
        rapidht.minkowski_functionals(np.zeros(8, bool))  # 1D: neither an image nor a volume
    assert rapidht.MinkowskiFields((12, 10, 6), (2.0,))(np.ones((12, 10, 6), bool)).shape == (4, 1, 12, 10, 6)
    with pytest.raises(ValueError):
        rapidht.MinkowskiFields((16, 16, 16), (8.0,))  # ball does not fit
    with pytest.raises(ValueError):
        rapidht.MinkowskiFields((16, 16, 16), (2.0,), window="cube")
    mf = rapidht.MinkowskiFields((8, 8, 8), (2.0,))
    with pytest.raises(ValueError):
        mf(np.zeros((8, 8, 16), bool))
    with pytest.raises(ValueError):
        rapidht.minkowski_densities(np.zeros((8, 8, 8), bool), dtype=np.int32)


def boolean_model(size, lam, radius, rng):
    """Union of balls of `radius` around Poisson germs on a periodic size^3 grid (B-204)."""
    body = np.zeros((size,) * 3, dtype=bool)
    reach = int(np.ceil(radius)) + 1
    offsets = np.arange(-reach, reach + 1)
    for g in rng.uniform(0.0, size, size=(rng.poisson(lam * size**3), 3)):
        base = np.floor(g).astype(int)
        idx = [(base[a] + offsets) % size for a in range(3)]
        d = [base[a] + offsets + 0.5 - g[a] for a in range(3)]
        inside = d[0][:, None, None] ** 2 + d[1][None, :, None] ** 2 + d[2][None, None, :] ** 2 <= radius**2
        body[np.ix_(*idx)] |= inside
    return body


def test_boolean_model_matches_cell_count_and_miles_volume():
    """Smooth surfaces, lenses and tunnels instead of noise; V against Miles' 1 - exp(-lam v).

    Only V is compared with Miles: S and M of digitised surfaces are biased (about 3/2 for a
    lone ball), and chi of a digitised Boolean model is biased at any resolution with 6- or
    26-adjacency (B-204, tools/b204_miles.py).
    """
    rng = np.random.default_rng(3)
    radius, size, phi = 4.0, 64, 0.4
    lam = -np.log(1.0 - phi) / (4.0 / 3.0 * np.pi * radius**3)
    fractions = []
    for _ in range(6):
        body = boolean_model(size, lam, radius, rng)
        mf = rapidht.minkowski_functionals(body)
        assert mf == pytest.approx(cell_count_functionals(body), abs=1e-6)
        fractions.append(mf["volume"] / size**3)
    se = np.std(fractions, ddof=1) / np.sqrt(len(fractions))
    assert abs(np.mean(fractions) - phi) < 4.0 * se + 1e-3


def freudenthal_euler(x: np.ndarray) -> int:
    """chi of the Freudenthal triangulation of the voxel centres, periodic (B-206).

    Simplices are chains p, p + s1, p + s1 + s2, ... with disjoint non-empty 0/1 steps
    along the C++ axes (width, height, depth) = numpy axes (2, 1, 0).
    """
    x = x.astype(bool)

    def shift(a, step):
        return np.roll(a, tuple(-((step >> c) & 1) for c in range(3)), axis=(2, 1, 0))

    total = int(x.sum())
    for a in range(1, 8):
        xa = x & shift(x, a)
        total -= int(xa.sum())
        for b in range(1, 8):
            if a & b:
                continue
            xb = xa & shift(x, a | b)
            total += int(xb.sum())
            for c in range(1, 8):
                if c & (a | b):
                    continue
                total -= int((xb & shift(x, a | b | c)).sum())
    return total


@pytest.mark.parametrize("seed", range(3))
def test_kuhn14_euler_matches_freudenthal_count_and_is_self_complementary(seed):
    v = random_volume((6, 8, 5), seed=seed)
    mf = rapidht.minkowski_functionals(v, adjacency="kuhn14")
    assert mf["euler"] == pytest.approx(freudenthal_euler(v), abs=1e-9)
    assert rapidht.minkowski_functionals(~v, adjacency="kuhn14")["euler"] == pytest.approx(mf["euler"], abs=1e-9)
    cubes = rapidht.minkowski_functionals(v)
    assert {k: mf[k] for k in ("volume", "surface", "mean_curvature")} == pytest.approx(
        {k: cubes[k] for k in ("volume", "surface", "mean_curvature")}
    )
    d = rapidht.minkowski_densities(v, dtype=np.float64, adjacency="kuhn14")
    assert d[3].sum() == pytest.approx(mf["euler"], abs=1e-9)
    with pytest.raises(ValueError):
        rapidht.minkowski_functionals(v, adjacency="18")


def cells_2d(img):
    """Area, perimeter and chi of the union of closed pixels on the torus, by counting cells with rolls."""
    a = img.astype(bool)
    faces = a.sum()
    # edge between pixels (j, i) and (j - 1, i) along axis 0, and (j, i) and (j, i - 1) along axis 1
    edges = (a | np.roll(a, 1, axis=0)).sum() + (a | np.roll(a, 1, axis=1)).sum()
    vertices = (a | np.roll(a, 1, 0) | np.roll(a, 1, 1) | np.roll(np.roll(a, 1, 0), 1, 1)).sum()
    return faces, 2 * edges - 4 * faces, vertices - edges + faces


def test_2d_functionals_densities_and_fields_match_numpy():
    rng = np.random.default_rng(5)
    img = rng.random((24, 18)) < 0.4
    area, perimeter, euler = cells_2d(img)
    m = rapidht.minkowski_functionals(img)
    assert (m["area"], m["perimeter"], m["euler"]) == pytest.approx((area, perimeter, euler))
    d = rapidht.minkowski_densities(img, dtype=np.float64)
    assert d.shape == (3, 24, 18)
    assert d.sum(axis=(1, 2)) == pytest.approx([area, perimeter, euler])
    # Fields: the density convolved with a ball window, periodic, through numpy's FFT.
    mf = rapidht.MinkowskiFields(img.shape, radii=(2.0, 4.0), normalisation="sum", dtype=np.float64)
    f = mf(img)
    assert f.shape == (3, 2, 24, 18)
    for s, r in enumerate((2.0, 4.0)):
        ball = rapidht.make_window((1, 24, 18), "ball", r)[0]
        want = np.real(np.fft.ifft2(np.fft.fft2(d) * np.fft.fft2(ball)))
        assert np.allclose(f[:, s], want, atol=1e-9)


def test_one_object_called_from_several_threads():
    # The methods run without the GIL and the objects keep work buffers; each call holds
    # its object's lock (B-705). Without it, 79 of 80 results came out wrong here.
    from concurrent.futures import ThreadPoolExecutor

    rng = np.random.default_rng(1)
    vols = [rng.random((16, 16, 16)) < 0.4 for _ in range(16)]
    mf = rapidht.MinkowskiFields((16, 16, 16), radii=(2.0, 3.0))
    serial = [mf(v) for v in vols]
    for _ in range(3):
        with ThreadPoolExecutor(8) as ex:
            parallel = list(ex.map(mf, vols))
        assert all(np.array_equal(a, b) for a, b in zip(serial, parallel))
