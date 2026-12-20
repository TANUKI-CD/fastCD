"""Checks of stability_release.py with stand-ins for the two libraries."""

from __future__ import annotations

import json

import numpy as np
import pytest

# The release check reuses the study, which needs gmpy2
pytest.importorskip("gmpy2")
import stability_release as release  # noqa: E402


class Product:
    """A stand-in library whose product is the coordinatewise product, scaled."""

    def __init__(self, auto_scale=1.0, flip=None):
        self.auto_scale, self.flip = auto_scale, flip

    def multiply(self, x, y, algorithm):
        result = x * y * (self.auto_scale if algorithm == release.AUTO else 1.0)
        if self.flip == algorithm:
            # Change the sign of one zero, which only a bitwise comparison sees
            result[0] = -0.0
        return result

    def multiply_batch(self, xs, ys, algorithm):
        return np.stack([self.multiply(x, y, algorithm) for x, y in zip(xs, ys, strict=True)])


def pairs(n, count=3):
    values = np.arange(1.0, count * n + 1).reshape(count, n)
    values[:, 0] = 0.0
    return values, values + 1.0


def test_equal_libraries_have_no_differing_output():
    check = release.Check(Product(), Product(), direct_max=8)
    xs, ys = pairs(8)
    check.group("gaussian", "real", 8, ["a", "b", "c"], xs, ys)
    xs, ys = pairs(16)
    check.group("families", "real", 16, ["d", "e", "f"], xs, ys)
    result = check.result()
    assert result["differing_outputs"] == 0 and result["mismatches"] == []
    # Direct products stop at direct_max, and each pair gives a single and a batched output
    assert result["counts"]["direct"] == {"cases": 3, "comparisons": 6, "mismatches": 0}
    assert result["counts"]["quasilinear"]["comparisons"] == 12
    assert result["sources"] == {"gaussian": {"pairs": 3, "comparisons": 18},
                                 "families": {"pairs": 3, "comparisons": 12}}


def test_a_signed_zero_is_a_difference():
    flipped = release.ALGORITHMS["quasilinear"]
    check = release.Check(Product(), Product(flip=flipped), direct_max=8)
    xs, ys = pairs(4, count=2)
    check.group("gaussian", "real", 4, ["a", "b"], xs, ys)
    result = check.result()
    assert result["counts"]["quasilinear"]["mismatches"] == 4
    assert result["counts"]["direct"]["mismatches"] == 0
    assert result["mismatches"][0] == {"algorithm": "quasilinear", "source": "gaussian", "key": "a",
                                       "output": "single", "coordinate": 0,
                                       "measured": "0x0.0p+0", "earlier": "-0x0.0p+0"}


def test_auto_differences_are_counted_and_do_not_fail():
    check = release.Check(Product(), Product(auto_scale=2.0), direct_max=8)
    xs, ys = pairs(4, count=2)
    check.group("gaussian", "real", 4, ["a", "b"], xs, ys)
    result = check.result()
    assert result["differing_outputs"] == 0
    assert result["auto"] == [
        {"domain": "real", "output": "batch", "dimension": 4, "comparisons": 2, "differing": 2},
        {"domain": "real", "output": "single", "dimension": 4, "comparisons": 2, "differing": 2},
    ]


def test_complex_pairs_request_no_cariow_cariowa_product():
    assert set(release.algorithms("complex", 16, 1024)) == {"quasilinear", "direct"}
    assert set(release.algorithms("real", 2048, 1024)) == {"quasilinear"}
    assert set(release.algorithms("real", 16, 1024)) == {"quasilinear", "direct", "cariow_cariowa"}


def test_gaussian_pairs_are_reproducible_and_normalized():
    xs, ys = release.gaussian_pairs("complex", 8, 4, seed=1)
    again, _ = release.gaussian_pairs("complex", 8, 4, seed=1)
    assert xs.shape == (4, 8) and xs.dtype == np.complex128 and np.array_equal(xs, again)
    assert np.linalg.norm(ys[0]) == pytest.approx(1.0)
    assert not np.array_equal(xs[0], xs[1])


def test_dimensions_must_be_powers_of_two():
    assert release.dimensions(8) == [2, 4, 8]
    with pytest.raises(SystemExit):
        release.dimensions(12)
    assert json.dumps(release.Check(Product(), Product(), 8).result())
