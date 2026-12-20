"""Corpus-size, exact-product, error, and report checks of compare.py."""

from __future__ import annotations

import argparse
import math

import compare as driver
import numpy as np
import pytest


def test_corpus_holds_at_least_32_pairs():
    args = argparse.Namespace(doubles=16384)
    assert driver.pairs_at(args, 2) == 8192
    assert driver.pairs_at(args, 512) == 32
    assert driver.pairs_at(args, 1024) == 32


def test_dimensions_are_listed_with_an_oxford_comma():
    assert driver.listed(["512"]) == "dimension 512"
    assert driver.listed(["256", "512"]) == "dimensions 256 and 512"
    assert driver.listed(["128", "256", "512"]) == "dimensions 128, 256, and 512"


def test_error_is_measured_against_the_exact_product():
    pytest.importorskip("gmpy2")
    # (1 + 2i)(3 + 4i) = -5 + 10i, and the norms multiply to sqrt(5) * 5
    x, y = np.array([[1.0, 2.0]]), np.array([[3.0, 4.0]])
    exact = driver.exact_products(x, y)
    assert [float(v) for v in exact[0][0]] == [-5.0, 10.0]
    assert exact[0][1] == pytest.approx(driver.UNIT_ROUNDOFF * math.sqrt(5.0) * 5.0)
    assert driver.errors(np.array([[-5.0, 10.0]]), exact)["max"] == 0.0
    off = driver.errors(np.array([[-5.0, 10.0 + 2.0**-40]]), exact)
    assert off["pairs"] == 1
    assert off["median"] == pytest.approx(2.0**-40 / exact[0][1])


def run(dimension, times, built=True, wide=True):
    """Build the record of one dimension in which every task took a fixed time."""
    observations = {name: [value] * 4 for name, value in times.items()}
    stats = driver.real_benchmark
    return {
        "dimension": dimension, "pairs": 32, "lanes": 4, "fastcd_kernels": "avx512",
        "build": {"runner": {"kyosu": built, "wide": built and wide},
                  "kyosu_failed": not built, "wide_failed": built and not wide},
        "observations": observations,
        "summary": {name: stats.summarize(values) for name, values in observations.items()},
        "ratios": {f"{slow}/{fast}": stats.paired_ratio(observations[slow], observations[fast])
                   for slow, fast in driver.RATIOS
                   if slow in observations and fast in observations},
        "eta": {name: {"pairs": 4, "median": 0.5, "max": 1.25} for name in times},
    }


def test_runner_forms_follow_the_bounds_of_the_run(monkeypatch):
    args = argparse.Namespace(kyosu_max=512, wide_max=256)
    tried = []

    def compile_runner(args, n, kyosu, wide):
        tried.append((n, kyosu, wide))
        return {"built": not wide, "kyosu": kyosu, "wide": wide}

    monkeypatch.setattr(driver, "compile_runner", compile_runner)
    small, middle, large = (driver.build(args, n) for n in (64, 512, 1024))
    assert tried == [(64, True, True), (64, True, False), (512, True, False),
                     (1024, False, False)]
    assert small["wide_failed"] and not small["kyosu_failed"]
    assert not middle["wide_failed"] and not middle["kyosu_failed"]
    assert not large["wide_failed"] and not large["kyosu_failed"]
    assert not large["runner"]["kyosu"]


def test_report_leaves_blank_the_tasks_that_did_not_run(tmp_path):
    full = {"kyosu_single": 8.0, "kyosu_wide": 4.0, "fastcd_single": 2.0, "fastcd_batch": 1.0,
            "hypercomplex": 900.0, "pyfastcd_single": 90.0, "pyfastcd_batch": 45.0}
    narrow = {name: value for name, value in full.items() if name != "kyosu_wide"}
    python_only = {name: full[name] for name in ("fastcd_single", "fastcd_batch",
                                                 "pyfastcd_single", "pyfastcd_batch")}
    document = {
        "cpu": "test processor", "machine": "x86_64", "git": None,
        "configuration": {"cpu": 3, "cxx_flags": "-O3", "doubles": 16384, "blocks": 4,
                          "kyosu_max": 16, "wide_max": 16, "hypercomplex_max": 16,
                          "compile_memory_gb": 16.0},
        "versions": {"cxx": "c++ 1", "fastcd": "1.6.0", "kyosu": "k", "eve": "e",
                     "hypercomplex": "0.3.4", "python": "3.14", "numpy": "2.5"},
        "runs": [run(8, full), run(16, narrow, wide=False), run(32, python_only, built=False)],
    }
    path = tmp_path / "compare.md"
    driver.report(path, document)
    text = path.read_text()
    assert "| 8 | 8.00 [8.00, 8.00] | 2.00 [2.00, 2.00] | 4.00 [4.00, 4.00] |" in text
    assert "| 16 |  | 1.00 [1.00, 1.00] |  |" in text
    assert "| 32 |  | 2.00 [2.00, 2.00] |  |" in text
    prose = " ".join(text.split())
    assert "At dimension 16 the compiler did not build the runner with `eve::wide`" in prose
    assert "At dimension 32 the compiler built no runner with Kyosu" in prose
    assert "| 8 | 0.50 / 1.25 |" in text
    assert all(len(line) <= 80 for line in text.splitlines() if not line.startswith("|"))
