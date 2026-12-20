"""Paired-statistics, digest, report, and runner checks of simd.py."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest
import simd as driver


def observations(times):
    """Build five blocks in which every task takes a fixed time per product."""
    return [
        {
            "block": block,
            "operation": operation,
            "lanes": lanes,
            "elapsed_ns": time * (block + 1),
            "products": block + 1,
        }
        for block in range(5)
        for (operation, lanes), time in times.items()
    ]


def test_speedups_divide_the_scalar_time_by_each_lane_count():
    times = {("real_batch", 1): 800, ("real_batch", 2): 400, ("real_batch", 8): 100,
             ("direct_batch", 1): 90}
    result = driver.summary({"observations": observations(times)})
    assert result["real_batch"]["ns_per_product"]["1"]["mean"] == 800
    assert set(result["real_batch"]["speedup"]) == {"2", "8"}
    for lanes, value in (("2", 2), ("8", 8)):
        ratio = result["real_batch"]["speedup"][lanes]
        assert ratio["geometric_mean"] == pytest.approx(value)
        assert ratio["ci95"] == pytest.approx([value, value])
    # An operation that only the scalar code ran has no speedups
    assert result["direct_batch"]["speedup"] == {}


def test_results_digest_ignores_run_order_and_follows_every_digest():
    runs = [
        {"dimension": 16, "trials": 32, "digests": {"real_batch": "aa", "auto_batch": "bb"}},
        {"dimension": 32, "trials": 32, "digests": {"real_batch": "cc"}},
    ]
    first = driver.results_digest(runs)
    assert driver.results_digest(runs[::-1]) == first
    runs[1]["digests"]["real_batch"] = "cd"
    assert driver.results_digest(runs) != first


def test_options_that_cannot_be_reported_are_rejected(tmp_path):
    base = ["--runner", str(tmp_path / "runner"), "--output", str(tmp_path / "o.json")]
    with pytest.raises(SystemExit):
        driver.parse_arguments([*base, "--trials", "100"])
    with pytest.raises(SystemExit):
        driver.parse_arguments([*base, "--dimensions", "24"])
    with pytest.raises(SystemExit):
        driver.parse_arguments([*base, "--blocks", "1"])
    assert driver.parse_arguments(base).trials == 256


def test_report_names_the_lane_counts_and_the_digest(tmp_path):
    times = {("real_batch", 1): 800, ("real_batch", 2): 400}
    run = {"dimension": 64, "trials": 32, "digests": {"real_batch": "aa"},
           "observations": observations(times)}
    run["summary"] = driver.summary(run)
    document = {
        "cpu": "test", "machine": "aarch64",
        "configuration": {"trials": 32, "blocks": 5, "cpu": None},
        "metadata": {"simd": "neon", "compiler": "cc", "lanes": [1, 2]},
        "runs": [run], "results_digest": driver.results_digest([run]),
    }
    driver.report(tmp_path / "r.md", document)
    text = (tmp_path / "r.md").read_text()
    assert "| N | Scalar, ns | 2 lanes |" in text
    assert "| 64 | 800.00 | 2.00 [2.00, 2.00] |" in text
    assert "| Processor | test (aarch64), not pinned |" in text
    assert "| Kernels selected | neon, 2 lanes |" in text
    assert "on the machine specified in this report" in " ".join(text.split())
    assert document["results_digest"] in text
    # A build without kernels reports the scalar times alone
    document["metadata"]["lanes"] = [1]
    run["observations"] = observations({("real_batch", 1): 800})
    run["summary"] = driver.summary(run)
    driver.report(tmp_path / "r.md", document)
    text = (tmp_path / "r.md").read_text()
    assert "| N | Scalar, ns |\n|---:|---:|\n| 64 | 800.00 |\n" in text
    assert "The build has no SIMD kernels" in " ".join(text.split())


@pytest.fixture
def runner():
    root = Path(__file__).resolve().parents[1]
    runner = Path(
        os.environ.get("FASTCD_SIMD_RUNNER", root / "build/fastcd_simd_benchmark")
    )
    if not runner.is_file():
        if "FASTCD_SIMD_RUNNER" in os.environ:
            pytest.fail(f"FASTCD_SIMD_RUNNER is not a file: {runner}")
        pytest.skip("native SIMD runner is not built here")
    return str(runner.resolve())


def test_native_runner_rejects_negative_counts(runner):
    result = subprocess.run([runner, "--blocks", "-2"], capture_output=True, text=True)
    assert result.returncode != 0
    assert "invalid number" in result.stderr


@pytest.mark.parametrize("n", [1, 8, 16, 64, 256])
def test_native_runner_compares_and_balances_every_lane_count(runner, n):
    metadata = json.loads(subprocess.check_output([runner, "--metadata"], text=True))
    command = [runner, "--dimension", str(n), "--trials", "32", "--blocks", "4",
               "--warmup", "0", "--min-time-ms", "0"]
    run = json.loads(subprocess.check_output(command, text=True))
    operations = set(driver.OPERATIONS) - ({"real_single"} if n < 2 else set())
    assert run["agreement"] is True and set(run["digests"]) == operations
    tasks = {(o, lanes) for o in operations for lanes in metadata["lanes"]}
    assert len(run["observations"]) == 4 * len(tasks)
    for block in range(4):
        current = [o for o in run["observations"] if o["block"] == block]
        assert {(o["operation"], o["lanes"]) for o in current} == tasks
    # The quasilinear products are the same whether single or in a batch
    assert run["digests"].get("real_single", run["digests"]["real_batch"]) == (
        run["digests"]["real_batch"]
    )
    assert run["digests"]["complex_single"] == run["digests"]["complex_batch"]
