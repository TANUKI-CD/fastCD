"""Checks of machines.py on synthetic results of two machines."""

from __future__ import annotations

import json

import machines
import pytest
import simd as simd_driver


def real_document(times, sources="aa  src/direct.c", lanes=2):
    """Build a real result in which each algorithm takes a fixed time."""
    modes = {}
    for mode in ("batch", "single"):
        modes[mode] = {
            name: {"algorithm": name, "status": "ok",
                   "summary": {"mean": time, "ci95": [time, time]},
                   # A small spread keeps the paired intervals finite
                   "observations_ns_per_product": [time, time * 1.001, time * 0.999]}
            for name, time in times.items()
        }
    return {
        "schema": machines.REAL_SCHEMA,
        "host": {"processor": "test processor", "machine": "aarch64"},
        "runner_metadata": {"compiler": {"name": "gcc", "version": "13"},
                            "simd": "neon" if lanes == 2 else "avx512", "simd_lanes": lanes},
        "provenance": {"git": {"commit": "0123456789abcdef", "dirty": False},
                       "build_record": f"build_id=x\nsource_sha256:\n{sources}\n"},
        "protocol": {"modes": ["batch", "single"]},
        "results": [{"dimension": 64, "default_algorithm": "quasilinear",
                     "default_batch_algorithm": "quasilinear", "modes": modes}],
    }


def simd_document(lanes, digest="aa", dimension=64):
    """Build a SIMD result whose widest lane count halves the scalar time."""
    top = max(lanes)
    observations = [
        {"block": block, "operation": "real_batch", "lanes": n,
         "elapsed_ns": (800 if n == 1 else 400) * (block + 1), "products": block + 1}
        for block in range(4) for n in (1, top)
    ]
    run = {"dimension": dimension, "trials": 32, "digests": {"real_batch": digest},
           "observations": observations}
    run["summary"] = simd_driver.summary(run)
    return {
        "schema": machines.SIMD_SCHEMA, "cpu": "test processor", "machine": "x86_64",
        "metadata": {"simd": "avx512" if top == 8 else "neon", "compiler": "gcc 13",
                     "lanes": lanes},
        "git": {"commit": None, "dirty": None},
        "provenance": {"build_record": "build_id=y\nsource_sha256:\naa  src/direct.c\n"},
        "runs": [run], "results_digest": simd_driver.results_digest([run]),
    }


def write(tmp_path, name, document):
    path = tmp_path / name
    path.write_text(json.dumps(document))
    return str(path)


def test_report_has_a_column_per_machine(tmp_path):
    fast_ql = {"direct": 900.0, "cariow_cariowa": 700.0, "quasilinear": 400.0}
    fast_cc = {"direct": 900.0, "cariow_cariowa": 300.0, "quasilinear": 400.0}
    arguments = [
        "arm=" + write(tmp_path, "real-arm.json", real_document(fast_ql)),
        "arm=" + write(tmp_path, "simd-arm.json", simd_document([1, 2])),
        "x86=" + write(tmp_path, "real-x86.json", real_document(fast_cc, lanes=8)),
        "x86=" + write(tmp_path, "simd-x86.json", simd_document([1, 2, 4, 8])),
    ]
    text = machines.render(machines.load(arguments))
    assert "| arm | test processor (aarch64) | gcc 13 | neon, 2 lanes | commit `0123456789ab` |" in text
    assert "| x86 | test processor (aarch64) | gcc 13 | avx512, 8 lanes |" in text
    assert "Every result was built from the same source files" in text
    assert "| 64 | quasilinear | Cariow-Cariowa | quasilinear |" in text
    # The default costs a third more than Cariow-Cariowa on the second machine
    assert "| 64 | fastest | 1.333 [" in text
    assert "| 64 | 400.00 | 400.00 |" in text
    assert "| N | arm, 2 lanes | x86, 8 lanes |" in text
    assert "| 64 | 2.00 [2.00, 2.00] | 2.00 [2.00, 2.00] |" in text
    assert "computed the same products bit for bit" in text
    assert "| arm | real-arm.json |" in text


def test_digests_are_compared_only_over_the_same_products(tmp_path):
    def text(second):
        # The prose is wrapped, so compare it with the line breaks removed
        return " ".join(machines.render(machines.load([
            "a=" + write(tmp_path, "a.json", simd_document([1, 2])),
            "b=" + write(tmp_path, "b.json", second),
        ])).split())

    assert "differ in at least one bit" in text(simd_document([1, 2], digest="bb"))
    assert "digests cannot be compared" in text(simd_document([1, 2], dimension=128))


def test_differing_sources_are_named(tmp_path):
    text = machines.render(machines.load([
        "a=" + write(tmp_path, "a.json", real_document({"quasilinear": 1.0})),
        "b=" + write(tmp_path, "b.json", real_document({"quasilinear": 1.0}, sources="bb  src/direct.c")),
    ]))
    text = " ".join(text.split())
    assert "were not all built from the same source files" in text
    assert "a (real); b (real)" in text


def test_arguments_must_label_completed_results(tmp_path):
    with pytest.raises(SystemExit):
        machines.load(["no-label.json"])
    with pytest.raises(SystemExit):
        machines.load(["a=" + write(tmp_path, "p.json", {"schema": machines.REAL_SCHEMA + "-partial"})])
    first = "a=" + write(tmp_path, "a.json", simd_document([1, 2]))
    with pytest.raises(SystemExit):
        machines.load([first, first])
    output = tmp_path / "report.md"
    assert machines.main(["--output", str(output), first]) == 0
    with pytest.raises(SystemExit):
        machines.main(["--output", str(output), first])
