"""Check that a build returns the products of an earlier release bit for bit.

The script multiplies the same operand pairs with two shared libraries, the
measured build and a build of an earlier release, and requires the two
products of each pair to be equal in every bit. It takes the pairs from two
sources: the pairs that a stability.py run stored, which cover every operand
family of the study at every dimension, and further Gaussian pairs that it
draws at each dimension, --gaussian of them. Each pair is multiplied as a
single product and as one element of a batch that holds the pairs of its
source, domain, and dimension, and a product is compared with the earlier
release's product of the same kind.

The requirement applies to each algorithm that the call names: quasilinear
at every dimension, direct through --direct-max, and Cariow-Cariowa for the
real pairs through dimension 1024. Products under FASTCD_ALGORITHM_AUTO are
compared as well, but a release may select another algorithm at a dimension,
so the output counts their differences by domain, kind, and dimension, and
these do not fail the check.
"""

from __future__ import annotations

import argparse
import ctypes as ct
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import stability as study

ALGORITHMS = {"direct": 1, "cariow_cariowa": 2, "quasilinear": 3}
AUTO = 0
CC_MAX = 1024
# The differing outputs that the JSON file describes in full
DETAILED = 200


def algorithms(domain: str, n: int, direct_max: int) -> dict[str, int]:
    """Name the algorithms that a call can request at one domain and dimension."""
    chosen = {"quasilinear": ALGORITHMS["quasilinear"]}
    if n <= direct_max:
        chosen["direct"] = ALGORITHMS["direct"]
    if domain == "real" and 4 <= n <= CC_MAX:
        chosen["cariow_cariowa"] = ALGORITHMS["cariow_cariowa"]
    return chosen


def gaussian_pairs(domain: str, n: int, count: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Draw count Gaussian operand pairs as the study draws its Gaussian family."""
    xs, ys = [], []
    for sample in range(count):
        entropy = [seed, domain == "complex", n, sample]
        state = int(np.random.SeedSequence(entropy).generate_state(1, dtype=np.uint64)[0])
        x, y = study.make_inputs(domain, n, "gaussian", state)
        xs.append(x)
        ys.append(y)
    return np.stack(xs), np.stack(ys)


def difference(first: np.ndarray, second: np.ndarray) -> dict[str, Any]:
    """Describe the first coordinate at which two products differ."""
    width = 2 if np.iscomplexobj(first) else 1
    a, b = first.view(np.float64), second.view(np.float64)
    index = int(np.flatnonzero(a.view(np.uint64) != b.view(np.uint64))[0])
    return {"coordinate": index // width, "measured": float(a[index]).hex(), "earlier": float(b[index]).hex()}


class Check:
    """The comparisons of one run and their tallies."""

    def __init__(self, measured: study.Library, earlier: study.Library, direct_max: int):
        self.measured, self.earlier, self.direct_max = measured, earlier, direct_max
        self.counts: dict[str, dict[str, int]] = defaultdict(lambda: {"cases": 0, "comparisons": 0, "mismatches": 0})
        self.sources: dict[str, dict[str, int]] = defaultdict(lambda: {"pairs": 0, "comparisons": 0})
        self.auto: dict[tuple[str, str, int], dict[str, int]] = defaultdict(lambda: {"comparisons": 0, "differing": 0})
        self.mismatches: list[dict[str, Any]] = []
        self.digest = hashlib.sha256()

    def group(self, source: str, domain: str, n: int, keys: list[str], xs: np.ndarray, ys: np.ndarray) -> None:
        """Compare every product of the pairs of one source, domain, and dimension."""
        self.sources[source]["pairs"] += len(keys)
        requested = {**algorithms(domain, n, self.direct_max), "auto": AUTO}
        for name, algorithm in requested.items():
            batches = [library.multiply_batch(xs, ys, algorithm) for library in (self.measured, self.earlier)]
            for index, key in enumerate(keys):
                singles = [library.multiply(xs[index], ys[index], algorithm)
                           for library in (self.measured, self.earlier)]
                outputs = {"single": singles, "batch": [batches[0][index], batches[1][index]]}
                for kind, (new, old) in outputs.items():
                    equal = new.tobytes() == old.tobytes()
                    if name == "auto":
                        tally = self.auto[domain, kind, n]
                        tally["comparisons"] += 1
                        tally["differing"] += not equal
                        continue
                    self.counts[name]["comparisons"] += 1
                    self.sources[source]["comparisons"] += 1
                    self.digest.update(new.astype(new.dtype.newbyteorder("<")).tobytes())
                    if not equal:
                        self.counts[name]["mismatches"] += 1
                        if len(self.mismatches) < DETAILED:
                            self.mismatches.append({"algorithm": name, "source": source, "key": key, "output": kind,
                                                    **difference(new, old)})
                if name != "auto":
                    self.counts[name]["cases"] += 1

    def result(self) -> dict[str, Any]:
        differing = sum(count["mismatches"] for count in self.counts.values())
        return {"counts": dict(sorted(self.counts.items())), "sources": dict(self.sources),
                "differing_outputs": differing, "mismatches": self.mismatches,
                "auto": [{"domain": domain, "output": kind, "dimension": n, **tally}
                         for (domain, kind, n), tally in sorted(self.auto.items())],
                "measured_outputs_sha256": self.digest.hexdigest()}


def describe(path: Path, library: study.Library) -> dict[str, Any]:
    """Record the file, the version, and the kernels of one library."""
    library.lib.fastcd_version_string.restype = ct.c_char_p
    return {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "version": library.lib.fastcd_version_string().decode(), "kernels": library.kernels()}


def dimensions(maximum: int) -> list[int]:
    if maximum < 2 or maximum & (maximum - 1):
        raise SystemExit("maximum dimensions must be powers of two, 2 or larger")
    return [1 << level for level in range(1, maximum.bit_length())]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measured", type=Path, required=True, help="shared library of the measured build")
    parser.add_argument("--earlier", type=Path, required=True, help="shared library of the earlier release")
    parser.add_argument("--accuracy", type=Path, help="stability.py JSON results, whose stored pairs are compared")
    parser.add_argument("--gaussian", type=int, default=1000,
                        help="Gaussian pairs drawn at each domain and dimension (default: 1000)")
    parser.add_argument("--real-max", type=int, default=2048, help="largest real dimension of the Gaussian pairs")
    parser.add_argument("--complex-max", type=int, default=512, help="largest complex dimension of the Gaussian pairs")
    parser.add_argument("--direct-max", type=int, default=1024, help="largest dimension of the direct products")
    parser.add_argument("--seed", type=int, default=20261217, help="seed of the Gaussian pairs")
    parser.add_argument("--output", type=Path, required=True, help="JSON file to write")
    args = parser.parse_args(argv)
    if args.accuracy is None and args.gaussian < 1:
        raise SystemExit("nothing to compare: give --accuracy or a positive --gaussian")
    measured, earlier = study.Library(args.measured), study.Library(args.earlier)
    check = Check(measured, earlier, args.direct_max)
    record: dict[str, Any] = {"schema": "fastcd-stability-release-1", "completed": True,
                              "command": [sys.executable, *sys.argv],
                              "measured": describe(args.measured, measured),
                              "earlier": describe(args.earlier, earlier), "direct_max": args.direct_max}
    if args.accuracy is not None:
        document = json.loads(args.accuracy.read_text())
        if not document.get("completed"):
            raise SystemExit("the accuracy study did not finish")
        groups: dict[tuple[str, int], list[str]] = defaultdict(list)
        for row in document["samples"]:
            groups[row["domain"], row["dimension"]].append(row["key"])
        with np.load(args.accuracy.with_name(document["corpus"]["path"])) as corpus:
            for (domain, n), keys in sorted(groups.items()):
                check.group("families", domain, n, keys, np.stack([corpus[key + "_x"] for key in keys]),
                            np.stack([corpus[key + "_y"] for key in keys]))
        record["accuracy_sha256"] = hashlib.sha256(args.accuracy.read_bytes()).hexdigest()
        record["families"] = sorted({row["family"] for row in document["samples"]})
    if args.gaussian > 0:
        for domain, maximum in (("real", args.real_max), ("complex", args.complex_max)):
            for n in dimensions(maximum):
                xs, ys = gaussian_pairs(domain, n, args.gaussian, args.seed)
                check.group("gaussian", domain, n, [f"{domain}_{n}_gaussian_{i}" for i in range(args.gaussian)], xs, ys)
        record["gaussian"] = {"pairs_per_dimension": args.gaussian, "seed": args.seed,
                              "real_max": args.real_max, "complex_max": args.complex_max}
    record.update(check.result())
    args.output.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    changed = sorted({(row["domain"], row["output"], row["dimension"]) for row in record["auto"] if row["differing"]})
    for name, count in record["counts"].items():
        print(f"{name}: {count['comparisons']:,} outputs compared, {count['mismatches']:,} differ")
    print("AUTO differs at: " + (", ".join(f"{d} {kind} {n}" for d, kind, n in changed) or "no dimension"))
    if record["differing_outputs"]:
        raise SystemExit(f"{record['differing_outputs']} outputs differ from the earlier release; see {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
