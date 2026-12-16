#!/usr/bin/env python3
"""Check the operation counts of the scalar Cariow-Cariowa kernels.

The script compiles the generated leaves and the table kernel of
src/cariow_cariowa_impl.h as C++, with a number type that counts its own
operations, multiplies once at every dimension from 1 through 1024, and
asserts the counts M, A, and E that docs/mathematics.md gives for
Cariow-Cariowa, in its conventions: sign changes, multiplications by +/-1,
and operations on known zeros are free. At dimension 1, which the docs do not
list, the expected counts are (2, 1, 1).

Above the leaf dimension, the additions actually executed exceed A by one per
chain for each nonempty group of mask words, since every chain starts from
zero, and the script asserts this as well. The options --leaf, --chains, and
--words set FASTCD_CC_LEAF, FASTCD_CC_TABLE_CHAINS, and FASTCD_CC_WORD_BLOCK,
and --output also writes the JSON report to a file. The compiler is $CXX, or
c++ by default.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import tempfile
from pathlib import Path

PROBE = r'''#include <cstdio>
#include <cstdint>
#include <vector>
struct Number {
    double value;
    bool fixed;
    Number(double v = 0.0, bool f = true) : value(v), fixed(f) {}
};
static unsigned long long products, additions, scalings, executed_additions;
static Number operator-(Number a) { return Number(-a.value, a.fixed); }
static Number operator+(Number a, Number b) {
    ++executed_additions;
    if (a.fixed && b.fixed) return Number(a.value + b.value);
    if (a.fixed && a.value == 0.0) return b;
    if (b.fixed && b.value == 0.0) return a;
    ++additions;
    return Number(a.value + b.value, false);
}
static Number operator-(Number a, Number b) {
    ++executed_additions;
    if (a.fixed && b.fixed) return Number(a.value - b.value);
    if (b.fixed && b.value == 0.0) return a;
    if (a.fixed && a.value == 0.0) return -b;
    ++additions;
    return Number(a.value - b.value, false);
}
static Number operator*(Number a, Number b) {
    if (a.fixed && b.fixed) return Number(a.value * b.value);
    if (a.fixed || b.fixed) {
        double constant = a.fixed ? a.value : b.value;
        if (constant == 0.0) return Number(0.0);
        if (constant != 1.0 && constant != -1.0) ++scalings;
    } else {
        ++products;
    }
    return Number(a.value * b.value, false);
}


#define restrict __restrict
#define FASTCD_REAL Number
#define FASTCD_ZERO Number(0.0)
#define FASTCD_NAME(name) measured_##name
#define FASTCD_NOINLINE
#include "generated/cariow_cariowa_masks.h"
#include "generated/cariow_cariowa_kernels.h"
#include "cariow_cariowa_impl.h"
static const uint64_t* masks(size_t n) {
    switch (n) {
        case 16: return &fastcd_cc_mask_16[0][0];
        case 32: return &fastcd_cc_mask_32[0][0];
        case 64: return &fastcd_cc_mask_64[0][0];
        case 128: return &fastcd_cc_mask_128[0][0];
        case 256: return &fastcd_cc_mask_256[0][0];
        case 512: return &fastcd_cc_mask_512[0][0];
        default: return &fastcd_cc_mask_1024[0][0];
    }
}
int main() {
    for (size_t n = 1; n <= 1024; n *= 2) {
        std::vector<Number> x(n), y(n), out(n), scratch(2*n);
        for (size_t i = 0; i < n; i++) {
            x[i] = Number(0.25, false); y[i] = Number(0.5, false);
        }
        products = additions = scalings = executed_additions = 0;
        if (n > FASTCD_CC_LEAF) {
            measured_cc_table_mul(out.data(), x.data(), y.data(), n,
                                  masks(n), scratch.data());
        } else switch (n) {
            case 1: measured_cc_mul_1(out.data(), x.data(), y.data()); break;
            case 2: measured_cc_mul_2(out.data(), x.data(), y.data()); break;
            case 4: measured_cc_mul_4(out.data(), x.data(), y.data()); break;
            case 8: measured_cc_mul_8(out.data(), x.data(), y.data()); break;
            case 16: measured_cc_mul_16(out.data(), x.data(), y.data()); break;
            case 32: measured_cc_mul_32(out.data(), x.data(), y.data()); break;
            case 64: measured_cc_mul_64(out.data(), x.data(), y.data()); break;
        }
        size_t groups = 0;
        if (n > FASTCD_CC_LEAF) {
            size_t words = n > 64 ? n / 64 : 1;
            const uint64_t* table = masks(n);
            for (size_t k = 0; k < n; k++) {
                for (size_t g = 0; g < words; g += FASTCD_CC_WORD_BLOCK) {
                    uint64_t present = 0;
                    for (size_t w = g; w < words && w - g < FASTCD_CC_WORD_BLOCK; w++)
                        present |= table[k * words + w];
                    if (present) groups++;
                }
            }
        }
        std::printf("{\"dimension\":%zu,\"M\":%llu,\"A\":%llu,\"E\":%llu,"
                    "\"A_executed\":%llu,\"zero_additions\":%llu,"
                    "\"nonempty_word_groups\":%zu}\n",
                    n, products, additions, scalings, executed_additions,
                    executed_additions - additions, groups);
    }
}
'''


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="JSON report to write")
    parser.add_argument("--leaf", type=int, choices=(8, 16, 32, 64), default=64,
                        help="value of FASTCD_CC_LEAF")
    parser.add_argument("--chains", type=int, choices=(4, 8), default=4,
                        help="value of FASTCD_CC_TABLE_CHAINS")
    parser.add_argument("--words", type=int, choices=(1, 2, 4), default=4,
                        help="value of FASTCD_CC_WORD_BLOCK")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    compiler = shlex.split(os.environ.get("CXX", "c++"))
    with tempfile.TemporaryDirectory(prefix="fastcd-cc-counts-") as tmp:
        source, binary = Path(tmp) / "counts.cpp", Path(tmp) / "counts"
        source.write_text(PROBE)
        subprocess.run(compiler + ["-std=c++17", "-O0", "-I", str(root / "src"),
                                  f"-DFASTCD_CC_LEAF={args.leaf}",
                                  f"-DFASTCD_CC_TABLE_CHAINS={args.chains}",
                                  f"-DFASTCD_CC_WORD_BLOCK={args.words}",
                                  str(source), "-o", str(binary)], check=True)
        result = subprocess.run([str(binary)], check=True, text=True,
                                capture_output=True)
    rows = [json.loads(line) for line in result.stdout.splitlines()]
    for row in rows:
        n = row["dimension"]
        expected = ((2, 1, 1) if n == 1 else
                    (n * (n - 1) // 2 + 2,
                     3 * n * (n.bit_length() - 1) + (n * (n - 3) + 4) // 2,
                     3 if n == 2 else 2 * n))
        assert tuple(row[k] for k in ("M", "A", "E")) == expected, row
        if n > args.leaf:
            assert row["A_executed"] == row["A"] + args.chains * row[
                "nonempty_word_groups"], row
            row["A_executed_every_group"] = row["A"] + args.chains * n
        else:
            row["A_executed_every_group"] = row["A_executed"]
    files = ["tools/check_cariow_counts.py", "src/cariow_cariowa.c",
             "src/cariow_cariowa_impl.h",
             "src/generated/cariow_cariowa_kernels.h",
             "src/generated/cariow_cariowa_masks.h", "tools/generate_kernels.py"]
    document = {"status": "ok",
                "method": ("the scalar kernels compiled as C++ with a number type "
                           "that counts its own operations"),
                "leaf": args.leaf, "chains": args.chains,
                "word_block": args.words, "counts": rows,
                "source_sha256": {name: hashlib.sha256(
                    (root / name).read_bytes()).hexdigest() for name in files},
                "scope": ("the Cariow-Cariowa schedule without an outer doubling "
                          "step; the build with one (FASTCD_CC_DOUBLING=1) is not "
                          "counted"),
                "A_convention": ("A follows docs/mathematics.md, in which operations "
                                 "on known zeros are free"),
                "A_executed_convention": ("the additions that the source executes, "
                                          "including those that start a chain from "
                                          "zero; this is not a count of machine "
                                          "instructions"),
                "small_dimension_note": ("the generated schedule has M = 2, A = 1, "
                                         "and E = 1 at dimension 1, and E = 3 at "
                                         "dimension 2")}
    if args.output:
        args.output.write_text(json.dumps(document, indent=2) + "\n")
    print(json.dumps(document, indent=2))


if __name__ == "__main__":
    main()
