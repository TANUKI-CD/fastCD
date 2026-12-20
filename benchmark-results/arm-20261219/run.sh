#!/bin/bash
# Official ARM campaign: the SIMD protocol with its tests and accuracy run, the real
# protocol, the real protocol of the previous release, and the comparison with Kyosu
# and hypercomplex, one after another
cd /root/campaign
PY=/root/campaign/venv/bin/python
export PATH=/root/campaign/venv/bin:$PATH
step() { local name=$1; shift; date -Is > logs/$name.start; "$@" > logs/$name.log 2>&1; echo $? > logs/$name.exit; date -Is > logs/$name.end; }
step simd src/benchmarks/run_simd.sh --label arm-gcc --python $PY --accuracy pilot
step real src/benchmarks/run_dedicated.sh --label arm-gcc
step simd-clang src/benchmarks/run_simd.sh --label arm-clang --cc clang --python $PY --accuracy none
step real-old src-old/benchmarks/run_dedicated.sh --label arm-v1.5.1 --cpu 5
mkdir -p src/benchmark-results/compare-arm
step compare $PY src/benchmarks/compare.py --kyosu deps/kyosu/include --eve deps/eve/include --library b-compare/libfastcd.a --build-dir compare-build --output src/benchmark-results/compare-arm/compare.json --kyosu-max 1024 --hypercomplex-max 1024 --compile-memory-gb 75
date -Is > logs/campaign.done
