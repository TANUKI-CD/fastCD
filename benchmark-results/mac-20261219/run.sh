#!/bin/bash
# Official Mac campaign: the SIMD protocol with its tests and accuracy run, the real
# protocol, the real protocol of the previous release, and the comparison with Kyosu
# and hypercomplex, one after another
cd $HOME/campaign2
PY=$HOME/campaign2/venv/bin/python
export PATH=$HOME/campaign2/venv/bin:$PATH
step() { local name=$1; shift; date +%Y-%m-%dT%H:%M:%S%z > logs/$name.start; "$@" > logs/$name.log 2>&1; echo $? > logs/$name.exit; date +%Y-%m-%dT%H:%M:%S%z > logs/$name.end; }
step simd src/benchmarks/run_simd.sh --label mac --python $PY --accuracy pilot
step real src/benchmarks/run_dedicated.sh --label mac
step real-old src-old/benchmarks/run_dedicated.sh --label mac-v1.5.1
mkdir -p compare-results
step compare $PY src/benchmarks/compare.py --kyosu deps/kyosu/include --eve deps/eve/include --library b-compare/libfastcd.a --build-dir compare-build --output compare-results/compare.json --kyosu-max 256 --wide-max 128 --hypercomplex-max 256 --compile-timeout 1500
date > logs/campaign.done
