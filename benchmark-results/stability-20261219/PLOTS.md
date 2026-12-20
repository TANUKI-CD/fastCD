# Charts of accuracy and speed

The six charts show the relative error and the speed of fastCD's multiplication
algorithms at each dimension, for the measured build of the study: the
quasilinear, direct, and Cariow-Cariowa algorithms over real coefficients, and
the quasilinear and direct algorithms over complex coefficients.

| Chart | Files |
|:---|:---|
| Relative error, real coefficients | [PNG](relative-error-real.png), [SVG](relative-error-real.svg), [PDF](relative-error-real.pdf) |
| Speed of single products, real coefficients | [PNG](speed-real-single.png), [SVG](speed-real-single.svg), [PDF](speed-real-single.pdf) |
| Speed of batched products, real coefficients | [PNG](speed-real-batch.png), [SVG](speed-real-batch.svg), [PDF](speed-real-batch.pdf) |
| Relative error, complex coefficients | [PNG](relative-error-complex.png), [SVG](relative-error-complex.svg), [PDF](relative-error-complex.pdf) |
| Speed of single products, complex coefficients | [PNG](speed-complex-single.png), [SVG](speed-complex-single.svg), [PDF](speed-complex-single.pdf) |
| Speed of batched products, complex coefficients | [PNG](speed-complex-batch.png), [SVG](speed-complex-batch.svg), [PDF](speed-complex-batch.pdf) |

## Accuracy charts

A point is the median relative error `E_rel`, which docs/stability.md defines,
of one algorithm over the Gaussian and uniform cases of the study at one
dimension, with complex errors measured in the Euclidean norm of the
coefficients. A case whose exact product is zero has no relative error and is
left out, while a case whose computed product is exact counts with an error of
zero. `plot-data.json` lists the cases and the count behind every point.

## Speed charts

A point is the median speed of one algorithm at one dimension, in products per
second, over 12 blocks timed on logical CPU 2 with the benchmark runners of the
measured build. Every block times each algorithm on the same 32 stored operand
pairs for at least 20 ms, and the runners check every product that they time.
Over real coefficients the order of the algorithms changes from block to block.
Over complex coefficients one runner process per block times single and batched
products of both algorithms in rotating order, and the value of a block is the
median of its four timings. `plot-data.json` and `plot-data.csv` give a
bootstrap 95% interval for every point.

## Axes

The dimension `N` is on a logarithmic axis of base two. The vertical axis is
logarithmic where every plotted median is positive and linear otherwise. A
median says nothing about the largest error at a dimension, for which the
accuracy tables give the 99th percentile and the maximum.

## Drawing the charts again

On the machine that ran the study, from the repository root:

```sh
python3 /hdd/math/fastCD/build/campaign-8a80c74/stability-work/measured-source/benchmarks/stability_plots.py --accuracy /hdd/math/fastCD/benchmark-results/stability-20261219/raw/accuracy.json --build-dir /hdd/math/fastCD/build/campaign-8a80c74/stability-work/builds/balanced-simd --output /hdd/math/fastCD/benchmark-results/stability-20261219 --raw /hdd/math/fastCD/benchmark-results/stability-20261219/raw --source /hdd/math/fastCD/build/campaign-8a80c74/stability-work/measured-source --measure --real-algorithms quasilinear direct cariow_cariowa --blocks 12 --minimum-ms 20 --trials 32 --real-max 1024 --complex-max 512 --cpu 2
```

Without `--measure`, the same command draws the charts from the recorded timings
instead of timing the products again.
