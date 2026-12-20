The table gives the time of a Cariow-Cariowa product in the builds of the
baseline and the measured commit. The measured commit combines the block totals
of the long correction sums of this algorithm by balanced accumulation, which
the baseline does not. Both builds are without the SIMD kernels of
multiplication, so that this is the only difference between their Cariow-Cariowa
products.

The times are medians over 12 paired blocks on logical CPU 2, in ns per product,
where a block times the same operands with both builds. "Measured / baseline" is
the median of the ratios within each block, with a paired bootstrap 95%
interval, so a value above 1 means that the measured build was the slower. The
two builds contain the same direct multiplication, and "direct control" is the
same ratio for the direct product, which shows the noise between the builds.

| Mode | N | Baseline, ns | Measured, ns | Measured / baseline | Direct control |
|:---|---:|---:|---:|:---|---:|
| single | 16 | 112.06 | 118.12 | 1.043 [1.026, 1.070] | 0.950 |
| batch | 16 | 96.723 | 95.903 | 0.985 [0.953, 1.000] | 0.990 |
| single | 64 | 1984.2 | 1947.5 | 0.991 [0.966, 1.033] | 1.017 |
| batch | 64 | 1915.3 | 1943.8 | 0.993 [0.974, 1.050] | 1.020 |
| single | 128 | 8073.2 | 8018.7 | 0.990 [0.951, 1.058] | 1.002 |
| batch | 128 | 7953.1 | 8094.5 | 0.987 [0.938, 1.037] | 0.938 |
| single | 256 | 28410 | 28887 | 1.043 [0.974, 1.077] | 0.963 |
| batch | 256 | 28713 | 28574 | 1.004 [0.962, 1.057] | 0.957 |
| single | 512 | 1.0506e+05 | 1.114e+05 | 1.040 [1.019, 1.088] | 0.953 |
| batch | 512 | 1.0744e+05 | 1.1426e+05 | 1.075 [1.006, 1.134] | 0.951 |
| single | 1024 | 4.1256e+05 | 4.3289e+05 | 1.067 [1.030, 1.108] | 0.946 |
| batch | 1024 | 4.0725e+05 | 4.2508e+05 | 1.025 [0.983, 1.070] | 0.948 |
