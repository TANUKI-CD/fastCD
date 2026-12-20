The table gives the time of the quasilinear product in two builds that differ
only in the order of its long sums: the baseline adds them in sequence, and the
measured build adds them by balanced accumulation. Both builds are without the
SIMD kernels of multiplication, so that the order of the sums is the only
difference between their quasilinear products.

The times are medians over 12 paired blocks on logical CPU 2, in ns per product,
where a block times the same operands with both builds. "Balanced / sequential"
is the median of the ratios within each block, with a paired bootstrap 95%
interval, so a value above 1 is the cost of balanced accumulation. The two
builds contain the same direct multiplication, and "direct control" is the same
ratio for the direct product, which shows the noise between the builds. "Direct
/ balanced" compares direct multiplication with the quasilinear product of the
measured build, and a value above 1 means that the quasilinear product was the
faster.

| Coefficients | Mode | N | Sequential, ns | Balanced, ns | Balanced / sequential | Direct, ns | Direct / balanced | Direct control |
|:---|:---|---:|---:|---:|:---|---:|---:|---:|
| real | single | 16 | 116.1 | 112.1 | 0.969 [0.952, 1.022] | 84.9 | 0.758 | 0.952 |
| real | batch | 16 | 92.32 | 86.57 | 0.935 [0.908, 0.961] | 57.5 | 0.661 | 1.001 |
| real | single | 64 | 678.3 | 729.1 | 1.075 [1.058, 1.104] | 1202 | 1.640 | 1.012 |
| real | batch | 64 | 631.3 | 712.8 | 1.157 [1.094, 1.196] | 1102 | 1.541 | 0.988 |
| real | single | 256 | 3384 | 3670 | 1.103 [1.056, 1.147] | 1.726e+04 | 4.634 | 0.953 |
| real | batch | 256 | 3354 | 3646 | 1.080 [1.040, 1.147] | 1.726e+04 | 4.701 | 0.976 |
| real | single | 1024 | 1.777e+04 | 1.99e+04 | 1.117 [1.071, 1.174] | 2.783e+05 | 14.193 | 0.941 |
| real | batch | 1024 | 1.778e+04 | 1.914e+04 | 1.085 [1.042, 1.102] | 2.77e+05 | 14.353 | 0.948 |
| complex | single | 16 | 305.4 | 321.2 | 1.049 [1.029, 1.067] | 527.5 | 1.651 | 1.048 |
| complex | batch | 16 | 268.3 | 289.7 | 1.077 [1.064, 1.095] | 510.7 | 1.773 | 1.063 |
| complex | single | 64 | 1603 | 1687 | 1.072 [1.041, 1.092] | 8459 | 5.002 | 1.060 |
| complex | batch | 64 | 1540 | 1648 | 1.061 [1.048, 1.101] | 8316 | 5.025 | 1.058 |
| complex | single | 256 | 8112 | 8884 | 1.112 [1.089, 1.138] | 1.354e+05 | 15.258 | 1.082 |
| complex | batch | 256 | 7837 | 8887 | 1.121 [1.087, 1.153] | 1.352e+05 | 15.220 | 1.071 |
