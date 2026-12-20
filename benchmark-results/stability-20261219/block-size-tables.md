Balanced accumulation adds the terms of a long sum in sequence in blocks and
combines the block totals pairwise, and the library uses blocks of 8 terms. The
table gives the time of the quasilinear product of the measured commit built
with blocks of 4, 8, and 16 terms, all without the SIMD kernels of
multiplication, which exist only for blocks of 8.

The times are medians over 4 paired blocks on logical CPU 2, in ns per product,
where a paired block times the same operands with every build. Each ratio
divides the time of a block size by the time of blocks of 8 within each paired
block and gives the median with a paired bootstrap 95% interval, so a value
above 1 means that blocks of 8 were the faster.

| Coefficients | Mode | N | Blocks of 4, ns | Blocks of 8, ns | Blocks of 16, ns | 4 / 8 | 16 / 8 |
|:---|:---|---:|---:|---:|---:|:---|:---|
| real | batch | 64 | 736.4 | 681.7 | 664.1 | 1.086 [1.061, 1.101] | 0.979 [0.950, 1.021] |
| real | single | 64 | 784.5 | 697 | 670.2 | 1.107 [1.033, 1.207] | 0.971 [0.945, 1.020] |
| real | batch | 256 | 3933 | 3726 | 3564 | 1.053 [1.042, 1.059] | 0.967 [0.937, 0.991] |
| real | single | 256 | 3882 | 3848 | 3579 | 1.027 [0.967, 1.089] | 0.946 [0.888, 1.016] |
| real | batch | 1024 | 2.275e+04 | 1.972e+04 | 1.9e+04 | 1.108 [1.051, 1.287] | 0.966 [0.953, 1.511] |
| real | single | 1024 | 2.173e+04 | 1.915e+04 | 1.919e+04 | 1.082 [1.057, 1.209] | 0.996 [0.984, 1.019] |
| complex | batch | 64 | 1721 | 1631 | 1717 | 1.062 [1.013, 1.093] | 1.068 [0.948, 1.123] |
| complex | single | 64 | 1772 | 1674 | 1734 | 1.062 [1.043, 1.068] | 1.036 [0.972, 1.135] |
| complex | batch | 256 | 9144 | 8677 | 8565 | 1.054 [1.006, 1.135] | 1.013 [0.932, 1.029] |
| complex | single | 256 | 9214 | 8588 | 8704 | 1.073 [1.013, 1.128] | 1.029 [0.948, 1.036] |
