/*
 * Quasilinear products of elements with complex coefficients on the kernels
 * of quasilinear_simd.h. It is included by simd_impl.h after that file.
 *
 * As complex.c explains, identifying iota with the complex unit makes the
 * kernel C_k compute X cross Y for the imaginary parts of two complex
 * elements, from the planes of the real and imaginary parts of their
 * coefficients, so a product is one call of the kernel at the full dimension
 * followed by the terms that complete
 * xy = (alpha beta - <X, Y>) + alpha Y + beta X + X cross Y. The two entry
 * points make that call in the two ways of quasilinear_simd.h, and both
 * complete the product with the operations of product() in complex.c, in the
 * same order, so the result is that of the scalar code.
 */

/* ---------- Single products ---------- */

/*
 * The workspace holds the four planes of the operands and the two of
 * X cross Y, N doubles each, and then the scratch of the kernel. Once the
 * kernel returns, its scratch holds the terms x_i y_i of the pairing <X, Y>,
 * as a plane of real parts and one of imaginary parts, which are summed
 * separately as dot_blocks does. Each loop takes FASTCD_SIMD_LANES
 * coefficients at a time and so also computes coordinate 0, which is
 * replaced by the scalar part at the end.
 */
// Multiply two complex elements of dimension 16 or more
static void c128_simd_mul(double* restrict out, const double* x,
        const double* y, size_t dimension, double* restrict workspace) {
    double* x_real = simd_align(workspace);
    double* x_imag = x_real + dimension;
    double* y_real = x_imag + dimension;
    double* y_imag = y_real + dimension;
    double* cross_real = y_imag + dimension;
    double* cross_imag = cross_real + dimension;
    double* scratch = cross_imag + dimension;
    double* pairing_real = scratch;
    double* pairing_imag = pairing_real + dimension;
    double* totals = pairing_imag + dimension;
    FastCDVec alpha_real = simd_broadcast(x[0]);
    FastCDVec alpha_imag = simd_broadcast(x[1]);
    FastCDVec beta_real = simd_broadcast(y[0]);
    FastCDVec beta_imag = simd_broadcast(y[1]);
    double scalar_real;
    double scalar_imag;

    // Split the interleaved coefficients into planes
    for (size_t i = 0; i < dimension; i += FASTCD_SIMD_LANES) {
        FastCDVec a = simd_load(x + 2 * i);
        FastCDVec b = simd_load(x + 2 * i + FASTCD_SIMD_LANES);

        simd_store(x_real + i, simd_even_runs(a, b, 1));
        simd_store(x_imag + i, simd_odd_runs(a, b, 1));
        a = simd_load(y + 2 * i);
        b = simd_load(y + 2 * i + FASTCD_SIMD_LANES);
        simd_store(y_real + i, simd_even_runs(a, b, 1));
        simd_store(y_imag + i, simd_odd_runs(a, b, 1));
    }
    ql_simd_planes(cross_real, cross_imag, x_real, x_imag, y_real, y_imag,
            dimension, scratch, 1);
    for (size_t i = 0; i < dimension; i += FASTCD_SIMD_LANES) {
        FastCDVec xr = simd_load(x_real + i), xi = simd_load(x_imag + i);
        FastCDVec yr = simd_load(y_real + i), yi = simd_load(y_imag + i);
        // alpha y_i and beta x_i
        FastCDVec first_real = alpha_real * yr - alpha_imag * yi;
        FastCDVec first_imag = alpha_real * yi + alpha_imag * yr;
        FastCDVec second_real = beta_real * xr - beta_imag * xi;
        FastCDVec second_imag = beta_real * xi + beta_imag * xr;
        FastCDVec result_real = simd_load(cross_real + i)
            + (first_real + second_real);
        FastCDVec result_imag = simd_load(cross_imag + i)
            + (first_imag + second_imag);

        // The term x_i y_i of the pairing
        simd_store(pairing_real + i, xr * yr - xi * yi);
        simd_store(pairing_imag + i, xr * yi + xi * yr);
        simd_store(out + 2 * i,
                simd_interleave_low(result_real, result_imag, 1));
        simd_store(out + 2 * i + FASTCD_SIMD_LANES,
                simd_interleave_high(result_real, result_imag, 1));
    }
    // alpha beta - <X, Y>
    scalar_real = x[0] * y[0] - x[1] * y[1];
    scalar_imag = x[0] * y[1] + x[1] * y[0];
    out[0] = scalar_real - ql_simd_sum(pairing_real + 1, dimension - 1, totals);
    out[1] = scalar_imag - ql_simd_sum(pairing_imag + 1, dimension - 1, totals);
}

/* ---------- Batches: one product in each lane ---------- */

/* On entry v[l] holds FASTCD_SIMD_LANES / 2 adjacent coefficients of element
 * l, and the transposed vectors are the real and imaginary parts of those
 * coordinates in turn, with one element in each lane. */
// Pack coordinates of FASTCD_SIMD_LANES complex elements into the adjacent layout
FASTCD_SIMD_INLINE void c128_simd_pack(FastCDVec* restrict operands,
        const double* elements, size_t stride, size_t dimension) {
    for (size_t j = 0; j < dimension; j += FASTCD_SIMD_LANES / 2) {
        FastCDVec v[FASTCD_SIMD_LANES];

        for (size_t l = 0; l < FASTCD_SIMD_LANES; l++) {
            v[l] = simd_load(elements + 2 * (l * stride + j));
        }
        simd_transpose(v);
        for (size_t c = 0; c < FASTCD_SIMD_LANES / 2; c++) {
            operands[4 * (j + c)] = v[2 * c];
            operands[4 * (j + c) + 1] = v[2 * c + 1];
        }
    }
}

/*
 * The workspace holds the operands in the adjacent layout, 4N vectors, then
 * the result, 2N vectors, and the scratch of the kernel, 4N vectors. The
 * coefficients of an element are already adjacent pairs of doubles, so
 * transposing FASTCD_SIMD_LANES elements gives the real and imaginary
 * vectors of a coordinate next to each other, as the layout wants them. The
 * pass after the kernel adds alpha Y + beta X and the terms of the pairing
 * <X, Y>, the latter in blocks of eight whose totals take the scratch of the
 * kernel.
 */
// Evaluate a strided batch of complex quasilinear products, one per lane
static void c128_simd_batch(double* restrict out, size_t out_stride,
        const double* x, size_t x_stride, const double* y, size_t y_stride,
        size_t count, size_t dimension, double* restrict workspace) {
    FastCDVec* operands = (FastCDVec*)(void*)simd_align(workspace);
    FastCDVec* product = operands + 4 * dimension;
    FastCDVec* scratch = product + 2 * dimension;

    for (size_t i = 0; i < count; i += FASTCD_SIMD_LANES) {
        FastCDVec alpha_real, alpha_imag, beta_real, beta_imag;

        c128_simd_pack(operands, x + 2 * i * x_stride, x_stride, dimension);
        c128_simd_pack(operands + 2, y + 2 * i * y_stride, y_stride, dimension);
        ql_simd_kernel(product, operands, dimension, scratch);
        alpha_real = operands[0];
        alpha_imag = operands[1];
        beta_real = operands[2];
        beta_imag = operands[3];
        for (size_t base = 1; base < dimension; base += 8) {
            size_t stop = base + 8 < dimension ? base + 8 : dimension;
            FastCDVec real_sum = simd_broadcast(0.0);
            FastCDVec imag_sum = simd_broadcast(0.0);

            for (size_t j = base; j < stop; j++) {
                FastCDVec xr = operands[4 * j], xi = operands[4 * j + 1];
                FastCDVec yr = operands[4 * j + 2], yi = operands[4 * j + 3];
                // alpha y_j and beta x_j
                FastCDVec first_real = alpha_real * yr - alpha_imag * yi;
                FastCDVec first_imag = alpha_real * yi + alpha_imag * yr;
                FastCDVec second_real = beta_real * xr - beta_imag * xi;
                FastCDVec second_imag = beta_real * xi + beta_imag * xr;
                // The term x_j y_j of the pairing
                FastCDVec term_real = xr * yr - xi * yi;
                FastCDVec term_imag = xr * yi + xi * yr;

                if (j == base) {
                    real_sum = term_real;
                    imag_sum = term_imag;
                } else {
                    real_sum = real_sum + term_real;
                    imag_sum = imag_sum + term_imag;
                }
                product[2 * j] = product[2 * j] + (first_real + second_real);
                product[2 * j + 1] = product[2 * j + 1]
                    + (first_imag + second_imag);
            }
            scratch[base / 8 * 2] = real_sum;
            scratch[base / 8 * 2 + 1] = imag_sum;
        }
        ql_simd_reduce(scratch, dimension / 8, 2);
        // alpha beta - <X, Y>
        product[0] = (alpha_real * beta_real - alpha_imag * beta_imag)
            - scratch[0];
        product[1] = (alpha_real * beta_imag + alpha_imag * beta_real)
            - scratch[1];
        // Transpose each pair of result vectors back into the elements
        for (size_t j = 0; j < dimension; j += FASTCD_SIMD_LANES / 2) {
            FastCDVec v[FASTCD_SIMD_LANES];

            for (size_t c = 0; c < FASTCD_SIMD_LANES / 2; c++) {
                v[2 * c] = product[2 * (j + c)];
                v[2 * c + 1] = product[2 * (j + c) + 1];
            }
            simd_transpose(v);
            for (size_t l = 0; l < FASTCD_SIMD_LANES; l++) {
                simd_store(out + 2 * ((i + l) * out_stride + j), v[l]);
            }
        }
    }
}
