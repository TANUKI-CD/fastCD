/*
 * The quasilinear recursion of quasilinear_impl.h on the lane types: single
 * products and batches of real elements, and the kernel C_k, which
 * complex_simd.h also uses. It is included by simd_impl.h after the lane
 * types and the generated leaves, and uses the notation of
 * docs/mathematics.md.
 *
 * The lanes are filled in two ways. A batch puts one product in each lane,
 * so the whole recursion of a product runs in one lane. A single product
 * starts with one call of the kernel, but the two recursive calls of a call,
 * for Z_+ and Z_-, are independent, so each level below the top runs twice
 * as many calls side by side as the level above, until the calls fill the
 * FASTCD_SIMD_LANES lanes or reach the octonion leaf. Either way each lane
 * performs the operations of the scalar recursion in its order, and each
 * balanced sum receives its terms in the same order, so the result is that
 * of the scalar code.
 *
 * A call that fills the lanes and is above the octonion leaf runs on the
 * adjacent layout, and so do the calls below it. In this layout coordinate j
 * of the operands of a call is four consecutive vectors, the real and
 * imaginary parts of coordinate j of x and then of y, and coordinate j of
 * the result is two, its real and imaginary parts. The operands of a call
 * are then one array, where quasilinear_impl.h has four planes.
 */

/* ---------- The kernel on the adjacent layout ---------- */

// Compute the kernel C_3 on the adjacent layout, out of line
static FASTCD_NOINLINE void ql_simd_leaf(FastCDVec* restrict out,
        const FastCDVec* operands) {
    FASTCD_VEC(ql_adjacent_cross_8)(out, operands);
}

/* Column c of sums holds the block totals of one sum in order, total b at
 * sums[b * columns + c]. When the number of blocks is a power of two,
 * adding consecutive totals in pairs, level by level, performs the
 * additions of balanced_sum.h in its order. */
// Reduce each column of block totals to one total, left in sums[0..columns)
FASTCD_SIMD_INLINE void ql_simd_reduce(FastCDVec* restrict sums, size_t blocks,
        size_t columns) {
    for (; blocks > 1; blocks >>= 1) {
        for (size_t b = 0; b < blocks >> 1; b++) {
            for (size_t c = 0; c < columns; c++) {
                sums[b * columns + c] = sums[2 * b * columns + c]
                    + sums[(2 * b + 1) * columns + c];
            }
        }
    }
}

/*
 * The first pass over the operands of a call of dimension 2 * half. It
 * writes the operands u + iota s and v + iota t of Z_+ to plus and, when
 * both is set, those of Z_- at plus + 4 * half. It also adds the terms of
 * lambda from Delta, Omega, and W in blocks of eight, with three vectors of
 * sums for the totals of each block, and leaves the real and imaginary
 * parts of lambda in lambda[0] and lambda[1].
 */
// Form the operands of the recursive calls and sum the terms of lambda
FASTCD_SIMD_INLINE void ql_simd_split(FastCDVec* restrict lambda,
        const FastCDVec* operands, size_t half, FastCDVec* restrict sums,
        FastCDVec* restrict plus, int both) {
    for (size_t base = 1; base < half; base += 8) {
        size_t stop = base + 8 < half ? base + 8 : half;
        FastCDVec p_sum = simd_broadcast(0.0);
        FastCDVec q_sum = simd_broadcast(0.0);
        FastCDVec w_sum = simd_broadcast(0.0);

        for (size_t i = base; i < stop; i++) {
            const FastCDVec* low = operands + 4 * i;
            const FastCDVec* high = low + 4 * half;
            FastCDVec u_real = low[0], u_imag = low[1];
            FastCDVec v_real = low[2], v_imag = low[3];
            FastCDVec s_real = high[0], s_imag = high[1];
            FastCDVec t_real = high[2], t_imag = high[3];
            FastCDVec u_sum = u_real + u_imag, v_sum = v_real + v_imag;
            FastCDVec s_sum = s_real + s_imag, t_sum = t_real + t_imag;
            // The terms of lambda from Delta, Omega, and W at coordinate i
            FastCDVec p = s_real * v_real - t_real * u_real;
            FastCDVec q = s_imag * v_imag - t_imag * u_imag;
            FastCDVec w = s_sum * v_sum - t_sum * u_sum;
            FastCDVec* child = plus + 4 * i;

            if (i == base) {
                p_sum = p;
                q_sum = q;
                w_sum = w;
            } else {
                p_sum = p_sum + p;
                q_sum = q_sum + q;
                w_sum = w_sum + w;
            }
            // u + iota s and v + iota t
            child[0] = u_real - s_imag;
            child[1] = u_imag + s_real;
            child[2] = v_real - t_imag;
            child[3] = v_imag + t_real;
            if (both) {
                // u - iota s and v - iota t
                child[4 * half] = u_real + s_imag;
                child[4 * half + 1] = u_imag - s_real;
                child[4 * half + 2] = v_real + t_imag;
                child[4 * half + 3] = v_imag - t_real;
            }
        }
        sums[base / 8 * 3] = p_sum;
        sums[base / 8 * 3 + 1] = q_sum;
        sums[base / 8 * 3 + 2] = w_sum;
    }
    ql_simd_reduce(sums, half / 8, 3);
    lambda[0] = sums[0] - sums[1];
    lambda[1] = (sums[2] - sums[0]) - sums[1];
}

// Form the operands u - iota s and v - iota t of Z_-
FASTCD_SIMD_INLINE void ql_simd_minus(FastCDVec* restrict minus,
        const FastCDVec* operands, size_t half) {
    for (size_t i = 1; i < half; i++) {
        const FastCDVec* low = operands + 4 * i;
        const FastCDVec* high = low + 4 * half;
        FastCDVec* child = minus + 4 * i;

        child[0] = low[0] + high[1];
        child[1] = low[1] - high[0];
        child[2] = low[2] + high[3];
        child[3] = low[3] - high[2];
    }
}

/* On entry out holds Z_+ in its lower half and Z_- in its upper half, and
 * on return it holds F and G. Coordinate 0 of F is that of Z_+, which is
 * zero. */
// Assemble the halves (F, G) of C_k(X, Y) from Z_+, Z_-, and lambda
FASTCD_SIMD_INLINE void ql_simd_assemble(FastCDVec* restrict out,
        const FastCDVec* operands, size_t half, const FastCDVec* lambda) {
    const FastCDVec* scalar = operands + 4 * half;
    FastCDVec gamma_real = scalar[0], gamma_imag = scalar[1];
    FastCDVec delta_real = scalar[2], delta_imag = scalar[3];
    FastCDVec gamma_sum = gamma_real + gamma_imag;
    FastCDVec delta_sum = delta_real + delta_imag;

    for (size_t i = 1; i < half; i++) {
        const FastCDVec* low = operands + 4 * i;
        const FastCDVec* high = low + 4 * half;
        FastCDVec* first = out + 2 * i;
        FastCDVec* second = first + 2 * half;
        FastCDVec plus_real = first[0], plus_imag = first[1];
        FastCDVec minus_real = second[0], minus_imag = second[1];
        // The first and last outputs of Delta, Omega, and W at coordinate i
        FastCDVec p_first = gamma_real * high[2] - delta_real * high[0];
        FastCDVec q_first = gamma_imag * high[3] - delta_imag * high[1];
        FastCDVec w_first = gamma_sum * (high[2] + high[3])
            - delta_sum * (high[0] + high[1]);
        FastCDVec p_second = delta_real * low[0] - gamma_real * low[2];
        FastCDVec q_second = delta_imag * low[1] - gamma_imag * low[3];
        FastCDVec w_second = delta_sum * (low[0] + low[1])
            - gamma_sum * (low[2] + low[3]);

        first[0] = (plus_real + minus_real) * 0.5 + (p_first - q_first);
        first[1] = (plus_imag + minus_imag) * 0.5
            + ((w_first - p_first) - q_first);
        // G adds iota (Z_+ - Z_-) / 2, and iota (a + iota b) = -b + iota a
        second[0] = (p_second - q_second) - (plus_imag - minus_imag) * 0.5;
        second[1] = ((w_second - p_second) - q_second)
            + (plus_real - minus_real) * 0.5;
    }
    out[2 * half] = lambda[0];
    out[2 * half + 1] = lambda[1];
}

static void ql_simd_kernel(FastCDVec* restrict out, const FastCDVec* operands,
        size_t dimension, FastCDVec* restrict scratch);

/*
 * One call of the kernel above the leaf. scratch holds the operands of one
 * recursive call, 2 * dimension vectors, and then the scratch of the
 * recursive calls, which run one after the other and share both. At
 * dimension 16, where the recursive calls are leaves and need no scratch,
 * the first pass forms the operands of both, in 4 * dimension vectors. The
 * first pass keeps its block totals in out, before any call writes to it.
 */
// Compute one call of the kernel on the adjacent layout
FASTCD_SIMD_INLINE void ql_simd_node(FastCDVec* restrict out,
        const FastCDVec* operands, size_t dimension, FastCDVec* restrict scratch) {
    size_t half = dimension >> 1;
    int leaves = half == 8;
    FastCDVec* minus = leaves ? scratch + 4 * half : scratch;
    FastCDVec* child_scratch = scratch + 4 * half;
    FastCDVec lambda[2];

    ql_simd_split(lambda, operands, half, out, scratch, leaves);
    // Z_+, in the lower half of out
    if (leaves) ql_simd_leaf(out, scratch);
    else ql_simd_kernel(out, scratch, half, child_scratch);
    if (!leaves) ql_simd_minus(scratch, operands, half);
    // Z_-, in the upper half of out
    if (leaves) ql_simd_leaf(out + 2 * half, minus);
    else ql_simd_kernel(out + 2 * half, minus, half, child_scratch);
    ql_simd_assemble(out, operands, half, lambda);
}

/* The copies of ql_simd_node at fixed dimensions give the compiler constant
 * loop bounds in the smallest calls, which are the most numerous. */
// Compute the kernel C_k of dimension 16 or more on the adjacent layout
static FASTCD_NOINLINE void ql_simd_kernel(FastCDVec* restrict out,
        const FastCDVec* operands, size_t dimension, FastCDVec* restrict scratch) {
    if (dimension == 16) {
        ql_simd_node(out, operands, 16, scratch);
#if FASTCD_SIMD_LANES == 4
    } else if (dimension == 32) {
        ql_simd_node(out, operands, 32, scratch);
#endif
    } else {
        ql_simd_node(out, operands, dimension, scratch);
    }
}

/* ---------- Batches: one product in each lane ---------- */

/*
 * The one-call root and the reconstruction of FASTCD_SIMD_LANES products,
 * one in each lane. With half = N / 2, coordinate j of operands holds x_j,
 * x_(half + j), y_j, and y_(half + j), which for j > 0 are the real and
 * imaginary parts of coordinate j of u + iota s and of v + iota t, so the
 * kernel reads its operands in place. Coordinate 0 holds alpha, gamma,
 * beta, and delta, which the kernel ignores. On return coordinate j of out
 * holds coordinates j and half + j of the product.
 *
 * After the kernel, one pass completes F and G, adds alpha Y + beta X, and
 * adds the terms of lambda and of the pairing <X, Y> in blocks of eight. The
 * scalar code adds the terms x_i y_i of the pairing, i = 1 to N - 1, in the
 * blocks i = 1 to 8, 9 to 16, and so on. The pass therefore forms the totals
 * of the blocks with i <= half in one column and of those with i > half in
 * another, with gamma delta, the term at i = half, as the eighth term of the
 * last block of the first column. Each column has half / 8 blocks, a power
 * of two, so each column total is the balanced sum of its half of the terms,
 * and adding the two performs the last addition of the balanced sum of the
 * scalar code.
 */
// Multiply FASTCD_SIMD_LANES pairs of elements held in the adjacent layout
static void ql_simd_root(FastCDVec* restrict out, const FastCDVec* operands,
        size_t half, FastCDVec* restrict scratch) {
    FastCDVec alpha = operands[0], gamma = operands[1];
    FastCDVec beta = operands[2], delta = operands[3];

    ql_simd_kernel(out, operands, half, scratch);
    for (size_t base = 1; base < half; base += 8) {
        size_t stop = base + 8 < half ? base + 8 : half;
        FastCDVec low_sum = simd_broadcast(0.0);
        FastCDVec high_sum = simd_broadcast(0.0);
        FastCDVec lambda_sum = simd_broadcast(0.0);

        for (size_t i = base; i < stop; i++) {
            FastCDVec u = operands[4 * i], s = operands[4 * i + 1];
            FastCDVec v = operands[4 * i + 2], t = operands[4 * i + 3];
            FastCDVec pair = s * v - t * u;
            FastCDVec first = (out[2 * i] + gamma * t) - delta * s;
            FastCDVec second = (delta * u - gamma * v) - out[2 * i + 1];

            if (i == base) {
                low_sum = u * v;
                high_sum = s * t;
                lambda_sum = pair;
            } else {
                low_sum = low_sum + u * v;
                high_sum = high_sum + s * t;
                lambda_sum = lambda_sum + pair;
            }
            out[2 * i] = first + (alpha * v + beta * u);
            out[2 * i + 1] = second + (alpha * t + beta * s);
        }
        if (stop == half) low_sum = low_sum + gamma * delta;
        scratch[base / 8 * 3] = low_sum;
        scratch[base / 8 * 3 + 1] = high_sum;
        scratch[base / 8 * 3 + 2] = lambda_sum;
    }
    ql_simd_reduce(scratch, half / 8, 3);
    out[0] = alpha * beta - (scratch[0] + scratch[1]);
    out[1] = scratch[2] + (alpha * delta + beta * gamma);
}

// Batches of products of dimension 2 through 16 with the generated leaves
FASTCD_SIMD_LEAF_BATCH(ql_simd_batch_2, 2, ql_mul_2)
FASTCD_SIMD_LEAF_BATCH(ql_simd_batch_4, 4, ql_mul_4)
FASTCD_SIMD_LEAF_BATCH(ql_simd_batch_8, 8, ql_mul_8)
FASTCD_SIMD_LEAF_BATCH(ql_simd_batch_16, 16, ql_mul_16)

/*
 * From dimension 32 the workspace holds the operands in the adjacent layout,
 * 2N vectors, then the result, N vectors, and the scratch of the kernel, 2N
 * vectors. The operands are packed eight coordinates at a time, a multiple
 * of every lane count, from the lower and upper halves of x and of y in
 * turn, so that each pass of the loop fills 32 consecutive vectors.
 */
// Evaluate a strided batch of quasilinear products, one product per lane
static void ql_simd_batch(double* restrict out, size_t out_stride,
        const double* x, size_t x_stride, const double* y, size_t y_stride,
        size_t count, size_t dimension, double* restrict workspace) {
    size_t half = dimension >> 1;
    FastCDVec* operands;
    FastCDVec* product;
    FastCDVec* scratch;

    // The batches through dimension 16 are given no workspace
    switch (dimension) {
        case 2:
            ql_simd_batch_2(out, out_stride, x, x_stride, y, y_stride, count);
            return;
        case 4:
            ql_simd_batch_4(out, out_stride, x, x_stride, y, y_stride, count);
            return;
        case 8:
            ql_simd_batch_8(out, out_stride, x, x_stride, y, y_stride, count);
            return;
        case 16:
            ql_simd_batch_16(out, out_stride, x, x_stride, y, y_stride, count);
            return;
        default:
            break;
    }
    operands = (FastCDVec*)(void*)simd_align(workspace);
    product = operands + 4 * half;
    scratch = product + 2 * half;
    for (size_t i = 0; i < count; i += FASTCD_SIMD_LANES) {
        const double* x_low = x + i * x_stride;
        const double* y_low = y + i * y_stride;
        double* out_low = out + i * out_stride;

        for (size_t first = 0; first < half; first += 8) {
            FastCDVec* group = operands + 4 * first;

            simd_pack(group, 4, x_low + first, x_stride, 8);
            simd_pack(group + 1, 4, x_low + half + first, x_stride, 8);
            simd_pack(group + 2, 4, y_low + first, y_stride, 8);
            simd_pack(group + 3, 4, y_low + half + first, y_stride, 8);
        }
        ql_simd_root(product, operands, half, scratch);
        simd_unpack(out_low, out_stride, product, 2, half);
        simd_unpack(out_low + half, out_stride, product + 1, 2, half);
    }
}

/* ---------- Single products: recursive calls in the lanes ---------- */

/*
 * In the levels of a single product that double the lanes, a plane holds
 * lanes doubles per coordinate, one for each call that runs side by side:
 * 1 at the top, where the planes are those of the caller, and twice as many
 * at each level below. Every loop of this code takes one vector at a time,
 * FASTCD_SIMD_LANES / lanes coordinates of every call, and so also computes
 * coordinate 0, which the scalar code skips. The values there are
 * discarded: coordinate 0 of each operand of the recursive calls is set to
 * zero, coordinate 0 of F and of G is written afterwards, and the sums start
 * at coordinate 1. Computing them can raise floating-point exception flags
 * that the scalar code would not.
 */

static void ql_simd_planes(double* restrict out_real, double* restrict out_imag,
        const double* x_real, const double* x_imag, const double* y_real,
        const double* y_imag, size_t dimension, double* restrict workspace,
        size_t lanes);

/* The terms are count = 8m - 1 consecutive doubles, with m a power of two,
 * and totals is scratch for m doubles. The full blocks are added
 * FASTCD_SIMD_LANES at a time, one block in each lane, so that the terms of
 * each block are added in order, as in the scalar code. */
// Add terms in blocks of eight with the additions of balanced_sum.h
static double ql_simd_sum(const double* terms, size_t count,
        double* restrict totals) {
    size_t blocks = (count + 1) / 8;
    size_t b = 0;
    double last;

    for (; b + FASTCD_SIMD_LANES < blocks; b += FASTCD_SIMD_LANES) {
        FastCDVec column[8];

        // Transpose so that lane l of column[j] holds term j of block b + l
        for (size_t first = 0; first < 8; first += FASTCD_SIMD_LANES) {
            FastCDVec v[FASTCD_SIMD_LANES];

            for (size_t l = 0; l < FASTCD_SIMD_LANES; l++) {
                v[l] = simd_load(terms + 8 * (b + l) + first);
            }
            simd_transpose(v);
            for (size_t c = 0; c < FASTCD_SIMD_LANES; c++) {
                column[first + c] = v[c];
            }
        }
        simd_store(totals + b, ((((((column[0] + column[1]) + column[2])
                                + column[3]) + column[4]) + column[5])
                    + column[6]) + column[7]);
    }
    for (; b + 1 < blocks; b++) {
        const double* t = terms + 8 * b;

        totals[b] = ((((((t[0] + t[1]) + t[2]) + t[3]) + t[4]) + t[5]) + t[6])
            + t[7];
    }
    // The last block has seven terms
    last = terms[8 * b];
    for (size_t j = 1; j < 7; j++) last = last + terms[8 * b + j];
    totals[b] = last;
    for (; blocks > 1; blocks >>= 1) {
        for (size_t i = 0; i < blocks >> 1; i++) {
            totals[i] = totals[2 * i] + totals[2 * i + 1];
        }
    }
    return totals[0];
}

/* p, q, and w hold the terms of lambda from Delta, Omega, and W, lanes
 * doubles per term. With 2 or 4 lanes the sums of balanced_sum.h run at
 * that lane type, and with 1 lane ql_simd_sum computes the same sums with
 * several blocks in the lanes of a vector. */
// Sum the terms of lambda and store it for every call in the lanes
FASTCD_SIMD_INLINE void ql_simd_lambda(double* restrict lambda_real,
        double* restrict lambda_imag, const double* p, const double* q,
        const double* w, size_t count, double* restrict totals, size_t lanes) {
#if FASTCD_SIMD_LANES == 8
    if (lanes == 4) {
        fastcd_lanes4_Sum3 sums = fastcd_lanes4_sum3_arrays(
                (const FastCDLanes4*)(const void*)p,
                (const FastCDLanes4*)(const void*)q,
                (const FastCDLanes4*)(const void*)w, count);

        *(FastCDLanes4*)(void*)lambda_real = sums.first - sums.second;
        *(FastCDLanes4*)(void*)lambda_imag = (sums.third - sums.first)
            - sums.second;
        return;
    }
#endif
#if FASTCD_SIMD_LANES >= 4
    if (lanes == 2) {
        fastcd_lanes2_Sum3 sums = fastcd_lanes2_sum3_arrays(
                (const FastCDLanes2*)(const void*)p,
                (const FastCDLanes2*)(const void*)q,
                (const FastCDLanes2*)(const void*)w, count);

        *(FastCDLanes2*)(void*)lambda_real = sums.first - sums.second;
        *(FastCDLanes2*)(void*)lambda_imag = (sums.third - sums.first)
            - sums.second;
        return;
    }
#endif
    (void)lanes;
    {
        double p_sum = ql_simd_sum(p, count, totals);
        double q_sum = ql_simd_sum(q, count, totals);
        double w_sum = ql_simd_sum(w, count, totals);

        lambda_real[0] = p_sum - q_sum;
        lambda_imag[0] = (w_sum - p_sum) - q_sum;
    }
}

/*
 * The wider call runs Z_+ and Z_- of every call in the lanes side by side:
 * in a coordinate of its planes, the lanes doubles of Z_+ come first and
 * those of Z_- follow. Since a vector holds FASTCD_SIMD_LANES / lanes
 * coordinates of the narrower planes, interleaving the runs of lanes doubles
 * of u + iota s and u - iota s gives the vectors of the wider planes.
 * Coordinate i of a wider plane starts i * step doubles into it, where step
 * is 2 * lanes for separate planes and 8 * lanes for the adjacent layout.
 */
// Form the real and imaginary planes of u + iota s and u - iota s
FASTCD_SIMD_INLINE void ql_simd_widen_operand(double* restrict wide_real,
        double* restrict wide_imag, const double* real, const double* imag,
        size_t half, size_t step, size_t lanes) {
    const size_t group = FASTCD_SIMD_LANES / lanes;

    for (size_t i = 0; i < half; i += group) {
        // Re_C(u +- iota s) = Re_C u -+ Im_C s
        FastCDVec a = simd_load(real + i * lanes);
        FastCDVec b = simd_load(imag + (half + i) * lanes);
        FastCDVec plus = a - b;
        FastCDVec minus = a + b;

        simd_store(wide_real + i * step, simd_interleave_low(plus, minus, lanes));
        simd_store(wide_real + (i + group / 2) * step,
                simd_interleave_high(plus, minus, lanes));
        // Im_C(u +- iota s) = Im_C u +- Re_C s
        a = simd_load(imag + i * lanes);
        b = simd_load(real + (half + i) * lanes);
        plus = a + b;
        minus = a - b;
        simd_store(wide_imag + i * step, simd_interleave_low(plus, minus, lanes));
        simd_store(wide_imag + (i + group / 2) * step,
                simd_interleave_high(plus, minus, lanes));
    }
    // The operands of the recursive calls are imaginary: coordinate 0 is zero
    for (size_t l = 0; l < 2 * lanes; l++) {
        wide_real[l] = 0.0;
        wide_imag[l] = 0.0;
    }
}

/*
 * One call of the kernel on planes of lanes doubles per coordinate, whose
 * recursive calls Z_+ and Z_- run as one wider call with 2 * lanes lanes.
 * The workspace holds the operands of the wider call, four planes of half
 * coordinates of 2 * lanes doubles each, then its result, two such planes,
 * and its scratch. When the wider call fills the FASTCD_SIMD_LANES lanes and
 * is not a leaf, its operands and result take the same storage in the
 * adjacent layout. Once the wider call returns, the first three operand
 * planes hold the terms of lambda, and the result planes serve their sums
 * as scratch.
 */
// Compute one call of the kernel by a call with twice the lanes
FASTCD_SIMD_INLINE void ql_simd_widen(double* restrict out_real,
        double* restrict out_imag, const double* x_real, const double* x_imag,
        const double* y_real, const double* y_imag, size_t dimension,
        double* restrict workspace, const size_t lanes) {
    const size_t group = FASTCD_SIMD_LANES / lanes;
    const size_t half = dimension >> 1;
    const size_t plane = half * 2 * lanes;
    const int adjacent = 2 * lanes == FASTCD_SIMD_LANES && half >= 16;
    const size_t step = adjacent ? 8 * lanes : 2 * lanes;
    const size_t child_step = adjacent ? 4 * lanes : 2 * lanes;
    double* wide = workspace;
    double* wide_x_imag = adjacent ? wide + 2 * lanes : wide + plane;
    double* wide_y_real = adjacent ? wide + 4 * lanes : wide + 2 * plane;
    double* wide_y_imag = adjacent ? wide + 6 * lanes : wide + 3 * plane;
    double* child = wide + 4 * plane;
    double* child_imag = adjacent ? child + 2 * lanes : child + plane;
    double* child_scratch = child + 2 * plane;
    double* p_terms = wide;
    double* q_terms = wide + plane;
    double* w_terms = wide + 2 * plane;
    FastCDVec gamma_real, gamma_imag, delta_real, delta_imag;
    FastCDVec gamma_sum, delta_sum;

    // Repeat gamma and delta of every call across the coordinates of a vector
    for (size_t l = 0; l < FASTCD_SIMD_LANES; l++) {
        gamma_real[l] = x_real[half * lanes + l % lanes];
        gamma_imag[l] = x_imag[half * lanes + l % lanes];
        delta_real[l] = y_real[half * lanes + l % lanes];
        delta_imag[l] = y_imag[half * lanes + l % lanes];
    }
    gamma_sum = gamma_real + gamma_imag;
    delta_sum = delta_real + delta_imag;

    ql_simd_widen_operand(wide, wide_x_imag, x_real, x_imag, half, step, lanes);
    ql_simd_widen_operand(wide_y_real, wide_y_imag, y_real, y_imag, half, step,
            lanes);
    if (adjacent) {
        ql_simd_kernel((FastCDVec*)(void*)child, (const FastCDVec*)(void*)wide,
                half, (FastCDVec*)(void*)child_scratch);
    } else {
        ql_simd_planes(child, child_imag, wide, wide_x_imag, wide_y_real,
                wide_y_imag, half, child_scratch, 2 * lanes);
    }
    // Assemble F and G
    for (size_t i = 0; i < half; i += group) {
        FastCDVec u_real = simd_load(x_real + i * lanes);
        FastCDVec u_imag = simd_load(x_imag + i * lanes);
        FastCDVec v_real = simd_load(y_real + i * lanes);
        FastCDVec v_imag = simd_load(y_imag + i * lanes);
        FastCDVec s_real = simd_load(x_real + (half + i) * lanes);
        FastCDVec s_imag = simd_load(x_imag + (half + i) * lanes);
        FastCDVec t_real = simd_load(y_real + (half + i) * lanes);
        FastCDVec t_imag = simd_load(y_imag + (half + i) * lanes);
        // Separate the runs of Z_+ from those of Z_-
        FastCDVec c0 = simd_load(child + i * child_step);
        FastCDVec c1 = simd_load(child + (i + group / 2) * child_step);
        FastCDVec plus_real = simd_even_runs(c0, c1, lanes);
        FastCDVec minus_real = simd_odd_runs(c0, c1, lanes);
        FastCDVec d0 = simd_load(child_imag + i * child_step);
        FastCDVec d1 = simd_load(child_imag + (i + group / 2) * child_step);
        FastCDVec plus_imag = simd_even_runs(d0, d1, lanes);
        FastCDVec minus_imag = simd_odd_runs(d0, d1, lanes);
        // All three outputs of Delta, Omega, and W at coordinate i
        FastCDVec u_sum = u_real + u_imag, v_sum = v_real + v_imag;
        FastCDVec s_sum = s_real + s_imag, t_sum = t_real + t_imag;
        FastCDVec p_first = gamma_real * t_real - delta_real * s_real;
        FastCDVec p_scalar = s_real * v_real - t_real * u_real;
        FastCDVec p_second = delta_real * u_real - gamma_real * v_real;
        FastCDVec q_first = gamma_imag * t_imag - delta_imag * s_imag;
        FastCDVec q_scalar = s_imag * v_imag - t_imag * u_imag;
        FastCDVec q_second = delta_imag * u_imag - gamma_imag * v_imag;
        FastCDVec w_first = gamma_sum * t_sum - delta_sum * s_sum;
        FastCDVec w_scalar = s_sum * v_sum - t_sum * u_sum;
        FastCDVec w_second = delta_sum * u_sum - gamma_sum * v_sum;
        FastCDVec first_real = p_first - q_first;
        FastCDVec first_imag = (w_first - p_first) - q_first;
        FastCDVec second_real = p_second - q_second;
        FastCDVec second_imag = (w_second - p_second) - q_second;
        FastCDVec difference_real = (plus_real - minus_real) * 0.5;
        FastCDVec difference_imag = (plus_imag - minus_imag) * 0.5;

        // Keep the terms of lambda from Delta, Omega, and W for the sums below
        simd_store(p_terms + i * lanes, p_scalar);
        simd_store(q_terms + i * lanes, q_scalar);
        simd_store(w_terms + i * lanes, w_scalar);
        first_real = (plus_real + minus_real) * 0.5 + first_real;
        first_imag = (plus_imag + minus_imag) * 0.5 + first_imag;
        // G adds iota (Z_+ - Z_-) / 2, and iota (a + iota b) = -b + iota a
        second_real = second_real - difference_imag;
        second_imag = second_imag + difference_real;
        simd_store(out_real + i * lanes, first_real);
        simd_store(out_imag + i * lanes, first_imag);
        simd_store(out_real + (half + i) * lanes, second_real);
        simd_store(out_imag + (half + i) * lanes, second_imag);
    }
    // F has scalar coordinate 0 and G has scalar coordinate lambda
    for (size_t l = 0; l < lanes; l++) {
        out_real[l] = 0.0;
        out_imag[l] = 0.0;
    }
    ql_simd_lambda(out_real + half * lanes, out_imag + half * lanes,
            p_terms + lanes, q_terms + lanes, w_terms + lanes, half - 1, child,
            lanes);
}

// Compute the kernel on planes of doubles by a call with two lanes
static FASTCD_NOINLINE void ql_simd_widen_1(double* restrict out_real,
        double* restrict out_imag, const double* x_real, const double* x_imag,
        const double* y_real, const double* y_imag, size_t dimension,
        double* restrict workspace) {
    ql_simd_widen(out_real, out_imag, x_real, x_imag, y_real, y_imag,
            dimension, workspace, 1);
}

#if FASTCD_SIMD_LANES >= 4
// Compute two calls of the kernel in the lanes by a call with four lanes
static FASTCD_NOINLINE void ql_simd_widen_2(double* restrict out_real,
        double* restrict out_imag, const double* x_real, const double* x_imag,
        const double* y_real, const double* y_imag, size_t dimension,
        double* restrict workspace) {
    ql_simd_widen(out_real, out_imag, x_real, x_imag, y_real, y_imag,
            dimension, workspace, 2);
}
#endif

#if FASTCD_SIMD_LANES == 8
// Compute four calls of the kernel in the lanes by a call with eight lanes
static FASTCD_NOINLINE void ql_simd_widen_4(double* restrict out_real,
        double* restrict out_imag, const double* x_real, const double* x_imag,
        const double* y_real, const double* y_imag, size_t dimension,
        double* restrict workspace) {
    ql_simd_widen(out_real, out_imag, x_real, x_imag, y_real, y_imag,
            dimension, workspace, 4);
}
#endif

/*
 * Planes of 1 lane come from the caller and have dimension 16 or more.
 * Planes of 2, 4, or 8 lanes come from ql_simd_widen, aligned for their
 * lane type, and have dimension 8 or more. A call of dimension 8 is the
 * generated leaf at the lane type, and a larger call doubles the lanes
 * again. That never exceeds FASTCD_SIMD_LANES, because ql_simd_widen sends
 * a call that fills the lanes and is above the leaf to the adjacent layout
 * instead.
 */
// Compute the kernel on planes that hold lanes calls side by side
static void ql_simd_planes(double* restrict out_real, double* restrict out_imag,
        const double* x_real, const double* x_imag, const double* y_real,
        const double* y_imag, size_t dimension, double* restrict workspace,
        size_t lanes) {
    if (lanes == 2 && dimension == 8) {
        fastcd_lanes2_ql_complex_cross_8((FastCDLanes2*)(void*)out_real,
                (FastCDLanes2*)(void*)out_imag,
                (const FastCDLanes2*)(const void*)x_real,
                (const FastCDLanes2*)(const void*)x_imag,
                (const FastCDLanes2*)(const void*)y_real,
                (const FastCDLanes2*)(const void*)y_imag);
        return;
    }
#if FASTCD_SIMD_LANES >= 4
    if (lanes == 4 && dimension == 8) {
        fastcd_lanes4_ql_complex_cross_8((FastCDLanes4*)(void*)out_real,
                (FastCDLanes4*)(void*)out_imag,
                (const FastCDLanes4*)(const void*)x_real,
                (const FastCDLanes4*)(const void*)x_imag,
                (const FastCDLanes4*)(const void*)y_real,
                (const FastCDLanes4*)(const void*)y_imag);
        return;
    }
    if (lanes == 2) {
        ql_simd_widen_2(out_real, out_imag, x_real, x_imag, y_real, y_imag,
                dimension, workspace);
        return;
    }
#endif
#if FASTCD_SIMD_LANES == 8
    if (lanes == 8 && dimension == 8) {
        fastcd_lanes8_ql_complex_cross_8((FastCDLanes8*)(void*)out_real,
                (FastCDLanes8*)(void*)out_imag,
                (const FastCDLanes8*)(const void*)x_real,
                (const FastCDLanes8*)(const void*)x_imag,
                (const FastCDLanes8*)(const void*)y_real,
                (const FastCDLanes8*)(const void*)y_imag);
        return;
    }
    if (lanes == 4) {
        ql_simd_widen_4(out_real, out_imag, x_real, x_imag, y_real, y_imag,
                dimension, workspace);
        return;
    }
#endif
    ql_simd_widen_1(out_real, out_imag, x_real, x_imag, y_real, y_imag,
            dimension, workspace);
}

/*
 * The one-call root, as in ql_cross_recursive: the kernel takes the halves
 * of x and y as its planes and leaves Re_C Z in the lower half of out and
 * Im_C Z in the upper half. One pass then completes the halves (F, G),
 * FASTCD_SIMD_LANES coordinates at a time, and for a complete product also
 * adds alpha Y + beta X, as reconstruct does, and stores the terms of the
 * pairing <X, Y>. The terms of lambda and of the pairing go to the scratch
 * of the kernel, which is dead by then, and are summed after the pass.
 */
// Compute an alternating product, or a complete product when product is set
FASTCD_SIMD_INLINE void ql_simd_single(double* restrict out, const double* x,
        const double* y, size_t dimension, double* restrict workspace,
        const int product) {
    size_t half = dimension >> 1;
    double* scratch = simd_align(workspace);
    double* lambda_terms = scratch;
    double* pairing_terms = lambda_terms + half;
    double* totals = pairing_terms + dimension;
    FastCDVec gamma = simd_broadcast(x[half]);
    FastCDVec delta = simd_broadcast(y[half]);
    FastCDVec alpha = simd_broadcast(x[0]);
    FastCDVec beta = simd_broadcast(y[0]);
    double lambda;

    ql_simd_planes(out, out + half, x, x + half, y, y + half, half, scratch, 1);
    for (size_t i = 0; i < half; i += FASTCD_SIMD_LANES) {
        FastCDVec x_low = simd_load(x + i);
        FastCDVec y_low = simd_load(y + i);
        FastCDVec x_high = simd_load(x + half + i);
        FastCDVec y_high = simd_load(y + half + i);
        FastCDVec out_low = simd_load(out + i);
        FastCDVec out_high = simd_load(out + half + i);
        FastCDVec pair = x_high * y_low - y_high * x_low;
        FastCDVec first = out_low + gamma * y_high;
        FastCDVec second = delta * x_low - gamma * y_low;

        first = first - delta * x_high;
        second = second - out_high;
        simd_store(lambda_terms + i, pair);
        if (product) {
            simd_store(pairing_terms + i, x_low * y_low);
            simd_store(pairing_terms + half + i, x_high * y_high);
            first = first + (alpha * y_low + beta * x_low);
            second = second + (alpha * y_high + beta * x_high);
        }
        simd_store(out + i, first);
        simd_store(out + half + i, second);
    }
    lambda = ql_simd_sum(lambda_terms + 1, half - 1, totals);
    if (product) {
        double pairing = ql_simd_sum(pairing_terms + 1, dimension - 1, totals);

        // Coordinate half is lambda with its part of alpha Y + beta X
        out[half] = lambda + (x[0] * y[half] + y[0] * x[half]);
        out[0] = x[0] * y[0] - pairing;
    } else {
        out[0] = 0.0;
        out[half] = lambda;
    }
}

// Multiply two elements of dimension 32 or more
static void ql_simd_mul(double* restrict out, const double* x, const double* y,
        size_t dimension, double* restrict workspace) {
    ql_simd_single(out, x, y, dimension, workspace, 1);
}

// Compute the alternating product of two elements of dimension 32 or more
static void ql_simd_cross(double* restrict out, const double* x,
        const double* y, size_t dimension, double* restrict workspace) {
    ql_simd_single(out, x, y, dimension, workspace, 0);
}
