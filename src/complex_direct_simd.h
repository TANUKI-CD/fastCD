/*
 * Batches of products of complex elements below dimension 16 with a
 * different product in each lane. It is included by simd_impl.h after the
 * lane types and the generated leaves.
 *
 * A complex coefficient of the lanes is a pair of vectors, its real and
 * imaginary parts, and the functions below repeat direct() and product() of
 * complex.c on such pairs, operation for operation, so every lane holds the
 * result of the scalar code. The quasilinear product calls the generated
 * leaf of the kernel C_k at the lane type and sums the pairing <X, Y> term
 * after term, as the scalar code does for a sum of at most eight terms.
 *
 * An element of dimension N is 2N adjacent doubles, so the packing of
 * simd_impl.h for real elements of dimension 2N gives the real part of
 * coordinate j in vector 2j and its imaginary part in vector 2j + 1.
 */

// A complex coefficient of FASTCD_SIMD_LANES elements
typedef struct FastCDVecComplex {
    FastCDVec real;
    FastCDVec imag;
} FastCDVecComplex;

// Add two coefficients
FASTCD_SIMD_INLINE FastCDVecComplex c128_simd_add(FastCDVecComplex a,
        FastCDVecComplex b) {
    FastCDVecComplex r = {a.real + b.real, a.imag + b.imag};

    return r;
}

// Subtract two coefficients
FASTCD_SIMD_INLINE FastCDVecComplex c128_simd_sub(FastCDVecComplex a,
        FastCDVecComplex b) {
    FastCDVecComplex r = {a.real - b.real, a.imag - b.imag};

    return r;
}

// Negate a coefficient
FASTCD_SIMD_INLINE FastCDVecComplex c128_simd_neg(FastCDVecComplex a) {
    FastCDVecComplex r = {-a.real, -a.imag};

    return r;
}

// Multiply two coefficients
FASTCD_SIMD_INLINE FastCDVecComplex c128_simd_times(FastCDVecComplex a,
        FastCDVecComplex b) {
    FastCDVecComplex r = {a.real * b.real - a.imag * b.imag,
        a.real * b.imag + a.imag * b.real};

    return r;
}

/* The signs are those of direct() in complex.c: a term is positive when i or
 * j is 0, negative when i = j, and otherwise positive exactly for the cyclic
 * pairs (1,2), (2,3), and (3,1). */
// Multiply elements of dimension at most 4 by the sums of the direct product
FASTCD_SIMD_INLINE void c128_simd_direct_leaf(FastCDVecComplex* restrict out,
        const FastCDVecComplex* x, const FastCDVecComplex* y, size_t dimension) {
    for (size_t k = 0; k < dimension; k++) {
        FastCDVecComplex sum = c128_simd_times(x[0], y[k]);

        for (size_t i = 1; i < dimension; i++) {
            size_t j = i ^ k;
            FastCDVecComplex term = c128_simd_times(x[i], y[j]);
            int positive = j == 0 || (i != j && i % 3 + 1 == j);

            sum = positive ? c128_simd_add(sum, term) : c128_simd_sub(sum, term);
        }
        out[k] = sum;
    }
}

/* Dimension 8 takes one step of the doubling formula
 * (a, b)(c, d) = (ac - conjugate(d) b, da + b conjugate(c)), whose four
 * products of dimension 4 are sums of c128_simd_direct_leaf. */
// Multiply elements of dimension 2, 4, or 8 by the direct product
FASTCD_SIMD_INLINE void c128_simd_direct(FastCDVecComplex* restrict out,
        const FastCDVecComplex* x, const FastCDVecComplex* y, size_t dimension) {
    FastCDVecComplex conjugate[4];
    FastCDVecComplex product[4];

    if (dimension <= 4) {
        c128_simd_direct_leaf(out, x, y, dimension);
        return;
    }
    c128_simd_direct_leaf(out, x, y, 4);
    conjugate[0] = y[4];
    for (size_t i = 1; i < 4; i++) conjugate[i] = c128_simd_neg(y[4 + i]);
    c128_simd_direct_leaf(product, conjugate, x + 4, 4);
    for (size_t i = 0; i < 4; i++) out[i] = c128_simd_sub(out[i], product[i]);
    c128_simd_direct_leaf(out + 4, y + 4, x, 4);
    conjugate[0] = y[0];
    for (size_t i = 1; i < 4; i++) conjugate[i] = c128_simd_neg(y[i]);
    c128_simd_direct_leaf(product, x + 4, conjugate, 4);
    for (size_t i = 0; i < 4; i++) {
        out[4 + i] = c128_simd_add(out[4 + i], product[i]);
    }
}

#if FASTCD_HAVE_SIMD_QL
/* With x = alpha + X and y = beta + Y, the product is
 * (alpha beta - <X, Y>) + alpha Y + beta X + X cross Y, and the leaf gives
 * X cross Y on planes of real and of imaginary parts. */
// Multiply elements of dimension 2, 4, or 8 by the quasilinear product
FASTCD_SIMD_INLINE void c128_simd_quasilinear(FastCDVecComplex* restrict out,
        const FastCDVecComplex* x, const FastCDVecComplex* y, size_t dimension) {
    FastCDVec x_real[8], x_imag[8], y_real[8], y_imag[8];
    FastCDVec cross_real[8], cross_imag[8];
    FastCDVecComplex scalar = c128_simd_times(x[0], y[0]);
    FastCDVecComplex pairing = c128_simd_times(x[1], y[1]);

    for (size_t i = 0; i < dimension; i++) {
        x_real[i] = x[i].real;
        x_imag[i] = x[i].imag;
        y_real[i] = y[i].real;
        y_imag[i] = y[i].imag;
    }
    if (dimension == 2) {
        FASTCD_VEC(ql_complex_cross_2)(cross_real, cross_imag, x_real, x_imag,
                y_real, y_imag);
    } else if (dimension == 4) {
        FASTCD_VEC(ql_complex_cross_4)(cross_real, cross_imag, x_real, x_imag,
                y_real, y_imag);
    } else {
        FASTCD_VEC(ql_complex_cross_8)(cross_real, cross_imag, x_real, x_imag,
                y_real, y_imag);
    }
    for (size_t i = 1; i < dimension; i++) {
        FastCDVecComplex cross = {cross_real[i], cross_imag[i]};

        out[i] = c128_simd_add(cross, c128_simd_add(c128_simd_times(x[0], y[i]),
                    c128_simd_times(y[0], x[i])));
    }
    for (size_t i = 2; i < dimension; i++) {
        pairing = c128_simd_add(pairing, c128_simd_times(x[i], y[i]));
    }
    out[0] = c128_simd_sub(scalar, pairing);
}
#endif

// Multiply octonions over C by the generated kernel of rank 44
FASTCD_SIMD_INLINE void c128_simd_octonion(FastCDVecComplex* restrict out,
        const FastCDVecComplex* x, const FastCDVecComplex* y) {
    FastCDVec x_real[8], x_imag[8], y_real[8], y_imag[8];
    FastCDVec out_real[8], out_imag[8];

    for (size_t i = 0; i < 8; i++) {
        x_real[i] = x[i].real;
        x_imag[i] = x[i].imag;
        y_real[i] = y[i].real;
        y_imag[i] = y[i].imag;
    }
    FASTCD_VEC(octonion_complex_mul_8)(out_real, out_imag, x_real, x_imag,
            y_real, y_imag);
    for (size_t i = 0; i < 8; i++) {
        out[i].real = out_real[i];
        out[i].imag = out_imag[i];
    }
}

// The products that c128_simd_small_batch evaluates
enum {
    C128_SIMD_DIRECT,
    C128_SIMD_QUASILINEAR,
    C128_SIMD_OCTONION  // the kernel of rank 44, at dimension 8 only
};

/* The planes stay in the frame, as in simd_leaf_batch, and the function
 * that calls this one is marked FASTCD_SIMD_FLATTEN. With more lanes than
 * the 2N doubles of an element, the elements of each array must be
 * adjacent. */
// Evaluate a batch of complex products of dimension 2, 4, or 8
FASTCD_SIMD_INLINE void c128_simd_small_batch(double* restrict out,
        size_t out_stride, const double* x, size_t x_stride, const double* y,
        size_t y_stride, size_t count, size_t dimension, int method) {
    const size_t doubles = 2 * dimension;
    FastCDVec planes[3 * 16];
    FastCDVec* x_plane = planes;
    FastCDVec* y_plane = planes + 16;
    FastCDVec* out_plane = planes + 32;

    for (size_t i = 0; i < count; i += FASTCD_SIMD_LANES) {
        FastCDVecComplex x_lanes[8], y_lanes[8], out_lanes[8];

#if FASTCD_SIMD_LANES == 8
        if (doubles < FASTCD_SIMD_LANES) {
            simd_pack_short(x_plane, x + i * doubles, doubles);
            simd_pack_short(y_plane, y + i * doubles, doubles);
        } else
#endif
        {
            simd_pack(x_plane, 1, x + 2 * i * x_stride, 2 * x_stride, doubles);
            simd_pack(y_plane, 1, y + 2 * i * y_stride, 2 * y_stride, doubles);
        }
        for (size_t j = 0; j < dimension; j++) {
            x_lanes[j].real = x_plane[2 * j];
            x_lanes[j].imag = x_plane[2 * j + 1];
            y_lanes[j].real = y_plane[2 * j];
            y_lanes[j].imag = y_plane[2 * j + 1];
        }
#if FASTCD_HAVE_SIMD_QL
        if (method == C128_SIMD_QUASILINEAR) {
            c128_simd_quasilinear(out_lanes, x_lanes, y_lanes, dimension);
        } else
#endif
        if (method == C128_SIMD_OCTONION) {
            c128_simd_octonion(out_lanes, x_lanes, y_lanes);
        } else {
            c128_simd_direct(out_lanes, x_lanes, y_lanes, dimension);
        }
        for (size_t j = 0; j < dimension; j++) {
            out_plane[2 * j] = out_lanes[j].real;
            out_plane[2 * j + 1] = out_lanes[j].imag;
        }
#if FASTCD_SIMD_LANES == 8
        if (doubles < FASTCD_SIMD_LANES) {
            simd_unpack_short(out + i * doubles, out_plane, doubles);
            continue;
        }
#endif
        simd_unpack(out + 2 * i * out_stride, 2 * out_stride, out_plane, 1,
                doubles);
    }
}

// Define the batch function of one product at one dimension
#define FASTCD_SIMD_C128_SMALL_BATCH(name, dimension, method) \
    static FASTCD_NOINLINE FASTCD_SIMD_FLATTEN void name(double* restrict out, \
            size_t out_stride, const double* x, size_t x_stride, \
            const double* y, size_t y_stride, size_t count) { \
        c128_simd_small_batch(out, out_stride, x, x_stride, y, y_stride, \
                count, dimension, method); \
    }

FASTCD_SIMD_C128_SMALL_BATCH(c128_simd_direct_batch_2, 2, C128_SIMD_DIRECT)
FASTCD_SIMD_C128_SMALL_BATCH(c128_simd_direct_batch_4, 4, C128_SIMD_DIRECT)
FASTCD_SIMD_C128_SMALL_BATCH(c128_simd_direct_batch_8, 8, C128_SIMD_DIRECT)
FASTCD_SIMD_C128_SMALL_BATCH(c128_simd_octonion_batch_8, 8, C128_SIMD_OCTONION)
#if FASTCD_HAVE_SIMD_QL
FASTCD_SIMD_C128_SMALL_BATCH(c128_simd_quasilinear_batch_2, 2,
        C128_SIMD_QUASILINEAR)
FASTCD_SIMD_C128_SMALL_BATCH(c128_simd_quasilinear_batch_4, 4,
        C128_SIMD_QUASILINEAR)
FASTCD_SIMD_C128_SMALL_BATCH(c128_simd_quasilinear_batch_8, 8,
        C128_SIMD_QUASILINEAR)
#endif

// Evaluate a strided batch of octonion products over C, one per lane
static void c128_simd_octonion_batch(double* restrict out, size_t out_stride,
        const double* x, size_t x_stride, const double* y, size_t y_stride,
        size_t count, size_t dimension, double* restrict workspace) {
    (void)dimension;
    (void)workspace;
    c128_simd_octonion_batch_8(out, out_stride, x, x_stride, y, y_stride,
            count);
}

/* simd.c calls this kernel only below dimension 16, and gives it no
 * workspace. */
// Evaluate a strided batch of complex direct products, one per lane
static void c128_simd_direct_batch(double* restrict out, size_t out_stride,
        const double* x, size_t x_stride, const double* y, size_t y_stride,
        size_t count, size_t dimension, double* restrict workspace) {
    (void)workspace;
    switch (dimension) {
        case 2:
            c128_simd_direct_batch_2(out, out_stride, x, x_stride, y, y_stride,
                    count);
            return;
        case 4:
            c128_simd_direct_batch_4(out, out_stride, x, x_stride, y, y_stride,
                    count);
            return;
        case 8:
            c128_simd_direct_batch_8(out, out_stride, x, x_stride, y, y_stride,
                    count);
            return;
        default:
            return;
    }
}
