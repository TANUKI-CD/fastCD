/* Value-level multiplication schedules shared by the packed finite-field
 * backends and by finite_prime.c: the quasilinear product cd(), and loop(),
 * which multiplies operands of 2n values by combining cd() with an XOR
 * convolution. Before including this file, a unit defines FASTCD_FF_NAME,
 * Context, and Word, a value that holds one residue modulo p or a vector of
 * them in the unit's encoding, and it defines the value operations VZERO,
 * VADD, VSUB, VMUL, VDIFF (a*b - c*d), VHALF, and VNORMALIZE as macros that
 * use a local pointer ctx. Nothing here depends on the encoding, the modulus,
 * or the instruction set.
 *
 * The quasilinear schedule is that of docs/mathematics.md. Its kernel C_k
 * takes coefficients a + iota b in F_p[iota]/(iota^2 + 1), each operand held
 * as two planes of values, one for the parts a and one for the parts b. Since
 * iota stays formal, the schedule needs no square root of -1 modulo p, and its
 * only operations are addition, subtraction, multiplication, and halving,
 * the last exact because p is odd. */

// Direct recursion built from the same value operations
#include "direct_value.h"

// The three outputs of the nonrecursive map B for one coordinate
typedef struct {
    Word first, scalar, second;
} FASTCD_FF_NAME(ValueNonrecursive);

// Evaluate B=(gamma*t-delta*s, s*v-t*u, delta*u-gamma*v) in value arithmetic
static inline FASTCD_FF_ALWAYS_INLINE FASTCD_FF_NAME(ValueNonrecursive)
        FASTCD_FF_NAME(vnonrecursive)(Word u, Word v, Word s, Word t, Word gamma,
                Word delta, const Context* restrict ctx) {
    (void)ctx;
    FASTCD_FF_NAME(ValueNonrecursive)
    r = {VDIFF(gamma, t, delta, s), VDIFF(s, v, t, u), VDIFF(delta, u, gamma, v)};
    return r;
}

/* Index 0 of an input plane is never read, since C_k takes imaginary
 * elements, and that lets cd() pass the halves of x and y unchanged. Index 0
 * of each output plane is set to zero. */
// Evaluate the kernel C_k of dimension n = 2^k on coefficient planes
static FASTCD_FF_UNUSED void FASTCD_FF_NAME(pair_cross)(Word* restrict real,
        Word* restrict imag, const Word* xr, const Word* xi, const Word* yr,
        const Word* yi, size_t n, Word* restrict workspace,
        const Context* restrict ctx) {
    size_t h = n / 2;
    // C_k vanishes at dimensions 1 and 2, and at dimension 4 both recursive
    // calls vanish, leaving only the nonrecursive map below
    if (n <= 2) {
        for (size_t i = 0; i < n; i++) real[i] = imag[i] = VZERO;
        return;
    }
    if (n > 4) {
        // Four half-size input planes precede one reusable child workspace
        Word* ar = workspace;
        Word* ai = ar + h;
        Word* br = ai + h;
        Word* bi = br + h;
        Word* child = bi + h;
        ar[0] = ai[0] = br[0] = bi[0] = VZERO;
        // Z_plus = C(u + iota s, v + iota t), with zero scalar input entries
        for (size_t i = 1; i < h; i++) {
            ar[i] = VSUB(xr[i], xi[h + i]);
            ai[i] = VADD(xi[i], xr[h + i]);
            br[i] = VSUB(yr[i], yi[h + i]);
            bi[i] = VADD(yi[i], yr[h + i]);
        }
        FASTCD_FF_NAME(pair_cross)(real, imag, ar, ai, br, bi, h, child, ctx);
        // Reuse the input planes and child scratch for Z_minus
        for (size_t i = 1; i < h; i++) {
            ar[i] = VADD(xr[i], xi[h + i]);
            ai[i] = VSUB(xi[i], xr[h + i]);
            br[i] = VADD(yr[i], yi[h + i]);
            bi[i] = VSUB(yi[i], yr[h + i]);
        }
        FASTCD_FF_NAME(pair_cross)(real + h, imag + h, ar, ai, br, bi, h, child, ctx);
    } else
        for (size_t i = 0; i < n; i++) real[i] = imag[i] = VZERO;
    /* The nonrecursive map B over coefficients a + iota b comes from three
     * evaluations over the field by the three-product formula: with p, q, and
     * w its values on the parts a, the parts b, and the sums a + b, it is
     * (p - q) + iota ((w - p) - q). gp, gq, and gw hold the part a, the part
     * b, and the sum of gamma, and dp, dq, and dw those of delta. The scalar
     * output is a sum over the coordinates, so its three evaluations
     * accumulate in ap, aq, and aw and are combined once, after the loop. */
    Word gp = xr[h], gq = xi[h], dp = yr[h], dq = yi[h];
    Word gw = VADD(gp, gq), dw = VADD(dp, dq);
    Word ap = VZERO, aq = VZERO, aw = VZERO;
    for (size_t i = 1; i < h; i++) {
        Word ur = xr[i], ui = xi[i], vr = yr[i], vi = yi[i];
        Word sr = xr[h + i], si = xi[h + i], tr = yr[h + i], ti = yi[h + i];
        FASTCD_FF_NAME(ValueNonrecursive)
        p = FASTCD_FF_NAME(vnonrecursive)(ur, vr, sr, tr, gp, dp, ctx);
        FASTCD_FF_NAME(ValueNonrecursive)
        q = FASTCD_FF_NAME(vnonrecursive)(ui, vi, si, ti, gq, dq, ctx);
        FASTCD_FF_NAME(ValueNonrecursive)
        w = FASTCD_FF_NAME(vnonrecursive)(
                VADD(ur, ui), VADD(vr, vi), VADD(sr, si), VADD(tr, ti), gw, dw, ctx);
        ap = VADD(ap, p.scalar);
        aq = VADD(aq, q.scalar);
        aw = VADD(aw, w.scalar);
        Word fr = VSUB(p.first, q.first), fi = VSUB(VSUB(w.first, p.first), q.first);
        Word gr = VSUB(p.second, q.second),
             gi = VSUB(VSUB(w.second, p.second), q.second);
        /* With Z_plus in the lower and Z_minus in the upper halves of the
         * output, the lower half becomes f + (Z_plus + Z_minus)/2 and the
         * upper half g + iota (Z_plus - Z_minus)/2, where
         * iota (a + iota b) = -b + iota a. */
        Word pr = real[i], pi = imag[i], mr = real[h + i], mi = imag[h + i];
        real[i] = VADD(fr, VHALF(VADD(pr, mr)));
        imag[i] = VADD(fi, VHALF(VADD(pi, mi)));
        real[h + i] = VADD(gr, VHALF(VSUB(mi, pi)));
        imag[h + i] = VADD(gi, VHALF(VSUB(pr, mr)));
    }
    real[0] = imag[0] = VZERO;
    real[h] = VSUB(ap, aq);
    imag[h] = VSUB(VSUB(aw, ap), aq);
}

// Multiply two elements of dimension n by the quasilinear schedule
static FASTCD_FF_UNUSED void FASTCD_FF_NAME(cd)(Word* restrict out, const Word* x,
        const Word* y, size_t n, Word* restrict workspace,
        const Context* restrict ctx) {
    // Backends with a direct flag run the defining recursion on request
#if defined(FASTCD_FF_IS_DIRECT)
    if (FASTCD_FF_IS_DIRECT(ctx)) {
        FASTCD_FF_NAME(direct_values)(out, x, y, n, workspace, ctx);
        return;
    }
#endif
    size_t h = n / 2;
    /* At the one-call root, one kernel call on the halves of x and y computes
     * Z = C(u + iota s, v + iota t) one level down, leaving Re_C(Z) in the
     * lower and Im_C(Z) in the upper half of out, and the loop below forms
     * X cross Y = (Re_C(Z) + f, lambda + g - Im_C(Z)). Below dimension 8 the
     * kernel is zero, so out is cleared instead. */
    if (n >= 8)
        FASTCD_FF_NAME(pair_cross)(out, out + h, x, x + h, y, y + h, h, workspace, ctx);
    else
        for (size_t i = 0; i < n; i++) out[i] = VZERO;
    if (n >= 4) {
        Word g = x[h], d = y[h], sum = VZERO;
        for (size_t i = 1; i < h; i++) {
            FASTCD_FF_NAME(ValueNonrecursive)
            v = FASTCD_FF_NAME(vnonrecursive)(
                    x[i], y[i], x[h + i], y[h + i], g, d, ctx);
            sum = VADD(sum, v.scalar);
            out[i] = VADD(out[i], v.first);
            out[h + i] = VSUB(v.second, out[h + i]);
        }
        out[h] = sum;
    }
    /* Complete the product by the splitting
     * xy = (alpha beta - <X, Y>) + alpha Y + beta X + X cross Y, with
     * alpha = x[0] and beta = y[0]. */
    Word dot = VMUL(x[0], y[0]);
    for (size_t i = 1; i < n; i++) {
        dot = VSUB(dot, VMUL(x[i], y[i]));
        out[i] = VADD(out[i], VADD(VMUL(x[0], y[i]), VMUL(y[0], x[i])));
    }
    out[0] = dot;
}

// Apply the unnormalized Walsh-Hadamard transform of length n in place
static FASTCD_FF_UNUSED void FASTCD_FF_NAME(hadamard)(
        Word* a, size_t n, const Context* restrict ctx) {
    (void)ctx;
    size_t start = 1;
    // Fuse the first three butterfly levels so each eight-value tile stays in
    // registers before the larger widths
    if (n >= 8) {
        for (size_t base = 0; base < n; base += 8) {
            Word a0 = a[base], a1 = a[base + 1], a2 = a[base + 2], a3 = a[base + 3];
            Word a4 = a[base + 4], a5 = a[base + 5], a6 = a[base + 6], a7 = a[base + 7];
            Word b0 = VADD(a0, a1), b1 = VSUB(a0, a1), b2 = VADD(a2, a3),
                 b3 = VSUB(a2, a3);
            Word b4 = VADD(a4, a5), b5 = VSUB(a4, a5), b6 = VADD(a6, a7),
                 b7 = VSUB(a6, a7);
            Word c0 = VADD(b0, b2), c1 = VADD(b1, b3), c2 = VSUB(b0, b2),
                 c3 = VSUB(b1, b3);
            Word c4 = VADD(b4, b6), c5 = VADD(b5, b7), c6 = VSUB(b4, b6),
                 c7 = VSUB(b5, b7);
            a[base] = VADD(c0, c4);
            a[base + 1] = VADD(c1, c5);
            a[base + 2] = VADD(c2, c6);
            a[base + 3] = VADD(c3, c7);
            a[base + 4] = VSUB(c0, c4);
            a[base + 5] = VSUB(c1, c5);
            a[base + 6] = VSUB(c2, c6);
            a[base + 7] = VSUB(c3, c7);
        }
        start = 8;
    }
    for (size_t width = start; width < n; width *= 2)
        for (size_t base = 0; base < n; base += 2 * width)
            for (size_t j = 0; j < width; j++) {
                Word u = a[base + j], v = a[base + width + j];
                a[base + j] = VADD(u, v);
                a[base + width + j] = VSUB(u, v);
            }
}

/* Each operand is a pair of halves of n values, x = (x0, x1) and
 * y = (y0, y1). The sums x0 + x1 and y0 + y1 are multiplied by the unsigned
 * XOR convolution, which adds the product of values i and j of the two
 * factors into value i XOR j of the result. It is computed with three
 * Walsh-Hadamard transforms and VNORMALIZE, which must multiply by 1/n. The
 * differences x0 - x1 and y0 - y1 are multiplied by cd(), and the output
 * halves are half the sum and half the difference of the two products. The
 * workspace holds five arrays of n values, followed by the scratch of cd(). */
// Multiply in the loop schedule, on operands of 2n values
static FASTCD_FF_UNUSED void FASTCD_FF_NAME(loop)(Word* restrict out, const Word* x,
        const Word* y, size_t n, Word* restrict workspace,
        const Context* restrict ctx) {
    Word* c = workspace;
    Word* u = c + n;
    Word* cp = u + n;
    Word* up = cp + n;
    Word* g = up + n;
    Word* scratch = g + n;
    for (size_t i = 0; i < n; i++) {
        c[i] = VADD(x[i], x[n + i]);
        u[i] = VSUB(x[i], x[n + i]);
        cp[i] = VADD(y[i], y[n + i]);
        up[i] = VSUB(y[i], y[n + i]);
    }
    FASTCD_FF_NAME(hadamard)(c, n, ctx);
    FASTCD_FF_NAME(hadamard)(cp, n, ctx);
    for (size_t i = 0; i < n; i++) c[i] = VMUL(c[i], cp[i]);
    FASTCD_FF_NAME(hadamard)(c, n, ctx);
    for (size_t i = 0; i < n; i++) c[i] = VNORMALIZE(c[i]);
    FASTCD_FF_NAME(cd)(g, u, up, n, scratch, ctx);
    for (size_t i = 0; i < n; i++) {
        out[i] = VHALF(VADD(c[i], g[i]));
        out[n + i] = VHALF(VSUB(c[i], g[i]));
    }
}
