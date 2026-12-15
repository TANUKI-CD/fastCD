/*
 * Direct multiplication over F_(p^d) for one fixed degree: the doubling formula
 * evaluated recursively, as in src/direct_impl.h, on coefficients of d
 * canonical residues. finite_instance.h includes this file once per degree,
 * with FASTCD_FF_DEGREE, FASTCD_FF_NAME, and FASTCD_FF_JOIN defined, so it has
 * no include guard.
 */
// Evaluate (a,b)(c,d) = (ac - conjugate(d)b, da + b conjugate(c))
static void FASTCD_FF_NAME(direct)(uint32_t* out, const uint32_t* x, const uint32_t* y,
        size_t n, const FastCDField* f, uint32_t* w) {
    const size_t d = FASTCD_FF_DEGREE;
    if (n <= 4) {
        /*
         * Through dimension 4, output k sums the field products of x_i and
         * y_j over the pairs with i XOR j = k. A term is positive when i or j
         * is 0, negative when i = j, and otherwise positive exactly for the
         * cyclic pairs (1,2), (2,3), and (3,1), from e1 e2 = e3.
         */
        uint32_t product[FASTCD_FF_DEGREE];
        for (size_t k = 0; k < n; k++) {
            for (size_t i = 0; i < n; i++) {
                size_t j = i ^ k;
                int positive = i == 0 || j == 0 || (i != j && i % 3 + 1 == j);
                FASTCD_FF_JOIN(fastcd_ff_product, FASTCD_FF_DEGREE)(product, x + i * d, y + j * d, f);
                if (i == 0)
                    memcpy(out + k * d, product, d * sizeof(uint32_t));
                else if (positive)
                    for (size_t l = 0; l < d; l++)
                        out[k * d + l] = fastcd_ff_add(out[k * d + l], product[l], f);
                else
                    for (size_t l = 0; l < d; l++)
                        out[k * d + l] = fastcd_ff_sub(out[k * d + l], product[l], f);
            }
        }
        return;
    }
    size_t h = n / 2, words = h * d;
    /*
     * Scratch holds one conjugated half, one partial product, and the scratch
     * of the four recursive calls, which run in sequence and share it. The
     * total R(N) = N*d + R(N/2) words stays below 2*N*d.
     */
    uint32_t* temp = w;
    uint32_t* product = w + words;
    uint32_t* child = w + 2 * words;
    // Lower half: ac - conjugate(d)b
    FASTCD_FF_NAME(direct)(out, x, y, h, f, child);
    // Conjugation keeps coordinate 0, the first d words, and negates the rest
    memcpy(temp, y + words, d * sizeof(uint32_t));
    for (size_t i = 1; i < h; i++) fastcd_field_neg(temp + i * d, y + words + i * d, f);
    FASTCD_FF_NAME(direct)(product, temp, x + words, h, f, child);
    for (size_t i = 0; i < words; i++) out[i] = fastcd_ff_sub(out[i], product[i], f);
    // Upper half: da + b conjugate(c), keeping this multiplication order
    FASTCD_FF_NAME(direct)(out + words, y + words, x, h, f, child);
    memcpy(temp, y, d * sizeof(uint32_t));
    for (size_t i = 1; i < h; i++) fastcd_field_neg(temp + i * d, y + i * d, f);
    FASTCD_FF_NAME(direct)(product, x + words, temp, h, f, child);
    for (size_t i = 0; i < words; i++)
        out[words + i] = fastcd_ff_add(out[words + i], product[i], f);
}
