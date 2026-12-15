/*
 * The arithmetic context shared by the two extension modules. _domains_core
 * creates one PyFastCDDomain for each complex or finite-field parent and
 * stores it in a capsule that the parent keeps as _ctx, and _core reads that
 * capsule to run Element arithmetic without leaving C. Both modules are
 * built from one source tree, so they agree on this layout. A context is
 * immutable after construction and every operation allocates its own
 * scratch, so any number of operations may use one context at once. The
 * header also holds the status translations and the zero-divisor message
 * that both modules raise. Include Python.h before this header.
 */

#ifndef PYFASTCD_DOMAIN_H
#define PYFASTCD_DOMAIN_H

#include "fastcd/complex.h"
#include "fastcd/finite.h"

// Name of the capsule that holds the PyFastCDDomain of a parent
#define PYFASTCD_DOMAIN_CAPSULE "pyfastcd.domain"

// Message for a zero quadratic norm in a reciprocal or a zero scalar divisor
#define PYFASTCD_ZERO_DIVISOR_MESSAGE "zero quadratic norm or scalar divisor"

/* The context of a parent of dimension n over a field of degree d, where
 * d = 1 over C and over a prime field. The storage of one element has the
 * trailing axes counted by features, with the extents in shape: (n,) or
 * (n, d) for an algebra, and () or (d,) for a field scalar, whose context
 * has n = 1 and field_scalar set. The size of that storage is bytes, finite
 * distinguishes a finite field from C, and plan holds the finite-field
 * arithmetic. */
typedef struct {
    int finite, field_scalar, features;
    size_t n, d, bytes;
    Py_ssize_t shape[2];
    FastCDPlanFF plan;
} PyFastCDDomain;

// Translate a finite-field status into a Python exception, with the GIL held
static inline int pyfastcd_domain_ff_error(FastCDFFStatus status) {
    if (status == FASTCD_FF_SUCCESS) return 0;
    PyErr_SetString(status == FASTCD_FF_ZERO_NORM             ? PyExc_ZeroDivisionError
                    : status == FASTCD_FF_SIZE_OVERFLOW       ? PyExc_OverflowError
                    : status == FASTCD_FF_INVALID_BASIS_INDEX ? PyExc_IndexError
                                                              : PyExc_ValueError,
            fastcd_ff_status_string(status));
    return -1;
}

// Translate a complex status using the corresponding real-API exceptions
static inline int pyfastcd_domain_complex_error(FastCDStatus status) {
    if (status == FASTCD_SUCCESS) return 0;
    PyErr_SetString(status == FASTCD_ZERO_NORM             ? PyExc_ZeroDivisionError
                    : status == FASTCD_SIZE_OVERFLOW       ? PyExc_OverflowError
                    : status == FASTCD_INVALID_BASIS_INDEX ? PyExc_IndexError
                                                           : PyExc_ValueError,
            fastcd_status_string(status));
    return -1;
}

#endif
