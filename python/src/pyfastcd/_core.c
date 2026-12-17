/*
 * The compiled pyfastcd._core extension. It defines the Element type, which
 * stores the coefficients of one element inline for every parent, and the
 * private entry points through which Algebra and ElementArray run the
 * fastCD kernels over R on single elements and on strided NumPy buffers.
 * Elements over C and finite fields run their arithmetic here as well, with
 * the contexts of _domain.h, in the section "Complex and finite-field
 * elements".
 */

#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "fastcd/fastcd.h"

#include "_domain.h"

/* The same messages are defined in pyfastcd._validation, so an error reads
 * the same whether the C or the Python layer raises it. */
#define PYFASTCD_DIFFERENT_ALGEBRA_MESSAGE "operands belong to different algebras"
#define PYFASTCD_COMPLEX_SCALAR_MESSAGE "complex scalars are not supported"
#define PYFASTCD_MODULAR_POWER_MESSAGE \
    "modular exponentiation is not defined for Cayley-Dickson elements"
#define PYFASTCD_INTEGER_EXPONENT_MESSAGE \
    "Cayley-Dickson powers require an integer exponent"

#define PYFASTCD_STACK_WORKSPACE_LENGTH ((size_t)1024)
#define PYFASTCD_GIL_RELEASE_COUNT ((size_t)32)

_Static_assert(sizeof(double) == 8 && FLT_RADIX == 2
        && DBL_MANT_DIG == 53 && DBL_MAX_EXP == 1024
        && DBL_MIN_EXP == -1021,
        "pyfastcd requires an eight-byte IEC 60559 binary64-compatible double");

typedef struct {
    PyObject_VAR_HEAD
    PyObject* algebra;
    Py_ssize_t buffer_shape;
    Py_ssize_t buffer_stride;
    double coefficients[];
} PyFastCDElement;

/* Complex and finite-field Elements keep this trailer after their
 * coefficients. It describes their storage to the buffer protocol and holds
 * a reference to the context capsule of the parent, so the context that
 * native arithmetic reads lives as long as the element. A real Element has
 * no trailer and exports a stride of 8, so a negative buffer_stride marks
 * the elements that have one. */
typedef struct {
    Py_ssize_t shape[2], strides[2], length;
    int ndim, complex;
    PyObject* context;
    const PyFastCDDomain* domain;
} PyFastCDDomainStorage;

_Static_assert(sizeof(PyFastCDDomainStorage) % sizeof(double) == 0,
        "domain trailer must occupy whole aligned storage units");

// Locate the trailer at the end of a complex or finite-field Element
static PyFastCDDomainStorage* pyfastcd_domain_storage(PyFastCDElement* value) {
    return (PyFastCDDomainStorage*)((unsigned char*)value->coefficients +
            (size_t)Py_SIZE(value) * sizeof(double) - sizeof(PyFastCDDomainStorage));
}

typedef enum {
    PYFASTCD_UNARY_CONJUGATE = 1,
    PYFASTCD_UNARY_IMAG_PART,
    PYFASTCD_UNARY_NORMALIZE,
    PYFASTCD_UNARY_RECIPROCAL,
    PYFASTCD_UNARY_SQUARE
} PyFastCDUnaryOperation;

typedef enum {
    PYFASTCD_BINARY_MULTIPLY = 1,
    PYFASTCD_BINARY_IMAG_CROSS,
    PYFASTCD_BINARY_COMMUTATOR,
    PYFASTCD_BINARY_ANTICOMMUTATOR
} PyFastCDBinaryOperation;

typedef enum {
    PYFASTCD_SCALAR_INNER = 1,
    PYFASTCD_SCALAR_NORM_SQUARED,
    PYFASTCD_SCALAR_NORM
} PyFastCDScalarOperation;

typedef struct {
    double stack[PYFASTCD_STACK_WORKSPACE_LENGTH];
    FastCDWorkspaceF64 value;
    bool heap_allocated;
} PyFastCDWorkspace;

typedef struct {
    uintptr_t first;
    uintptr_t last;
    bool empty;
} PyFastCDBufferSpan;

typedef struct {
    uintptr_t first;
    uintptr_t last;
} PyFastCDBufferInterval;

static PyTypeObject PyFastCDElementType;

// Detect the trailer of a complex or finite-field Element
static int pyfastcd_is_extended(PyObject* o) {
    return PyObject_TypeCheck(o, &PyFastCDElementType) &&
            ((PyFastCDElement*)o)->buffer_stride < 0;
}

// Borrow the Python adapter module for complex and finite-field parents
static PyObject* pyfastcd_domains_module(void) {
    static PyObject* module = NULL;

    // The adapters import this extension, so they load on first use, not at
    // initialization, and the reference is then kept for the process lifetime
    if (module == NULL) module = PyImport_ImportModule("pyfastcd._domains");
    return module;
}

// Pass a slot of a complex or finite-field Element to _domains.element_dispatch
static PyObject* pyfastcd_domain_call(
        const char* name, PyObject* self, PyObject* extra) {
    PyObject* module = pyfastcd_domains_module();
    if (!module) return NULL;
    return PyObject_CallMethod(
            module, "element_dispatch", "sOO", name, self, extra ? extra : Py_None);
}

// Let the adapter select a containing CD parent for mixed field-scalar operands
static PyObject* pyfastcd_domain_binary(
        const char* name, PyObject* left, PyObject* right) {
    PyObject* module = pyfastcd_domains_module();
    if (!module) return NULL;
    return PyObject_CallMethod(module, "element_binary", "sOO", name, left, right);
}

// Pass a slot that takes keywords to _domains.element_keywords
static PyObject* pyfastcd_domain_keywords(
        const char* name, PyObject* self, PyObject* args, PyObject* kwargs) {
    PyObject* module = pyfastcd_domains_module();
    if (!module) return NULL;
    return PyObject_CallMethod(module, "element_keywords", "sOOO", name, self, args,
            kwargs ? kwargs : Py_None);
}

/* ---------- Error and allocation helpers ---------- */

// Translate a fastCD status into the corresponding Python exception
static int pyfastcd_set_status_error(FastCDStatus status) {
    PyObject* exception = PyExc_RuntimeError;

    switch (status) {
        case FASTCD_SUCCESS:
            return 0;
        case FASTCD_INVALID_DIMENSION:
        case FASTCD_INVALID_LEVEL:
        case FASTCD_INVALID_STRIDE:
        case FASTCD_OVERLAPPING_BUFFERS:
        case FASTCD_UNSUPPORTED_ALGORITHM:
        case FASTCD_INVALID_COUNT:
            exception = PyExc_ValueError;
            break;
        case FASTCD_INVALID_BASIS_INDEX:
            exception = PyExc_IndexError;
            break;
        case FASTCD_ZERO_NORM:
            exception = PyExc_ZeroDivisionError;
            break;
        case FASTCD_SIZE_OVERFLOW:
            exception = PyExc_OverflowError;
            break;
        case FASTCD_INSUFFICIENT_WORKSPACE:
        case FASTCD_NULL_POINTER:
            exception = PyExc_RuntimeError;
            break;
        default:
            exception = PyExc_RuntimeError;
            break;
    }
    PyErr_SetString(exception, fastcd_status_string(status));
    return -1;
}

// Validate and convert a Python-sized Cayley-Dickson dimension
static int pyfastcd_dimension_from_ssize(Py_ssize_t value, size_t* dimension) {
    if (dimension == NULL) {
        PyErr_SetString(PyExc_RuntimeError, "internal null dimension pointer");
        return -1;
    }
    if (value <= 0 || (uintmax_t)value > (uintmax_t)SIZE_MAX) {
        PyErr_SetString(PyExc_ValueError,
                "dimension must be a positive power of two");
        return -1;
    }
    *dimension = (size_t)value;
    if (!fastcd_valid_dimension(*dimension)) {
        PyErr_SetString(PyExc_ValueError,
                "dimension must be a positive power of two");
        return -1;
    }
    return 0;
}

// Allocate an element and initialize its parent and buffer metadata
static PyFastCDElement* pyfastcd_element_allocate(PyObject* algebra,
        size_t dimension) {
    PyFastCDElement* result;

    if (algebra == NULL) {
        PyErr_SetString(PyExc_RuntimeError, "element algebra is null");
        return NULL;
    }
    if (dimension > (size_t)PY_SSIZE_T_MAX
            || dimension > ((size_t)PY_SSIZE_T_MAX
                - sizeof(PyFastCDElement)) / sizeof(double)) {
        PyErr_SetString(PyExc_OverflowError,
                "element dimension exceeds Python container limits");
        return NULL;
    }
    result = (PyFastCDElement*)PyFastCDElementType.tp_alloc(
            &PyFastCDElementType, (Py_ssize_t)dimension);
    if (result == NULL) return NULL;
    result->algebra = Py_NewRef(algebra);
    result->buffer_shape = (Py_ssize_t)dimension;
    result->buffer_stride = (Py_ssize_t)sizeof(double);
    return result;
}

static PyFastCDElement* pyfastcd_extended_copy(PyFastCDElement* source);

// Copy an element while retaining its algebra parent
static PyFastCDElement* pyfastcd_element_copy(PyFastCDElement* source) {
    if (pyfastcd_is_extended((PyObject*)source))
        return pyfastcd_extended_copy(source);

    size_t dimension = (size_t)Py_SIZE(source);
    PyFastCDElement* result = pyfastcd_element_allocate(source->algebra,
            dimension);

    if (result == NULL) return NULL;
    memcpy(result->coefficients, source->coefficients,
            dimension * sizeof(double));
    return result;
}

// Allocate stack or heap storage for a requested workspace length
static int pyfastcd_workspace_allocate(PyFastCDWorkspace* workspace,
        size_t length, bool force_heap) {
    if (workspace == NULL) {
        PyErr_SetString(PyExc_RuntimeError, "internal null workspace");
        return -1;
    }
    workspace->heap_allocated = false;
    workspace->value.length = length;
    if (length == 0) {
        workspace->value.data = NULL;
        return 0;
    }
    if (!force_heap && length <= PYFASTCD_STACK_WORKSPACE_LENGTH) {
        workspace->value.data = workspace->stack;
        return 0;
    }
    if (length > SIZE_MAX / sizeof(double)) {
        PyErr_SetString(PyExc_OverflowError, "workspace size overflow");
        return -1;
    }
    workspace->value.data = PyMem_Malloc(length * sizeof(double));
    if (workspace->value.data == NULL) {
        PyErr_NoMemory();
        return -1;
    }
    workspace->heap_allocated = true;
    return 0;
}

// Release heap storage owned by a temporary workspace
static void pyfastcd_workspace_release(PyFastCDWorkspace* workspace) {
    if (workspace != NULL && workspace->heap_allocated) {
        PyMem_Free(workspace->value.data);
        workspace->value.data = NULL;
        workspace->value.length = 0;
        workspace->heap_allocated = false;
    }
}

// Query and allocate workspace for a dimension-dependent operation
static int pyfastcd_workspace_for_query(PyFastCDWorkspace* workspace,
        size_t dimension,
        FastCDStatus (*query)(size_t, size_t*)) {
    size_t length = 0;
    FastCDStatus status = query(dimension, &length);

    if (status != FASTCD_SUCCESS) return pyfastcd_set_status_error(status);
    return pyfastcd_workspace_allocate(workspace, length, false);
}

/* ---------- Multiplication algorithm selection ---------- */

static const FastCDAlgorithm pyfastcd_algorithms[] = {
    FASTCD_ALGORITHM_AUTO,
    FASTCD_ALGORITHM_DIRECT,
    FASTCD_ALGORITHM_CARIOW_CARIOWA,
    FASTCD_ALGORITHM_QUASILINEAR,
    FASTCD_ALGORITHM_OCTONION_RANK44
};

#define PYFASTCD_ALGORITHM_COUNT \
    (sizeof(pyfastcd_algorithms) / sizeof(pyfastcd_algorithms[0]))

// Validate an integer algorithm code received from the Python layer
static int pyfastcd_algorithm_from_code(int code, FastCDAlgorithm* algorithm) {
    for (size_t i = 0; i < PYFASTCD_ALGORITHM_COUNT; i++) {
        if (code == (int)pyfastcd_algorithms[i]) {
            *algorithm = pyfastcd_algorithms[i];
            return 0;
        }
    }
    PyErr_SetString(PyExc_ValueError, "unknown multiplication algorithm code");
    return -1;
}

// Map a public algorithm name onto the matching FastCDAlgorithm value
static int pyfastcd_algorithm_from_name(PyObject* name,
        FastCDAlgorithm* algorithm) {
    const char* text;
    Py_ssize_t length;

    if (!PyUnicode_Check(name)) {
        PyErr_Format(PyExc_TypeError,
                "algorithm must be a str, not %.100s", Py_TYPE(name)->tp_name);
        return -1;
    }
    text = PyUnicode_AsUTF8AndSize(name, &length);
    if (text == NULL) return -1;
    for (size_t i = 0; i < PYFASTCD_ALGORITHM_COUNT; i++) {
        const char* candidate = fastcd_algorithm_string(pyfastcd_algorithms[i]);

        if (strlen(candidate) == (size_t)length
                && memcmp(text, candidate, (size_t)length) == 0) {
            *algorithm = pyfastcd_algorithms[i];
            return 0;
        }
    }
    PyErr_Format(PyExc_ValueError,
            "unknown multiplication algorithm %R; expected one of "
            "'%s', '%s', '%s', or '%s', or '%s' at dimension 8", name,
            fastcd_algorithm_string(FASTCD_ALGORITHM_AUTO),
            fastcd_algorithm_string(FASTCD_ALGORITHM_DIRECT),
            fastcd_algorithm_string(FASTCD_ALGORITHM_CARIOW_CARIOWA),
            fastcd_algorithm_string(FASTCD_ALGORITHM_QUASILINEAR),
            fastcd_algorithm_string(FASTCD_ALGORITHM_OCTONION_RANK44));
    return -1;
}

// Require an algorithm to multiply elements of a validated dimension
static int pyfastcd_require_algorithm_support(FastCDAlgorithm algorithm,
        size_t dimension) {
    if (!fastcd_algorithm_supports_dimension(algorithm, dimension)) {
        PyErr_Format(PyExc_ValueError,
                "multiplication algorithm '%s' does not support dimension %zu",
                fastcd_algorithm_string(algorithm), dimension);
        return -1;
    }
    return 0;
}

// Allocate the workspace required by a selected multiplication algorithm
static int pyfastcd_algorithm_workspace(PyFastCDWorkspace* workspace,
        size_t dimension, FastCDAlgorithm algorithm) {
    size_t length = 0;
    FastCDStatus status = fastcd_mul_algorithm_workspace_size(dimension,
            algorithm, &length);

    if (status != FASTCD_SUCCESS) return pyfastcd_set_status_error(status);
    return pyfastcd_workspace_allocate(workspace, length, false);
}

// Require equal dimensions, and one parent for complex or finite elements
static int pyfastcd_check_same_dimension(const PyFastCDElement* left,
        const PyFastCDElement* right) {
    if (Py_SIZE(left) != Py_SIZE(right) ||
        ((pyfastcd_is_extended((PyObject*)left) || pyfastcd_is_extended((PyObject*)right))
            && left->algebra != right->algebra)) {
        PyErr_SetString(PyExc_ValueError,
                PYFASTCD_DIFFERENT_ALGEBRA_MESSAGE);
        return -1;
    }
    return 0;
}

// Report whether a PEP 3118 format denotes a complex scalar
static bool pyfastcd_complex_buffer_format(const char* format) {
    if (format == NULL) return false;
    if (*format == '@' || *format == '=' || *format == '<'
            || *format == '>' || *format == '!') {
        format++;
    }
    return *format == 'Z';
}

// Report whether a PEP 3118 format denotes one real numeric scalar
static bool pyfastcd_real_numeric_buffer_format(const char* format) {
    const char* real_formats = "?bBhHiIlLqQnNefdg";

    if (format == NULL) return false;
    if (*format == '@' || *format == '=' || *format == '<'
            || *format == '>' || *format == '!') {
        format++;
    }
    return format[0] != '\0' && format[1] == '\0'
        && strchr(real_formats, format[0]) != NULL;
}

// Report whether a PEP 3118 format denotes a native double
static bool pyfastcd_native_double_format(const char* format) {
    const uint16_t one = 1;
    bool little_endian = *(const unsigned char*)&one == 1;

    if (format == NULL) return false;
    if (strcmp(format, "d") == 0 || strcmp(format, "@d") == 0
            || strcmp(format, "=d") == 0) {
        return true;
    }
    return (little_endian && strcmp(format, "<d") == 0)
        || (!little_endian && (strcmp(format, ">d") == 0
            || strcmp(format, "!d") == 0));
}

typedef enum {
    PYFASTCD_NOT_SCALAR = 0,
    PYFASTCD_SCALAR_OBJECT,
    PYFASTCD_SCALAR_INTEGER_BUFFER,
    PYFASTCD_SCALAR_FLOAT_BUFFER,
    PYFASTCD_SCALAR_WIDE_BUFFER
} PyFastCDScalarKind;

// Recognize scalar semantics without rounding the value to binary64
static PyFastCDScalarKind pyfastcd_real_scalar_kind(PyObject* value) {
    Py_buffer view = {0};
    PyFastCDScalarKind kind = PYFASTCD_SCALAR_OBJECT;

    if (PyObject_TypeCheck(value, &PyFastCDElementType)) return 0;
    if (PyComplex_Check(value)) {
        PyErr_SetString(PyExc_TypeError, PYFASTCD_COMPLEX_SCALAR_MESSAGE);
        return 0;
    }
    if (!PyFloat_Check(value) && !PyLong_Check(value)
            && PyObject_GetBuffer(value, &view,
                PyBUF_FORMAT | PyBUF_ND | PyBUF_STRIDES) == 0) {
        bool is_complex = pyfastcd_complex_buffer_format(view.format);
        bool is_real_numeric = pyfastcd_real_numeric_buffer_format(
                view.format);

        if (view.ndim != 0) {
            PyBuffer_Release(&view);
            return 0;
        }
        if (is_complex) {
            PyBuffer_Release(&view);
            PyErr_SetString(PyExc_TypeError, PYFASTCD_COMPLEX_SCALAR_MESSAGE);
            return 0;
        }
        if (!is_real_numeric) {
            PyBuffer_Release(&view);
            PyErr_SetString(PyExc_TypeError,
                    "scalar must have a real numeric dtype");
            return 0;
        }
        const char* format = view.format;
        if (*format == '@' || *format == '=' || *format == '<'
                || *format == '>' || *format == '!') format++;
        if (strchr("efdg", *format) == NULL) {
            kind = PYFASTCD_SCALAR_INTEGER_BUFFER;
        } else {
            kind = view.itemsize <= (Py_ssize_t)sizeof(double)
                ? PYFASTCD_SCALAR_FLOAT_BUFFER : PYFASTCD_SCALAR_WIDE_BUFFER;
        }
        PyBuffer_Release(&view);
    } else if (PyErr_Occurred()) {
        if (PyErr_ExceptionMatches(PyExc_TypeError)
                || PyErr_ExceptionMatches(PyExc_BufferError)) {
            PyErr_Clear();
        } else if (PyErr_ExceptionMatches(PyExc_ValueError)) {
            PyErr_Clear();
            PyErr_SetString(PyExc_TypeError,
                    "scalar must have a real numeric dtype");
            return 0;
        } else {
            return 0;
        }
    }
    PyNumberMethods* number = Py_TYPE(value)->tp_as_number;
    if (number == NULL || (number->nb_float == NULL && number->nb_index == NULL)) {
        return 0;
    }
    return kind;
}

// Convert a recognized scalar for binary64 construction and arithmetic
static int pyfastcd_as_real_scalar(PyObject* value, double* scalar) {
    PyObject* converted;

    if (pyfastcd_real_scalar_kind(value) == PYFASTCD_NOT_SCALAR) return 0;
    converted = PyNumber_Float(value);
    if (converted == NULL) return 0;
    *scalar = PyFloat_AS_DOUBLE(converted);
    Py_DECREF(converted);
    return 1;
}

// Keep exact integer, rational, decimal, and extended-float comparison values
static PyObject* pyfastcd_comparison_scalar(PyObject* value) {
    PyFastCDScalarKind kind = pyfastcd_real_scalar_kind(value);

    if (kind == PYFASTCD_NOT_SCALAR) {
        if (PyErr_Occurred()) return NULL;
        Py_RETURN_NOTIMPLEMENTED;
    }
    if (kind == PYFASTCD_SCALAR_INTEGER_BUFFER) return PyNumber_Long(value);
    if (kind == PYFASTCD_SCALAR_FLOAT_BUFFER) return PyNumber_Float(value);
    return Py_NewRef(value);
}

/* ---------- Element construction ---------- */

// Copy compatible one-dimensional buffer coefficients into an element
static int pyfastcd_copy_buffer_coefficients(PyFastCDElement* element,
        PyObject* source) {
    Py_buffer view;
    size_t dimension = (size_t)Py_SIZE(element);

    if (PyObject_GetBuffer(source, &view,
                PyBUF_FORMAT | PyBUF_ND | PyBUF_STRIDES) < 0) {
        if (PyErr_ExceptionMatches(PyExc_TypeError)
                || PyErr_ExceptionMatches(PyExc_BufferError)) {
            PyErr_Clear();
            return 0;
        }
        return -1;
    }
    if (view.ndim != 1 || view.shape == NULL
            || view.shape[0] != (Py_ssize_t)dimension) {
        PyBuffer_Release(&view);
        PyErr_Format(PyExc_ValueError,
                "coefficient input must have shape (%zu,)", dimension);
        return -1;
    }
    if (pyfastcd_complex_buffer_format(view.format)) {
        PyBuffer_Release(&view);
        PyErr_SetString(PyExc_TypeError,
                "complex coefficients are not supported");
        return -1;
    }
    if (view.itemsize != (Py_ssize_t)sizeof(double)
            || !pyfastcd_native_double_format(view.format)) {
        PyBuffer_Release(&view);
        return 0;
    }
    if (view.strides == NULL) {
        memcpy(element->coefficients, view.buf,
                dimension * sizeof(double));
    } else {
        const char* pointer = (const char*)view.buf;
        for (size_t i = 0; i < dimension; i++) {
            memcpy(&element->coefficients[i], pointer,
                    sizeof(double));
            pointer += view.strides[0];
        }
    }
    PyBuffer_Release(&view);
    return 1;
}

// Convert a stable snapshot of a coefficient sequence into an element
static int pyfastcd_copy_sequence_coefficients(PyFastCDElement* element,
        PyObject* source) {
    PyObject* sequence;
    size_t dimension = (size_t)Py_SIZE(element);

    if (PyUnicode_Check(source) || PyBytes_Check(source)
            || PyByteArray_Check(source)) {
        PyErr_SetString(PyExc_TypeError,
                "coefficients must be real numeric values");
        return -1;
    }
    /* The input must define the coordinate order, as sequences and iterators
     * do, since a set, mapping, or other unordered iterable would silently
     * assign coordinates in hash order. */
    if (!PySequence_Check(source) && !PyIter_Check(source)) {
        PyErr_SetString(PyExc_TypeError,
                "coefficients must be a sequence, iterator, or buffer");
        return -1;
    }
    // Conversions may call Python and mutate source, so a tuple holds stable
    // references to every coefficient for the whole conversion loop
    sequence = PySequence_Tuple(source);
    if (sequence == NULL) return -1;
    if (PyTuple_GET_SIZE(sequence) != (Py_ssize_t)dimension) {
        Py_DECREF(sequence);
        PyErr_Format(PyExc_ValueError,
                "coefficient input must contain exactly %zu values",
                dimension);
        return -1;
    }
    for (size_t i = 0; i < dimension; i++) {
        PyObject* item = PyTuple_GET_ITEM(sequence, (Py_ssize_t)i);
        double value;
        int is_scalar = pyfastcd_as_real_scalar(item, &value);

        if (!is_scalar) {
            Py_DECREF(sequence);
            if (!PyErr_Occurred()) {
                PyErr_SetString(PyExc_TypeError,
                        "coefficients must be real numeric values");
            }
            return -1;
        }
        element->coefficients[i] = value;
    }
    Py_DECREF(sequence);
    return 0;
}

// Construct an element from another element, a buffer, or a sequence
static PyObject* pyfastcd_element_from_object(PyObject* Py_UNUSED(module),
        PyObject* args) {
    PyObject* algebra;
    PyObject* source;
    Py_ssize_t dimension_value;
    size_t dimension;
    PyFastCDElement* result;
    int buffer_result;

    if (!PyArg_ParseTuple(args, "OnO:_element",
                &algebra, &dimension_value, &source)) {
        return NULL;
    }
    if (pyfastcd_dimension_from_ssize(dimension_value, &dimension) < 0) {
        return NULL;
    }
    if (PyObject_TypeCheck(source, &PyFastCDElementType)) {
        PyFastCDElement* other = (PyFastCDElement*)source;
        if ((size_t)Py_SIZE(other) != dimension) {
            PyErr_SetString(PyExc_ValueError,
                    PYFASTCD_DIFFERENT_ALGEBRA_MESSAGE);
            return NULL;
        }
        result = pyfastcd_element_allocate(algebra, dimension);
        if (result == NULL) return NULL;
        memcpy(result->coefficients, other->coefficients,
                dimension * sizeof(double));
        return (PyObject*)result;
    }

    {
        double scalar;
        int is_scalar = pyfastcd_as_real_scalar(source, &scalar);
        FastCDStatus status;

        if (!is_scalar && PyErr_Occurred()) return NULL;
        if (is_scalar) {
            result = pyfastcd_element_allocate(algebra, dimension);
            if (result == NULL) return NULL;
            status = fastcd_scalar_f64(result->coefficients, dimension,
                    scalar);
            if (status != FASTCD_SUCCESS) {
                Py_DECREF(result);
                pyfastcd_set_status_error(status);
                return NULL;
            }
            return (PyObject*)result;
        }
    }

    result = pyfastcd_element_allocate(algebra, dimension);
    if (result == NULL) return NULL;
    buffer_result = pyfastcd_copy_buffer_coefficients(result, source);
    if (buffer_result < 0) {
        Py_DECREF(result);
        return NULL;
    }
    if (buffer_result == 0
            && pyfastcd_copy_sequence_coefficients(result, source) < 0) {
        Py_DECREF(result);
        return NULL;
    }
    return (PyObject*)result;
}

// Construct an element whose only nonzero coefficient is a real scalar
static PyObject* pyfastcd_scalar_element(PyObject* Py_UNUSED(module),
        PyObject* args) {
    PyObject* algebra;
    Py_ssize_t dimension_value;
    double scalar;
    size_t dimension;
    PyFastCDElement* result;
    FastCDStatus status;

    if (!PyArg_ParseTuple(args, "Ond:_scalar",
                &algebra, &dimension_value, &scalar)) {
        return NULL;
    }
    if (pyfastcd_dimension_from_ssize(dimension_value, &dimension) < 0) {
        return NULL;
    }
    result = pyfastcd_element_allocate(algebra, dimension);
    if (result == NULL) return NULL;
    status = fastcd_scalar_f64(result->coefficients, dimension, scalar);
    if (status != FASTCD_SUCCESS) {
        Py_DECREF(result);
        pyfastcd_set_status_error(status);
        return NULL;
    }
    return (PyObject*)result;
}

// Construct one standard-basis element for a validated algebra dimension
static PyObject* pyfastcd_basis_element(PyObject* Py_UNUSED(module),
        PyObject* args) {
    PyObject* algebra;
    Py_ssize_t dimension_value;
    Py_ssize_t index_value;
    size_t dimension;
    PyFastCDElement* result;
    FastCDStatus status;

    if (!PyArg_ParseTuple(args, "Onn:_basis",
                &algebra, &dimension_value, &index_value)) {
        return NULL;
    }
    if (pyfastcd_dimension_from_ssize(dimension_value, &dimension) < 0) {
        return NULL;
    }
    if (index_value < 0 || (size_t)index_value >= dimension) {
        PyErr_SetString(PyExc_IndexError, "basis index is out of range");
        return NULL;
    }
    result = pyfastcd_element_allocate(algebra, dimension);
    if (result == NULL) return NULL;
    status = fastcd_basis_f64(result->coefficients, dimension,
            (size_t)index_value);
    if (status != FASTCD_SUCCESS) {
        Py_DECREF(result);
        pyfastcd_set_status_error(status);
        return NULL;
    }
    return (PyObject*)result;
}

/* ---------- Complex and finite-field elements ---------- */

/* Elements over C and finite fields store their coefficients inline, like
 * real ones, and their trailer holds the arithmetic context of their parent,
 * so the functions below run arithmetic without calling Python. They handle
 * operands of one parent, an element combined with a scalar of its
 * coefficient field or with a builtin int, float, or complex that the field
 * accepts, equality within one parent, hashing, integer indexing, and
 * integer powers. Every other case is passed, with the name of its slot, to
 * the adapters in pyfastcd._domains, which coerce operands and choose the
 * parent of a mixed operation. Because an Element is immutable and its
 * constructor reduces finite-field residues, these paths need none of the
 * layout and residue checks that array storage requires. */

// Attribute names of the private parent slots read by native operations
static PyObject* pyfastcd_context_name;
static PyObject* pyfastcd_field_name;

// One coefficient-field scalar in native storage
typedef union {
    uint32_t words[FASTCD_FF_MAX_DEGREE];
    FastCDComplexF64 complex;
} PyFastCDDomainScalar;

// Scratch for one element operation, on the stack when it is small enough
typedef struct {
    union {
        double doubles[PYFASTCD_STACK_WORKSPACE_LENGTH];
        uint32_t words[2 * PYFASTCD_STACK_WORKSPACE_LENGTH];
    } stack;
    void* data;
    size_t length;
    bool heap_allocated;
} PyFastCDDomainWorkspace;

// Return the arithmetic context stored with a complex or finite-field element
static const PyFastCDDomain* pyfastcd_element_domain(PyFastCDElement* element) {
    return pyfastcd_domain_storage(element)->domain;
}

// View the storage of a finite-field element as its residue words
static uint32_t* pyfastcd_element_words(PyFastCDElement* element) {
    return (uint32_t*)(void*)element->coefficients;
}

// Return a new reference to a parent's context capsule and borrow its context
static const PyFastCDDomain* pyfastcd_parent_domain(PyObject* parent,
        PyObject** context) {
    const PyFastCDDomain* domain;

    *context = PyObject_GetAttr(parent, pyfastcd_context_name);
    if (*context == NULL) return NULL;
    domain = PyCapsule_GetPointer(*context, PYFASTCD_DOMAIN_CAPSULE);
    if (domain == NULL) Py_CLEAR(*context);
    return domain;
}

// Allocate zero-filled storage for one element of a complex or finite parent
static PyFastCDElement* pyfastcd_extended_allocate(PyObject* parent,
        PyObject* context, const PyFastCDDomain* domain) {
    size_t item = domain->finite ? sizeof(uint32_t) : sizeof(FastCDComplexF64);
    // Round coefficient bytes up to double alignment, then reserve the trailer
    // inside the same variable allocation
    size_t units = (domain->bytes + sizeof(double) - 1) / sizeof(double)
        + sizeof(PyFastCDDomainStorage) / sizeof(double);
    PyFastCDElement* element = pyfastcd_element_allocate(parent, units);
    PyFastCDDomainStorage* storage;
    Py_ssize_t stride = (Py_ssize_t)item;

    if (element == NULL) return NULL;
    storage = pyfastcd_domain_storage(element);
    storage->ndim = domain->features;
    storage->complex = !domain->finite;
    storage->length = (Py_ssize_t)domain->bytes;
    for (int axis = domain->features - 1; axis >= 0; axis--) {
        storage->shape[axis] = domain->shape[axis];
        storage->strides[axis] = stride;
        stride *= domain->shape[axis];
    }
    storage->context = Py_NewRef(context);
    storage->domain = domain;
    // Publish the domain marker only after the trailer is complete
    element->buffer_stride = -1;
    return element;
}

// Allocate an element with the parent and context of an existing element
static PyFastCDElement* pyfastcd_extended_like(PyFastCDElement* source) {
    PyFastCDDomainStorage* storage = pyfastcd_domain_storage(source);

    return pyfastcd_extended_allocate(source->algebra, storage->context,
            storage->domain);
}

// Allocate an element of the coefficient field of a finite-field element
static PyFastCDElement* pyfastcd_field_allocate(PyFastCDElement* source) {
    const PyFastCDDomain* domain = pyfastcd_element_domain(source);
    const PyFastCDDomain* field_domain;
    PyFastCDElement* result;
    PyObject* field;
    PyObject* context;

    // A field scalar is its own coefficient, with its own parent
    if (domain->field_scalar) return pyfastcd_extended_like(source);
    field = PyObject_GetAttr(source->algebra, pyfastcd_field_name);
    if (field == NULL) return NULL;
    field_domain = pyfastcd_parent_domain(field, &context);
    if (field_domain == NULL) {
        Py_DECREF(field);
        return NULL;
    }
    result = pyfastcd_extended_allocate(field, context, field_domain);
    Py_DECREF(context);
    Py_DECREF(field);
    return result;
}

// Size scratch for one operation of a complex or finite-field context
static int pyfastcd_domain_workspace(PyFastCDDomainWorkspace* workspace,
        const PyFastCDDomain* domain, FastCDOperation operation) {
    size_t item = domain->finite ? sizeof(uint32_t) : sizeof(double);
    size_t length = 0;

    if (domain->finite) {
        if (pyfastcd_domain_ff_error(fastcd_apply_workspace_size_ff(
                        &domain->plan, operation, &length)) < 0) {
            return -1;
        }
    } else if (pyfastcd_domain_complex_error(fastcd_workspace_size_c128(
                    domain->n, operation, &length)) < 0) {
        return -1;
    }
    workspace->length = length;
    workspace->heap_allocated = false;
    workspace->data = length == 0 ? NULL : (void*)&workspace->stack;
    if (length > sizeof(workspace->stack) / item) {
        if (length > SIZE_MAX / item) {
            PyErr_SetString(PyExc_OverflowError, "workspace size overflow");
            return -1;
        }
        workspace->data = PyMem_Malloc(length * item);
        if (workspace->data == NULL) {
            PyErr_NoMemory();
            return -1;
        }
        workspace->heap_allocated = true;
    }
    return 0;
}

// Run one operation on elements of a complex or finite-field context
static int pyfastcd_domain_run(const PyFastCDDomain* domain,
        FastCDOperation operation, void* out, const void* x, const void* y,
        const void* z, FastCDAlgorithm algorithm, size_t basis_index) {
    PyFastCDDomainWorkspace workspace;
    int result;

    if (pyfastcd_domain_workspace(&workspace, domain, operation) < 0) {
        return -1;
    }
    if (domain->finite) {
        result = pyfastcd_domain_ff_error(fastcd_apply_ff((uint32_t*)out,
                    (const uint32_t*)x, (const uint32_t*)y,
                    (const uint32_t*)z, &domain->plan, operation,
                    basis_index, algorithm, (uint32_t*)workspace.data,
                    workspace.length));
    } else {
        FastCDWorkspaceF64 scratch = {(double*)workspace.data,
            workspace.length};

        result = pyfastcd_domain_complex_error(fastcd_apply_c128(
                    (FastCDComplexF64*)out, (const FastCDComplexF64*)x,
                    (const FastCDComplexF64*)y, (const FastCDComplexF64*)z,
                    domain->n, operation, basis_index, algorithm, &scratch));
    }
    if (workspace.heap_allocated) PyMem_Free(workspace.data);
    return result;
}

// Reject a zero scalar divisor, or a zero quadratic norm when scalar is NULL
static int pyfastcd_domain_require_denominator(const PyFastCDDomain* domain,
        const void* x, const PyFastCDDomainScalar* scalar) {
    PyFastCDDomainScalar value;
    bool is_zero = true;

    if (scalar != NULL) {
        value = *scalar;
    } else if (pyfastcd_domain_run(domain, FASTCD_OP_QUADRATIC_NORM, &value,
                x, NULL, NULL, FASTCD_ALGORITHM_AUTO, 0) < 0) {
        return -1;
    }
    if (domain->finite) {
        for (size_t i = 0; i < domain->d; i++) {
            if (value.words[i] != 0) is_zero = false;
        }
    } else {
        is_zero = value.complex.real == 0 && value.complex.imag == 0;
    }
    if (is_zero) {
        PyErr_SetString(PyExc_ZeroDivisionError,
                PYFASTCD_ZERO_DIVISOR_MESSAGE);
        return -1;
    }
    return 0;
}

// Apply a kernel operation to elements of one complex or finite-field parent
static PyObject* pyfastcd_extended_apply(FastCDOperation operation,
        PyFastCDElement* x, PyFastCDElement* y, PyFastCDElement* z,
        FastCDAlgorithm algorithm, size_t basis_index) {
    const PyFastCDDomain* domain = pyfastcd_element_domain(x);
    PyFastCDElement* result;

    if (operation == FASTCD_OP_INNER
            || operation == FASTCD_OP_QUADRATIC_NORM) {
        // Complex reductions return a Python complex, and finite reductions an
        // element of the coefficient field
        if (!domain->finite) {
            FastCDComplexF64 value;

            if (pyfastcd_domain_run(domain, operation, &value,
                        x->coefficients, y ? y->coefficients : NULL, NULL,
                        algorithm, basis_index) < 0) {
                return NULL;
            }
            return PyComplex_FromDoubles(value.real, value.imag);
        }
        result = pyfastcd_field_allocate(x);
    } else {
        // Nonzero elements can have zero quadratic norm over these fields
        if (operation == FASTCD_OP_RECIPROCAL
                && pyfastcd_domain_require_denominator(domain,
                    x->coefficients, NULL) < 0) {
            return NULL;
        }
        result = pyfastcd_extended_like(x);
    }
    if (result == NULL) return NULL;
    if (pyfastcd_domain_run(domain, operation, result->coefficients,
                x->coefficients, y ? y->coefficients : NULL,
                z ? z->coefficients : NULL, algorithm, basis_index) < 0) {
        Py_DECREF(result);
        return NULL;
    }
    return (PyObject*)result;
}

// Scale or divide every coefficient of an element by one field scalar
static PyObject* pyfastcd_extended_scale(FastCDOperation operation,
        PyFastCDElement* x, const PyFastCDDomainScalar* scalar) {
    const PyFastCDDomain* domain = pyfastcd_element_domain(x);
    PyFastCDElement* result;

    if (operation == FASTCD_OP_DIVIDE
            && pyfastcd_domain_require_denominator(domain, NULL, scalar) < 0) {
        return NULL;
    }
    result = pyfastcd_extended_like(x);
    if (result == NULL) return NULL;
    if (pyfastcd_domain_run(domain, operation, result->coefficients,
                x->coefficients, scalar, NULL, FASTCD_ALGORITHM_AUTO, 0) < 0) {
        Py_DECREF(result);
        return NULL;
    }
    return (PyObject*)result;
}

// Add or subtract a field scalar embedded in coordinate zero
static PyObject* pyfastcd_extended_shift(FastCDOperation operation,
        PyFastCDElement* x, const PyFastCDDomainScalar* scalar,
        bool scalar_on_left) {
    const PyFastCDDomain* domain = pyfastcd_element_domain(x);
    size_t item = domain->finite ? sizeof(uint32_t) : sizeof(FastCDComplexF64);
    PyFastCDElement* result = pyfastcd_extended_like(x);

    if (result == NULL) return NULL;
    /* The new storage is zero, so writing the scalar into coordinate zero
     * embeds it as an element. The kernel then combines it with x in place,
     * which addition and subtraction allow, and because the kernel processes
     * every coordinate, signed zeros and rounding match the same operation
     * on two elements. */
    memcpy(result->coefficients, scalar, domain->d * item);
    if (pyfastcd_domain_run(domain, operation, result->coefficients,
                scalar_on_left ? result->coefficients : x->coefficients,
                scalar_on_left ? x->coefficients : result->coefficients,
                NULL, FASTCD_ALGORITHM_AUTO, 0) < 0) {
        Py_DECREF(result);
        return NULL;
    }
    return (PyObject*)result;
}

// Report whether two finite contexts have the same field presentation
static bool pyfastcd_same_field(const PyFastCDDomain* left,
        const PyFastCDDomain* right) {
    const FastCDField* a = &left->plan.field;
    const FastCDField* b = &right->plan.field;

    // Fields are cached by characteristic and modulus, so equal presentations
    // identify one FiniteField object
    return a->prime == b->prime && a->degree == b->degree
        && memcmp(a->modulus, b->modulus,
                (a->degree + 1) * sizeof(uint32_t)) == 0;
}

// Read a scalar of an exact builtin type; other values use the adapters
static bool pyfastcd_builtin_scalar(const PyFastCDDomain* domain,
        PyObject* value, PyFastCDDomainScalar* scalar) {
    memset(scalar, 0, sizeof(*scalar));
    if (domain->finite) {
        long long prime = (long long)domain->plan.field.prime;
        long long residue;
        int overflow;

        // Integers embed in the prime subfield, reduced to a canonical residue
        if (!PyLong_CheckExact(value) && !PyBool_Check(value)) return false;
        residue = PyLong_AsLongLongAndOverflow(value, &overflow);
        if (overflow != 0) return false;
        residue %= prime;
        scalar->words[0] = (uint32_t)(residue < 0 ? residue + prime : residue);
        return true;
    }
    if (PyFloat_CheckExact(value)) {
        scalar->complex.real = PyFloat_AS_DOUBLE(value);
        return true;
    }
    if (PyComplex_CheckExact(value)) {
        scalar->complex.real = PyComplex_RealAsDouble(value);
        scalar->complex.imag = PyComplex_ImagAsDouble(value);
        return true;
    }
    if (PyLong_CheckExact(value) || PyBool_Check(value)) {
        double converted = PyLong_AsDouble(value);

        // An integer beyond binary64 range is reported by the adapters
        if (converted == -1.0 && PyErr_Occurred()) {
            PyErr_Clear();
            return false;
        }
        scalar->complex.real = converted;
        return true;
    }
    return false;
}

/* Run a binary operator natively when its operands are two elements of one
 * parent, a finite-field scalar and an element of an algebra over the same
 * field, or an element and a builtin scalar that pyfastcd_builtin_scalar
 * reads; division runs here only when an element is divided by a scalar.
 * Return false, with no exception set, when the Python adapters must handle
 * the pair instead; otherwise *result holds the outcome, which is NULL when
 * an exception is set. */
static bool pyfastcd_extended_operator(FastCDOperation operation,
        PyObject* left_object, PyObject* right_object, PyObject** result) {
    bool left_extended = pyfastcd_is_extended(left_object);
    bool right_extended = pyfastcd_is_extended(right_object);
    PyFastCDElement* element;
    PyFastCDDomainScalar scalar;
    bool scalar_on_left;

    if (left_extended && right_extended) {
        PyFastCDElement* left = (PyFastCDElement*)left_object;
        PyFastCDElement* right = (PyFastCDElement*)right_object;
        const PyFastCDDomain* left_domain = pyfastcd_element_domain(left);
        const PyFastCDDomain* right_domain = pyfastcd_element_domain(right);

        if (left->algebra == right->algebra) {
            if (operation == FASTCD_OP_ADD
                    || operation == FASTCD_OP_SUBTRACT) {
                *result = pyfastcd_extended_apply(operation, left, right,
                        NULL, FASTCD_ALGORITHM_AUTO, 0);
                return true;
            }
            if (!left_domain->field_scalar) {
                // Division by a complete Cayley-Dickson element is undefined
                if (operation != FASTCD_OP_MULTIPLY) return false;
                *result = pyfastcd_extended_apply(operation, left, right,
                        NULL, FASTCD_ALGORITHM_AUTO, 0);
                return true;
            }
            // Field scalars multiply and divide as coefficients
            memcpy(&scalar, right->coefficients, right_domain->bytes);
            *result = pyfastcd_extended_scale(
                    operation == FASTCD_OP_MULTIPLY ? FASTCD_OP_SCALE
                        : FASTCD_OP_DIVIDE, left, &scalar);
            return true;
        }
        // A scalar of the coefficient field combines with a containing element
        if (!left_domain->finite || !right_domain->finite
                || left_domain->field_scalar == right_domain->field_scalar
                || !pyfastcd_same_field(left_domain, right_domain)) {
            return false;
        }
        scalar_on_left = left_domain->field_scalar;
        element = scalar_on_left ? right : left;
        memcpy(&scalar, (scalar_on_left ? left : right)->coefficients,
                (scalar_on_left ? left_domain : right_domain)->bytes);
    } else {
        scalar_on_left = right_extended;
        element = (PyFastCDElement*)(scalar_on_left ? right_object
                : left_object);
        if (!pyfastcd_builtin_scalar(pyfastcd_element_domain(element),
                    scalar_on_left ? left_object : right_object, &scalar)) {
            return false;
        }
    }
    switch (operation) {
        case FASTCD_OP_MULTIPLY:
            *result = pyfastcd_extended_scale(FASTCD_OP_SCALE, element,
                    &scalar);
            return true;
        case FASTCD_OP_DIVIDE:
            // A scalar dividend is converted by the adapters
            if (scalar_on_left) return false;
            *result = pyfastcd_extended_scale(FASTCD_OP_DIVIDE, element,
                    &scalar);
            return true;
        default:
            *result = pyfastcd_extended_shift(operation, element, &scalar,
                    scalar_on_left);
            return true;
    }
}

// Report whether all operands are complex or finite elements of one parent
static bool pyfastcd_same_extended_parent(PyObject* x, PyObject* y,
        PyObject* z) {
    if (!pyfastcd_is_extended(x)) return false;
    if (y != NULL && (!pyfastcd_is_extended(y)
                || ((PyFastCDElement*)y)->algebra
                    != ((PyFastCDElement*)x)->algebra)) {
        return false;
    }
    return z == NULL || (pyfastcd_is_extended(z)
            && ((PyFastCDElement*)z)->algebra
                == ((PyFastCDElement*)x)->algebra);
}

// Apply an operation to same-parent operands, or return NULL without an error
static PyObject* pyfastcd_extended_method(FastCDOperation operation,
        PyObject* x, PyObject* y, PyObject* z) {
    if (!pyfastcd_same_extended_parent(x, y, z)) return NULL;
    return pyfastcd_extended_apply(operation, (PyFastCDElement*)x,
            (PyFastCDElement*)y, (PyFastCDElement*)z, FASTCD_ALGORITHM_AUTO,
            0);
}

// Copy a complex or finite-field element
static PyFastCDElement* pyfastcd_extended_copy(PyFastCDElement* source) {
    PyFastCDElement* result = pyfastcd_extended_like(source);

    if (result == NULL) return NULL;
    memcpy(result->coefficients, source->coefficients,
            pyfastcd_element_domain(source)->bytes);
    return result;
}

// Return one coefficient of a complex or finite-field element
static PyObject* pyfastcd_extended_coefficient(PyFastCDElement* element,
        size_t index) {
    const PyFastCDDomain* domain = pyfastcd_element_domain(element);
    PyFastCDElement* result;

    if (!domain->finite) {
        const FastCDComplexF64* values
            = (const FastCDComplexF64*)element->coefficients;

        return PyComplex_FromDoubles(values[index].real, values[index].imag);
    }
    result = pyfastcd_field_allocate(element);
    if (result == NULL) return NULL;
    memcpy(result->coefficients,
            pyfastcd_element_words(element) + index * domain->d,
            domain->d * sizeof(uint32_t));
    return (PyObject*)result;
}

// Compare two complex or finite-field elements of one parent exactly
static bool pyfastcd_extended_equal(PyFastCDElement* left,
        PyFastCDElement* right) {
    const PyFastCDDomain* domain = pyfastcd_element_domain(left);

    if (domain->finite) {
        return memcmp(left->coefficients, right->coefficients,
                domain->bytes) == 0;
    }
    // Compare values, so that NaN differs from itself and zeros of either
    // sign agree
    for (size_t i = 0; i < 2 * domain->n; i++) {
        if (!(left->coefficients[i] == right->coefficients[i])) return false;
    }
    return true;
}

// Report whether any coefficient of a complex or finite element is nonzero
static bool pyfastcd_extended_nonzero(PyFastCDElement* element) {
    const PyFastCDDomain* domain = pyfastcd_element_domain(element);

    if (domain->finite) {
        const uint32_t* words = pyfastcd_element_words(element);

        for (size_t i = 0; i < domain->n * domain->d; i++) {
            if (words[i] != 0) return true;
        }
        return false;
    }
    for (size_t i = 0; i < 2 * domain->n; i++) {
        if (element->coefficients[i] != 0.0) return true;
    }
    return false;
}

/* Raise a complex or finite-field element to an integer power by repeated
 * squaring, after taking the reciprocal for a negative exponent. Starting
 * from the identity, the accumulator is multiplied on the right by
 * x**(2**k) for each bit k set in the exponent, from the lowest, so x**3 is
 * (1 * x) * x.square(). _domains._power uses the same order, so the power
 * of an Element and of an array agree bit for bit even where the grouping
 * changes the rounding over C. */
static PyObject* pyfastcd_extended_power(PyFastCDElement* value,
        long long exponent) {
    const PyFastCDDomain* domain = pyfastcd_element_domain(value);
    PyFastCDElement* result;
    PyObject* base;
    PyObject* next;

    if (exponent < 0) {
        base = pyfastcd_extended_apply(FASTCD_OP_RECIPROCAL, value, NULL,
                NULL, FASTCD_ALGORITHM_AUTO, 0);
        if (base == NULL) return NULL;
        exponent = -exponent;
    } else {
        base = Py_NewRef((PyObject*)value);
    }
    if (exponent == 1 || exponent == 2) {
        next = exponent == 1
            ? (PyObject*)pyfastcd_extended_copy((PyFastCDElement*)base)
            : pyfastcd_extended_apply(FASTCD_OP_SQUARE,
                    (PyFastCDElement*)base, NULL, NULL,
                    FASTCD_ALGORITHM_AUTO, 0);
        Py_DECREF(base);
        return next;
    }
    result = pyfastcd_extended_like(value);
    if (result == NULL) {
        Py_DECREF(base);
        return NULL;
    }
    // New storage is zero, so setting coordinate zero gives the identity
    if (domain->finite) {
        pyfastcd_element_words(result)[0] = 1;
    } else {
        result->coefficients[0] = 1.0;
    }
    while (exponent != 0) {
        if ((exponent & 1) != 0) {
            if (domain->field_scalar) {
                PyFastCDDomainScalar scalar;

                memcpy(&scalar, ((PyFastCDElement*)base)->coefficients,
                        domain->bytes);
                next = pyfastcd_extended_scale(FASTCD_OP_SCALE, result,
                        &scalar);
            } else {
                next = pyfastcd_extended_apply(FASTCD_OP_MULTIPLY, result,
                        (PyFastCDElement*)base, NULL, FASTCD_ALGORITHM_AUTO,
                        0);
            }
            Py_DECREF(result);
            result = (PyFastCDElement*)next;
            if (result == NULL) break;
        }
        exponent >>= 1;
        if (exponent != 0) {
            next = pyfastcd_extended_apply(FASTCD_OP_SQUARE,
                    (PyFastCDElement*)base, NULL, NULL,
                    FASTCD_ALGORITHM_AUTO, 0);
            Py_DECREF(base);
            base = next;
            if (base == NULL) {
                Py_DECREF(result);
                return NULL;
            }
        }
    }
    Py_DECREF(base);
    return (PyObject*)result;
}

// Hash a key and release it; a NULL key reports a pending exception
static Py_hash_t pyfastcd_hash_key(PyObject* key) {
    Py_hash_t result;

    if (key == NULL) return -1;
    result = PyObject_Hash(key);
    Py_DECREF(key);
    return result;
}

// Build a tuple of the first count coefficient words or complex values
static PyObject* pyfastcd_extended_tuple(PyFastCDElement* element,
        size_t count) {
    const PyFastCDDomain* domain = pyfastcd_element_domain(element);
    PyObject* tuple = PyTuple_New((Py_ssize_t)count);

    if (tuple == NULL) return NULL;
    for (size_t i = 0; i < count; i++) {
        PyObject* item = domain->finite
            ? PyLong_FromUnsignedLong(pyfastcd_element_words(element)[i])
            : PyComplex_FromDoubles(element->coefficients[2 * i],
                    element->coefficients[2 * i + 1]);

        if (item == NULL) {
            Py_DECREF(tuple);
            return NULL;
        }
        PyTuple_SET_ITEM(tuple, (Py_ssize_t)i, item);
    }
    return tuple;
}

/* Hash a complex or finite-field element consistently with equality. An
 * element that embeds a coefficient scalar hashes like that scalar: a
 * complex number, an integer of the prime subfield, or otherwise a scalar of
 * the coefficient field. Every other element hashes its parent together with
 * its coefficients. */
static Py_hash_t pyfastcd_extended_hash(PyFastCDElement* self) {
    const PyFastCDDomain* domain = pyfastcd_element_domain(self);
    size_t count = domain->finite ? domain->n * domain->d : domain->n;
    PyObject* parent = self->algebra;
    PyObject* field = NULL;
    PyObject* values;
    bool scalar = true;
    bool pure = true;
    Py_hash_t result;

    if (!domain->finite) {
        for (size_t i = 0; i < 2 * domain->n; i++) {
            /* NaN never compares equal, so any fixed value is consistent
             * with equality, while a fresh complex number would hash by
             * identity and change between calls. */
            if (isnan(self->coefficients[i])) return (Py_hash_t)domain->n;
            if (i >= 2 && self->coefficients[i] != 0.0) pure = false;
        }
        if (pure) {
            return pyfastcd_hash_key(PyComplex_FromDoubles(
                        self->coefficients[0], self->coefficients[1]));
        }
    } else {
        const uint32_t* words = pyfastcd_element_words(self);

        for (size_t i = domain->d; i < count; i++) {
            if (words[i] != 0) scalar = false;
        }
        if (scalar) {
            // The element equals a scalar of its coefficient field
            count = domain->d;
            if (!domain->field_scalar) {
                field = PyObject_GetAttr(self->algebra, pyfastcd_field_name);
                if (field == NULL) return -1;
                parent = field;
            }
        }
        for (size_t i = 1; i < count; i++) {
            if (words[i] != 0) pure = false;
        }
        if (pure) {
            Py_XDECREF(field);
            return pyfastcd_hash_key(PyLong_FromUnsignedLong(words[0]));
        }
    }
    values = pyfastcd_extended_tuple(self, count);
    if (values == NULL) {
        Py_XDECREF(field);
        return -1;
    }
    result = pyfastcd_hash_key(PyTuple_Pack(2, parent, values));
    Py_DECREF(values);
    Py_XDECREF(field);
    return result;
}

// Construct an element of a complex or finite-field parent from its bytes
static PyObject* pyfastcd_extended_element(PyObject* Py_UNUSED(module),
        PyObject* args) {
    PyObject* parent;
    PyObject* payload;
    PyObject* context;
    const PyFastCDDomain* domain;
    PyFastCDElement* element;
    Py_buffer view;

    if (!PyArg_ParseTuple(args, "OO:_extended_element", &parent, &payload)) {
        return NULL;
    }
    domain = pyfastcd_parent_domain(parent, &context);
    if (domain == NULL) return NULL;
    if (PyObject_GetBuffer(payload, &view, PyBUF_C_CONTIGUOUS) < 0) {
        Py_DECREF(context);
        return NULL;
    }
    if ((size_t)view.len != domain->bytes) {
        PyBuffer_Release(&view);
        Py_DECREF(context);
        PyErr_SetString(PyExc_ValueError, "coefficient byte length mismatch");
        return NULL;
    }
    element = pyfastcd_extended_allocate(parent, context, domain);
    Py_DECREF(context);
    if (element == NULL) {
        PyBuffer_Release(&view);
        return NULL;
    }
    memcpy(element->coefficients, view.buf, domain->bytes);
    PyBuffer_Release(&view);
    if (domain->finite) {
        /* Native Element arithmetic relies on canonical residues, and
         * callers may pass unreduced words, so the residues are reduced
         * here; canonical words are unchanged. */
        uint32_t* words = pyfastcd_element_words(element);
        uint32_t prime = domain->plan.field.prime;

        for (size_t i = 0; i < domain->n * domain->d; i++) {
            if (words[i] >= prime) words[i] %= prime;
        }
    }
    return (PyObject*)element;
}

// Apply one operation to complex or finite-field elements of one parent
static PyObject* pyfastcd_apply_elements_entry(PyObject* Py_UNUSED(module),
        PyObject* args) {
    int operation_value;
    int algorithm_value;
    Py_ssize_t basis_index;
    PyObject* x;
    PyObject* y = NULL;
    PyObject* z = NULL;
    FastCDOperation operation;
    bool binary;
    bool ternary;

    if (!PyArg_ParseTuple(args, "iinO|OO:_apply_elements", &operation_value,
                &algorithm_value, &basis_index, &x, &y, &z)) {
        return NULL;
    }
    if (operation_value < FASTCD_OP_MULTIPLY
            || operation_value > FASTCD_OP_RIGHT_OPERATOR_COMMUTATOR
            || operation_value == FASTCD_OP_SCALE
            || operation_value == FASTCD_OP_DIVIDE || basis_index < 0) {
        PyErr_SetString(PyExc_ValueError, "invalid operation or basis index");
        return NULL;
    }
    // The library rejects the octonion kernel where it does not exist
    if (algorithm_value != FASTCD_ALGORITHM_AUTO
            && algorithm_value != FASTCD_ALGORITHM_DIRECT
            && algorithm_value != FASTCD_ALGORITHM_QUASILINEAR
            && algorithm_value != FASTCD_ALGORITHM_OCTONION_RANK44) {
        PyErr_SetString(PyExc_ValueError,
                "unsupported multiplication algorithm");
        return NULL;
    }
    operation = (FastCDOperation)operation_value;
    ternary = operation == FASTCD_OP_ASSOCIATOR
        || operation == FASTCD_OP_LEFT_OPERATOR_COMMUTATOR
        || operation == FASTCD_OP_RIGHT_OPERATOR_COMMUTATOR;
    binary = ternary || operation == FASTCD_OP_MULTIPLY
        || operation == FASTCD_OP_ADD || operation == FASTCD_OP_SUBTRACT
        || operation == FASTCD_OP_INNER || operation == FASTCD_OP_IMAG_CROSS
        || operation == FASTCD_OP_COMMUTATOR
        || operation == FASTCD_OP_ANTICOMMUTATOR;
    if (binary != (y != NULL) || ternary != (z != NULL)) {
        PyErr_SetString(PyExc_TypeError, "wrong number of operands");
        return NULL;
    }
    if (!pyfastcd_same_extended_parent(x, y, z)) {
        PyErr_SetString(PyExc_TypeError,
                "operands must be complex or finite-field elements of one parent");
        return NULL;
    }
    return pyfastcd_extended_apply(operation, (PyFastCDElement*)x,
            (PyFastCDElement*)y, (PyFastCDElement*)z,
            (FastCDAlgorithm)algorithm_value, (size_t)basis_index);
}

/* ---------- Element protocol methods ---------- */

// Visit the algebra reference held by an element for cyclic garbage collection
static int pyfastcd_element_traverse(PyFastCDElement* self, visitproc visit,
        void* arg) {
    Py_VISIT(self->algebra);
    return 0;
}

// Clear the algebra reference held by an element
static int pyfastcd_element_clear(PyFastCDElement* self) {
    Py_CLEAR(self->algebra);
    return 0;
}

// Untrack, clear, and free an element object
static void pyfastcd_element_dealloc(PyFastCDElement* self) {
    PyObject_GC_UnTrack(self);
    // A context capsule refers to no Python object, so it needs no traversal
    if (self->buffer_stride < 0) {
        Py_CLEAR(pyfastcd_domain_storage(self)->context);
    }
    pyfastcd_element_clear(self);
    Py_TYPE(self)->tp_free((PyObject*)self);
}

// Reject direct Element construction outside an Algebra parent
static PyObject* pyfastcd_element_new_forbidden(PyTypeObject* type,
        PyObject* Py_UNUSED(args), PyObject* Py_UNUSED(keywords)) {
    PyErr_Format(PyExc_TypeError,
            "%s objects are created by calling an Algebra",
            type->tp_name);
    return NULL;
}

// Return the number of coefficients of an element
static Py_ssize_t pyfastcd_element_length(PyObject* self) {
    if (pyfastcd_is_extended(self)) {
        const PyFastCDDomain* domain
            = pyfastcd_element_domain((PyFastCDElement*)self);

        if (!domain->field_scalar) return (Py_ssize_t)domain->n;
        // A field scalar has no length, which the adapter reports
        PyObject* result = pyfastcd_domain_call("len", self, NULL);
        if (!result)
            return -1;
        Py_ssize_t length = PyLong_AsSsize_t(result);
        Py_DECREF(result);
        return length;
    }

    return Py_SIZE((PyFastCDElement*)self);
}

// Return one coefficient using Python sequence index semantics
static PyObject* pyfastcd_element_item(PyObject* self, Py_ssize_t index) {
    if (pyfastcd_is_extended(self)) {
        const PyFastCDDomain* domain
            = pyfastcd_element_domain((PyFastCDElement*)self);

        if (!domain->field_scalar && index >= 0
                && (size_t)index < domain->n) {
            return pyfastcd_extended_coefficient((PyFastCDElement*)self,
                    (size_t)index);
        }
        // The adapter reports field scalars and indices that are out of range
        PyObject* key = PyLong_FromSsize_t(index);
        if (!key)
            return NULL;
        PyObject* result = pyfastcd_domain_call("getitem", self, key);
        Py_DECREF(key);
        return result;
    }

    PyFastCDElement* element = (PyFastCDElement*)self;
    Py_ssize_t dimension = Py_SIZE(element);

    if (index < 0) index += dimension;
    if (index < 0 || index >= dimension) {
        PyErr_SetString(PyExc_IndexError, "element index is out of range");
        return NULL;
    }
    return PyFloat_FromDouble(element->coefficients[index]);
}

// Return one coefficient through the sequence protocol slot
static PyObject* pyfastcd_element_sequence_item(PyObject* self,
        Py_ssize_t index) {
    // PySequence_GetItem has already added the length to a negative index,
    // so a negative value here is out of range rather than a wraparound
    if (index < 0) {
        PyErr_SetString(PyExc_IndexError, "element index is out of range");
        return NULL;
    }
    return pyfastcd_element_item(self, index);
}

// Iterate over the coefficients in coordinate order
static PyObject* pyfastcd_element_iter(PyObject* self) {
    if (pyfastcd_is_extended(self))
        return pyfastcd_domain_call("iter", self, NULL);

    return PySeqIter_New(self);
}

// Return an indexed coefficient or a tuple for a coefficient slice
static PyObject* pyfastcd_element_subscript(PyObject* self, PyObject* key) {
    if (pyfastcd_is_extended(self)) {
        const PyFastCDDomain* domain
            = pyfastcd_element_domain((PyFastCDElement*)self);

        // Slices, other index types, and every error go to the adapter
        if (!domain->field_scalar && PyLong_CheckExact(key)) {
            Py_ssize_t index = PyLong_AsSsize_t(key);

            if (index == -1 && PyErr_Occurred()) {
                // An index beyond the Py_ssize_t range is out of range
                PyErr_Clear();
            } else {
                if (index < 0) index += (Py_ssize_t)domain->n;
                if (index >= 0 && (size_t)index < domain->n) {
                    return pyfastcd_extended_coefficient(
                            (PyFastCDElement*)self, (size_t)index);
                }
            }
        }
        return pyfastcd_domain_call("getitem", self, key);
    }

    PyFastCDElement* element = (PyFastCDElement*)self;
    Py_ssize_t dimension = Py_SIZE(element);

    if (PyIndex_Check(key)) {
        Py_ssize_t index = PyNumber_AsSsize_t(key, PyExc_IndexError);
        if (index == -1 && PyErr_Occurred()) return NULL;
        return pyfastcd_element_item(self, index);
    }
    if (PySlice_Check(key)) {
        Py_ssize_t start;
        Py_ssize_t stop;
        Py_ssize_t step;
        Py_ssize_t length;
        PyObject* tuple;

        if (PySlice_GetIndicesEx(key, dimension, &start, &stop, &step,
                    &length) < 0) {
            return NULL;
        }
        tuple = PyTuple_New(length);
        if (tuple == NULL) return NULL;
        for (Py_ssize_t i = 0; i < length; i++) {
            PyObject* value = PyFloat_FromDouble(
                    element->coefficients[start + i * step]);
            if (value == NULL) {
                Py_DECREF(tuple);
                return NULL;
            }
            PyTuple_SET_ITEM(tuple, i, value);
        }
        return tuple;
    }
    PyErr_SetString(PyExc_TypeError,
            "element indices must be integers or slices");
    return NULL;
}

// Export the immutable coefficient storage through the buffer protocol
static int pyfastcd_element_getbuffer(PyObject* exporter, Py_buffer* view,
        int flags) {
    if (pyfastcd_is_extended(exporter)) {
        PyFastCDElement* e = (PyFastCDElement*)exporter;
        PyFastCDDomainStorage* storage = pyfastcd_domain_storage(e);
        if (!view) {
            PyErr_SetString(PyExc_BufferError, "buffer view is null");
            return -1;
        }
        if (flags & PyBUF_WRITABLE) {
            PyErr_SetString(PyExc_BufferError,
                            "Cayley-Dickson elements are immutable");
            return -1;
        }
        if ((flags & PyBUF_F_CONTIGUOUS) == PyBUF_F_CONTIGUOUS &&
                storage->ndim == 2 && storage->shape[0] > 1 && storage->shape[1] > 1) {
            PyErr_SetString(PyExc_BufferError,
                    "coefficient storage is not Fortran-contiguous");
            return -1;
        }
        view->obj = Py_NewRef(exporter);
        view->buf = e->coefficients;
        view->len = storage->length;
        view->readonly = 1;
        view->itemsize = storage->complex ? 16 : 4;
        view->format =
            (flags & PyBUF_FORMAT) ? (char *)(storage->complex ? "Zd" : "I") : NULL;
        view->ndim = storage->ndim;
        view->shape = (flags & PyBUF_ND) ? storage->shape : NULL;
        view->strides =
            ((flags & PyBUF_STRIDES) == PyBUF_STRIDES) ? storage->strides : NULL;
        view->suboffsets = NULL;
        view->internal = NULL;
        return 0;
    }

    PyFastCDElement* self = (PyFastCDElement*)exporter;

    if (view == NULL) {
        PyErr_SetString(PyExc_BufferError, "buffer view is null");
        return -1;
    }
    if ((flags & PyBUF_WRITABLE) == PyBUF_WRITABLE) {
        PyErr_SetString(PyExc_BufferError,
                "Cayley-Dickson elements are immutable");
        return -1;
    }
    view->obj = Py_NewRef(exporter);
    view->buf = self->coefficients;
    view->len = Py_SIZE(self) * (Py_ssize_t)sizeof(double);
    view->readonly = 1;
    view->itemsize = (Py_ssize_t)sizeof(double);
    view->format = (flags & PyBUF_FORMAT) ? (char*)"d" : NULL;
    view->ndim = 1;
    view->shape = (flags & PyBUF_ND) ? &self->buffer_shape : NULL;
    view->strides = ((flags & PyBUF_STRIDES) == PyBUF_STRIDES)
        ? &self->buffer_stride : NULL;
    view->suboffsets = NULL;
    view->internal = NULL;
    return 0;
}

// Format an element with its coefficients and algebra parent
static PyObject* pyfastcd_element_repr(PyObject* self) {
    if (pyfastcd_is_extended(self))
        return pyfastcd_domain_call("repr", self, NULL);

    PyFastCDElement* element = (PyFastCDElement*)self;
    PyObject* list = PyList_New(Py_SIZE(element));
    PyObject* list_repr;
    PyObject* result;

    if (list == NULL) return NULL;
    for (Py_ssize_t i = 0; i < Py_SIZE(element); i++) {
        PyObject* value = PyFloat_FromDouble(element->coefficients[i]);
        if (value == NULL) {
            Py_DECREF(list);
            return NULL;
        }
        PyList_SET_ITEM(list, i, value);
    }
    list_repr = PyObject_Repr(list);
    Py_DECREF(list);
    if (list_repr == NULL) return NULL;
    result = PyUnicode_FromFormat("Element(%U, algebra=%R)", list_repr,
            element->algebra);
    Py_DECREF(list_repr);
    return result;
}

// Compare an element exactly with another element or an embedded real scalar
static PyObject* pyfastcd_element_richcompare(PyObject* left_object,
        PyObject* right_object, int operation) {
    if (pyfastcd_is_extended(left_object) || pyfastcd_is_extended(right_object)) {
        if (operation != Py_EQ && operation != Py_NE)
            Py_RETURN_NOTIMPLEMENTED;
        if (pyfastcd_same_extended_parent(left_object, right_object, NULL)) {
            bool same = pyfastcd_extended_equal((PyFastCDElement*)left_object,
                    (PyFastCDElement*)right_object);

            return PyBool_FromLong(operation == Py_EQ ? same : !same);
        }
        return pyfastcd_domain_binary(operation == Py_EQ ? "eq" : "ne", left_object,
                                      right_object);
    }

    PyFastCDElement* left;
    int equal = 0;

    if (operation != Py_EQ && operation != Py_NE) Py_RETURN_NOTIMPLEMENTED;
    if (!PyObject_TypeCheck(left_object, &PyFastCDElementType)) {
        Py_RETURN_NOTIMPLEMENTED;
    }
    left = (PyFastCDElement*)left_object;
    if (PyObject_TypeCheck(right_object, &PyFastCDElementType)) {
        PyFastCDElement* right = (PyFastCDElement*)right_object;
        if (Py_SIZE(left) == Py_SIZE(right)) {
            equal = 1;
            for (Py_ssize_t i = 0; i < Py_SIZE(left); i++) {
                if (!(left->coefficients[i] == right->coefficients[i])) {
                    equal = 0;
                    break;
                }
            }
        }
    } else {
        PyObject* scalar = pyfastcd_comparison_scalar(right_object);
        if (scalar != NULL && scalar != Py_NotImplemented) {
            PyObject* real = PyFloat_FromDouble(left->coefficients[0]);
            if (real == NULL) {
                Py_DECREF(scalar);
                return NULL;
            }
            equal = PyObject_RichCompareBool(real, scalar, Py_EQ);
            Py_DECREF(real);
            Py_DECREF(scalar);
            if (equal < 0) return NULL;
            for (Py_ssize_t i = 1; equal && i < Py_SIZE(left); i++) {
                if (!(left->coefficients[i] == 0.0)) equal = 0;
            }
        } else if (PyErr_Occurred()) {
            // Unsupported scalar types allow reflected comparison, and other
            // failures during scalar normalization propagate
            if (!PyErr_ExceptionMatches(PyExc_TypeError)) return NULL;
            PyErr_Clear();
            Py_RETURN_NOTIMPLEMENTED;
        } else {
            Py_XDECREF(scalar);
            Py_RETURN_NOTIMPLEMENTED;
        }
    }
    if (operation == Py_NE) equal = !equal;
    return PyBool_FromLong(equal);
}

// Hash an element consistently with equality against elements and real scalars
static Py_hash_t pyfastcd_element_hash(PyObject* self_object) {
    if (pyfastcd_is_extended(self_object))
        return pyfastcd_extended_hash((PyFastCDElement*)self_object);

    PyFastCDElement* self = (PyFastCDElement*)self_object;
    Py_ssize_t dimension = Py_SIZE(self);
    bool embedded_real = true;
    PyObject* key;
    Py_hash_t result;

    for (Py_ssize_t i = 0; i < dimension; i++) {
        if (isnan(self->coefficients[i])) {
            // NaN gets a fixed hash, for the reason in pyfastcd_extended_hash
            return (Py_hash_t)dimension;
        }
        if (i > 0 && self->coefficients[i] != 0.0) embedded_real = false;
    }
    if (embedded_real) {
        // x == r holds for the real scalar r = x[0], so hash like that float,
        // as Python hashes equal ints, floats, and NumPy scalars alike
        key = PyFloat_FromDouble(self->coefficients[0]);
    } else {
        key = PyTuple_New(dimension + 1);
        if (key == NULL) return -1;
        PyTuple_SET_ITEM(key, 0, PyLong_FromSsize_t(dimension));
        for (Py_ssize_t i = 0; i < dimension; i++) {
            PyTuple_SET_ITEM(key, i + 1,
                    PyFloat_FromDouble(self->coefficients[i]));
        }
        for (Py_ssize_t i = 0; i <= dimension; i++) {
            if (PyTuple_GET_ITEM(key, i) == NULL) {
                Py_DECREF(key);
                return -1;
            }
        }
    }
    if (key == NULL) return -1;
    result = PyObject_Hash(key);
    Py_DECREF(key);
    return result;
}

// Report whether any coefficient of an element is nonzero
static int pyfastcd_element_bool(PyObject* self) {
    if (pyfastcd_is_extended(self))
        return pyfastcd_extended_nonzero((PyFastCDElement*)self);

    PyFastCDElement* element = (PyFastCDElement*)self;

    for (Py_ssize_t i = 0; i < Py_SIZE(element); i++) {
        if (element->coefficients[i] != 0.0) return 1;
    }
    return 0;
}

/* ---------- Scalar arithmetic slots ---------- */

// Add compatible elements or add an embedded real scalar
static PyObject* pyfastcd_element_add(PyObject* left_object,
        PyObject* right_object) {
    if (pyfastcd_is_extended(left_object) || pyfastcd_is_extended(right_object)) {
        PyObject* native;

        if (pyfastcd_extended_operator(FASTCD_OP_ADD, left_object,
                    right_object, &native)) {
            return native;
        }
        return pyfastcd_domain_binary("add", left_object, right_object);
    }

    PyFastCDElement* element;
    PyFastCDElement* result;
    double scalar;
    int scalar_result;
    bool element_on_left;

    if (PyObject_TypeCheck(left_object, &PyFastCDElementType)) {
        element = (PyFastCDElement*)left_object;
        element_on_left = true;
    } else if (PyObject_TypeCheck(right_object, &PyFastCDElementType)) {
        element = (PyFastCDElement*)right_object;
        element_on_left = false;
    } else {
        Py_RETURN_NOTIMPLEMENTED;
    }
    if (PyObject_TypeCheck(left_object, &PyFastCDElementType)
            && PyObject_TypeCheck(right_object, &PyFastCDElementType)) {
        PyFastCDElement* left = (PyFastCDElement*)left_object;
        PyFastCDElement* right = (PyFastCDElement*)right_object;
        FastCDStatus status;

        if (pyfastcd_check_same_dimension(left, right) < 0) return NULL;
        result = pyfastcd_element_allocate(left->algebra,
                (size_t)Py_SIZE(left));
        if (result == NULL) return NULL;
        status = fastcd_add_f64(result->coefficients, left->coefficients,
                right->coefficients, (size_t)Py_SIZE(left));
        if (status != FASTCD_SUCCESS) {
            Py_DECREF(result);
            pyfastcd_set_status_error(status);
            return NULL;
        }
        return (PyObject*)result;
    }
    scalar_result = pyfastcd_as_real_scalar(element_on_left
            ? right_object : left_object, &scalar);
    if (!scalar_result) {
        if (PyErr_Occurred()) return NULL;
        Py_RETURN_NOTIMPLEMENTED;
    }
    result = pyfastcd_element_copy(element);
    if (result == NULL) return NULL;
    result->coefficients[0] += scalar;
    return (PyObject*)result;
}

// Subtract compatible elements or an embedded real scalar in either order
static PyObject* pyfastcd_element_subtract(PyObject* left_object,
        PyObject* right_object) {
    if (pyfastcd_is_extended(left_object) || pyfastcd_is_extended(right_object)) {
        PyObject* native;

        if (pyfastcd_extended_operator(FASTCD_OP_SUBTRACT, left_object,
                    right_object, &native)) {
            return native;
        }
        return pyfastcd_domain_binary("subtract", left_object, right_object);
    }

    if (PyObject_TypeCheck(left_object, &PyFastCDElementType)
            && PyObject_TypeCheck(right_object, &PyFastCDElementType)) {
        PyFastCDElement* left = (PyFastCDElement*)left_object;
        PyFastCDElement* right = (PyFastCDElement*)right_object;
        PyFastCDElement* result;
        FastCDStatus status;

        if (pyfastcd_check_same_dimension(left, right) < 0) return NULL;
        result = pyfastcd_element_allocate(left->algebra,
                (size_t)Py_SIZE(left));
        if (result == NULL) return NULL;
        status = fastcd_sub_f64(result->coefficients, left->coefficients,
                right->coefficients, (size_t)Py_SIZE(left));
        if (status != FASTCD_SUCCESS) {
            Py_DECREF(result);
            pyfastcd_set_status_error(status);
            return NULL;
        }
        return (PyObject*)result;
    }
    if (PyObject_TypeCheck(left_object, &PyFastCDElementType)) {
        PyFastCDElement* left = (PyFastCDElement*)left_object;
        PyFastCDElement* result;
        double scalar;
        int scalar_result = pyfastcd_as_real_scalar(right_object, &scalar);

        if (!scalar_result) {
            if (PyErr_Occurred()) return NULL;
            Py_RETURN_NOTIMPLEMENTED;
        }
        result = pyfastcd_element_copy(left);
        if (result == NULL) return NULL;
        result->coefficients[0] -= scalar;
        return (PyObject*)result;
    }
    if (PyObject_TypeCheck(right_object, &PyFastCDElementType)) {
        PyFastCDElement* right = (PyFastCDElement*)right_object;
        PyFastCDElement* result;
        double scalar;
        int scalar_result = pyfastcd_as_real_scalar(left_object, &scalar);

        if (!scalar_result) {
            if (PyErr_Occurred()) return NULL;
            Py_RETURN_NOTIMPLEMENTED;
        }
        result = pyfastcd_element_allocate(right->algebra,
                (size_t)Py_SIZE(right));
        if (result == NULL) return NULL;
        result->coefficients[0] = scalar - right->coefficients[0];
        for (Py_ssize_t i = 1; i < Py_SIZE(right); i++) {
            result->coefficients[i] = -right->coefficients[i];
        }
        return (PyObject*)result;
    }
    Py_RETURN_NOTIMPLEMENTED;
}

// Multiply compatible elements or scale an element by a real scalar
static PyObject* pyfastcd_element_multiply(PyObject* left_object,
        PyObject* right_object) {
    if (pyfastcd_is_extended(left_object) || pyfastcd_is_extended(right_object)) {
        PyObject* native;

        if (pyfastcd_extended_operator(FASTCD_OP_MULTIPLY, left_object,
                    right_object, &native)) {
            return native;
        }
        return pyfastcd_domain_binary("multiply", left_object, right_object);
    }

    if (PyObject_TypeCheck(left_object, &PyFastCDElementType)
            && PyObject_TypeCheck(right_object, &PyFastCDElementType)) {
        PyFastCDElement* left = (PyFastCDElement*)left_object;
        PyFastCDElement* right = (PyFastCDElement*)right_object;
        size_t dimension = (size_t)Py_SIZE(left);
        PyFastCDElement* result;
        PyFastCDWorkspace workspace;
        FastCDStatus status;

        if (pyfastcd_check_same_dimension(left, right) < 0) return NULL;
        result = pyfastcd_element_allocate(left->algebra, dimension);
        if (result == NULL) return NULL;
        if (pyfastcd_workspace_for_query(&workspace, dimension,
                    fastcd_mul_workspace_size) < 0) {
            Py_DECREF(result);
            return NULL;
        }
        status = fastcd_mul_f64(result->coefficients, left->coefficients,
                right->coefficients, dimension, &workspace.value);
        pyfastcd_workspace_release(&workspace);
        if (status != FASTCD_SUCCESS) {
            Py_DECREF(result);
            pyfastcd_set_status_error(status);
            return NULL;
        }
        return (PyObject*)result;
    }
    {
        PyFastCDElement* element;
        PyFastCDElement* result;
        double scalar;
        int scalar_result;
        FastCDStatus status;

        if (PyObject_TypeCheck(left_object, &PyFastCDElementType)) {
            element = (PyFastCDElement*)left_object;
            scalar_result = pyfastcd_as_real_scalar(right_object, &scalar);
        } else if (PyObject_TypeCheck(right_object, &PyFastCDElementType)) {
            element = (PyFastCDElement*)right_object;
            scalar_result = pyfastcd_as_real_scalar(left_object, &scalar);
        } else {
            Py_RETURN_NOTIMPLEMENTED;
        }
        if (!scalar_result) {
            if (PyErr_Occurred()) return NULL;
            Py_RETURN_NOTIMPLEMENTED;
        }
        result = pyfastcd_element_allocate(element->algebra,
                (size_t)Py_SIZE(element));
        if (result == NULL) return NULL;
        status = fastcd_scale_f64(result->coefficients,
                element->coefficients, scalar, (size_t)Py_SIZE(element));
        if (status != FASTCD_SUCCESS) {
            Py_DECREF(result);
            pyfastcd_set_status_error(status);
            return NULL;
        }
        return (PyObject*)result;
    }
}

// Return the coordinatewise negation of an element
static PyObject* pyfastcd_element_negative(PyObject* self_object) {
    if (pyfastcd_is_extended(self_object))
        return pyfastcd_extended_method(FASTCD_OP_NEGATE, self_object, NULL, NULL);

    PyFastCDElement* self = (PyFastCDElement*)self_object;
    PyFastCDElement* result = pyfastcd_element_allocate(self->algebra,
            (size_t)Py_SIZE(self));
    FastCDStatus status;

    if (result == NULL) return NULL;
    status = fastcd_neg_f64(result->coefficients, self->coefficients,
            (size_t)Py_SIZE(self));
    if (status != FASTCD_SUCCESS) {
        Py_DECREF(result);
        pyfastcd_set_status_error(status);
        return NULL;
    }
    return (PyObject*)result;
}

// Return an independent copy for unary positive
static PyObject* pyfastcd_element_positive(PyObject* self_object) {
    return (PyObject*)pyfastcd_element_copy(
            (PyFastCDElement*)self_object);
}

// Return the Euclidean norm used by Python absolute value
static PyObject* pyfastcd_element_absolute(PyObject* self_object) {
    if (pyfastcd_is_extended(self_object))
        return pyfastcd_domain_call("absolute", self_object, NULL);

    PyFastCDElement* self = (PyFastCDElement*)self_object;
    double value;
    FastCDStatus status = fastcd_norm_f64(&value, self->coefficients,
            (size_t)Py_SIZE(self));

    if (status != FASTCD_SUCCESS) {
        pyfastcd_set_status_error(status);
        return NULL;
    }
    return PyFloat_FromDouble(value);
}

// Divide an element coordinatewise by a nonzero real scalar
static PyObject* pyfastcd_element_true_divide(PyObject* left_object,
        PyObject* right_object) {
    if (pyfastcd_is_extended(left_object) || pyfastcd_is_extended(right_object)) {
        PyObject* native;

        if (pyfastcd_extended_operator(FASTCD_OP_DIVIDE, left_object,
                    right_object, &native)) {
            return native;
        }
        return pyfastcd_domain_binary("divide", left_object, right_object);
    }

    PyFastCDElement* left;
    PyFastCDElement* result;
    double scalar;
    int scalar_result;

    if (!PyObject_TypeCheck(left_object, &PyFastCDElementType)) {
        Py_RETURN_NOTIMPLEMENTED;
    }
    left = (PyFastCDElement*)left_object;
    scalar_result = pyfastcd_as_real_scalar(right_object, &scalar);
    if (!scalar_result) {
        if (PyErr_Occurred()) return NULL;
        Py_RETURN_NOTIMPLEMENTED;
    }
    if (scalar == 0.0) {
        PyErr_SetString(PyExc_ZeroDivisionError, "division by zero scalar");
        return NULL;
    }
    result = pyfastcd_element_allocate(left->algebra,
            (size_t)Py_SIZE(left));
    if (result == NULL) return NULL;
    for (Py_ssize_t i = 0; i < Py_SIZE(left); i++) {
        result->coefficients[i] = left->coefficients[i] / scalar;
    }
    return (PyObject*)result;
}

// Evaluate an integer element power by repeated squaring
static PyObject* pyfastcd_element_power(PyObject* base_object,
        PyObject* exponent_object, PyObject* modulus) {
    if (pyfastcd_is_extended(base_object)) {
        // Other exponent types, huge exponents, and every error use the adapter
        if (modulus == Py_None && PyLong_CheckExact(exponent_object)) {
            int overflow;
            long long exponent = PyLong_AsLongLongAndOverflow(exponent_object,
                    &overflow);

            if (overflow == 0 && exponent != LLONG_MIN) {
                return pyfastcd_extended_power((PyFastCDElement*)base_object,
                        exponent);
            }
        }
        PyObject* pair = PyTuple_Pack(2, exponent_object, modulus ? modulus : Py_None);
        if (!pair)
            return NULL;
        PyObject* result = pyfastcd_domain_call("power", base_object, pair);
        Py_DECREF(pair);
        return result;
    }

    PyFastCDElement* base_element;
    PyFastCDElement* result;
    PyObject* indexed_exponent;
    long long signed_exponent;
    unsigned long long exponent;
    size_t dimension;
    size_t workspace_length;
    double* storage;
    double* accumulator;
    double* base;
    double* temporary;
    PyFastCDWorkspace workspace;
    FastCDStatus status;
    bool accumulator_initialized = false;

    if (!PyObject_TypeCheck(base_object, &PyFastCDElementType)) {
        Py_RETURN_NOTIMPLEMENTED;
    }
    if (modulus != Py_None) {
        PyErr_SetString(PyExc_TypeError,
                PYFASTCD_MODULAR_POWER_MESSAGE);
        return NULL;
    }
    if (!PyIndex_Check(exponent_object)) {
        PyErr_SetString(PyExc_TypeError,
                PYFASTCD_INTEGER_EXPONENT_MESSAGE);
        return NULL;
    }
    indexed_exponent = PyNumber_Index(exponent_object);
    if (indexed_exponent == NULL) return NULL;
    signed_exponent = PyLong_AsLongLong(indexed_exponent);
    Py_DECREF(indexed_exponent);
    if (signed_exponent == -1 && PyErr_Occurred()) return NULL;
    base_element = (PyFastCDElement*)base_object;
    dimension = (size_t)Py_SIZE(base_element);

    if (signed_exponent == 0) {
        result = pyfastcd_element_allocate(base_element->algebra, dimension);
        if (result == NULL) return NULL;
        status = fastcd_scalar_f64(result->coefficients, dimension, 1.0);
        if (status != FASTCD_SUCCESS) {
            Py_DECREF(result);
            pyfastcd_set_status_error(status);
            return NULL;
        }
        return (PyObject*)result;
    }
    if (signed_exponent == 1) {
        return (PyObject*)pyfastcd_element_copy(base_element);
    }
    if (signed_exponent == 2) {
        result = pyfastcd_element_allocate(base_element->algebra, dimension);
        if (result == NULL) return NULL;
        status = fastcd_square_f64(result->coefficients,
                base_element->coefficients, dimension);
        if (status != FASTCD_SUCCESS) {
            Py_DECREF(result);
            pyfastcd_set_status_error(status);
            return NULL;
        }
        return (PyObject*)result;
    }

    status = fastcd_mul_workspace_size(dimension, &workspace_length);
    if (status != FASTCD_SUCCESS) {
        pyfastcd_set_status_error(status);
        return NULL;
    }
    if (dimension > SIZE_MAX / (3 * sizeof(double))) {
        PyErr_SetString(PyExc_OverflowError,
                "power temporary-storage size overflow");
        return NULL;
    }
    storage = PyMem_Malloc(3 * dimension * sizeof(double));
    if (storage == NULL) return PyErr_NoMemory();
    accumulator = storage;
    base = storage + dimension;
    temporary = storage + 2 * dimension;
    if (pyfastcd_workspace_allocate(&workspace, workspace_length, false) < 0) {
        PyMem_Free(storage);
        return NULL;
    }
    memcpy(base, base_element->coefficients, dimension * sizeof(double));
    if (signed_exponent < 0) {
        status = fastcd_reciprocal_f64(base, base, dimension);
        if (status != FASTCD_SUCCESS) goto power_error;
        exponent = signed_exponent == LLONG_MIN
            ? (unsigned long long)LLONG_MAX + 1ULL
            : (unsigned long long)(-signed_exponent);
    } else {
        exponent = (unsigned long long)signed_exponent;
    }

    while (exponent != 0) {
        if ((exponent & 1ULL) != 0) {
            if (!accumulator_initialized) {
                memcpy(accumulator, base, dimension * sizeof(double));
                accumulator_initialized = true;
            } else {
                status = fastcd_mul_f64(temporary, accumulator, base,
                        dimension, &workspace.value);
                if (status != FASTCD_SUCCESS) goto power_error;
                memcpy(accumulator, temporary, dimension * sizeof(double));
            }
        }
        exponent >>= 1;
        if (exponent != 0) {
            status = fastcd_square_f64(base, base, dimension);
            if (status != FASTCD_SUCCESS) goto power_error;
        }
    }
    result = pyfastcd_element_allocate(base_element->algebra, dimension);
    if (result == NULL) goto power_python_error;
    memcpy(result->coefficients, accumulator, dimension * sizeof(double));
    pyfastcd_workspace_release(&workspace);
    PyMem_Free(storage);
    return (PyObject*)result;

power_error:
    pyfastcd_set_status_error(status);
power_python_error:
    pyfastcd_workspace_release(&workspace);
    PyMem_Free(storage);
    return NULL;
}

/* ---------- Named scalar operations ---------- */

// Dispatch a named unary operation and return a new element
static PyObject* pyfastcd_unary_element_result(PyFastCDElement* self,
        PyFastCDUnaryOperation operation) {
    size_t dimension = (size_t)Py_SIZE(self);
    PyFastCDElement* result = pyfastcd_element_allocate(self->algebra,
            dimension);
    FastCDStatus status = FASTCD_SUCCESS;

    if (result == NULL) return NULL;
    switch (operation) {
        case PYFASTCD_UNARY_CONJUGATE:
            status = fastcd_conjugate_f64(result->coefficients,
                    self->coefficients, dimension);
            break;
        case PYFASTCD_UNARY_IMAG_PART:
            status = fastcd_imag_part_f64(result->coefficients,
                    self->coefficients, dimension);
            break;
        case PYFASTCD_UNARY_NORMALIZE:
            status = fastcd_normalize_f64(result->coefficients,
                    self->coefficients, dimension);
            break;
        case PYFASTCD_UNARY_RECIPROCAL:
            status = fastcd_reciprocal_f64(result->coefficients,
                    self->coefficients, dimension);
            break;
        case PYFASTCD_UNARY_SQUARE:
            status = fastcd_square_f64(result->coefficients,
                    self->coefficients, dimension);
            break;
        default:
            Py_DECREF(result);
            PyErr_SetString(PyExc_RuntimeError,
                    "unknown fastCD unary operation");
            return NULL;
    }
    if (status != FASTCD_SUCCESS) {
        Py_DECREF(result);
        pyfastcd_set_status_error(status);
        return NULL;
    }
    return (PyObject*)result;
}

// Dispatch a named binary operation and return a new element
static PyObject* pyfastcd_binary_element_result(PyFastCDElement* self,
        PyObject* other_object, PyFastCDBinaryOperation operation) {
    PyFastCDElement* other;
    PyFastCDElement* result;
    PyFastCDWorkspace workspace;
    size_t dimension = (size_t)Py_SIZE(self);
    FastCDStatus status;

    if (!PyObject_TypeCheck(other_object, &PyFastCDElementType)) {
        PyErr_SetString(PyExc_TypeError,
                "operand must be a pyfastcd.Element");
        return NULL;
    }
    other = (PyFastCDElement*)other_object;
    if (pyfastcd_check_same_dimension(self, other) < 0) return NULL;
    result = pyfastcd_element_allocate(self->algebra, dimension);
    if (result == NULL) return NULL;

    switch (operation) {
        case PYFASTCD_BINARY_MULTIPLY:
            if (pyfastcd_workspace_for_query(&workspace, dimension,
                        fastcd_mul_workspace_size) < 0) {
                Py_DECREF(result);
                return NULL;
            }
            status = fastcd_mul_f64(result->coefficients,
                    self->coefficients, other->coefficients, dimension,
                    &workspace.value);
            break;
        case PYFASTCD_BINARY_IMAG_CROSS:
        case PYFASTCD_BINARY_COMMUTATOR:
            if (pyfastcd_workspace_for_query(&workspace, dimension,
                        fastcd_imag_cross_workspace_size) < 0) {
                Py_DECREF(result);
                return NULL;
            }
            status = operation == PYFASTCD_BINARY_IMAG_CROSS
                ? fastcd_imag_cross_f64(result->coefficients,
                        self->coefficients, other->coefficients, dimension,
                        &workspace.value)
                : fastcd_commutator_f64(result->coefficients,
                        self->coefficients, other->coefficients, dimension,
                        &workspace.value);
            break;
        case PYFASTCD_BINARY_ANTICOMMUTATOR:
            workspace.heap_allocated = false;
            workspace.value.data = NULL;
            workspace.value.length = 0;
            status = fastcd_anticommutator_f64(result->coefficients,
                    self->coefficients, other->coefficients, dimension);
            break;
        default:
            Py_DECREF(result);
            PyErr_SetString(PyExc_RuntimeError,
                    "unknown fastCD binary operation");
            return NULL;
    }
    pyfastcd_workspace_release(&workspace);
    if (status != FASTCD_SUCCESS) {
        Py_DECREF(result);
        pyfastcd_set_status_error(status);
        return NULL;
    }
    return (PyObject*)result;
}

// Expose element copying through the Python method table
static PyObject* pyfastcd_element_copy_method(PyObject* self,
        PyObject* Py_UNUSED(arguments)) {
    return (PyObject*)pyfastcd_element_copy((PyFastCDElement*)self);
}

PyDoc_STRVAR(pyfastcd_element_copy_doc,
"copy($self, /)\n"
"--\n\n"
"Return an independent copy of this element.\n"
"\n"
"Returns\n"
"-------\n"
"Element\n"
"    A new element with its own coefficient storage.");

// Expose Cayley-Dickson conjugation as an element method
static PyObject* pyfastcd_element_conjugate(PyObject* self,
        PyObject* Py_UNUSED(arguments)) {
    if (pyfastcd_is_extended(self))
        return pyfastcd_extended_method(FASTCD_OP_CONJUGATE, self, NULL, NULL);

    return pyfastcd_unary_element_result((PyFastCDElement*)self,
            PYFASTCD_UNARY_CONJUGATE);
}

PyDoc_STRVAR(pyfastcd_element_conjugate_doc,
"conjugate($self, /)\n"
"--\n\n"
"Return the conjugate of this element.\n"
"\n"
"Returns\n"
"-------\n"
"Element\n"
"    A new element with coordinate zero kept and every other coordinate\n"
"    negated.\n"
"\n"
"Notes\n"
"-----\n"
"Only the signs of coordinates change, so complex coefficients are not\n"
"conjugated and the Frobenius map of a finite field is not applied.");

// Expose imaginary-part extraction as an element method
static PyObject* pyfastcd_element_imag_part(PyObject* self,
        PyObject* Py_UNUSED(arguments)) {
    if (pyfastcd_is_extended(self))
        return pyfastcd_extended_method(FASTCD_OP_IMAG_PART, self, NULL, NULL);

    return pyfastcd_unary_element_result((PyFastCDElement*)self,
            PYFASTCD_UNARY_IMAG_PART);
}

PyDoc_STRVAR(pyfastcd_element_imag_part_doc,
"imag_part($self, /)\n"
"--\n\n"
"Return the imaginary part of this element.\n"
"\n"
"Returns\n"
"-------\n"
"Element\n"
"    A new element with coordinate zero set to zero and the other\n"
"    coordinates kept.");

// Return the bilinear coefficient pairing of two elements
static PyObject* pyfastcd_element_inner(PyObject* self_object,
        PyObject* other_object) {
    if (pyfastcd_is_extended(self_object) || pyfastcd_is_extended(other_object)) {
        PyObject* native = pyfastcd_extended_method(FASTCD_OP_INNER,
                self_object, other_object, NULL);

        if (native != NULL || PyErr_Occurred()) return native;
        return pyfastcd_domain_call("inner", self_object, other_object);
    }

    PyFastCDElement* self = (PyFastCDElement*)self_object;
    PyFastCDElement* other;
    double value;
    FastCDStatus status;

    if (!PyObject_TypeCheck(other_object, &PyFastCDElementType)) {
        PyErr_SetString(PyExc_TypeError,
                "inner-product operand must be a pyfastcd.Element");
        return NULL;
    }
    other = (PyFastCDElement*)other_object;
    if (pyfastcd_check_same_dimension(self, other) < 0) return NULL;
    status = fastcd_inner_f64(&value, self->coefficients,
            other->coefficients, (size_t)Py_SIZE(self));
    if (status != FASTCD_SUCCESS) {
        pyfastcd_set_status_error(status);
        return NULL;
    }
    return PyFloat_FromDouble(value);
}

PyDoc_STRVAR(pyfastcd_element_inner_doc,
"inner($self, other, /)\n"
"--\n\n"
"Return the coefficient pairing with ``other``.\n"
"\n"
"The pairing of ``x`` and ``y`` is ``sum_i x_i*y_i``: the Euclidean inner\n"
"product over R, and bilinear, without conjugation, over C.\n"
"\n"
"Parameters\n"
"----------\n"
"other : Element\n"
"    An element of the same parent.\n"
"\n"
"Returns\n"
"-------\n"
"float, complex, or Element\n"
"    A float over R, a complex over C, and over a finite field an Element\n"
"    whose parent is the coefficient field.\n"
"\n"
"Raises\n"
"------\n"
"TypeError\n"
"    If ``other`` is not an Element.\n"
"ValueError\n"
"    If ``other`` has another parent.\n"
"\n"
"Notes\n"
"-----\n"
"Over R the sum is accumulated in order, without compensation or scaling,\n"
"and over a finite field it is exact.");

// Return the sum of the squared coefficients of an element
static PyObject* pyfastcd_element_norm_squared(PyObject* self_object,
        PyObject* Py_UNUSED(arguments)) {
    if (pyfastcd_is_extended(self_object))
        return pyfastcd_extended_method(FASTCD_OP_QUADRATIC_NORM, self_object,
                NULL, NULL);

    PyFastCDElement* self = (PyFastCDElement*)self_object;
    double value;
    FastCDStatus status = fastcd_norm_squared_f64(&value,
            self->coefficients, (size_t)Py_SIZE(self));

    if (status != FASTCD_SUCCESS) {
        pyfastcd_set_status_error(status);
        return NULL;
    }
    return PyFloat_FromDouble(value);
}

PyDoc_STRVAR(pyfastcd_element_norm_squared_doc,
"norm_squared($self, /)\n"
"--\n\n"
"Return the same value as ``quadratic_norm()``.\n"
"\n"
"Over C this is the bilinear ``sum_i x_i**2``, not the Hermitian\n"
"``sum_i abs(x_i)**2`` that the name might suggest.");

// Return the Euclidean coefficient norm of an element
static PyObject* pyfastcd_element_norm(PyObject* self_object,
        PyObject* Py_UNUSED(arguments)) {
    return pyfastcd_element_absolute(self_object);
}

PyDoc_STRVAR(pyfastcd_element_norm_doc,
"norm($self, /)\n"
"--\n\n"
"Return the Euclidean norm of this element.\n"
"\n"
"Returns\n"
"-------\n"
"float\n"
"    The norm, computed with scaled accumulation, which avoids needless\n"
"    overflow and underflow. ``abs(self)`` returns the same value.\n"
"\n"
"Raises\n"
"------\n"
"TypeError\n"
"    If the coefficients are not real; use ``quadratic_norm()`` instead.");

// Return a normalized copy of an element
static PyObject* pyfastcd_element_normalized(PyObject* self,
        PyObject* Py_UNUSED(arguments)) {
    if (pyfastcd_is_extended(self))
        return pyfastcd_domain_call("normalized", self, NULL);

    return pyfastcd_unary_element_result((PyFastCDElement*)self,
            PYFASTCD_UNARY_NORMALIZE);
}

PyDoc_STRVAR(pyfastcd_element_normalized_doc,
"normalized($self, /)\n"
"--\n\n"
"Divide this element by its Euclidean norm.\n"
"\n"
"Returns\n"
"-------\n"
"Element\n"
"    The element ``x / norm(x)``, as a new element.\n"
"\n"
"Raises\n"
"------\n"
"TypeError\n"
"    If the coefficients are not real.\n"
"ZeroDivisionError\n"
"    If every coefficient is exactly zero; no tolerance is applied to\n"
"    small elements.\n"
"\n"
"Notes\n"
"-----\n"
"The norm uses scaled accumulation, which avoids needless overflow and\n"
"underflow.");

// Return the canonical conjugate-over-norm-squared reciprocal
static PyObject* pyfastcd_element_reciprocal(PyObject* self,
        PyObject* Py_UNUSED(arguments)) {
    if (pyfastcd_is_extended(self))
        return pyfastcd_extended_method(FASTCD_OP_RECIPROCAL, self, NULL, NULL);

    return pyfastcd_unary_element_result((PyFastCDElement*)self,
            PYFASTCD_UNARY_RECIPROCAL);
}

PyDoc_STRVAR(pyfastcd_element_reciprocal_doc,
"reciprocal($self, /)\n"
"--\n\n"
"Return the reciprocal of this element.\n"
"\n"
"Returns\n"
"-------\n"
"Element\n"
"    A new element ``conjugate(x) / Q(x)``, where ``Q(x)`` is\n"
"    ``quadratic_norm()``.\n"
"\n"
"Raises\n"
"------\n"
"ZeroDivisionError\n"
"    Over R, if the element is zero, and over C and finite fields, if the\n"
"    computed ``Q(x)`` is zero, which happens for some nonzero elements.\n"
"\n"
"Notes\n"
"-----\n"
"Over R the division is scaled, which avoids needless overflow and\n"
"underflow, so an element whose computed ``Q(x)`` underflows to zero still\n"
"has a reciprocal.\n"
"\n"
"In exact arithmetic the reciprocal ``r`` satisfies ``x*r == 1`` and\n"
"``r*x == 1``. From dimension 16 on, ``r*(x*y)`` need not equal ``y``, so\n"
"multiplying by the reciprocal does not undo a multiplication in general.");

// Return an element square through the specialized native kernel
static PyObject* pyfastcd_element_square(PyObject* self,
        PyObject* Py_UNUSED(arguments)) {
    if (pyfastcd_is_extended(self))
        return pyfastcd_extended_method(FASTCD_OP_SQUARE, self, NULL, NULL);

    return pyfastcd_unary_element_result((PyFastCDElement*)self,
            PYFASTCD_UNARY_SQUARE);
}

PyDoc_STRVAR(pyfastcd_element_square_doc,
"square($self, /)\n"
"--\n\n"
"Return the square of this element, computed by the linear-time square kernel.\n"
"\n"
"Returns\n"
"-------\n"
"Element\n"
"    A new element equal to ``x**2`` in exact arithmetic.\n"
"\n"
"Notes\n"
"-----\n"
"For ``x = alpha + u``, with scalar part ``alpha`` and imaginary part\n"
"``u``, the kernel evaluates\n"
"``x**2 = (alpha**2 - inner(u, u)) + 2*alpha*u``, which may round\n"
"differently from ``x * x``.");

// Return the alternating product of the imaginary parts of two elements
static PyObject* pyfastcd_element_imag_cross(PyObject* self,
        PyObject* other) {
    if (pyfastcd_is_extended(self) || pyfastcd_is_extended(other)) {
        PyObject* native = pyfastcd_extended_method(FASTCD_OP_IMAG_CROSS, self,
                other, NULL);

        if (native != NULL || PyErr_Occurred()) return native;
        return pyfastcd_domain_call("imag_cross", self, other);
    }

    return pyfastcd_binary_element_result((PyFastCDElement*)self, other,
            PYFASTCD_BINARY_IMAG_CROSS);
}

PyDoc_STRVAR(pyfastcd_element_imag_cross_doc,
"imag_cross($self, other, /)\n"
"--\n\n"
"Return the alternating product of the imaginary parts.\n"
"\n"
"Parameters\n"
"----------\n"
"other : Element\n"
"    An element of the same parent.\n"
"\n"
"Returns\n"
"-------\n"
"Element\n"
"    A new element ``(X*Y - Y*X)/2``, where ``X`` and ``Y`` are the\n"
"    imaginary parts of ``self`` and ``other``. Coordinate zero is zero.\n"
"\n"
"Raises\n"
"------\n"
"TypeError\n"
"    If ``other`` is not an Element.\n"
"ValueError\n"
"    If ``other`` has another parent.\n"
"\n"
"Notes\n"
"-----\n"
"At dimension four this is the three-dimensional vector cross product in\n"
"the basis ``e_1, e_2, e_3``. At higher dimensions it need not satisfy the\n"
"identities of that cross product.");

// Return the multiplication commutator of two elements
static PyObject* pyfastcd_element_commutator(PyObject* self,
        PyObject* other) {
    if (pyfastcd_is_extended(self) || pyfastcd_is_extended(other)) {
        PyObject* native = pyfastcd_extended_method(FASTCD_OP_COMMUTATOR, self,
                other, NULL);

        if (native != NULL || PyErr_Occurred()) return native;
        return pyfastcd_domain_call("commutator", self, other);
    }

    return pyfastcd_binary_element_result((PyFastCDElement*)self, other,
            PYFASTCD_BINARY_COMMUTATOR);
}

PyDoc_STRVAR(pyfastcd_element_commutator_doc,
"commutator($self, other, /)\n"
"--\n\n"
"Return the commutator ``self*other - other*self``.\n"
"\n"
"Parameters\n"
"----------\n"
"other : Element\n"
"    An element of the same parent.\n"
"\n"
"Returns\n"
"-------\n"
"Element\n"
"    A new element ``x*y - y*x``, for ``x`` this element and ``y`` the\n"
"    other.\n"
"\n"
"Raises\n"
"------\n"
"TypeError\n"
"    If ``other`` is not an Element.\n"
"ValueError\n"
"    If ``other`` has another parent.\n"
"\n"
"Notes\n"
"-----\n"
"The commutator is computed as twice ``imag_cross()``, not from two\n"
"products, so it may round differently from ``x*y - y*x``.");

// Return the multiplication anticommutator of two elements
static PyObject* pyfastcd_element_anticommutator(PyObject* self,
        PyObject* other) {
    if (pyfastcd_is_extended(self) || pyfastcd_is_extended(other)) {
        PyObject* native = pyfastcd_extended_method(FASTCD_OP_ANTICOMMUTATOR, self,
                other, NULL);

        if (native != NULL || PyErr_Occurred()) return native;
        return pyfastcd_domain_call("anticommutator", self, other);
    }

    return pyfastcd_binary_element_result((PyFastCDElement*)self, other,
            PYFASTCD_BINARY_ANTICOMMUTATOR);
}

PyDoc_STRVAR(pyfastcd_element_anticommutator_doc,
"anticommutator($self, other, /)\n"
"--\n\n"
"Return the anticommutator ``self*other + other*self``.\n"
"\n"
"Parameters\n"
"----------\n"
"other : Element\n"
"    An element of the same parent.\n"
"\n"
"Returns\n"
"-------\n"
"Element\n"
"    A new element ``x*y + y*x``, for ``x`` this element and ``y`` the\n"
"    other.\n"
"\n"
"Raises\n"
"------\n"
"TypeError\n"
"    If ``other`` is not an Element.\n"
"ValueError\n"
"    If ``other`` has another parent.\n"
"\n"
"Notes\n"
"-----\n"
"The anticommutator is computed with O(N) operations from the scalar and\n"
"imaginary parts, not from two products, so it may round differently from\n"
"``x*y + y*x``.");

// Return the associator of three compatible elements
static PyObject* pyfastcd_element_associator(PyObject* self_object,
        PyObject* args) {
    if (pyfastcd_is_extended(self_object)) {
        if (PyTuple_GET_SIZE(args) == 2) {
            PyObject* native = pyfastcd_extended_method(FASTCD_OP_ASSOCIATOR,
                    self_object, PyTuple_GET_ITEM(args, 0),
                    PyTuple_GET_ITEM(args, 1));

            if (native != NULL || PyErr_Occurred()) return native;
        }
        return pyfastcd_domain_call("associator", self_object, args);
    }

    PyFastCDElement* self = (PyFastCDElement*)self_object;
    PyObject* y_object;
    PyObject* z_object;
    PyFastCDElement* y;
    PyFastCDElement* z;
    PyFastCDElement* result;
    PyFastCDWorkspace workspace;
    size_t dimension = (size_t)Py_SIZE(self);
    FastCDStatus status;

    if (!PyArg_ParseTuple(args, "OO:associator", &y_object, &z_object)) {
        return NULL;
    }
    if (!PyObject_TypeCheck(y_object, &PyFastCDElementType)
            || !PyObject_TypeCheck(z_object, &PyFastCDElementType)) {
        PyErr_SetString(PyExc_TypeError,
                "associator operands must be pyfastcd.Element objects");
        return NULL;
    }
    y = (PyFastCDElement*)y_object;
    z = (PyFastCDElement*)z_object;
    if (pyfastcd_check_same_dimension(self, y) < 0
            || pyfastcd_check_same_dimension(self, z) < 0) {
        return NULL;
    }
    result = pyfastcd_element_allocate(self->algebra, dimension);
    if (result == NULL) return NULL;
    if (pyfastcd_workspace_for_query(&workspace, dimension,
                fastcd_associator_workspace_size) < 0) {
        Py_DECREF(result);
        return NULL;
    }
    status = fastcd_associator_f64(result->coefficients,
            self->coefficients, y->coefficients, z->coefficients,
            dimension, &workspace.value);
    pyfastcd_workspace_release(&workspace);
    if (status != FASTCD_SUCCESS) {
        Py_DECREF(result);
        pyfastcd_set_status_error(status);
        return NULL;
    }
    return (PyObject*)result;
}

PyDoc_STRVAR(pyfastcd_element_associator_doc,
"associator($self, y, z, /)\n"
"--\n\n"
"Return the associator ``(self*y)*z - self*(y*z)``.\n"
"\n"
"Parameters\n"
"----------\n"
"y, z : Element\n"
"    Elements of the same parent as ``self``.\n"
"\n"
"Returns\n"
"-------\n"
"Element\n"
"    A new element ``(x*y)*z - x*(y*z)``, for ``x`` this element.\n"
"\n"
"Raises\n"
"------\n"
"TypeError\n"
"    If ``y`` or ``z`` is not an Element.\n"
"ValueError\n"
"    If ``y`` or ``z`` has another parent.\n"
"\n"
"Notes\n"
"-----\n"
"The products are evaluated in exactly the grouping shown, which matters\n"
"from dimension 8 on, where multiplication is not associative.");

// Export element coefficients to a copied or zero-copy NumPy array
static PyObject* pyfastcd_element_to_numpy(PyObject* self,
        PyObject* args, PyObject* keywords) {
    static char* keyword_names[] = {"copy", NULL};
    PyObject* copy_object = Py_True;
    PyObject* numpy;
    PyObject* array;
    PyObject* result;

    if (!PyArg_ParseTupleAndKeywords(args, keywords, "|$O:to_numpy",
                keyword_names, &copy_object)) {
        return NULL;
    }
    if (!PyBool_Check(copy_object)) {
        PyErr_SetString(PyExc_TypeError, "copy must be True or False");
        return NULL;
    }
    numpy = PyImport_ImportModule("numpy");
    if (numpy == NULL) return NULL;
    array = PyObject_CallMethod(numpy, "asarray", "O", self);
    Py_DECREF(numpy);
    if (array == NULL) return NULL;
    if (copy_object == Py_False) return array;
    result = PyObject_CallMethod(array, "copy", NULL);
    Py_DECREF(array);
    return result;
}

PyDoc_STRVAR(pyfastcd_element_to_numpy_doc,
"to_numpy($self, /, *, copy=True)\n"
"--\n\n"
"Return the coefficients as an ndarray.\n"
"\n"
"Parameters\n"
"----------\n"
"copy : bool, optional\n"
"    If ``True``, return a writable copy. If ``False``, return a read-only\n"
"    view that shares the coefficient storage, like ``coefficients``.\n"
"\n"
"Returns\n"
"-------\n"
"numpy.ndarray\n"
"    The coefficients, with the parent's dtype and ``coefficient_shape``.\n"
"\n"
"Raises\n"
"------\n"
"TypeError\n"
"    If ``copy`` is not ``True`` or ``False``.\n"
"\n"
"Notes\n"
"-----\n"
"A view keeps this element alive. ``np.asarray(self)`` and\n"
"``memoryview(self)`` read the same storage without copying it.");

// Return the algebra call and coefficients needed to pickle an element
static PyObject* pyfastcd_element_reduce(PyObject* self_object,
        PyObject* Py_UNUSED(arguments)) {
    if (pyfastcd_is_extended(self_object))
        return pyfastcd_domain_call("reduce", self_object, NULL);

    PyFastCDElement* self = (PyFastCDElement*)self_object;
    PyObject* coefficients = PyTuple_New(Py_SIZE(self));
    PyObject* constructor_arguments;
    PyObject* result;

    if (coefficients == NULL) return NULL;
    for (Py_ssize_t i = 0; i < Py_SIZE(self); i++) {
        PyObject* value = PyFloat_FromDouble(self->coefficients[i]);
        if (value == NULL) {
            Py_DECREF(coefficients);
            return NULL;
        }
        PyTuple_SET_ITEM(coefficients, i, value);
    }
    constructor_arguments = PyTuple_Pack(1, coefficients);
    Py_DECREF(coefficients);
    if (constructor_arguments == NULL) return NULL;
    result = PyTuple_Pack(2, self->algebra, constructor_arguments);
    Py_DECREF(constructor_arguments);
    return result;
}

// Return the algebra parent exposed by the element descriptor
static PyObject* pyfastcd_element_get_algebra(PyObject* self, void* closure) {
    (void)closure;
    return Py_NewRef(((PyFastCDElement*)self)->algebra);
}

// Return the element coefficient dimension exposed by the descriptor
static PyObject* pyfastcd_element_get_dimension(PyObject* self,
        void* closure) {
    (void)closure;
    if (pyfastcd_is_extended(self)) {
        const PyFastCDDomain* domain
            = pyfastcd_element_domain((PyFastCDElement*)self);

        return PyLong_FromSize_t(domain->field_scalar ? 1 : domain->n);
    }

    return PyLong_FromSsize_t(Py_SIZE((PyFastCDElement*)self));
}

// Return the doubling level exposed by the element descriptor
static PyObject* pyfastcd_element_get_level(PyObject* self, void* closure) {
    size_t dimension = (size_t)Py_SIZE((PyFastCDElement*)self);
    size_t level;
    FastCDStatus status;

    (void)closure;
    if (pyfastcd_is_extended(self)) {
        const PyFastCDDomain* domain
            = pyfastcd_element_domain((PyFastCDElement*)self);

        // A coefficient-field scalar is at level zero
        dimension = domain->field_scalar ? 1 : domain->n;
    }
    status = fastcd_level(dimension, &level);
    if (status != FASTCD_SUCCESS) {
        pyfastcd_set_status_error(status);
        return NULL;
    }
    return PyLong_FromSize_t(level);
}

// Return the scalar coordinate exposed by the element descriptor
static PyObject* pyfastcd_element_get_real(PyObject* self, void* closure) {
    (void)closure;
    if (pyfastcd_is_extended(self)) {
        PyFastCDElement* element = (PyFastCDElement*)self;

        // A field scalar is its own scalar coordinate
        if (pyfastcd_element_domain(element)->field_scalar) {
            return (PyObject*)pyfastcd_extended_copy(element);
        }
        return pyfastcd_extended_coefficient(element, 0);
    }

    return PyFloat_FromDouble(((PyFastCDElement*)self)->coefficients[0]);
}

// Return the imaginary part exposed by the element descriptor
static PyObject* pyfastcd_element_get_imag(PyObject* self, void* closure) {
    (void)closure;
    if (pyfastcd_is_extended(self))
        return pyfastcd_extended_method(FASTCD_OP_IMAG_PART, self, NULL, NULL);

    return pyfastcd_unary_element_result((PyFastCDElement*)self,
            PYFASTCD_UNARY_IMAG_PART);
}

// Return a read-only NumPy view exposed by the coefficients descriptor
static PyObject* pyfastcd_element_get_coefficients(PyObject* self,
        void* closure) {
    PyObject* numpy;
    PyObject* result;

    (void)closure;
    numpy = PyImport_ImportModule("numpy");
    if (numpy == NULL) return NULL;
    result = PyObject_CallMethod(numpy, "asarray", "O", self);
    Py_DECREF(numpy);
    return result;
}

// Return the coefficient shape exposed to NumPy
static PyObject* pyfastcd_element_get_shape(PyObject* self, void* closure) {
    (void)closure;
    if (pyfastcd_is_extended(self)) {
        PyFastCDDomainStorage* storage
            = pyfastcd_domain_storage((PyFastCDElement*)self);
        PyObject* shape = PyTuple_New(storage->ndim);

        if (shape == NULL) return NULL;
        for (int axis = 0; axis < storage->ndim; axis++) {
            PyObject* extent = PyLong_FromSsize_t(storage->shape[axis]);

            if (extent == NULL) {
                Py_DECREF(shape);
                return NULL;
            }
            PyTuple_SET_ITEM(shape, axis, extent);
        }
        return shape;
    }

    return Py_BuildValue("(n)", Py_SIZE((PyFastCDElement*)self));
}

// Return the storage dtype exposed to NumPy
static PyObject* pyfastcd_element_get_dtype(PyObject* self, void* closure) {
    if (pyfastcd_is_extended(self))
        return pyfastcd_domain_call("dtype", self, NULL);

    PyObject* numpy;
    PyObject* result;

    (void)self;
    (void)closure;
    numpy = PyImport_ImportModule("numpy");
    if (numpy == NULL) return NULL;
    result = PyObject_CallMethod(numpy, "dtype", "s", "float64");
    Py_DECREF(numpy);
    return result;
}

// Return the priority used to route mixed NumPy operations to fastCD
static PyObject* pyfastcd_element_get_array_priority(PyObject* self,
        void* closure) {
    (void)self;
    (void)closure;
    return PyFloat_FromDouble(1000.0);
}

// Delegate supported NumPy ufunc dispatch to the Python operator layer
static PyObject* pyfastcd_element_array_ufunc(PyObject* self,
        PyObject* args, PyObject* keywords) {
    if (pyfastcd_is_extended(self))
        return pyfastcd_domain_keywords("__array_ufunc__", self, args, keywords);

    static PyObject* function = NULL;
    PyObject* module;
    PyObject* full_arguments;
    PyObject* result;
    Py_ssize_t argument_count = PyTuple_GET_SIZE(args);

    // Imported on first use and then kept, as in pyfastcd_domains_module
    if (function == NULL) {
        module = PyImport_ImportModule("pyfastcd._operators");
        if (module == NULL) return NULL;
        function = PyObject_GetAttrString(module, "_element_array_ufunc");
        Py_DECREF(module);
        if (function == NULL) return NULL;
    }
    full_arguments = PyTuple_New(argument_count + 1);
    if (full_arguments == NULL) return NULL;
    PyTuple_SET_ITEM(full_arguments, 0, Py_NewRef(self));
    for (Py_ssize_t i = 0; i < argument_count; i++) {
        PyTuple_SET_ITEM(full_arguments, i + 1,
                Py_NewRef(PyTuple_GET_ITEM(args, i)));
    }
    result = PyObject_Call(function, full_arguments, keywords);
    Py_DECREF(full_arguments);
    return result;
}

PyDoc_STRVAR(pyfastcd_element_array_ufunc_doc,
"__array_ufunc__($self, ufunc, method, *inputs, **kwargs)\n"
"--\n\n"
"Apply a supported NumPy ufunc with its algebraic meaning.\n"
"\n"
"The supported ufuncs, called directly, are ``add``, ``subtract``,\n"
"``multiply``, ``true_divide``, ``power``, ``negative``, ``positive``,\n"
"``square``, ``conjugate``, ``absolute``, ``equal``, and ``not_equal``.\n"
"Each does what the matching operator or method does, so ``multiply`` is\n"
"the Cayley-Dickson product, never a coordinatewise product, and\n"
"``absolute`` needs real coefficients. Only ``multiply`` accepts ``out=``,\n"
"which must be an ElementArray or an ndarray with exactly the shape of the\n"
"result and the parent's dtype.\n"
"\n"
"A zero-dimensional ndarray with a suitable dtype counts as a coefficient\n"
"scalar. Any other ufunc, ufunc method such as ``reduce``, keyword option,\n"
"or operand, such as a nonscalar ndarray, returns ``NotImplemented``, so\n"
"NumPy raises ``TypeError`` unless another operand handles the call.");

PyDoc_STRVAR(pyfastcd_element_algebra_doc,
"Algebra or FiniteField: The parent of this element.\n"
"\n"
"The methods that return elements return them in this parent, except that\n"
"over a finite field ``inner()`` and ``quadratic_norm()`` return an Element\n"
"of the coefficient field.");

PyDoc_STRVAR(pyfastcd_element_dimension_doc,
"int: The number of coefficients of this element.");

PyDoc_STRVAR(pyfastcd_element_level_doc,
"int: Parent level ``n`` satisfying ``dimension == 2**n``.");

PyDoc_STRVAR(pyfastcd_element_real_doc,
"float, complex, or Element: Coordinate zero of this element.\n"
"\n"
"The value is a float over R, a complex over C, and over a finite field an\n"
"Element whose parent is the coefficient field. A scalar of a coefficient\n"
"field returns a copy of itself.");

PyDoc_STRVAR(pyfastcd_element_imag_doc,
"Element: The imaginary part, as a new element.\n"
"\n"
"This is equivalent to ``imag_part()``; it is not a view.");

PyDoc_STRVAR(pyfastcd_element_coefficients_doc,
"numpy.ndarray: A read-only view of the coefficient storage.\n"
"\n"
"No coefficients are copied. The view has the parent's dtype and\n"
"``coefficient_shape`` and keeps this element alive, and\n"
"``to_numpy(copy=True)`` returns storage that can be written.");

PyDoc_STRVAR(pyfastcd_element_shape_doc,
"tuple[int, ...]: The parent's ``coefficient_shape``.\n"
"\n"
"An element has shape ``(dimension,)``, or ``(dimension, deg)`` over an\n"
"extension field of degree ``deg``. A scalar of a coefficient field has\n"
"shape ``()`` at degree one and ``(deg,)`` otherwise.");

PyDoc_STRVAR(pyfastcd_element_dtype_doc,
"numpy.dtype: The parent's coefficient dtype.\n"
"\n"
"It is float64 over R, complex128 over C, and uint32 over finite fields.");

PyDoc_STRVAR(pyfastcd_element_array_priority_doc,
"float: The NumPy dispatch priority, ``1000.0``.\n"
"\n"
"The priority makes NumPy pass a supported ufunc call with mixed operands\n"
"to this class instead of treating the element as an array of coordinates.");

static PyGetSetDef pyfastcd_element_getset[] = {
    {"algebra", pyfastcd_element_get_algebra, NULL,
        pyfastcd_element_algebra_doc, NULL},
    {"dimension", pyfastcd_element_get_dimension, NULL,
        pyfastcd_element_dimension_doc, NULL},
    {"level", pyfastcd_element_get_level, NULL,
        pyfastcd_element_level_doc, NULL},
    {"real", pyfastcd_element_get_real, NULL,
        pyfastcd_element_real_doc, NULL},
    {"imag", pyfastcd_element_get_imag, NULL,
        pyfastcd_element_imag_doc, NULL},
    {"coefficients", pyfastcd_element_get_coefficients, NULL,
        pyfastcd_element_coefficients_doc, NULL},
    {"shape", pyfastcd_element_get_shape, NULL,
        pyfastcd_element_shape_doc, NULL},
    {"dtype", pyfastcd_element_get_dtype, NULL,
        pyfastcd_element_dtype_doc, NULL},
    {"__array_priority__", pyfastcd_element_get_array_priority, NULL,
        pyfastcd_element_array_priority_doc, NULL},
    {NULL, NULL, NULL, NULL, NULL}
};

// Return the quadratic form Q(x), an alias of norm_squared
static PyObject* pyfastcd_element_quadratic_norm(PyObject* self, PyObject* args) {
    return pyfastcd_element_norm_squared(self, args);
}

PyDoc_STRVAR(pyfastcd_element_quadratic_norm_doc,
"quadratic_norm($self, /)\n"
"--\n\n"
"Return the quadratic form ``Q(x) = sum_i x_i**2`` of this element.\n"
"\n"
"Returns\n"
"-------\n"
"float, complex, or Element\n"
"    A float over R, a complex over C, and over a finite field an Element\n"
"    whose parent is the coefficient field.\n"
"\n"
"Notes\n"
"-----\n"
"Over R the sum uses scaled accumulation, which avoids needless overflow\n"
"and underflow. Over C and finite fields the form can vanish on nonzero\n"
"elements. In exact arithmetic ``x * x.conjugate()`` is the element with\n"
"``Q(x)`` at coordinate zero and zeros elsewhere. For a scalar ``c`` of a\n"
"coefficient field, ``Q(c)`` is ``c*c``, not the norm of ``c`` over the\n"
"prime field.");

static PyMethodDef pyfastcd_element_methods[] = {
    {"__class_getitem__", Py_GenericAlias, METH_O | METH_CLASS,
     "Support optional domain-specific static type annotations."},
    {"quadratic_norm", pyfastcd_element_quadratic_norm, METH_NOARGS,
     pyfastcd_element_quadratic_norm_doc},
    {"copy", pyfastcd_element_copy_method, METH_NOARGS, pyfastcd_element_copy_doc},
    {"conjugate", pyfastcd_element_conjugate, METH_NOARGS,
     pyfastcd_element_conjugate_doc},
    {"imag_part", pyfastcd_element_imag_part, METH_NOARGS,
     pyfastcd_element_imag_part_doc},
    {"inner", pyfastcd_element_inner, METH_O, pyfastcd_element_inner_doc},
    {"norm_squared", pyfastcd_element_norm_squared, METH_NOARGS,
     pyfastcd_element_norm_squared_doc},
    {"norm", pyfastcd_element_norm, METH_NOARGS, pyfastcd_element_norm_doc},
    {"normalized", pyfastcd_element_normalized, METH_NOARGS,
     pyfastcd_element_normalized_doc},
    {"reciprocal", pyfastcd_element_reciprocal, METH_NOARGS,
     pyfastcd_element_reciprocal_doc},
    {"square", pyfastcd_element_square, METH_NOARGS, pyfastcd_element_square_doc},
    {"imag_cross", pyfastcd_element_imag_cross, METH_O,
     pyfastcd_element_imag_cross_doc},
    {"commutator", pyfastcd_element_commutator, METH_O,
     pyfastcd_element_commutator_doc},
    {"anticommutator", pyfastcd_element_anticommutator, METH_O,
     pyfastcd_element_anticommutator_doc},
    {"associator", pyfastcd_element_associator, METH_VARARGS,
     pyfastcd_element_associator_doc},
    {"to_numpy", (PyCFunction)pyfastcd_element_to_numpy, METH_VARARGS | METH_KEYWORDS,
     pyfastcd_element_to_numpy_doc},
    {"__reduce__", pyfastcd_element_reduce, METH_NOARGS,
     "Return the pickle reconstruction data."},
    {"__array_ufunc__", (PyCFunction)pyfastcd_element_array_ufunc,
     METH_VARARGS | METH_KEYWORDS, pyfastcd_element_array_ufunc_doc},
    {NULL, NULL, 0, NULL}};

/* ---------- Private scalar entry points used by Algebra ---------- */

// Map an algorithm name onto its code after checking dimension support
static PyObject* pyfastcd_algorithm_entry(PyObject* Py_UNUSED(module),
        PyObject* args) {
    PyObject* name;
    Py_ssize_t dimension_value;
    size_t dimension;
    FastCDAlgorithm algorithm;

    if (!PyArg_ParseTuple(args, "On:_algorithm", &name, &dimension_value)) {
        return NULL;
    }
    if (pyfastcd_algorithm_from_name(name, &algorithm) < 0
            || pyfastcd_dimension_from_ssize(dimension_value, &dimension) < 0
            || pyfastcd_require_algorithm_support(algorithm, dimension) < 0) {
        return NULL;
    }
    return PyLong_FromLong((long)algorithm);
}

// Return the name of the algorithm that automatic selection uses
static PyObject* pyfastcd_default_algorithm_entry(PyObject* Py_UNUSED(module),
        PyObject* args) {
    Py_ssize_t dimension_value;
    size_t dimension;
    FastCDAlgorithm algorithm;
    FastCDStatus status;

    if (!PyArg_ParseTuple(args, "n:_default_algorithm", &dimension_value)) {
        return NULL;
    }
    if (pyfastcd_dimension_from_ssize(dimension_value, &dimension) < 0) {
        return NULL;
    }
    status = fastcd_default_algorithm(dimension, &algorithm);
    if (status != FASTCD_SUCCESS) {
        pyfastcd_set_status_error(status);
        return NULL;
    }
    return PyUnicode_FromString(fastcd_algorithm_string(algorithm));
}

// Return the name of the algorithm that automatic selection uses for fused sums
static PyObject* pyfastcd_default_sum_algorithm_entry(
        PyObject* Py_UNUSED(module), PyObject* args) {
    Py_ssize_t dimension_value;
    size_t dimension;
    FastCDAlgorithm algorithm;
    FastCDStatus status;

    if (!PyArg_ParseTuple(args, "n:_default_sum_algorithm", &dimension_value)) {
        return NULL;
    }
    if (pyfastcd_dimension_from_ssize(dimension_value, &dimension) < 0) {
        return NULL;
    }
    status = fastcd_default_sum_algorithm(dimension, &algorithm);
    if (status != FASTCD_SUCCESS) {
        pyfastcd_set_status_error(status);
        return NULL;
    }
    return PyUnicode_FromString(fastcd_algorithm_string(algorithm));
}

/*
 * Acquire a two-dimensional array of doubles prepared by the Python layer.
 * Its rows must be contiguous and aligned and must start a whole number of
 * doubles apart, at least one row length, and that distance is written to
 * *step. An empty array gets a step of zero, and a single row gets its row
 * length.
 */
static int pyfastcd_sum_buffer(PyObject* object, Py_buffer* view, int writable,
        size_t* step) {
    if (PyObject_GetBuffer(object, view, PyBUF_STRIDES | PyBUF_FORMAT
                | (writable ? PyBUF_WRITABLE : 0)) < 0) {
        return -1;
    }
    if (view->itemsize != (Py_ssize_t)sizeof(double) || view->format == NULL
            || strcmp(view->format, "d") != 0 || view->ndim != 2) goto invalid;
    if (view->shape[0] == 0 || view->shape[1] == 0) {
        *step = 0;
        return 0;
    }
    if (view->strides[1] != (Py_ssize_t)sizeof(double)
            || (uintptr_t)view->buf % sizeof(double) != 0
            || (view->shape[0] > 1 && (view->strides[0] <= 0
                    || view->strides[0] % (Py_ssize_t)sizeof(double) != 0
                    || view->strides[0] / (Py_ssize_t)sizeof(double)
                        < view->shape[1]))) {
        goto invalid;
    }
    *step = view->shape[0] > 1
        ? (size_t)(view->strides[0] / (Py_ssize_t)sizeof(double))
        : (size_t)view->shape[1];
    return 0;

invalid:
    PyBuffer_Release(view);
    PyErr_SetString(PyExc_TypeError,
            "internal sum operand is not an aligned float64 array of rows");
    return -1;
}

/*
 * Write a fused sum or a covariance of operands prepared by Algebra into
 * out, which has shape (1, dimension). Mode 0 sums the products of
 * corresponding elements stored one per row, with shape (count, dimension),
 * and an operand with one row is paired with every row of the other. Mode 1
 * sums the same products for elements stored as coordinate planes, with
 * shape (dimension, count). Mode 2 writes the covariance of two samples
 * stored one element per row, which divides by count - ddof. The
 * algorithm code applies to modes 0 and 1 only.
 */
static PyObject* pyfastcd_mul_sum_entry(PyObject* Py_UNUSED(module),
        PyObject* args) {
    int mode;
    int code;
    Py_ssize_t dimension_value;
    Py_ssize_t ddof_value;
    PyObject* ddof_object;
    PyObject* x_object;
    PyObject* y_object;
    PyObject* out_object;
    Py_buffer x;
    Py_buffer y;
    Py_buffer out;
    size_t dimension;
    size_t x_step;
    size_t y_step;
    size_t out_step;
    size_t x_count;
    size_t y_count;
    size_t count;
    size_t length = 0;
    double* data = NULL;
    FastCDWorkspaceF64 workspace;
    FastCDAlgorithm algorithm;
    FastCDStatus status;
    PyObject* result = NULL;

    if (!PyArg_ParseTuple(args, "iinOOOO:_mul_sum", &mode, &code,
                &dimension_value, &x_object, &y_object, &ddof_object,
                &out_object)) {
        return NULL;
    }
    if (pyfastcd_dimension_from_ssize(dimension_value, &dimension) < 0) {
        return NULL;
    }
    if (pyfastcd_algorithm_from_code(code, &algorithm) < 0) return NULL;
    // A ddof above PY_SSIZE_T_MAX exceeds every possible element count
    ddof_value = PyNumber_AsSsize_t(ddof_object,
            mode == 2 ? NULL : PyExc_OverflowError);
    if (ddof_value == -1 && PyErr_Occurred()) return NULL;
    if (mode < 0 || mode > 2 || ddof_value < 0) {
        PyErr_SetString(PyExc_ValueError, "invalid fused sum request");
        return NULL;
    }
    if (pyfastcd_sum_buffer(x_object, &x, 0, &x_step) < 0) return NULL;
    if (pyfastcd_sum_buffer(y_object, &y, 0, &y_step) < 0) {
        PyBuffer_Release(&x);
        return NULL;
    }
    if (pyfastcd_sum_buffer(out_object, &out, 1, &out_step) < 0) {
        PyBuffer_Release(&x);
        PyBuffer_Release(&y);
        return NULL;
    }
    if (out.shape[0] != 1 || (size_t)out.shape[1] != dimension) {
        PyErr_SetString(PyExc_ValueError, "fused sum output has the wrong shape");
        goto done;
    }
    if (mode == 1) {
        // Planes: one row per coordinate, and the rows hold the elements
        x_count = (size_t)x.shape[1];
        y_count = (size_t)y.shape[1];
        if ((size_t)x.shape[0] != dimension || (size_t)y.shape[0] != dimension
                || x_count != y_count || x_step != y_step) {
            PyErr_SetString(PyExc_ValueError, "fused sum operands do not match");
            goto done;
        }
        count = x_count;
    } else {
        x_count = (size_t)x.shape[0];
        y_count = (size_t)y.shape[0];
        if ((size_t)x.shape[1] != dimension || (size_t)y.shape[1] != dimension
                || (x_count != y_count
                    && (mode == 2 || (x_count != 1 && y_count != 1)))) {
            PyErr_SetString(PyExc_ValueError, "fused sum operands do not match");
            goto done;
        }
        // One element broadcasts against the other operand, which may be empty
        count = x_count == y_count ? x_count : x_count == 1 ? y_count : x_count;
        if (x_count != count) x_step = 0;
        if (y_count != count) y_step = 0;
    }
    if (mode == 2 && (size_t)ddof_value >= count) {
        pyfastcd_set_status_error(FASTCD_INVALID_COUNT);
        goto done;
    }
    workspace.data = NULL;
    workspace.length = 0;
    if (count > 0) {
        status = mode == 2 ? fastcd_covariance_workspace_size(dimension, &length)
            : fastcd_mul_sum_workspace_size(dimension, &length);
        if (status != FASTCD_SUCCESS) {
            pyfastcd_set_status_error(status);
            goto done;
        }
        data = PyMem_Malloc(length * sizeof(double));
        if (data == NULL) {
            PyErr_NoMemory();
            goto done;
        }
        workspace.data = data;
        workspace.length = length;
    }
    {
        const double* xp = (const double*)x.buf;
        const double* yp = (const double*)y.buf;
        double* op = (double*)out.buf;

        Py_BEGIN_ALLOW_THREADS
        if (mode == 0) {
            status = fastcd_mul_sum_with_algorithm_f64(op, xp, x_step, yp,
                    y_step, count, dimension, NULL, algorithm, &workspace);
        } else if (mode == 1) {
            status = fastcd_mul_sum_planes_with_algorithm_f64(op, xp, yp, x_step,
                    count, dimension, algorithm, &workspace);
        } else {
            status = fastcd_covariance_f64(op, xp, x_step, yp, y_step,
                    count, dimension, (size_t)ddof_value, &workspace);
        }
        Py_END_ALLOW_THREADS
    }
    if (status != FASTCD_SUCCESS) {
        pyfastcd_set_status_error(status);
        goto done;
    }
    result = Py_NewRef(Py_None);

done:
    PyMem_Free(data);
    PyBuffer_Release(&x);
    PyBuffer_Release(&y);
    PyBuffer_Release(&out);
    return result;
}

// Return the name of the algorithm that automatic selection uses for batches
static PyObject* pyfastcd_default_batch_algorithm_entry(
        PyObject* Py_UNUSED(module), PyObject* args) {
    Py_ssize_t dimension_value;
    size_t dimension;
    FastCDAlgorithm algorithm;
    FastCDStatus status;

    if (!PyArg_ParseTuple(args, "n:_default_batch_algorithm",
                &dimension_value)) {
        return NULL;
    }
    if (pyfastcd_dimension_from_ssize(dimension_value, &dimension) < 0) {
        return NULL;
    }
    status = fastcd_default_batch_algorithm(dimension, &algorithm);
    if (status != FASTCD_SUCCESS) {
        pyfastcd_set_status_error(status);
        return NULL;
    }
    return PyUnicode_FromString(fastcd_algorithm_string(algorithm));
}

// Multiply two elements with an explicitly selected algorithm
static PyObject* pyfastcd_multiply_element_entry(PyObject* Py_UNUSED(module),
        PyObject* args) {
    int algorithm_code;
    PyObject* left_object;
    PyObject* right_object;
    PyFastCDElement* left;
    PyFastCDElement* right;
    PyFastCDElement* result;
    FastCDAlgorithm algorithm;
    size_t dimension;
    PyFastCDWorkspace workspace;
    FastCDStatus status;

    if (!PyArg_ParseTuple(args, "iOO:_multiply_element", &algorithm_code,
                &left_object, &right_object)) {
        return NULL;
    }
    if (pyfastcd_algorithm_from_code(algorithm_code, &algorithm) < 0) {
        return NULL;
    }
    if (!PyObject_TypeCheck(left_object, &PyFastCDElementType)
            || !PyObject_TypeCheck(right_object, &PyFastCDElementType)) {
        PyErr_SetString(PyExc_TypeError,
                "multiplication requires two pyfastcd.Element operands");
        return NULL;
    }
    left = (PyFastCDElement*)left_object;
    right = (PyFastCDElement*)right_object;
    if (pyfastcd_check_same_dimension(left, right) < 0) return NULL;
    dimension = (size_t)Py_SIZE(left);
    if (pyfastcd_require_algorithm_support(algorithm, dimension) < 0
            || pyfastcd_algorithm_workspace(&workspace, dimension,
                algorithm) < 0) {
        return NULL;
    }
    result = pyfastcd_element_allocate(left->algebra, dimension);
    if (result == NULL) {
        pyfastcd_workspace_release(&workspace);
        return NULL;
    }
    status = fastcd_mul_with_algorithm_f64(result->coefficients,
            left->coefficients, right->coefficients, dimension, algorithm,
            &workspace.value);
    pyfastcd_workspace_release(&workspace);
    if (status != FASTCD_SUCCESS) {
        Py_DECREF(result);
        pyfastcd_set_status_error(status);
        return NULL;
    }
    return (PyObject*)result;
}

// Return the index and sign of a standard-basis product
static PyObject* pyfastcd_basis_product_entry(PyObject* Py_UNUSED(module),
        PyObject* args) {
    Py_ssize_t dimension_value;
    Py_ssize_t left_value;
    Py_ssize_t right_value;
    size_t dimension;
    FastCDBasisProduct product;
    FastCDStatus status;

    if (!PyArg_ParseTuple(args, "nnn:_basis_product", &dimension_value,
                &left_value, &right_value)) {
        return NULL;
    }
    if (pyfastcd_dimension_from_ssize(dimension_value, &dimension) < 0) {
        return NULL;
    }
    if (left_value < 0 || right_value < 0
            || (size_t)left_value >= dimension
            || (size_t)right_value >= dimension) {
        PyErr_SetString(PyExc_IndexError, "basis index is out of range");
        return NULL;
    }
    status = fastcd_basis_product(&product, dimension, (size_t)left_value,
            (size_t)right_value);
    if (status != FASTCD_SUCCESS) {
        pyfastcd_set_status_error(status);
        return NULL;
    }
    return Py_BuildValue("(Ni)", PyLong_FromSize_t(product.index),
            product.sign);
}

// Apply left or right standard-basis multiplication to an element
static PyObject* pyfastcd_basis_action_entry(PyObject* Py_UNUSED(module),
        PyObject* args, bool left_action) {
    PyObject* element_object;
    Py_ssize_t index_value;
    PyFastCDElement* element;
    PyFastCDElement* result;
    size_t dimension;
    FastCDStatus status;

    if (left_action) {
        if (!PyArg_ParseTuple(args, "nO:_basis_lmul", &index_value,
                    &element_object)) {
            return NULL;
        }
    } else if (!PyArg_ParseTuple(args, "On:_basis_rmul", &element_object,
                &index_value)) {
        return NULL;
    }
    if (!PyObject_TypeCheck(element_object, &PyFastCDElementType)) {
        PyErr_SetString(PyExc_TypeError,
                "basis action requires a pyfastcd.Element");
        return NULL;
    }
    element = (PyFastCDElement*)element_object;
    dimension = (size_t)Py_SIZE(element);
    if (index_value < 0 || (size_t)index_value >= dimension) {
        PyErr_SetString(PyExc_IndexError, "basis index is out of range");
        return NULL;
    }
    result = pyfastcd_element_allocate(element->algebra, dimension);
    if (result == NULL) return NULL;
    status = left_action
        ? fastcd_basis_lmul_f64(result->coefficients, (size_t)index_value,
                element->coefficients, dimension)
        : fastcd_basis_rmul_f64(result->coefficients, element->coefficients,
                (size_t)index_value, dimension);
    if (status != FASTCD_SUCCESS) {
        Py_DECREF(result);
        pyfastcd_set_status_error(status);
        return NULL;
    }
    return (PyObject*)result;
}

// Expose left standard-basis multiplication to the Python layer
static PyObject* pyfastcd_basis_lmul_entry(PyObject* module,
        PyObject* args) {
    return pyfastcd_basis_action_entry(module, args, true);
}

// Expose right standard-basis multiplication to the Python layer
static PyObject* pyfastcd_basis_rmul_entry(PyObject* module,
        PyObject* args) {
    return pyfastcd_basis_action_entry(module, args, false);
}

// Apply a left- or right-multiplication operator commutator
static PyObject* pyfastcd_operator_commutator_entry(
        PyObject* Py_UNUSED(module), PyObject* args, bool left_operator) {
    PyObject* a_object;
    PyObject* b_object;
    PyObject* x_object;
    PyFastCDElement* a;
    PyFastCDElement* b;
    PyFastCDElement* x;
    PyFastCDElement* result;
    PyFastCDWorkspace workspace;
    size_t dimension;
    FastCDStatus status;

    if (!PyArg_ParseTuple(args, "OOO:_operator_commutator", &a_object,
                &b_object, &x_object)) {
        return NULL;
    }
    if (!PyObject_TypeCheck(a_object, &PyFastCDElementType)
            || !PyObject_TypeCheck(b_object, &PyFastCDElementType)
            || !PyObject_TypeCheck(x_object, &PyFastCDElementType)) {
        PyErr_SetString(PyExc_TypeError,
                "operator commutator operands must be pyfastcd.Element objects");
        return NULL;
    }
    a = (PyFastCDElement*)a_object;
    b = (PyFastCDElement*)b_object;
    x = (PyFastCDElement*)x_object;
    if (pyfastcd_check_same_dimension(a, b) < 0
            || pyfastcd_check_same_dimension(a, x) < 0) {
        return NULL;
    }
    dimension = (size_t)Py_SIZE(a);
    result = pyfastcd_element_allocate(a->algebra, dimension);
    if (result == NULL) return NULL;
    if (pyfastcd_workspace_for_query(&workspace, dimension,
                left_operator ? fastcd_lop_commutator_workspace_size
                : fastcd_rop_commutator_workspace_size) < 0) {
        Py_DECREF(result);
        return NULL;
    }
    status = left_operator
        ? fastcd_lop_commutator_apply_f64(result->coefficients,
                a->coefficients, b->coefficients, x->coefficients,
                dimension, &workspace.value)
        : fastcd_rop_commutator_apply_f64(result->coefficients,
                a->coefficients, b->coefficients, x->coefficients,
                dimension, &workspace.value);
    pyfastcd_workspace_release(&workspace);
    if (status != FASTCD_SUCCESS) {
        Py_DECREF(result);
        pyfastcd_set_status_error(status);
        return NULL;
    }
    return (PyObject*)result;
}

// Expose a left multiplication-operator commutator to Python
static PyObject* pyfastcd_lop_commutator_entry(PyObject* module,
        PyObject* args) {
    return pyfastcd_operator_commutator_entry(module, args, true);
}

// Expose a right multiplication-operator commutator to Python
static PyObject* pyfastcd_rop_commutator_entry(PyObject* module,
        PyObject* args) {
    return pyfastcd_operator_commutator_entry(module, args, false);
}

/* ---------- Buffer helpers for vectorized operations ---------- */

// Acquire and validate a strided coefficient-array buffer
static int pyfastcd_acquire_element_buffer(PyObject* object,
        Py_buffer* view, size_t dimension, bool writable,
        const char* argument_name) {
    int flags = PyBUF_FORMAT | PyBUF_ND | PyBUF_STRIDES;

    if (writable) flags |= PyBUF_WRITABLE;
    if (PyObject_GetBuffer(object, view, flags) < 0) return -1;
    if (!pyfastcd_native_double_format(view->format)
            || view->itemsize != (Py_ssize_t)sizeof(double)) {
        PyBuffer_Release(view);
        PyErr_Format(PyExc_TypeError,
                "%s must have native float64 storage", argument_name);
        return -1;
    }
    if (view->suboffsets != NULL) {
        PyBuffer_Release(view);
        PyErr_Format(PyExc_ValueError,
                "%s must use direct strided storage", argument_name);
        return -1;
    }
    if (view->ndim < 1 || view->shape == NULL || view->strides == NULL
            || view->shape[view->ndim - 1] != (Py_ssize_t)dimension) {
        PyBuffer_Release(view);
        PyErr_Format(PyExc_ValueError,
                "%s must have a final axis of length %zu",
                argument_name, dimension);
        return -1;
    }
    if (view->strides[view->ndim - 1]
            != (Py_ssize_t)sizeof(double)
            && !(dimension == 1
                && view->strides[view->ndim - 1] == 0)) {
        PyBuffer_Release(view);
        PyErr_Format(PyExc_ValueError,
                "%s must be contiguous along its final axis",
                argument_name);
        return -1;
    }
    if (view->buf != NULL
            && (uintptr_t)view->buf % _Alignof(double) != 0) {
        PyBuffer_Release(view);
        PyErr_Format(PyExc_ValueError,
                "%s must be aligned for float64 access", argument_name);
        return -1;
    }
    for (int axis = 0; axis < view->ndim - 1; axis++) {
        if (view->shape[axis] > 1
                && view->strides[axis]
                    % (Py_ssize_t)_Alignof(double) != 0) {
            PyBuffer_Release(view);
            PyErr_Format(PyExc_ValueError,
                    "%s has an unsupported unaligned stride", argument_name);
            return -1;
        }
    }
    return 0;
}

// Acquire and validate a strided scalar-output buffer
static int pyfastcd_acquire_scalar_buffer(PyObject* object,
        Py_buffer* view, bool writable, const char* argument_name) {
    int flags = PyBUF_FORMAT | PyBUF_ND | PyBUF_STRIDES;

    if (writable) flags |= PyBUF_WRITABLE;
    if (PyObject_GetBuffer(object, view, flags) < 0) return -1;
    if (!pyfastcd_native_double_format(view->format)
            || view->itemsize != (Py_ssize_t)sizeof(double)) {
        PyBuffer_Release(view);
        PyErr_Format(PyExc_TypeError,
                "%s must have native float64 storage", argument_name);
        return -1;
    }
    if (view->suboffsets != NULL) {
        PyBuffer_Release(view);
        PyErr_Format(PyExc_ValueError,
                "%s must use direct strided storage", argument_name);
        return -1;
    }
    if (view->buf != NULL
            && (uintptr_t)view->buf % _Alignof(double) != 0) {
        PyBuffer_Release(view);
        PyErr_Format(PyExc_ValueError,
                "%s must be aligned for float64 access", argument_name);
        return -1;
    }
    if (view->strides != NULL) {
        for (int axis = 0; axis < view->ndim; axis++) {
            if (view->shape[axis] > 1
                    && view->strides[axis]
                        % (Py_ssize_t)_Alignof(double) != 0) {
                PyBuffer_Release(view);
                PyErr_Format(PyExc_ValueError,
                        "%s has an unsupported unaligned stride",
                        argument_name);
                return -1;
            }
        }
    }
    return 0;
}

// Require two element buffers to have identical shapes
static int pyfastcd_matching_element_buffers(const Py_buffer* left,
        const Py_buffer* right, const char* argument_name) {
    if (left->ndim != right->ndim) {
        PyErr_Format(PyExc_ValueError,
                "%s has the wrong number of axes", argument_name);
        return -1;
    }
    for (int axis = 0; axis < left->ndim; axis++) {
        if (left->shape[axis] != right->shape[axis]) {
            PyErr_Format(PyExc_ValueError,
                    "%s has an incompatible shape", argument_name);
            return -1;
        }
    }
    return 0;
}

// Require a scalar output to match an element buffer's batch shape
static int pyfastcd_matching_scalar_output(const Py_buffer* input,
        const Py_buffer* output) {
    if (output->ndim != input->ndim - 1) {
        PyErr_SetString(PyExc_ValueError,
                "scalar output has the wrong number of axes");
        return -1;
    }
    for (int axis = 0; axis < output->ndim; axis++) {
        if (output->shape[axis] != input->shape[axis]) {
            PyErr_SetString(PyExc_ValueError,
                    "scalar output has an incompatible shape");
            return -1;
        }
    }
    return 0;
}

// Require an input to match the output shape or to be one broadcast element
static int pyfastcd_matching_input(const Py_buffer* output,
        const Py_buffer* input, const char* argument_name) {
    // Acquisition has already checked the length of a single element
    if (input->ndim == 1) return 0;
    return pyfastcd_matching_element_buffers(output, input, argument_name);
}

// Require an input to match a scalar output's batch or to be one element
static int pyfastcd_matching_scalar_input(const Py_buffer* input,
        const Py_buffer* output) {
    if (input->ndim == 1) return 0;
    return pyfastcd_matching_scalar_output(input, output);
}

// Compute the number of elements over the leading batch axes of a buffer
static int pyfastcd_batch_count(const Py_buffer* buffer, int batch_ndim,
        size_t* count) {
    size_t result = 1;

    if (batch_ndim > PyBUF_MAX_NDIM) {
        PyErr_SetString(PyExc_ValueError, "too many batch axes");
        return -1;
    }
    for (int axis = 0; axis < batch_ndim; axis++) {
        size_t extent = (size_t)buffer->shape[axis];
        if (extent != 0 && result > SIZE_MAX / extent) {
            PyErr_SetString(PyExc_OverflowError,
                    "batch element count overflow");
            return -1;
        }
        result *= extent;
    }
    *count = result;
    return 0;
}

/* The addresses of the current element in an output and its inputs at one
 * C-order batch index. Stepping adds strides like an odometer, so strided,
 * reversed, and broadcast layouts are visited without dividing a flat
 * index. An input with no batch axes holds one element, which every step
 * reuses. */
typedef struct {
    char* at[4];
    const Py_ssize_t* strides[4];
    const Py_ssize_t* shape;
    int batch_ndim;
    int buffers;
    Py_ssize_t index[PyBUF_MAX_NDIM];
} PyFastCDCursor;

// Strides of an input that repeats one element along every batch axis
static const Py_ssize_t pyfastcd_repeat_strides[PyBUF_MAX_NDIM] = {0};

// Add a buffer whose leading axes are the batch axes, or that has none
static void pyfastcd_cursor_add(PyFastCDCursor* cursor,
        const Py_buffer* buffer, int batch_ndim) {
    cursor->at[cursor->buffers] = (char*)buffer->buf;
    cursor->strides[cursor->buffers] = batch_ndim == cursor->batch_ndim
        ? buffer->strides : pyfastcd_repeat_strides;
    cursor->buffers++;
}

// Point a cursor at the first element of an output with the given batch axes
static void pyfastcd_cursor_start(PyFastCDCursor* cursor,
        const Py_buffer* output, int batch_ndim) {
    cursor->shape = output->shape;
    cursor->batch_ndim = batch_ndim;
    cursor->buffers = 0;
    for (int axis = 0; axis < batch_ndim; axis++) cursor->index[axis] = 0;
    pyfastcd_cursor_add(cursor, output, batch_ndim);
}

// Step a cursor to the next batch index in C order
static void pyfastcd_cursor_next(PyFastCDCursor* cursor) {
    for (int axis = cursor->batch_ndim - 1; axis >= 0; axis--) {
        Py_ssize_t extent = cursor->shape[axis];

        if (++cursor->index[axis] < extent) {
            for (int i = 0; i < cursor->buffers; i++) {
                cursor->at[i] += cursor->strides[i][axis];
            }
            return;
        }
        cursor->index[axis] = 0;
        for (int i = 0; i < cursor->buffers; i++) {
            cursor->at[i] -= (extent - 1) * cursor->strides[i][axis];
        }
    }
}

// Report whether the buffer repeats one element along every batch axis
static bool pyfastcd_whole_buffer_broadcast(const Py_buffer* view) {
    for (int axis = 0; axis < view->ndim - 1; axis++) {
        if (view->strides[axis] != 0) return false;
    }
    return true;
}

// Return the inclusive address envelope touched by a strided buffer
static int pyfastcd_buffer_span(const Py_buffer* view,
        PyFastCDBufferSpan* span, const char* argument_name) {
    uintmax_t negative_extent = 0;
    uintmax_t positive_extent = 0;
    uintptr_t base;

    if (view == NULL || span == NULL) {
        PyErr_SetString(PyExc_RuntimeError, "internal null buffer span");
        return -1;
    }
    if (view->ndim < 0 || view->itemsize <= 0
            || (view->ndim > 0
                && (view->shape == NULL || view->strides == NULL))) {
        PyErr_Format(PyExc_ValueError,
                "%s has invalid buffer metadata", argument_name);
        return -1;
    }
    span->empty = false;
    for (int axis = 0; axis < view->ndim; axis++) {
        Py_ssize_t extent = view->shape[axis];
        Py_ssize_t stride = view->strides[axis];
        uintmax_t magnitude;
        uintmax_t contribution;
        uintmax_t* total;

        if (extent < 0) {
            PyErr_Format(PyExc_ValueError,
                    "%s has a negative shape extent", argument_name);
            return -1;
        }
        if (extent == 0) {
            span->empty = true;
            return 0;
        }
        magnitude = stride < 0
            ? (uintmax_t)(-(stride + 1)) + UINTMAX_C(1)
            : (uintmax_t)stride;
        if (magnitude != 0
                && (uintmax_t)(extent - 1) > UINTMAX_MAX / magnitude) {
            PyErr_Format(PyExc_OverflowError,
                    "%s buffer span is too large", argument_name);
            return -1;
        }
        contribution = (uintmax_t)(extent - 1) * magnitude;
        total = stride < 0 ? &negative_extent : &positive_extent;
        if (*total > UINTMAX_MAX - contribution) {
            PyErr_Format(PyExc_OverflowError,
                    "%s buffer span is too large", argument_name);
            return -1;
        }
        *total += contribution;
    }
    if (negative_extent > (uintmax_t)PY_SSIZE_T_MAX
            || positive_extent > (uintmax_t)PY_SSIZE_T_MAX) {
        PyErr_Format(PyExc_OverflowError,
                "%s buffer displacement exceeds Python index limits",
                argument_name);
        return -1;
    }
    if (view->buf == NULL) {
        PyErr_Format(PyExc_ValueError,
                "%s has null storage for a nonempty buffer", argument_name);
        return -1;
    }
    base = (uintptr_t)view->buf;
    if (negative_extent > (uintmax_t)base
            || positive_extent > (uintmax_t)(UINTPTR_MAX - base)
            || (uintmax_t)(view->itemsize - 1)
                > (uintmax_t)(UINTPTR_MAX - base) - positive_extent) {
        PyErr_Format(PyExc_OverflowError,
                "%s buffer address span overflow", argument_name);
        return -1;
    }
    span->first = base - (uintptr_t)negative_extent;
    span->last = base + (uintptr_t)positive_extent
        + (uintptr_t)(view->itemsize - 1);
    return 0;
}

// Return the address interval of one element within a validated buffer span
static int pyfastcd_record_interval(const Py_buffer* view, size_t flat_index,
        int batch_ndim, size_t record_bytes,
        PyFastCDBufferInterval* interval, const char* argument_name) {
    uintmax_t negative_offset = 0;
    uintmax_t positive_offset = 0;
    size_t remaining = flat_index;
    uintptr_t base = (uintptr_t)view->buf;
    uintmax_t delta;

    for (int axis = batch_ndim - 1; axis >= 0; axis--) {
        size_t extent = (size_t)view->shape[axis];
        size_t index = extent == 0 ? 0 : remaining % extent;
        Py_ssize_t stride = view->strides[axis];
        uintmax_t magnitude = stride < 0
            ? (uintmax_t)(-(stride + 1)) + UINTMAX_C(1)
            : (uintmax_t)stride;
        uintmax_t contribution;
        uintmax_t* total;

        if (extent != 0) remaining /= extent;
        if (magnitude != 0 && (uintmax_t)index > UINTMAX_MAX / magnitude) {
            PyErr_Format(PyExc_OverflowError,
                    "%s element address overflow", argument_name);
            return -1;
        }
        contribution = (uintmax_t)index * magnitude;
        total = stride < 0 ? &negative_offset : &positive_offset;
        if (*total > UINTMAX_MAX - contribution) {
            PyErr_Format(PyExc_OverflowError,
                    "%s element address overflow", argument_name);
            return -1;
        }
        *total += contribution;
    }
    if (positive_offset >= negative_offset) {
        delta = positive_offset - negative_offset;
        if (delta > (uintmax_t)(UINTPTR_MAX - base)) {
            PyErr_Format(PyExc_OverflowError,
                    "%s element address overflow", argument_name);
            return -1;
        }
        interval->first = base + (uintptr_t)delta;
    } else {
        delta = negative_offset - positive_offset;
        if (delta > (uintmax_t)base) {
            PyErr_Format(PyExc_OverflowError,
                    "%s element address overflow", argument_name);
            return -1;
        }
        interval->first = base - (uintptr_t)delta;
    }
    if (record_bytes == 0
            || record_bytes - 1 > UINTPTR_MAX - interval->first) {
        PyErr_Format(PyExc_OverflowError,
                "%s element extent overflow", argument_name);
        return -1;
    }
    interval->last = interval->first + record_bytes - 1;
    return 0;
}

// Order touched memory intervals by their first and last addresses
static int pyfastcd_interval_compare(const void* left_object,
        const void* right_object) {
    const PyFastCDBufferInterval* left = left_object;
    const PyFastCDBufferInterval* right = right_object;

    if (left->first < right->first) return -1;
    if (left->first > right->first) return 1;
    if (left->last < right->last) return -1;
    if (left->last > right->last) return 1;
    return 0;
}

// Test elements against one continuous address span
static int pyfastcd_records_overlap_span(const Py_buffer* view, size_t count,
        int batch_ndim, size_t record_bytes,
        const PyFastCDBufferSpan* span, const char* argument_name,
        bool* overlap) {
    for (size_t record = 0; record < count; record++) {
        PyFastCDBufferInterval interval;

        if (pyfastcd_record_interval(view, record, batch_ndim, record_bytes,
                    &interval, argument_name) < 0) {
            return -1;
        }
        if (interval.first <= span->last && span->first <= interval.last) {
            *overlap = true;
            return 0;
        }
    }
    *overlap = false;
    return 0;
}

// Test the exact intervals of touched elements after intersecting envelopes
static int pyfastcd_exact_buffer_overlap(const Py_buffer* output,
        bool scalar_output, const Py_buffer* input, size_t count,
        size_t dimension, const char* argument_name, bool* overlap) {
    PyFastCDBufferSpan output_span;
    PyFastCDBufferSpan input_span;
    PyFastCDBufferInterval* intervals;
    size_t element_bytes;
    size_t output_record_bytes;
    size_t merged_count;
    bool output_contiguous;
    bool input_contiguous;

    if (dimension > SIZE_MAX / sizeof(double)) {
        PyErr_SetString(PyExc_OverflowError, "element byte extent overflow");
        return -1;
    }
    element_bytes = dimension * sizeof(double);
    output_record_bytes = scalar_output ? sizeof(double) : element_bytes;
    if (pyfastcd_buffer_span(output, &output_span, "output") < 0
            || pyfastcd_buffer_span(input, &input_span, argument_name) < 0) {
        return -1;
    }
    if (output_span.empty || input_span.empty
            || output_span.first > input_span.last
            || input_span.first > output_span.last) {
        *overlap = false;
        return 0;
    }
    output_contiguous = PyBuffer_IsContiguous(output, 'C')
        || PyBuffer_IsContiguous(output, 'F');
    input_contiguous = PyBuffer_IsContiguous(input, 'C')
        || PyBuffer_IsContiguous(input, 'F');
    if (output_contiguous && input_contiguous) {
        *overlap = true;
        return 0;
    }
    if (output_contiguous) {
        return pyfastcd_records_overlap_span(input, count, input->ndim - 1,
                element_bytes, &output_span, argument_name, overlap);
    }
    if (input_contiguous) {
        return pyfastcd_records_overlap_span(output, count,
                scalar_output ? output->ndim : output->ndim - 1,
                output_record_bytes, &input_span, "output", overlap);
    }
    if (count > SIZE_MAX / sizeof(*intervals)) {
        PyErr_SetString(PyExc_OverflowError,
                "buffer overlap interval count overflow");
        return -1;
    }
    intervals = PyMem_Malloc(count * sizeof(*intervals));
    if (intervals == NULL) {
        PyErr_NoMemory();
        return -1;
    }
    for (size_t record = 0; record < count; record++) {
        if (pyfastcd_record_interval(input, record, input->ndim - 1,
                    element_bytes, &intervals[record], argument_name) < 0) {
            PyMem_Free(intervals);
            return -1;
        }
    }
    qsort(intervals, count, sizeof(*intervals), pyfastcd_interval_compare);
    merged_count = 0;
    for (size_t record = 0; record < count; record++) {
        if (merged_count == 0
                || intervals[record].first
                    > intervals[merged_count - 1].last) {
            intervals[merged_count++] = intervals[record];
        } else if (intervals[record].last
                > intervals[merged_count - 1].last) {
            intervals[merged_count - 1].last = intervals[record].last;
        }
    }
    for (size_t record = 0; record < count; record++) {
        PyFastCDBufferInterval candidate;
        size_t lower = 0;
        size_t upper = merged_count;

        if (pyfastcd_record_interval(output, record,
                    scalar_output ? output->ndim : output->ndim - 1,
                    output_record_bytes, &candidate, "output") < 0) {
            PyMem_Free(intervals);
            return -1;
        }
        while (lower < upper) {
            size_t middle = lower + (upper - lower) / 2;
            if (intervals[middle].first <= candidate.last) {
                lower = middle + 1;
            } else {
                upper = middle;
            }
        }
        if (lower > 0 && intervals[lower - 1].last >= candidate.first) {
            PyMem_Free(intervals);
            *overlap = true;
            return 0;
        }
    }
    PyMem_Free(intervals);
    *overlap = false;
    return 0;
}

// Reject exact overlap before an output can overwrite a later input element
static int pyfastcd_require_disjoint_output(const Py_buffer* output,
        bool scalar_output, const Py_buffer* input, size_t count,
        size_t dimension, const char* argument_name) {
    bool overlap;

    if (pyfastcd_exact_buffer_overlap(output, scalar_output, input, count,
                dimension, argument_name, &overlap) < 0) {
        return -1;
    }
    if (overlap) {
        PyErr_Format(PyExc_ValueError,
                "output must not overlap %s", argument_name);
        return -1;
    }
    return 0;
}

// Allocate the workspace required by a vectorized unary operation
static int pyfastcd_unary_workspace(size_t dimension,
        PyFastCDUnaryOperation operation, PyFastCDWorkspace* workspace) {
    (void)dimension;
    (void)operation;
    return pyfastcd_workspace_allocate(workspace, 0, false);
}

// Allocate the workspace required by a vectorized binary operation
static int pyfastcd_binary_workspace(size_t dimension,
        PyFastCDBinaryOperation operation, PyFastCDWorkspace* workspace) {
    switch (operation) {
        case PYFASTCD_BINARY_MULTIPLY:
            return pyfastcd_workspace_for_query(workspace, dimension,
                    fastcd_mul_workspace_size);
        case PYFASTCD_BINARY_IMAG_CROSS:
        case PYFASTCD_BINARY_COMMUTATOR:
            return pyfastcd_workspace_for_query(workspace, dimension,
                    fastcd_imag_cross_workspace_size);
        case PYFASTCD_BINARY_ANTICOMMUTATOR:
            return pyfastcd_workspace_allocate(workspace, 0, false);
        default:
            PyErr_SetString(PyExc_ValueError,
                    "unknown vectorized binary operation");
            return -1;
    }
}

// Apply a selected unary kernel to the coefficients of one element
static FastCDStatus pyfastcd_apply_unary_record(double* out,
        const double* x, size_t dimension,
        PyFastCDUnaryOperation operation,
        const FastCDWorkspaceF64* workspace) {
    (void)workspace;
    switch (operation) {
        case PYFASTCD_UNARY_CONJUGATE:
            return fastcd_conjugate_f64(out, x, dimension);
        case PYFASTCD_UNARY_IMAG_PART:
            return fastcd_imag_part_f64(out, x, dimension);
        case PYFASTCD_UNARY_NORMALIZE:
            return fastcd_normalize_f64(out, x, dimension);
        case PYFASTCD_UNARY_RECIPROCAL:
            return fastcd_reciprocal_f64(out, x, dimension);
        case PYFASTCD_UNARY_SQUARE:
            return fastcd_square_f64(out, x, dimension);
        default:
            return FASTCD_INVALID_DIMENSION;
    }
}

// Apply a selected binary kernel to the coefficients of two elements
static FastCDStatus pyfastcd_apply_binary_record(double* out,
        const double* x, const double* y, size_t dimension,
        PyFastCDBinaryOperation operation,
        const FastCDWorkspaceF64* workspace) {
    switch (operation) {
        case PYFASTCD_BINARY_MULTIPLY:
            return fastcd_mul_f64(out, x, y, dimension, workspace);
        case PYFASTCD_BINARY_IMAG_CROSS:
            return fastcd_imag_cross_f64(out, x, y, dimension, workspace);
        case PYFASTCD_BINARY_COMMUTATOR:
            return fastcd_commutator_f64(out, x, y, dimension, workspace);
        case PYFASTCD_BINARY_ANTICOMMUTATOR:
            return fastcd_anticommutator_f64(out, x, y, dimension);
        default:
            return FASTCD_INVALID_DIMENSION;
    }
}

// Apply a unary kernel across validated strided coefficient buffers
static PyObject* pyfastcd_apply_unary_into(PyObject* Py_UNUSED(module),
        PyObject* args) {
    int operation_value;
    PyObject* out_object;
    PyObject* x_object;
    Py_ssize_t dimension_value;
    size_t dimension;
    size_t count;
    Py_buffer out = {0};
    Py_buffer x = {0};
    PyFastCDWorkspace workspace;
    FastCDStatus status = FASTCD_SUCCESS;

    if (!PyArg_ParseTuple(args, "iOOn:_apply_unary_into",
                &operation_value, &out_object, &x_object,
                &dimension_value)) {
        return NULL;
    }
    if (pyfastcd_dimension_from_ssize(dimension_value, &dimension) < 0) {
        return NULL;
    }
    if (pyfastcd_acquire_element_buffer(out_object, &out, dimension, true,
                "output") < 0) {
        return NULL;
    }
    if (pyfastcd_acquire_element_buffer(x_object, &x, dimension, false,
                "input") < 0) {
        PyBuffer_Release(&out);
        return NULL;
    }
    if (pyfastcd_matching_element_buffers(&out, &x, "input") < 0
            || pyfastcd_batch_count(&out, out.ndim - 1, &count) < 0
            || pyfastcd_require_disjoint_output(&out, false, &x, count,
                dimension, "input") < 0
            || pyfastcd_unary_workspace(dimension,
                (PyFastCDUnaryOperation)operation_value, &workspace) < 0) {
        PyBuffer_Release(&x);
        PyBuffer_Release(&out);
        return NULL;
    }

#define PYFASTCD_RUN_UNARY_LOOP() \
    do { \
        PyFastCDCursor cursor; \
        pyfastcd_cursor_start(&cursor, &out, out.ndim - 1); \
        pyfastcd_cursor_add(&cursor, &x, x.ndim - 1); \
        for (size_t record = 0; record < count; \
                record++, pyfastcd_cursor_next(&cursor)) { \
            status = pyfastcd_apply_unary_record((double*)cursor.at[0], \
                    (const double*)cursor.at[1], dimension, \
                    (PyFastCDUnaryOperation)operation_value, \
                    &workspace.value); \
            if (status != FASTCD_SUCCESS) break; \
        } \
    } while (0)

    if (count >= PYFASTCD_GIL_RELEASE_COUNT) {
        Py_BEGIN_ALLOW_THREADS
        PYFASTCD_RUN_UNARY_LOOP();
        Py_END_ALLOW_THREADS
    } else {
        PYFASTCD_RUN_UNARY_LOOP();
    }
#undef PYFASTCD_RUN_UNARY_LOOP

    pyfastcd_workspace_release(&workspace);
    PyBuffer_Release(&x);
    PyBuffer_Release(&out);
    if (status != FASTCD_SUCCESS) {
        pyfastcd_set_status_error(status);
        return NULL;
    }
    Py_RETURN_NONE;
}

// Validate and execute every coefficient-array multiplication consistently
static PyObject* pyfastcd_multiply_into(PyObject* out_object,
        PyObject* x_object, PyObject* y_object, size_t dimension,
        FastCDAlgorithm algorithm) {
    size_t count;
    Py_buffer out = {0};
    Py_buffer x = {0};
    Py_buffer y = {0};
    PyFastCDWorkspace workspace;
    FastCDStatus status = FASTCD_SUCCESS;

    if (pyfastcd_acquire_element_buffer(out_object, &out, dimension, true,
                "output") < 0) {
        return NULL;
    }
    if (pyfastcd_acquire_element_buffer(x_object, &x, dimension, false,
                "left input") < 0) {
        PyBuffer_Release(&out);
        return NULL;
    }
    if (pyfastcd_acquire_element_buffer(y_object, &y, dimension, false,
                "right input") < 0) {
        PyBuffer_Release(&x);
        PyBuffer_Release(&out);
        return NULL;
    }
    if (pyfastcd_matching_input(&out, &x, "left input") < 0
            || pyfastcd_matching_input(&out, &y, "right input") < 0
            || pyfastcd_batch_count(&out, out.ndim - 1, &count) < 0
            || pyfastcd_require_disjoint_output(&out, false, &x, count,
                dimension, "left input") < 0
            || pyfastcd_require_disjoint_output(&out, false, &y, count,
                dimension, "right input") < 0
            || pyfastcd_require_algorithm_support(algorithm, dimension) < 0
            || pyfastcd_algorithm_workspace(&workspace, dimension,
                algorithm) < 0) {
        PyBuffer_Release(&y);
        PyBuffer_Release(&x);
        PyBuffer_Release(&out);
        return NULL;
    }
    /* Under AUTO, a batch of two or more elements uses the algorithm of
     * fastcd_default_batch_algorithm on every layout, so the contiguous
     * batch call and the strided loop below give the same results. The
     * workspace allocated for AUTO already covers that algorithm. */
    if (algorithm == FASTCD_ALGORITHM_AUTO && count >= 2) {
        (void)fastcd_default_batch_algorithm(dimension, &algorithm);
    }

    if (PyBuffer_IsContiguous(&out, 'C')
            && (PyBuffer_IsContiguous(&x, 'C')
                || pyfastcd_whole_buffer_broadcast(&x))
            && (PyBuffer_IsContiguous(&y, 'C')
                || pyfastcd_whole_buffer_broadcast(&y))) {
        size_t x_stride = pyfastcd_whole_buffer_broadcast(&x)
            ? 0 : dimension;
        size_t y_stride = pyfastcd_whole_buffer_broadcast(&y)
            ? 0 : dimension;

        if (count >= PYFASTCD_GIL_RELEASE_COUNT) {
            Py_BEGIN_ALLOW_THREADS
            status = fastcd_mul_batch_with_algorithm_f64((double*)out.buf,
                    dimension, (const double*)x.buf, x_stride,
                    (const double*)y.buf, y_stride, count, dimension,
                    algorithm, &workspace.value);
            Py_END_ALLOW_THREADS
        } else {
            status = fastcd_mul_batch_with_algorithm_f64((double*)out.buf,
                    dimension, (const double*)x.buf, x_stride,
                    (const double*)y.buf, y_stride, count, dimension,
                    algorithm, &workspace.value);
        }
    } else {
#define PYFASTCD_RUN_MULTIPLY_LOOP() \
        do { \
            PyFastCDCursor cursor; \
            pyfastcd_cursor_start(&cursor, &out, out.ndim - 1); \
            pyfastcd_cursor_add(&cursor, &x, x.ndim - 1); \
            pyfastcd_cursor_add(&cursor, &y, y.ndim - 1); \
            for (size_t record = 0; record < count; \
                    record++, pyfastcd_cursor_next(&cursor)) { \
                status = fastcd_mul_with_algorithm_f64( \
                        (double*)cursor.at[0], (const double*)cursor.at[1], \
                        (const double*)cursor.at[2], dimension, algorithm, \
                        &workspace.value); \
                if (status != FASTCD_SUCCESS) break; \
            } \
        } while (0)

        if (count >= PYFASTCD_GIL_RELEASE_COUNT) {
            Py_BEGIN_ALLOW_THREADS
            PYFASTCD_RUN_MULTIPLY_LOOP();
            Py_END_ALLOW_THREADS
        } else {
            PYFASTCD_RUN_MULTIPLY_LOOP();
        }
#undef PYFASTCD_RUN_MULTIPLY_LOOP
    }

    pyfastcd_workspace_release(&workspace);
    PyBuffer_Release(&y);
    PyBuffer_Release(&x);
    PyBuffer_Release(&out);
    if (status != FASTCD_SUCCESS) {
        pyfastcd_set_status_error(status);
        return NULL;
    }
    Py_RETURN_NONE;
}

// Apply a binary kernel across validated strided coefficient buffers
static PyObject* pyfastcd_apply_binary_into(PyObject* Py_UNUSED(module),
        PyObject* args) {
    int operation_value;
    PyObject* out_object;
    PyObject* x_object;
    PyObject* y_object;
    Py_ssize_t dimension_value;
    size_t dimension;
    size_t count;
    Py_buffer out = {0};
    Py_buffer x = {0};
    Py_buffer y = {0};
    PyFastCDWorkspace workspace;
    FastCDStatus status = FASTCD_SUCCESS;

    if (!PyArg_ParseTuple(args, "iOOOn:_apply_binary_into",
                &operation_value, &out_object, &x_object, &y_object,
                &dimension_value)) {
        return NULL;
    }
    if (pyfastcd_dimension_from_ssize(dimension_value, &dimension) < 0) {
        return NULL;
    }
    if ((PyFastCDBinaryOperation)operation_value
            == PYFASTCD_BINARY_MULTIPLY) {
        return pyfastcd_multiply_into(out_object, x_object, y_object,
                dimension, FASTCD_ALGORITHM_AUTO);
    }
    if (pyfastcd_acquire_element_buffer(out_object, &out, dimension, true,
                "output") < 0) {
        return NULL;
    }
    if (pyfastcd_acquire_element_buffer(x_object, &x, dimension, false,
                "left input") < 0) {
        PyBuffer_Release(&out);
        return NULL;
    }
    if (pyfastcd_acquire_element_buffer(y_object, &y, dimension, false,
                "right input") < 0) {
        PyBuffer_Release(&x);
        PyBuffer_Release(&out);
        return NULL;
    }
    if (pyfastcd_matching_input(&out, &x, "left input") < 0
            || pyfastcd_matching_input(&out, &y, "right input") < 0
            || pyfastcd_batch_count(&out, out.ndim - 1, &count) < 0
            || pyfastcd_require_disjoint_output(&out, false, &x, count,
                dimension, "left input") < 0
            || pyfastcd_require_disjoint_output(&out, false, &y, count,
                dimension, "right input") < 0
            || pyfastcd_binary_workspace(dimension,
                (PyFastCDBinaryOperation)operation_value, &workspace) < 0) {
        PyBuffer_Release(&y);
        PyBuffer_Release(&x);
        PyBuffer_Release(&out);
        return NULL;
    }

#define PYFASTCD_RUN_BINARY_LOOP() \
        do { \
            PyFastCDCursor cursor; \
            pyfastcd_cursor_start(&cursor, &out, out.ndim - 1); \
            pyfastcd_cursor_add(&cursor, &x, x.ndim - 1); \
            pyfastcd_cursor_add(&cursor, &y, y.ndim - 1); \
            for (size_t record = 0; record < count; \
                    record++, pyfastcd_cursor_next(&cursor)) { \
                status = pyfastcd_apply_binary_record((double*)cursor.at[0], \
                        (const double*)cursor.at[1], \
                        (const double*)cursor.at[2], dimension, \
                        (PyFastCDBinaryOperation)operation_value, \
                        &workspace.value); \
                if (status != FASTCD_SUCCESS) break; \
            } \
        } while (0)

        if (count >= PYFASTCD_GIL_RELEASE_COUNT) {
            Py_BEGIN_ALLOW_THREADS
            PYFASTCD_RUN_BINARY_LOOP();
            Py_END_ALLOW_THREADS
        } else {
            PYFASTCD_RUN_BINARY_LOOP();
        }
#undef PYFASTCD_RUN_BINARY_LOOP

    pyfastcd_workspace_release(&workspace);
    PyBuffer_Release(&y);
    PyBuffer_Release(&x);
    PyBuffer_Release(&out);
    if (status != FASTCD_SUCCESS) {
        pyfastcd_set_status_error(status);
        return NULL;
    }
    Py_RETURN_NONE;
}

// Apply an explicitly selected multiplication algorithm to coefficient buffers
static PyObject* pyfastcd_apply_multiply_into(PyObject* Py_UNUSED(module),
        PyObject* args) {
    int algorithm_code;
    PyObject* out_object;
    PyObject* x_object;
    PyObject* y_object;
    Py_ssize_t dimension_value;
    size_t dimension;
    FastCDAlgorithm algorithm;

    if (!PyArg_ParseTuple(args, "iOOOn:_apply_multiply_into",
                &algorithm_code, &out_object, &x_object, &y_object,
                &dimension_value)) {
        return NULL;
    }
    if (pyfastcd_algorithm_from_code(algorithm_code, &algorithm) < 0
            || pyfastcd_dimension_from_ssize(dimension_value, &dimension) < 0) {
        return NULL;
    }
    return pyfastcd_multiply_into(out_object, x_object, y_object, dimension,
            algorithm);
}

// Apply a scalar-valued kernel across validated coefficient buffers
static PyObject* pyfastcd_apply_scalar_into(PyObject* Py_UNUSED(module),
        PyObject* args) {
    int operation_value;
    PyObject* out_object;
    PyObject* x_object;
    PyObject* y_object = Py_None;
    Py_ssize_t dimension_value;
    size_t dimension;
    size_t count;
    Py_buffer out = {0};
    Py_buffer x = {0};
    Py_buffer y = {0};
    bool has_y;
    FastCDStatus status = FASTCD_SUCCESS;

    if (!PyArg_ParseTuple(args, "iOOOn:_apply_scalar_into",
                &operation_value, &out_object, &x_object, &y_object,
                &dimension_value)) {
        return NULL;
    }
    if (pyfastcd_dimension_from_ssize(dimension_value, &dimension) < 0) {
        return NULL;
    }
    has_y = (PyFastCDScalarOperation)operation_value == PYFASTCD_SCALAR_INNER;
    if (pyfastcd_acquire_scalar_buffer(out_object, &out, true,
                "output") < 0) {
        return NULL;
    }
    if (pyfastcd_acquire_element_buffer(x_object, &x, dimension, false,
                "left input") < 0) {
        PyBuffer_Release(&out);
        return NULL;
    }
    if (has_y && pyfastcd_acquire_element_buffer(y_object, &y, dimension,
                false, "right input") < 0) {
        PyBuffer_Release(&x);
        PyBuffer_Release(&out);
        return NULL;
    }
    if (pyfastcd_matching_scalar_input(&x, &out) < 0
            || (has_y && pyfastcd_matching_scalar_input(&y, &out) < 0)
            || pyfastcd_batch_count(&out, out.ndim, &count) < 0
            || pyfastcd_require_disjoint_output(&out, true, &x, count,
                dimension, "left input") < 0
            || (has_y && pyfastcd_require_disjoint_output(&out, true, &y,
                count, dimension, "right input") < 0)) {
        if (has_y) PyBuffer_Release(&y);
        PyBuffer_Release(&x);
        PyBuffer_Release(&out);
        return NULL;
    }

#define PYFASTCD_RUN_SCALAR_LOOP() \
    do { \
        PyFastCDCursor cursor; \
        pyfastcd_cursor_start(&cursor, &out, out.ndim); \
        pyfastcd_cursor_add(&cursor, &x, x.ndim - 1); \
        if (has_y) pyfastcd_cursor_add(&cursor, &y, y.ndim - 1); \
        for (size_t record = 0; record < count; \
                record++, pyfastcd_cursor_next(&cursor)) { \
            double* out_pointer = (double*)cursor.at[0]; \
            const double* x_pointer = (const double*)cursor.at[1]; \
            if ((PyFastCDScalarOperation)operation_value \
                    == PYFASTCD_SCALAR_INNER) { \
                status = fastcd_inner_f64(out_pointer, x_pointer, \
                        (const double*)cursor.at[2], dimension); \
            } else if ((PyFastCDScalarOperation)operation_value \
                    == PYFASTCD_SCALAR_NORM_SQUARED) { \
                status = fastcd_norm_squared_f64(out_pointer, x_pointer, \
                        dimension); \
            } else if ((PyFastCDScalarOperation)operation_value \
                    == PYFASTCD_SCALAR_NORM) { \
                status = fastcd_norm_f64(out_pointer, x_pointer, dimension); \
            } else { \
                status = FASTCD_INVALID_DIMENSION; \
            } \
            if (status != FASTCD_SUCCESS) break; \
        } \
    } while (0)

    if (count >= PYFASTCD_GIL_RELEASE_COUNT) {
        Py_BEGIN_ALLOW_THREADS
        PYFASTCD_RUN_SCALAR_LOOP();
        Py_END_ALLOW_THREADS
    } else {
        PYFASTCD_RUN_SCALAR_LOOP();
    }
#undef PYFASTCD_RUN_SCALAR_LOOP

    if (has_y) PyBuffer_Release(&y);
    PyBuffer_Release(&x);
    PyBuffer_Release(&out);
    if (status != FASTCD_SUCCESS) {
        pyfastcd_set_status_error(status);
        return NULL;
    }
    Py_RETURN_NONE;
}

// Apply the associator across validated coefficient buffers
static PyObject* pyfastcd_apply_associator_into(
        PyObject* Py_UNUSED(module), PyObject* args) {
    PyObject* out_object;
    PyObject* x_object;
    PyObject* y_object;
    PyObject* z_object;
    Py_ssize_t dimension_value;
    size_t dimension;
    size_t count;
    Py_buffer out = {0};
    Py_buffer x = {0};
    Py_buffer y = {0};
    Py_buffer z = {0};
    PyFastCDWorkspace workspace;
    FastCDStatus status = FASTCD_SUCCESS;

    if (!PyArg_ParseTuple(args, "OOOOn:_apply_associator_into", &out_object,
                &x_object, &y_object, &z_object, &dimension_value)) {
        return NULL;
    }
    if (pyfastcd_dimension_from_ssize(dimension_value, &dimension) < 0) {
        return NULL;
    }
    if (pyfastcd_acquire_element_buffer(out_object, &out, dimension, true,
                "output") < 0) return NULL;
    if (pyfastcd_acquire_element_buffer(x_object, &x, dimension, false,
                "first input") < 0) goto associator_release_out;
    if (pyfastcd_acquire_element_buffer(y_object, &y, dimension, false,
                "second input") < 0) goto associator_release_x;
    if (pyfastcd_acquire_element_buffer(z_object, &z, dimension, false,
                "third input") < 0) goto associator_release_y;
    if (pyfastcd_matching_input(&out, &x, "first input") < 0
            || pyfastcd_matching_input(&out, &y, "second input") < 0
            || pyfastcd_matching_input(&out, &z, "third input") < 0
            || pyfastcd_batch_count(&out, out.ndim - 1, &count) < 0
            || pyfastcd_require_disjoint_output(&out, false, &x, count,
                dimension, "first input") < 0
            || pyfastcd_require_disjoint_output(&out, false, &y, count,
                dimension, "second input") < 0
            || pyfastcd_require_disjoint_output(&out, false, &z, count,
                dimension, "third input") < 0
            || pyfastcd_workspace_for_query(&workspace, dimension,
                fastcd_associator_workspace_size) < 0) {
        goto associator_release_z;
    }

#define PYFASTCD_RUN_ASSOCIATOR_LOOP() \
    do { \
        PyFastCDCursor cursor; \
        pyfastcd_cursor_start(&cursor, &out, out.ndim - 1); \
        pyfastcd_cursor_add(&cursor, &x, x.ndim - 1); \
        pyfastcd_cursor_add(&cursor, &y, y.ndim - 1); \
        pyfastcd_cursor_add(&cursor, &z, z.ndim - 1); \
        for (size_t record = 0; record < count; \
                record++, pyfastcd_cursor_next(&cursor)) { \
            status = fastcd_associator_f64((double*)cursor.at[0], \
                    (const double*)cursor.at[1], \
                    (const double*)cursor.at[2], \
                    (const double*)cursor.at[3], dimension, \
                    &workspace.value); \
            if (status != FASTCD_SUCCESS) break; \
        } \
    } while (0)

    if (count >= PYFASTCD_GIL_RELEASE_COUNT) {
        Py_BEGIN_ALLOW_THREADS
        PYFASTCD_RUN_ASSOCIATOR_LOOP();
        Py_END_ALLOW_THREADS
    } else {
        PYFASTCD_RUN_ASSOCIATOR_LOOP();
    }
#undef PYFASTCD_RUN_ASSOCIATOR_LOOP

    pyfastcd_workspace_release(&workspace);
    PyBuffer_Release(&z);
    PyBuffer_Release(&y);
    PyBuffer_Release(&x);
    PyBuffer_Release(&out);
    if (status != FASTCD_SUCCESS) {
        pyfastcd_set_status_error(status);
        return NULL;
    }
    Py_RETURN_NONE;

associator_release_z:
    PyBuffer_Release(&z);
associator_release_y:
    PyBuffer_Release(&y);
associator_release_x:
    PyBuffer_Release(&x);
associator_release_out:
    PyBuffer_Release(&out);
    return NULL;
}

// Apply left or right basis multiplication across coefficient buffers
static PyObject* pyfastcd_apply_basis_into(PyObject* Py_UNUSED(module),
        PyObject* args) {
    int left_action;
    Py_ssize_t index_value;
    PyObject* out_object;
    PyObject* x_object;
    Py_ssize_t dimension_value;
    size_t dimension;
    size_t count;
    Py_buffer out = {0};
    Py_buffer x = {0};
    FastCDStatus status = FASTCD_SUCCESS;

    if (!PyArg_ParseTuple(args, "pnOOn:_apply_basis_into", &left_action,
                &index_value, &out_object, &x_object, &dimension_value)) {
        return NULL;
    }
    if (pyfastcd_dimension_from_ssize(dimension_value, &dimension) < 0) {
        return NULL;
    }
    if (index_value < 0 || (size_t)index_value >= dimension) {
        PyErr_SetString(PyExc_IndexError, "basis index is out of range");
        return NULL;
    }
    if (pyfastcd_acquire_element_buffer(out_object, &out, dimension, true,
                "output") < 0) return NULL;
    if (pyfastcd_acquire_element_buffer(x_object, &x, dimension, false,
                "input") < 0) {
        PyBuffer_Release(&out);
        return NULL;
    }
    if (pyfastcd_matching_element_buffers(&out, &x, "input") < 0
            || pyfastcd_batch_count(&out, out.ndim - 1, &count) < 0
            || pyfastcd_require_disjoint_output(&out, false, &x, count,
                dimension, "input") < 0) {
        PyBuffer_Release(&x);
        PyBuffer_Release(&out);
        return NULL;
    }

#define PYFASTCD_RUN_BASIS_LOOP() \
    do { \
        PyFastCDCursor cursor; \
        pyfastcd_cursor_start(&cursor, &out, out.ndim - 1); \
        pyfastcd_cursor_add(&cursor, &x, x.ndim - 1); \
        for (size_t record = 0; record < count; \
                record++, pyfastcd_cursor_next(&cursor)) { \
            double* out_pointer = (double*)cursor.at[0]; \
            const double* x_pointer = (const double*)cursor.at[1]; \
            status = left_action \
                ? fastcd_basis_lmul_f64(out_pointer, (size_t)index_value, \
                        x_pointer, dimension) \
                : fastcd_basis_rmul_f64(out_pointer, x_pointer, \
                        (size_t)index_value, dimension); \
            if (status != FASTCD_SUCCESS) break; \
        } \
    } while (0)

    if (count >= PYFASTCD_GIL_RELEASE_COUNT) {
        Py_BEGIN_ALLOW_THREADS
        PYFASTCD_RUN_BASIS_LOOP();
        Py_END_ALLOW_THREADS
    } else {
        PYFASTCD_RUN_BASIS_LOOP();
    }
#undef PYFASTCD_RUN_BASIS_LOOP

    PyBuffer_Release(&x);
    PyBuffer_Release(&out);
    if (status != FASTCD_SUCCESS) {
        pyfastcd_set_status_error(status);
        return NULL;
    }
    Py_RETURN_NONE;
}

// Apply an operator commutator across validated coefficient buffers
static PyObject* pyfastcd_apply_operator_into(PyObject* Py_UNUSED(module),
        PyObject* args) {
    int left_operator;
    PyObject* out_object;
    PyObject* a_object;
    PyObject* b_object;
    PyObject* x_object;
    Py_ssize_t dimension_value;
    size_t dimension;
    size_t count;
    Py_buffer out = {0};
    Py_buffer a = {0};
    Py_buffer b = {0};
    Py_buffer x = {0};
    PyFastCDWorkspace workspace;
    FastCDStatus status = FASTCD_SUCCESS;

    if (!PyArg_ParseTuple(args, "pOOOOn:_apply_operator_into",
                &left_operator, &out_object, &a_object, &b_object, &x_object,
                &dimension_value)) {
        return NULL;
    }
    if (pyfastcd_dimension_from_ssize(dimension_value, &dimension) < 0) {
        return NULL;
    }
    if (pyfastcd_acquire_element_buffer(out_object, &out, dimension, true,
                "output") < 0) return NULL;
    if (pyfastcd_acquire_element_buffer(a_object, &a, dimension, false,
                "a") < 0) goto operator_release_out;
    if (pyfastcd_acquire_element_buffer(b_object, &b, dimension, false,
                "b") < 0) goto operator_release_a;
    if (pyfastcd_acquire_element_buffer(x_object, &x, dimension, false,
                "x") < 0) goto operator_release_b;
    if (pyfastcd_matching_input(&out, &a, "a") < 0
            || pyfastcd_matching_input(&out, &b, "b") < 0
            || pyfastcd_matching_input(&out, &x, "x") < 0
            || pyfastcd_batch_count(&out, out.ndim - 1, &count) < 0
            || pyfastcd_require_disjoint_output(&out, false, &a, count,
                dimension, "a") < 0
            || pyfastcd_require_disjoint_output(&out, false, &b, count,
                dimension, "b") < 0
            || pyfastcd_require_disjoint_output(&out, false, &x, count,
                dimension, "x") < 0
            || pyfastcd_workspace_for_query(&workspace, dimension,
                left_operator ? fastcd_lop_commutator_workspace_size
                : fastcd_rop_commutator_workspace_size) < 0) {
        goto operator_release_x;
    }

#define PYFASTCD_RUN_OPERATOR_LOOP() \
    do { \
        PyFastCDCursor cursor; \
        pyfastcd_cursor_start(&cursor, &out, out.ndim - 1); \
        pyfastcd_cursor_add(&cursor, &a, a.ndim - 1); \
        pyfastcd_cursor_add(&cursor, &b, b.ndim - 1); \
        pyfastcd_cursor_add(&cursor, &x, x.ndim - 1); \
        for (size_t record = 0; record < count; \
                record++, pyfastcd_cursor_next(&cursor)) { \
            double* out_pointer = (double*)cursor.at[0]; \
            const double* a_pointer = (const double*)cursor.at[1]; \
            const double* b_pointer = (const double*)cursor.at[2]; \
            const double* x_pointer = (const double*)cursor.at[3]; \
            status = left_operator \
                ? fastcd_lop_commutator_apply_f64(out_pointer, a_pointer, \
                        b_pointer, x_pointer, dimension, &workspace.value) \
                : fastcd_rop_commutator_apply_f64(out_pointer, a_pointer, \
                        b_pointer, x_pointer, dimension, &workspace.value); \
            if (status != FASTCD_SUCCESS) break; \
        } \
    } while (0)

    if (count >= PYFASTCD_GIL_RELEASE_COUNT) {
        Py_BEGIN_ALLOW_THREADS
        PYFASTCD_RUN_OPERATOR_LOOP();
        Py_END_ALLOW_THREADS
    } else {
        PYFASTCD_RUN_OPERATOR_LOOP();
    }
#undef PYFASTCD_RUN_OPERATOR_LOOP

    pyfastcd_workspace_release(&workspace);
    PyBuffer_Release(&x);
    PyBuffer_Release(&b);
    PyBuffer_Release(&a);
    PyBuffer_Release(&out);
    if (status != FASTCD_SUCCESS) {
        pyfastcd_set_status_error(status);
        return NULL;
    }
    Py_RETURN_NONE;

operator_release_x:
    PyBuffer_Release(&x);
operator_release_b:
    PyBuffer_Release(&b);
operator_release_a:
    PyBuffer_Release(&a);
operator_release_out:
    PyBuffer_Release(&out);
    return NULL;
}

/* ---------- Type and module definitions ---------- */

static PySequenceMethods pyfastcd_element_sequence = {
    .sq_length = pyfastcd_element_length,
    .sq_item = pyfastcd_element_sequence_item
};

static PyMappingMethods pyfastcd_element_mapping = {
    .mp_length = pyfastcd_element_length,
    .mp_subscript = pyfastcd_element_subscript
};

static PyBufferProcs pyfastcd_element_buffer = {
    .bf_getbuffer = pyfastcd_element_getbuffer,
    .bf_releasebuffer = NULL
};

static PyNumberMethods pyfastcd_element_number = {
    .nb_add = pyfastcd_element_add,
    .nb_subtract = pyfastcd_element_subtract,
    .nb_multiply = pyfastcd_element_multiply,
    .nb_power = pyfastcd_element_power,
    .nb_negative = pyfastcd_element_negative,
    .nb_positive = pyfastcd_element_positive,
    .nb_bool = pyfastcd_element_bool,
    .nb_true_divide = pyfastcd_element_true_divide,
    .nb_absolute = pyfastcd_element_absolute
};

#ifdef Py_TPFLAGS_ITEMS_AT_END
#  define PYFASTCD_ITEMS_AT_END Py_TPFLAGS_ITEMS_AT_END
#else
#  define PYFASTCD_ITEMS_AT_END 0
#endif

PyDoc_STRVAR(pyfastcd_element_type_doc,
"An immutable element of a Cayley-Dickson algebra or scalar of a finite field.\n"
"\n"
"An element belongs to a parent, an Algebra or, for a field scalar, a\n"
"FiniteField, and it is created by the methods of the parent; the class\n"
"cannot be called directly or subclassed. Its coefficients are stored\n"
"contiguously with the parent's dtype and ``coefficient_shape``: float64\n"
"over R, complex128 over C, and over a finite field the uint32 coordinates\n"
"of each coefficient in the polynomial basis.\n"
"\n"
"An element is immutable and hashable, and every operation returns a new\n"
"element. An element equal to a coefficient scalar has the hash of that\n"
"scalar. ``np.asarray(x)`` and ``memoryview(x)`` read the coefficients\n"
"without copying them.\n"
"\n"
"Operators combine an element with elements and arrays of the same parent\n"
"and with coefficient-field scalars: ``+`` and ``-`` place a scalar at\n"
"coordinate zero, and ``*`` and ``/`` apply it to every coordinate. The\n"
"named methods, such as ``inner()`` and ``commutator()``, take Element\n"
"operands of the same parent. Conjugation negates every coordinate but the\n"
"first and leaves each coefficient as it is, so complex coefficients are\n"
"not conjugated.\n"
"\n"
"``quadratic_norm()`` and ``norm_squared()`` return the sum of the squares\n"
"of the coefficients, while ``norm()``, ``abs()``, and ``normalized()``\n"
"need real coefficients. ``reciprocal()`` raises ``ZeroDivisionError`` when\n"
"the quadratic norm is zero, which over C and finite fields happens for\n"
"some nonzero elements. A scalar of a coefficient field has no length and\n"
"cannot be indexed, and its coordinates are read through ``coefficients``.\n"
"\n"
"Powers are written ``x ** k``, since ``^`` is Python's bitwise XOR. An\n"
"integer power is computed by squaring in a fixed order, with ``x ** 2``\n"
"computed by ``square()``, and a negative power is the power of the\n"
"reciprocal. Over R the exponent must fit a C ``long long``, and over C and\n"
"finite fields it may be any Python integer. Multiplication is not\n"
"associative from dimension 8 on, and from dimension 16 on a product of\n"
"nonzero elements can be zero, so the grouping of a product must be written\n"
"with parentheses.");

static PyTypeObject PyFastCDElementType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "pyfastcd.Element",
    .tp_basicsize = offsetof(PyFastCDElement, coefficients),
    .tp_itemsize = sizeof(double),
    .tp_dealloc = (destructor)pyfastcd_element_dealloc,
    .tp_repr = pyfastcd_element_repr,
    .tp_as_number = &pyfastcd_element_number,
    .tp_as_sequence = &pyfastcd_element_sequence,
    .tp_as_mapping = &pyfastcd_element_mapping,
    .tp_as_buffer = &pyfastcd_element_buffer,
    .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_GC
        | PYFASTCD_ITEMS_AT_END,
    .tp_doc = pyfastcd_element_type_doc,
    .tp_richcompare = pyfastcd_element_richcompare,
    .tp_iter = pyfastcd_element_iter,
    .tp_hash = pyfastcd_element_hash,
    .tp_traverse = (traverseproc)pyfastcd_element_traverse,
    .tp_clear = (inquiry)pyfastcd_element_clear,
    .tp_methods = pyfastcd_element_methods,
    .tp_getset = pyfastcd_element_getset,
    .tp_new = pyfastcd_element_new_forbidden
};

_Static_assert(offsetof(PyFastCDElement, coefficients)
        % _Alignof(double) == 0,
        "Element coefficient storage must be aligned for double");

// Return the linked native library version to Python
static PyObject* pyfastcd_version(PyObject* Py_UNUSED(module),
        PyObject* Py_UNUSED(arguments)) {
    return PyUnicode_FromString(fastcd_version_string());
}

// Share exact scalar comparison normalization with ElementArray
static PyObject* pyfastcd_comparison_scalar_entry(PyObject* Py_UNUSED(module),
        PyObject* value) {
    return pyfastcd_comparison_scalar(value);
}

static PyMethodDef pyfastcd_module_methods[] = {
    {"_extended_element", pyfastcd_extended_element, METH_VARARGS,
     "Construct an Element of a complex or finite-field parent from its bytes."},
    {"_apply_elements", pyfastcd_apply_elements_entry, METH_VARARGS,
     "Apply an operation to complex or finite-field Elements of one parent."},
    {"_version", pyfastcd_version, METH_NOARGS,
     "Return the linked fastCD library version."},
    {"_comparison_scalar", pyfastcd_comparison_scalar_entry, METH_O,
     "Normalize a scalar for comparison without losing numeric precision."},
    {"_element", pyfastcd_element_from_object, METH_VARARGS,
     "Construct an owned Element for an Algebra."},
    {"_scalar", pyfastcd_scalar_element, METH_VARARGS,
     "Construct a scalar Element for an Algebra."},
    {"_basis", pyfastcd_basis_element, METH_VARARGS,
     "Construct a standard-basis Element for an Algebra."},
    {"_algorithm", pyfastcd_algorithm_entry, METH_VARARGS,
     "Map an algorithm name onto its code and check dimension support."},
    {"_default_algorithm", pyfastcd_default_algorithm_entry, METH_VARARGS,
     "Return the name of the algorithm that automatic selection uses."},
    {"_default_batch_algorithm", pyfastcd_default_batch_algorithm_entry, METH_VARARGS,
     "Return the name of the algorithm automatic selection uses for batches."},
    {"_default_sum_algorithm", pyfastcd_default_sum_algorithm_entry, METH_VARARGS,
     "Return the name of the algorithm automatic selection uses for fused sums."},
    {"_mul_sum", pyfastcd_mul_sum_entry, METH_VARARGS,
     "Write a fused sum of products or a covariance of prepared operands."},
    {"_multiply_element", pyfastcd_multiply_element_entry, METH_VARARGS,
     "Multiply two Elements with an explicitly selected algorithm."},
    {"_basis_product", pyfastcd_basis_product_entry, METH_VARARGS,
     "Return the index and sign of a standard-basis product."},
    {"_basis_lmul", pyfastcd_basis_lmul_entry, METH_VARARGS,
     "Apply left standard-basis multiplication to an Element."},
    {"_basis_rmul", pyfastcd_basis_rmul_entry, METH_VARARGS,
     "Apply right standard-basis multiplication to an Element."},
    {"_lop_commutator", pyfastcd_lop_commutator_entry, METH_VARARGS,
     "Apply a left multiplication-operator commutator."},
    {"_rop_commutator", pyfastcd_rop_commutator_entry, METH_VARARGS,
     "Apply a right multiplication-operator commutator."},
    {"_apply_unary_into", pyfastcd_apply_unary_into, METH_VARARGS,
     "Apply a unary operation to coefficient buffers."},
    {"_apply_binary_into", pyfastcd_apply_binary_into, METH_VARARGS,
     "Apply a binary operation to coefficient buffers."},
    {"_apply_multiply_into", pyfastcd_apply_multiply_into, METH_VARARGS,
     "Apply a selected multiplication algorithm to coefficient buffers."},
    {"_apply_scalar_into", pyfastcd_apply_scalar_into, METH_VARARGS,
     "Apply a scalar-valued operation to coefficient buffers."},
    {"_apply_associator_into", pyfastcd_apply_associator_into, METH_VARARGS,
     "Apply associators to coefficient buffers."},
    {"_apply_basis_into", pyfastcd_apply_basis_into, METH_VARARGS,
     "Apply standard-basis multiplication to coefficient buffers."},
    {"_apply_operator_into", pyfastcd_apply_operator_into, METH_VARARGS,
     "Apply operator commutators to coefficient buffers."},
    {NULL, NULL, 0, NULL}};

static struct PyModuleDef pyfastcd_module = {
    PyModuleDef_HEAD_INIT,
    .m_name = "pyfastcd._core",
    .m_doc = "Compiled scalar and buffer kernels for pyfastcd.",
    .m_size = -1,
    .m_methods = pyfastcd_module_methods
};

// Initialize the compiled pyfastcd core module and Element type
PyMODINIT_FUNC PyInit__core(void) {
    PyObject* module;

    if (PyType_Ready(&PyFastCDElementType) < 0) return NULL;
    pyfastcd_context_name = PyUnicode_InternFromString("_ctx");
    pyfastcd_field_name = PyUnicode_InternFromString("_field");
    if (pyfastcd_context_name == NULL || pyfastcd_field_name == NULL) {
        return NULL;
    }
    module = PyModule_Create(&pyfastcd_module);
    if (module == NULL) return NULL;
    Py_INCREF(&PyFastCDElementType);
    if (PyModule_AddObject(module, "Element",
                (PyObject*)&PyFastCDElementType) < 0) {
        Py_DECREF(&PyFastCDElementType);
        Py_DECREF(module);
        return NULL;
    }

#define PYFASTCD_ADD_INT_CONSTANT(name, value) \
    do { \
        if (PyModule_AddIntConstant(module, name, (long)(value)) < 0) { \
            Py_DECREF(module); \
            return NULL; \
        } \
    } while (0)

    PYFASTCD_ADD_INT_CONSTANT("_UNARY_CONJUGATE",
            PYFASTCD_UNARY_CONJUGATE);
    PYFASTCD_ADD_INT_CONSTANT("_UNARY_IMAG_PART",
            PYFASTCD_UNARY_IMAG_PART);
    PYFASTCD_ADD_INT_CONSTANT("_UNARY_NORMALIZE",
            PYFASTCD_UNARY_NORMALIZE);
    PYFASTCD_ADD_INT_CONSTANT("_UNARY_RECIPROCAL",
            PYFASTCD_UNARY_RECIPROCAL);
    PYFASTCD_ADD_INT_CONSTANT("_UNARY_SQUARE", PYFASTCD_UNARY_SQUARE);
    PYFASTCD_ADD_INT_CONSTANT("_BINARY_MULTIPLY",
            PYFASTCD_BINARY_MULTIPLY);
    PYFASTCD_ADD_INT_CONSTANT("_BINARY_IMAG_CROSS",
            PYFASTCD_BINARY_IMAG_CROSS);
    PYFASTCD_ADD_INT_CONSTANT("_BINARY_COMMUTATOR",
            PYFASTCD_BINARY_COMMUTATOR);
    PYFASTCD_ADD_INT_CONSTANT("_BINARY_ANTICOMMUTATOR",
            PYFASTCD_BINARY_ANTICOMMUTATOR);
    PYFASTCD_ADD_INT_CONSTANT("_SCALAR_INNER", PYFASTCD_SCALAR_INNER);
    PYFASTCD_ADD_INT_CONSTANT("_SCALAR_NORM_SQUARED",
            PYFASTCD_SCALAR_NORM_SQUARED);
    PYFASTCD_ADD_INT_CONSTANT("_SCALAR_NORM", PYFASTCD_SCALAR_NORM);
#undef PYFASTCD_ADD_INT_CONSTANT

    return module;
}
