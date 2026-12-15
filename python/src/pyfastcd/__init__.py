"""Fast, matrix-free Cayley-Dickson arithmetic over R, C, and finite fields.

``pyfastcd`` provides immutable scalar elements and NumPy-backed element
arrays. Coefficients are real ``float64`` by default; the selectors
``char`` and ``deg`` choose complex (``deg=2``) or finite-field (``char=p``)
coefficients instead, and a real parent rejects complex values.
Arithmetic runs in the compiled fastCD kernels, which build no
multiplication or operator matrices, and the Python API returns
mathematical values rather than native status codes or workspace buffers.

The conventional abbreviation is ``fcd``::

    import pyfastcd as fcd

    H = fcd.Algebra(dimension=4)
    a = H([1, 2, 3, 4])
    b = a ** 2

Use ``**`` for powers. In ordinary Python, ``^`` is bitwise XOR and is not
overridden as exponentiation.

Public API
----------
Algebra
    Immutable, cached parent and primary constructor.
Element
    Immutable scalar element backed directly by native coefficient storage.
ElementArray
    NumPy-backed batch with leading-axis broadcasting.
FiniteField
    Immutable finite coefficient field with a fixed polynomial basis.
BasisProduct
    Signed standard-basis multiplication result.
cd_element
    Convenience constructor that infers a power-of-two dimension.

Notes
-----
No operation conjugates complex coefficients. CD conjugation negates the
imaginary coordinates without conjugating their values, and
``quadratic_norm()`` returns the quadratic form ``sum_i x_i**2`` in the
coefficient field rather than a sum of absolute squares.
"""

from ._algebra import Algebra, BasisProduct, cd_element
from ._array import ElementArray
from ._core import Element, _version
from ._field import FiniteField

__version__ = _version()

__all__ = [
    "__version__",
    "Algebra",
    "BasisProduct",
    "Element",
    "ElementArray",
    "cd_element",
    "FiniteField",
]
