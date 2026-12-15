"""Private type aliases for real scalars, shared by _array.py and the stubs.

The union of concrete types avoids :class:`typing.SupportsFloat`, which
NumPy's complex scalar types satisfy although real parents reject complex
values. The ndarray arm admits the real dtypes and a zero-dimensional
shape, but only the runtime enforces that shape, since NumPy's factory
return annotations do not reliably carry array shapes.
"""

from __future__ import annotations

from decimal import Decimal
from fractions import Fraction
from typing import Any, TypeAlias

import numpy as np

_RealNumericDType: TypeAlias = np.bool_ | np.integer[Any] | np.floating[Any]
_RealScalarArray: TypeAlias = np.ndarray[
    tuple[()], np.dtype[_RealNumericDType]
]
_RealScalar: TypeAlias = (
    bool
    | int
    | float
    | Decimal
    | Fraction
    | np.bool_
    | np.integer[Any]
    | np.floating[Any]
    | _RealScalarArray
)
