"""The Algebra class, which is the parent of pyfastcd elements and arrays.

An Algebra is one standard Cayley-Dickson algebra over a chosen
coefficient field. It validates and caches that choice, constructs
elements and arrays, and provides the operations called on the algebra
rather than on an element: products with a chosen algorithm or output
array, fused sums of products, covariance, basis actions, and operator
commutators. The module also defines BasisProduct, the result of
:meth:`Algebra.basis_product`, and cd_element, which constructs an element
and infers the dimension of its algebra from its coefficients. The public
names are re-exported from :mod:`pyfastcd`.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from types import GenericAlias
from typing import TYPE_CHECKING, Any, SupportsIndex, cast, final

import numpy as np

from . import _array, _core, _domains, _domains_core
from ._core import Element
from ._field import FiniteField, _integer
from ._validation import (
    COMPLEX_SCALAR_MESSAGE,
    DIFFERENT_ALGEBRA_MESSAGE,
    INVALID_COUNT_MESSAGE,
    _basis_index,
    _dimension_and_level,
)

if TYPE_CHECKING:
    from ._array import ElementArray

_AUTO = _core._algorithm("auto", 1)
_MULTIPLY = _domains._MULTIPLY
_FLOAT64 = np.dtype(np.float64)
_COMPLEX128 = np.dtype(np.complex128)
_UINT32 = np.dtype(np.uint32)


@dataclass(frozen=True)
class BasisProduct:
    """The signed product of two standard basis elements.

    For ``p = A.basis_product(i, j)``,
    ``A.basis(i) * A.basis(j) == p.sign * A.basis(p.index)``.

    Attributes
    ----------
    index : int
        Index of the basis element in the product, which is ``i ^ j``.
    sign : int
        Sign of the product, ``1`` or ``-1``.

    Notes
    -----
    Instances are immutable and hashable, compare by value, and unpack as
    ``index, sign``. Direct construction does not validate the attributes.
    """

    index: int
    sign: int

    def __iter__(self) -> Iterator[int]:
        """Unpack as ``(index, sign)``."""

        yield self.index
        yield self.sign


@final
class Algebra:
    """A standard Cayley-Dickson algebra over a chosen coefficient field.

    Exactly one of ``dimension`` and ``level`` is given. The selectors
    ``char``, ``deg``, and ``field`` choose the coefficient field, which is
    R when they are omitted.

    Parameters
    ----------
    dimension : int, optional
        Dimension ``N`` over the coefficient field, a positive power of two.
    level : int, optional
        Doubling level ``n``, giving dimension ``2**n``.
    char : int, optional
        Characteristic of the coefficient field: zero (the default) for R
        or C, or an odd prime at most ``2**31-1`` for a finite field.
    deg : int, optional
        Degree of the coefficient field, independent of ``level``: 1 (the
        default) for R or 2 for C when ``char`` is zero, and 1 to 12 for a
        finite field.
    field : FiniteField, optional
        The finite coefficient field, given instead of ``char`` and ``deg``.

    Raises
    ------
    TypeError
        If neither or both of ``dimension`` and ``level`` are given, if an
        integer argument is not integer-like or is a Boolean, or if
        ``field`` is not a FiniteField or is given with a nondefault
        ``char`` or ``deg``.
    ValueError
        If ``dimension`` is not a positive power of two, if ``level`` is
        negative, or if ``char`` and ``deg`` select no supported field.
    OverflowError
        If the coefficients of one element would not fit in a Python
        container.

    Notes
    -----
    Algebras are immutable and cannot be subclassed. Algebras with the same
    dimension and coefficient field are one cached object, so
    ``Algebra(level=3) is Algebra(dimension=8)``.

    Coefficients are stored as ``float64`` over R, ``complex128`` over C,
    and ``uint32`` residues over a finite field, in arrays whose trailing
    axes are :attr:`coefficient_shape`.

    Examples
    --------
    >>> import pyfastcd as fcd
    >>> H = fcd.Algebra(dimension=4)
    >>> H.basis(1) * H.basis(2) == H.basis(3)
    True
    """

    __slots__ = (
        "_dimension",
        "_level",
        "_initialized",
        "_char",
        "_deg",
        "_field",
        "_ctx",
    )
    _dimension: int
    _level: int
    _initialized: bool
    _cache: dict[Any, Algebra] = {}
    _char: int
    _deg: int
    _field: Any
    _ctx: Any

    def __class_getitem__(cls, parameters: Any) -> Any:
        """Support optional domain-specific static type annotations."""

        return GenericAlias(cls, parameters)

    def __new__(
        cls,
        *,
        dimension: Any | None = None,
        level: Any | None = None,
        char: Any = 0,
        deg: Any = 1,
        field: Any = None,
    ) -> Algebra:
        """Return the cached Algebra for these arguments, creating it once.

        :class:`Algebra` documents the parameters and exceptions.
        """

        if cls is not Algebra:
            raise TypeError("Algebra cannot be subclassed")
        normalized_dimension, normalized_level = _dimension_and_level(
            dimension=dimension, level=level
        )
        p, d = _integer(char, "char"), _integer(deg, "deg")
        if field is not None:
            if not isinstance(field, FiniteField):
                raise TypeError("field must be a FiniteField")
            if p != 0 or d != 1:
                raise TypeError("field cannot be combined with char or deg")
            p, d = field.char, field.deg
        elif p:
            field = FiniteField(char=p, deg=d)
        elif d not in (1, 2):
            raise ValueError("char=0 supports only deg=1 (R) or deg=2 (C)")
        # Real parents are keyed by dimension alone, and others also by char,
        # deg, and field, so each presentation of a field has its own parent
        key = (
            normalized_dimension
            if p == 0 and d == 1
            else (normalized_dimension, p, d, field)
        )
        cached = cls._cache.get(key)
        if cached is not None:
            return cached
        self = super().__new__(cls)
        object.__setattr__(self, "_dimension", normalized_dimension)
        object.__setattr__(self, "_level", normalized_level)
        object.__setattr__(self, "_initialized", True)
        object.__setattr__(self, "_char", p)
        object.__setattr__(self, "_deg", d)
        object.__setattr__(self, "_field", field)
        # Complex and finite-field parents compute through a native context
        # from _domains_core, while real parents use _core
        if p or d != 1:
            ctx = _domains_core.context(
                field._native if field is not None else None,
                normalized_dimension,
                False,
            )
        else:
            ctx = None
        object.__setattr__(self, "_ctx", ctx)
        return cls._cache.setdefault(key, self)

    def __init__(
        self,
        *,
        dimension: Any | None = None,
        level: Any | None = None,
        char: Any = 0,
        deg: Any = 1,
        field: Any = None,
    ) -> None:
        """Do nothing, because ``__new__`` has already built the Algebra.

        Python calls ``__init__`` after every ``__new__``, including when
        ``__new__`` returns a cached Algebra, so it must not change state.
        """

        del dimension, level, char, deg, field

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Reject creation of Algebra subclasses."""

        del cls, kwargs
        raise TypeError("Algebra cannot be subclassed")

    def __setattr__(self, name: str, value: Any) -> None:
        """Reject assignment to an attribute.

        Raises
        ------
        AttributeError
            Always, because Algebra objects are immutable.
        """

        raise AttributeError("Algebra objects are immutable")

    def __delattr__(self, name: str) -> None:
        """Reject deletion of an attribute.

        Raises
        ------
        AttributeError
            Always, because Algebra objects are immutable.
        """

        del name
        raise AttributeError("Algebra objects are immutable")

    @property
    def dimension(self) -> int:
        """int: Number of coefficients over the selected field."""

        return self._dimension

    @property
    def level(self) -> int:
        """int: Doubling level ``n`` satisfying ``dimension == 2**n``."""

        return self._level

    @property
    def char(self) -> int:
        """int: Characteristic of the coefficient field, zero for R and C."""

        return self._char

    @property
    def deg(self) -> int:
        """int: Degree of the coefficient field, independent of ``level``."""

        return self._deg

    @property
    def field(self) -> Any:
        """FiniteField or None: The coefficient field, or None for R and C."""

        return self._field

    @property
    def coefficient_shape(self) -> tuple[int, ...]:
        """tuple of int: Shape of the coefficients of one element."""

        return (
            (self._dimension, self._deg)
            if self._char and self._deg > 1
            else (self._dimension,)
        )

    @property
    def dtype(self) -> np.dtype[np.float64]:
        """numpy.dtype: Coefficient storage dtype for the selected field."""

        if self._char:
            return cast("np.dtype[np.float64]", _UINT32)
        if self._deg == 2:
            return cast("np.dtype[np.float64]", _COMPLEX128)
        return _FLOAT64

    @property
    def default_algorithm(self) -> str:
        """str: Algorithm that ``"auto"`` selects for a single product.

        A single product is the product of two :class:`Element` objects or a
        batch of one element, and passing this name to :meth:`multiply`
        reproduces ``x * y`` exactly. The value is ``"direct"``,
        ``"cariow_cariowa"``, or ``"quasilinear"``, and complex and
        finite-field parents never select ``"cariow_cariowa"``.
        """

        if self._ctx is not None:
            return _domains_core.default_algorithm(self._ctx)
        return _core._default_algorithm(self.dimension)

    @property
    def default_batch_algorithm(self) -> str:
        """str: Algorithm that ``"auto"`` selects for a batch of two or more.

        Passing this name to :meth:`multiply` reproduces ``X * Y`` exactly
        when the broadcast batch holds two or more elements. Over R the
        batch kernels have their own default, which can differ from
        :attr:`default_algorithm`; over C and finite fields the two are
        equal.
        """

        if self._ctx is not None:
            return _domains_core.default_algorithm(self._ctx)
        return _core._default_batch_algorithm(self.dimension)

    def __repr__(self) -> str:
        """Return a constructor-oriented description of this parent."""

        if self.char:
            return f"Algebra(dimension={self.dimension}, field={self.field!r})"
        if self.deg == 2:
            return f"Algebra(dimension={self.dimension}, char=0, deg=2)"
        return f"Algebra(dimension={self.dimension}, level={self.level}, dtype=float64)"

    def __reduce__(self) -> tuple[Any, tuple[Any, ...]]:
        """Return reconstruction data that resolves through the parent cache."""

        if self._ctx is not None:
            return (
                _algebra_from_domain,
                (self.dimension, self.char, self.deg, self.field),
            )
        return (_algebra_from_dimension, (self.dimension,))

    def __call__(self, value: Any = 0) -> Element:
        """Return a new element of this algebra.

        Parameters
        ----------
        value : scalar, Element, sequence, iterator, or buffer, optional
            A scalar accepted by :meth:`scalar`, which is placed in
            coordinate zero (the default is zero); an Element of this
            algebra, which is copied; or the coefficients of one element,
            with shape :attr:`coefficient_shape`, from a sequence,
            iterator, or buffer. Over a finite field, each coefficient may
            also be a scalar of :attr:`field`.

        Returns
        -------
        Element
            A new immutable element of this algebra.

        Raises
        ------
        ValueError
            If the coefficients do not have exactly the shape
            :attr:`coefficient_shape`, or if an Element belongs to another
            algebra.
        TypeError
            If a value is not supported by the coefficient field, such as a
            complex or text value over R or a float over a finite field, or
            if the input is unordered, such as a set or dict.
        OverflowError
            If a real or complex value is too large for binary64.

        Notes
        -----
        Over R and C, coefficients are rounded to binary64. Over a finite
        field, integers are reduced modulo ``char``, however large they are,
        before they are stored as ``uint32``.
        """

        if self._ctx is not None:
            return cast(Element, _domains.element(self, value))
        if isinstance(value, Element) and value.algebra._ctx is not None:
            raise ValueError(DIFFERENT_ALGEBRA_MESSAGE)

        if isinstance(value, memoryview):
            try:
                value = np.asarray(value)
            except NotImplementedError as error:
                raise TypeError("unsupported coefficient buffer format") from error
        if isinstance(value, (complex, np.complexfloating)):
            raise TypeError(COMPLEX_SCALAR_MESSAGE)
        if isinstance(value, np.ndarray):
            if value.dtype.kind not in "biuf":
                raise TypeError("coefficient arrays must contain real numeric values")
        return _core._element(self, self.dimension, value)

    def scalar(self, value: Any) -> Element:
        """Return ``value * e_0``, the element with ``value`` in coordinate 0.

        Parameters
        ----------
        value : scalar
            A scalar of the coefficient field: over R a real number, such as
            an int, float, Decimal, Fraction, or real NumPy scalar; over C a
            real or complex number; and over a finite field an integer or a
            scalar of :attr:`field`. A sequence is never a scalar, so a value
            of an extension field outside its prime subfield is passed as a
            scalar of :attr:`field` built from its polynomial coordinates.

        Returns
        -------
        Element
            A new element with ``value`` in coordinate zero and zeros
            elsewhere.

        Raises
        ------
        TypeError
            If ``value`` is not a scalar of the coefficient field.
        ValueError, OverflowError
            If a real or complex value cannot be converted to binary64 or is
            too large for it.
        """

        if self._ctx is not None:
            if not _domains.scalar(value, self):
                raise TypeError("scalar must belong to the coefficient field")
            return self(value)

        if isinstance(
            value, (complex, np.complexfloating, str, bytes, bytearray, memoryview)
        ):
            raise TypeError(COMPLEX_SCALAR_MESSAGE)
        if isinstance(value, np.ndarray):
            if value.ndim != 0 or value.dtype.kind not in "biuf":
                raise TypeError("scalar must be a real scalar value")
        return _core._scalar(self, self.dimension, float(value))

    def zero(self) -> Element:
        """Return the additive identity as a new element.

        Returns
        -------
        Element
            A new element whose coefficients are all zero.
        """

        if self._ctx is not None:
            return self(0)

        return _core._scalar(self, self.dimension, 0.0)

    def one(self) -> Element:
        """Return the multiplicative identity as a new element.

        Returns
        -------
        Element
            A new element equal to ``e_0``.
        """

        if self._ctx is not None:
            return self(1)

        return _core._scalar(self, self.dimension, 1.0)

    def basis(self, index: Any) -> Element:
        """Return the standard basis element ``e_index``.

        Parameters
        ----------
        index : int
            Basis index in ``range(dimension)``.

        Returns
        -------
        Element
            A new element with coefficient one at ``index`` and zero
            elsewhere.

        Raises
        ------
        TypeError
            If ``index`` is not integer-like or is a Boolean.
        IndexError
            If ``index`` is outside ``range(dimension)``.
        """

        if self._ctx is not None:
            i = _basis_index(index, self.dimension)
            coefficients = np.zeros(self.coefficient_shape, dtype=self.dtype)
            coefficients.flat[i * (self.deg if self.char else 1)] = 1
            return self(coefficients)

        normalized = _basis_index(index, self.dimension)
        return _core._basis(self, self.dimension, normalized)

    def basis_product(self, left_index: Any, right_index: Any) -> BasisProduct:
        """Return ``e_left_index * e_right_index`` as an index and a sign.

        Parameters
        ----------
        left_index, right_index : int
            Basis indices in ``range(dimension)``.

        Returns
        -------
        BasisProduct
            The index ``left_index ^ right_index`` of the product and its
            sign.

        Raises
        ------
        TypeError
            If either index is not integer-like or is a Boolean.
        IndexError
            If either index is outside ``range(dimension)``.
        """

        left = _basis_index(left_index, self.dimension)
        right = _basis_index(right_index, self.dimension)
        index, sign = _core._basis_product(self.dimension, left, right)
        return BasisProduct(index=index, sign=sign)

    def array(self, values: Any) -> ElementArray:
        """Return a new array holding a copy of ``values``.

        Parameters
        ----------
        values : Element, ElementArray, array-like, or DLPack producer
            The coefficients of the elements, with shape
            ``batch_shape + coefficient_shape``. An Element or ElementArray
            must belong to this algebra. Over a finite field, each
            coefficient may also be a scalar of :attr:`field`.

        Returns
        -------
        ElementArray
            A new array whose storage is writable, aligned, and
            C-contiguous, with dtype :attr:`dtype`.

        Raises
        ------
        ValueError
            If the shape is not ``batch_shape + coefficient_shape``, if an
            Element or ElementArray belongs to another algebra, or if a
            DLPack producer is not host-accessible.
        TypeError
            If a value is not supported by the coefficient field.

        Notes
        -----
        Over a finite field, integers are reduced modulo ``char`` before
        they are stored as ``uint32``.
        """

        if self._ctx is not None:
            return cast("ElementArray", _domains.array(self, values, copy=True))

        return _array._array_from_values(self, values, copy=True)

    def asarray(self, values: Any, *, copy: bool | None = None) -> ElementArray:
        """Return an array that shares the storage of ``values`` if possible.

        Parameters
        ----------
        values : Element, ElementArray, array-like, or DLPack producer
            The coefficients of the elements, with shape
            ``batch_shape + coefficient_shape``, in host-accessible memory.
        copy : bool or None, optional
            ``None`` (the default) shares compatible storage and copies
            otherwise, ``True`` always copies, and ``False`` always shares.

        Returns
        -------
        ElementArray
            An array of this algebra. Shared storage keeps its batch strides
            and its writeability, so an array that views an Element is
            read-only.

        Raises
        ------
        TypeError
            If ``copy`` is not ``True``, ``False``, or ``None``, or if a
            value is not supported by the coefficient field.
        ValueError
            If the shape, algebra, or device is incompatible, or if
            ``copy=False`` and the storage cannot be shared.

        Notes
        -----
        Storage can be shared if it has dtype :attr:`dtype` in native byte
        order, is aligned, and has C-order strides along the coefficient
        axes; the batch axes may have any strides that keep the alignment.
        Over a finite field the storage must also hold residues in
        ``[0, char)``, and because shared storage can change, every
        arithmetic operation checks the residues again and raises
        ValueError if one is out of range. Another thread must not write
        shared storage while an operation reads it.
        """

        if self._ctx is not None:
            return cast("ElementArray", _domains.array(self, values, copy=copy))

        return _array._array_from_values(self, values, copy=copy)

    def multiply(
        self,
        x: Any,
        y: Any,
        *,
        out: Any | None = None,
        algorithm: str = "auto",
    ) -> Element | ElementArray:
        """Return the product of elements or arrays of this algebra.

        Parameters
        ----------
        x, y : scalar, Element, ElementArray, or array-like
            The factors. A scalar of the coefficient field scales every
            coordinate of the other factor, and over a finite field an
            ElementArray of scalars of :attr:`field` scales the
            corresponding elements of the other factor. Other array-likes
            must end in :attr:`coefficient_shape`, and the leading batch
            axes of the factors broadcast as in NumPy.
        out : ElementArray or numpy.ndarray, optional
            Storage for the result, with exactly its shape and with dtype
            :attr:`dtype`. It must be writable, aligned, and C-contiguous,
            and it must not overlap an input.
        algorithm : str, optional
            ``"auto"`` (the default), ``"direct"``, ``"quasilinear"``, or,
            over R only and through dimension 1024, ``"cariow_cariowa"``.
            ``"auto"`` selects :attr:`default_algorithm` for a single
            product and :attr:`default_batch_algorithm` for a batch of two
            or more elements. At dimension 8, over R and C, the name
            ``"octonion_rank44"`` selects a specialized octonion kernel
            with 44 multiplications in place of the 64 of ``"direct"``,
            which ``"auto"`` never selects. The name is checked even when
            no multiplication kernel runs, as for scalar factors or empty
            batches, whose results do not depend on it.

        Returns
        -------
        Element or ElementArray
            An Element when ``out`` is omitted and every factor is a scalar
            or an Element; otherwise an ElementArray, which is ``out``
            itself when ``out`` is an ElementArray and a new array wrapping
            ``out`` when it is an ndarray.

        Raises
        ------
        TypeError
            If a factor or ``out`` has an unsupported type, if ``out`` has
            the wrong dtype over R, or if ``algorithm`` is not a string.
        ValueError
            If ``algorithm`` is unknown or unavailable for this dimension or
            field, if a factor belongs to another algebra or has the wrong
            shape, if the shapes do not broadcast, or if ``out`` has the
            wrong shape or layout, has the wrong dtype over C or a finite
            field, or overlaps an input.

        Notes
        -----
        The algorithms can round differently. Operators, such as ``x * y``,
        ``numpy.multiply``, and powers, always use ``"auto"``.
        """

        elements = type(x) is Element and type(y) is Element and out is None
        if self._ctx is not None:
            if elements and x.algebra is self and y.algebra is self:
                return cast(
                    Element,
                    _core._apply_elements(
                        _MULTIPLY, _domains.algorithm_code(algorithm, self), 0, x, y
                    ),
                )
            return cast(
                "Element | ElementArray",
                _domains.multiply(self, x, y, out=out, algorithm=algorithm),
            )

        # Automatic selection is valid at every dimension, so only an explicit
        # name needs the dimension check
        code = (
            _AUTO
            if type(algorithm) is str and algorithm == "auto"
            else _core._algorithm(algorithm, self._dimension)
        )
        if elements:
            if x.algebra is not self or y.algebra is not self:
                raise ValueError(DIFFERENT_ALGEBRA_MESSAGE)
            return _core._multiply_element(code, x, y)
        ElementArray = _array.ElementArray
        if type(x) is ElementArray and type(y) is ElementArray:
            return _array._binary(
                self,
                x,
                y,
                _core._BINARY_MULTIPLY,
                out=out,
                allow_array_like=True,
                algorithm=code,
            )
        _is_real_scalar = _array._is_real_scalar
        _multiply = _array._multiply
        if isinstance(x, Element) and _is_real_scalar(y) and out is None:
            self._require_element(x)
            return cast("Element | ElementArray", x * y)
        if _is_real_scalar(x) and isinstance(y, Element) and out is None:
            self._require_element(y)
            return cast("Element | ElementArray", x * y)
        if _is_real_scalar(x) and _is_real_scalar(y):
            product = self.scalar(float(x) * float(y))
            if out is None:
                return product
            return cast(
                "Element | ElementArray",
                _multiply(self, product, 1.0, out=out, allow_array_like=True),
            )

        return cast(
            "Element | ElementArray",
            _multiply(self, x, y, out=out, allow_array_like=True, algorithm=code),
        )

    @property
    def default_sum_algorithm(self) -> str:
        """str: Algorithm that ``"auto"`` selects for :meth:`multiply_sum`.

        The value is ``"direct"`` or ``"quasilinear"`` and depends only on
        the dimension.

        Raises
        ------
        TypeError
            If the coefficients are not real.
        """

        self._require_real_sums()
        return _core._default_sum_algorithm(self.dimension)

    def multiply_sum(
        self,
        x: Any,
        y: Any,
        *,
        algorithm: str = "auto",
        planes: bool = False,
    ) -> Element:
        """Return the sum of the products of corresponding elements.

        The result is ``x[0] * y[0] + x[1] * y[1] + ...``, computed as a
        fused sum: the multiplications of the algorithm are accumulated
        over all pairs and its output map is applied once to the sums, so
        no product is formed. This method is experimental: its
        implementation may change, but its interface is expected to stay
        the same.

        Parameters
        ----------
        x, y : Element, ElementArray, or array-like
            Operands with the same batch shape, every axis of which is
            summed. Either operand may instead be a single element, which
            then multiplies every element of the other. With
            ``planes=True``, both are arrays of the same shape
            ``(dimension, count)``, whose row ``i`` holds coordinate ``i``
            of every element.
        algorithm : str, optional
            ``"auto"`` (the default, :attr:`default_sum_algorithm`),
            ``"direct"``, or ``"quasilinear"``.
        planes : bool, optional
            Read the operands as coordinate planes, the layout in which the
            kernels work, so that they need no conversion.

        Returns
        -------
        Element
            The sum, which is zero when the operands hold no elements.

        Raises
        ------
        TypeError
            If the coefficients are not real, if an operand is unsupported,
            or if ``algorithm`` is not a string.
        ValueError
            If the batch shapes differ and neither operand is a single
            element, if an operand belongs to another algebra or does not
            end in :attr:`coefficient_shape`, if the plane operands do not
            both have shape ``(dimension, count)`` for one ``count``, or if
            ``algorithm`` is unknown, ``"cariow_cariowa"``, or
            ``"octonion_rank44"``.

        Notes
        -----
        The result can round differently from the sum of ``x * y`` over its
        elements, and both layouts give the same bits for the same elements.
        A two-dimensional array of aligned float64 elements with contiguous
        coordinates, such as ``a[::2]``, is read in place, and other inputs
        are copied as needed.
        """

        self._require_real_sums()
        code = _core._algorithm(algorithm, self._dimension)
        if planes:
            xa, ya = self._sum_planes(x), self._sum_planes(y)
            if xa.shape != ya.shape:
                raise ValueError("plane operands must have the same shape")
            if xa.strides[0] != ya.strides[0]:
                # The kernel reads both operands with one distance between rows
                ya = np.require(ya, requirements=["C", "ALIGNED"])
                xa = np.require(xa, requirements=["C", "ALIGNED"])
            return self._fused(1, code, xa, ya, 0)
        (xa, x_batch), (ya, y_batch) = self._sum_records(x), self._sum_records(y)
        if x_batch != y_batch and xa.shape[0] != 1 and ya.shape[0] != 1:
            raise ValueError(
                "operands must have the same batch shape, or one must be a "
                "single element"
            )
        return self._fused(0, code, xa, ya, 0)

    def covariance(self, x: Any, y: Any, *, ddof: SupportsIndex = 1) -> Element:
        """Return the covariance of two samples of elements.

        The covariance is ``sum((x[p] - mean(x)) * conjugate(y[p] - mean(y)))
        / (count - ddof)``, where ``p`` runs over the ``count`` elements of
        each sample. It is an element of the algebra whose scalar coordinate
        is the sum of the real covariances of corresponding coordinates. This
        method is experimental: its implementation may change, but its
        interface is expected to stay the same.

        Parameters
        ----------
        x, y : Element, ElementArray, or array-like
            Samples with the same batch shape, every element of which is one
            observation. Unlike in :meth:`multiply_sum`, a single element is
            not repeated against the other sample.
        ddof : int, optional
            Delta degrees of freedom, which make the divisor
            ``count - ddof``. The default 1 gives the unbiased estimate.

        Returns
        -------
        Element
            The covariance.

        Raises
        ------
        TypeError
            If the coefficients are not real, if an operand is unsupported,
            or if ``ddof`` is not integer-like or is a Boolean.
        ValueError
            If the batch shapes differ, if an operand belongs to another
            algebra or does not end in :attr:`coefficient_shape`, if
            ``ddof`` is negative, or if ``count`` does not exceed ``ddof``.

        Notes
        -----
        The means are subtracted and the conjugate is taken as the elements
        are read, and the sum is a fused sum as in :meth:`multiply_sum`.

        At dimension 2, with complex samples ``z`` and ``w`` stored as rows
        ``[real, imag]``, the result has the coordinates of
        ``numpy.cov(z, w, ddof=ddof)[0, 1]``. In contrast,
        ``Algebra(dimension=1, char=0, deg=2)``, whose coefficient is
        complex, is a different algebra and raises TypeError.
        """

        self._require_real_sums()
        ddof = _integer(ddof, "ddof")
        if ddof < 0:
            raise ValueError("ddof must be nonnegative")
        (xa, x_batch), (ya, y_batch) = self._sum_records(x), self._sum_records(y)
        if x_batch != y_batch:
            raise ValueError("samples must have the same batch shape")
        if xa.shape[0] <= ddof:
            raise ValueError(INVALID_COUNT_MESSAGE)
        return self._fused(2, _AUTO, xa, ya, ddof)

    def _require_real_sums(self) -> None:
        """Reject parents whose coefficients are not real."""

        if self._ctx is not None:
            raise TypeError("fused sums require real coefficients")

    def _sum_rows(
        self, source: np.ndarray[Any, Any]
    ) -> np.ndarray[Any, np.dtype[np.float64]]:
        """Return a 2-D array as aligned float64 rows, copying only if needed.

        The kernels read contiguous rows whose starts are a whole number of
        doubles apart and at least one row apart, so a view that selects
        every k-th row of a larger array is passed through as it is.
        """

        usable = (
            source.dtype == _FLOAT64
            and source.dtype.isnative
            and source.flags.aligned
            and (source.shape[1] == 0 or source.strides[1] == 8)
            and (
                source.shape[0] <= 1
                or (
                    source.strides[0] % 8 == 0
                    and source.strides[0] >= 8 * source.shape[1]
                )
            )
        )
        if usable:
            return source
        return np.require(source, dtype=np.float64, requirements=["C", "ALIGNED"])

    def _sum_records(
        self, values: Any
    ) -> tuple[np.ndarray[Any, np.dtype[np.float64]], tuple[int, ...]]:
        """Return an operand as one element per row, and its batch shape."""

        coefficients = _array._coerce_coefficients(self, values, copy=None)
        batch = coefficients.shape[:-1]
        if coefficients.ndim != 2:
            coefficients = np.require(
                coefficients, dtype=np.float64, requirements=["C", "ALIGNED"]
            ).reshape(-1, self._dimension)
        return self._sum_rows(coefficients), batch

    def _sum_planes(self, values: Any) -> np.ndarray[Any, np.dtype[np.float64]]:
        """Return coordinate planes as (N, count) rows."""

        if isinstance(values, (Element, _array.ElementArray)) and (
            values.algebra is not self
        ):
            raise ValueError(DIFFERENT_ALGEBRA_MESSAGE)
        source = np.asarray(values)
        _array._validate_source_dtype(source)
        if source.ndim != 2 or source.shape[0] != self._dimension:
            raise ValueError(
                f"plane operands must have shape ({self._dimension}, count)"
            )
        return self._sum_rows(source)

    def _fused(
        self,
        mode: int,
        code: int,
        x: np.ndarray[Any, np.dtype[np.float64]],
        y: np.ndarray[Any, np.dtype[np.float64]],
        ddof: int,
    ) -> Element:
        """Run a fused sum of prepared operands and wrap the result."""

        out = np.empty((1, self._dimension), dtype=np.float64)
        _core._mul_sum(mode, code, self._dimension, x, y, ddof, out)
        return _core._element(self, self._dimension, out[0])

    def left_basis_multiply(
        self, index: Any, x: Any, *, out: Any | None = None
    ) -> Element | ElementArray:
        """Return ``e_index * x``, a signed permutation of the coordinates of x.

        Parameters
        ----------
        index : int
            Basis index in ``range(dimension)``.
        x : Element, ElementArray, or array-like
            Elements of this algebra, or coefficients ending in
            :attr:`coefficient_shape`. A scalar is not accepted and must
            first be converted with :meth:`scalar`.
        out : ElementArray or numpy.ndarray, optional
            Storage for the result, under the conditions on ``out`` in
            :meth:`multiply`.

        Returns
        -------
        Element or ElementArray
            An Element when ``x`` is an Element and ``out`` is omitted;
            otherwise an ElementArray, returned as by :meth:`multiply`.

        Raises
        ------
        TypeError
            If an argument has an unsupported type, if ``index`` is a
            Boolean, or if ``out`` has the wrong dtype over R.
        IndexError
            If ``index`` is outside ``range(dimension)``.
        ValueError
            If ``x`` belongs to another algebra or has the wrong shape, or
            if ``out`` does not otherwise meet the conditions of
            :meth:`multiply`.
        """

        if self._ctx is not None:
            return cast(
                "Element | ElementArray",
                _domains.apply(
                    self,
                    "basis_left",
                    x,
                    out=out,
                    index=_basis_index(index, self.dimension),
                    coerce=True,
                ),
            )

        normalized = _basis_index(index, self.dimension)
        if isinstance(x, Element) and out is None:
            self._require_element(x)
            return _core._basis_lmul(normalized, x)
        return _array._basis_action(self, normalized, x, left=True, out=out)

    def right_basis_multiply(
        self, x: Any, index: Any, *, out: Any | None = None
    ) -> Element | ElementArray:
        """Return ``x * e_index``, a signed permutation of the coordinates of x.

        Parameters
        ----------
        x : Element, ElementArray, or array-like
            Elements of this algebra, or coefficients ending in
            :attr:`coefficient_shape`. A scalar is not accepted and must
            first be converted with :meth:`scalar`.
        index : int
            Basis index in ``range(dimension)``.
        out : ElementArray or numpy.ndarray, optional
            Storage for the result, under the conditions on ``out`` in
            :meth:`multiply`.

        Returns
        -------
        Element or ElementArray
            An Element when ``x`` is an Element and ``out`` is omitted;
            otherwise an ElementArray, returned as by :meth:`multiply`.

        Raises
        ------
        TypeError
            If an argument has an unsupported type, if ``index`` is a
            Boolean, or if ``out`` has the wrong dtype over R.
        IndexError
            If ``index`` is outside ``range(dimension)``.
        ValueError
            If ``x`` belongs to another algebra or has the wrong shape, or
            if ``out`` does not otherwise meet the conditions of
            :meth:`multiply`.
        """

        if self._ctx is not None:
            return cast(
                "Element | ElementArray",
                _domains.apply(
                    self,
                    "basis_right",
                    x,
                    out=out,
                    index=_basis_index(index, self.dimension),
                    coerce=True,
                ),
            )

        normalized = _basis_index(index, self.dimension)
        if isinstance(x, Element) and out is None:
            self._require_element(x)
            return _core._basis_rmul(x, normalized)
        return _array._basis_action(self, normalized, x, left=False, out=out)

    def left_operator_commutator(
        self, a: Any, b: Any, x: Any, *, out: Any | None = None
    ) -> Element | ElementArray:
        """Return the commutator ``[L_a, L_b]`` applied to ``x``.

        The result is ``a*(b*x) - b*(a*x)``, where ``L_a`` is left
        multiplication by ``a``, ``L_a(x) = a*x``. The products are
        evaluated in exactly the grouping shown, without forming a matrix of
        ``L_a`` or ``L_b``, and from dimension 8 up, where the algebra is
        not associative, the result can differ from ``(a*b - b*a)*x``.

        Parameters
        ----------
        a, b, x : Element, ElementArray, or array-like
            Elements of this algebra, or coefficients ending in
            :attr:`coefficient_shape`, whose leading batch axes broadcast.
            A scalar is not accepted and must first be converted with
            :meth:`scalar`.
        out : ElementArray or numpy.ndarray, optional
            Storage for the result, under the conditions on ``out`` in
            :meth:`multiply`.

        Returns
        -------
        Element or ElementArray
            An Element when ``a``, ``b``, and ``x`` are Elements and ``out``
            is omitted; otherwise an ElementArray, returned as by
            :meth:`multiply`.

        Raises
        ------
        TypeError
            If an argument has an unsupported type, or if ``out`` has the
            wrong dtype over R.
        ValueError
            If an operand belongs to another algebra or has the wrong
            shape, if the shapes do not broadcast, or if ``out`` does not
            otherwise meet the conditions of :meth:`multiply`.
        """

        if self._ctx is not None:
            return cast(
                "Element | ElementArray",
                _domains.apply(
                    self, "left_operator_commutator", a, b, x, out=out, coerce=True
                ),
            )

        if all(isinstance(value, Element) for value in (a, b, x)) and out is None:
            for value in (a, b, x):
                self._require_element(value)
            return _core._lop_commutator(a, b, x)
        return _array._operator_commutator(self, a, b, x, left=True, out=out)

    def right_operator_commutator(
        self, a: Any, b: Any, x: Any, *, out: Any | None = None
    ) -> Element | ElementArray:
        """Return the commutator ``[R_a, R_b]`` applied to ``x``.

        The result is ``(x*b)*a - (x*a)*b``, where ``R_a`` is right
        multiplication by ``a``, ``R_a(x) = x*a``. The products are
        evaluated in exactly the grouping shown, without forming a matrix of
        ``R_a`` or ``R_b``, and from dimension 8 up, where the algebra is
        not associative, the result can differ from ``x*(b*a - a*b)``.

        Parameters
        ----------
        a, b, x : Element, ElementArray, or array-like
            Elements of this algebra, or coefficients ending in
            :attr:`coefficient_shape`, whose leading batch axes broadcast.
            A scalar is not accepted and must first be converted with
            :meth:`scalar`.
        out : ElementArray or numpy.ndarray, optional
            Storage for the result, under the conditions on ``out`` in
            :meth:`multiply`.

        Returns
        -------
        Element or ElementArray
            An Element when ``a``, ``b``, and ``x`` are Elements and ``out``
            is omitted; otherwise an ElementArray, returned as by
            :meth:`multiply`.

        Raises
        ------
        TypeError
            If an argument has an unsupported type, or if ``out`` has the
            wrong dtype over R.
        ValueError
            If an operand belongs to another algebra or has the wrong
            shape, if the shapes do not broadcast, or if ``out`` does not
            otherwise meet the conditions of :meth:`multiply`.
        """

        if self._ctx is not None:
            return cast(
                "Element | ElementArray",
                _domains.apply(
                    self, "right_operator_commutator", a, b, x, out=out, coerce=True
                ),
            )

        if all(isinstance(value, Element) for value in (a, b, x)) and out is None:
            for value in (a, b, x):
                self._require_element(value)
            return _core._rop_commutator(a, b, x)
        return _array._operator_commutator(self, a, b, x, left=False, out=out)

    def _require_element(self, value: Element) -> None:
        """Require an element to belong to this cached algebra parent."""

        if value.algebra is not self:
            raise ValueError(DIFFERENT_ALGEBRA_MESSAGE)


def _algebra_from_dimension(dimension: int) -> Algebra:
    """Recover a cached real algebra parent from its dimension."""

    return Algebra(dimension=dimension)


def cd_element(
    coefficients: Any, *, char: Any = 0, deg: Any = 1, field: Any = None
) -> Element:
    """Return a new element, inferring its dimension from its coefficients.

    Parameters
    ----------
    coefficients : Element or sequence
        The coefficients of one element, as a sequence or array, not an
        iterator, of shape ``(N,)``, or ``(N, deg)`` over a finite field of
        degree above one, where ``N`` is a positive power of two. Over a
        finite field, each coefficient may also be a scalar of the field.
        An Element is copied and keeps its algebra.
    char, deg, field : optional
        Selectors of the coefficient field, as for :class:`Algebra`. When
        they are omitted, the field is R, or that of an Element argument.

    Returns
    -------
    Element
        A new element of the algebra of dimension ``N`` over the selected
        field.

    Raises
    ------
    ValueError
        If the coefficients do not form one element of a positive
        power-of-two dimension, if the selectors choose no supported field,
        or if they do not describe the algebra of an Element argument.
    TypeError
        If a coefficient is not supported by the selected field, such as a
        complex, text, or object value over R or a float over a finite
        field, or if a selector is invalid as for :class:`Algebra`.

    Notes
    -----
    Calling an :class:`Algebra` directly makes the dimension explicit and
    avoids the inference.
    """

    if char != 0 or deg != 1 or field is not None:
        probe = Algebra(dimension=1, char=char, deg=deg, field=field)
        if isinstance(coefficients, Element):
            if (
                coefficients.algebra.char != probe.char
                or coefficients.algebra.deg != probe.deg
                or coefficients.algebra.field is not probe.field
            ):
                raise ValueError(DIFFERENT_ALGEBRA_MESSAGE)
            return cast(Element, coefficients.copy())
        values = np.asarray(
            _domains._finite_values(probe, coefficients)
            if probe.char
            else coefficients
        )
        axes = 2 if probe.char and probe.deg > 1 else 1
        if values.ndim != axes:
            raise ValueError("expected the coefficients of exactly one element")
        return Algebra(dimension=values.shape[0], char=char, deg=deg, field=field)(
            coefficients
        )
    if isinstance(coefficients, Element) and coefficients.algebra._ctx is not None:
        return cast(Element, coefficients.copy())

    if isinstance(coefficients, Element):
        return Algebra(dimension=coefficients.dimension)(coefficients)
    values = np.asarray(coefficients)
    if values.ndim != 1:
        raise ValueError("coefficients must be one-dimensional")
    algebra = Algebra(dimension=values.shape[0])
    return algebra(values)


def _algebra_from_domain(dimension: int, char: int, deg: int, field: Any) -> Algebra:
    """Restore a pickled complex or finite-field algebra with its field."""

    return (
        Algebra(dimension=dimension, field=field)
        if field is not None
        else Algebra(dimension=dimension, char=char, deg=deg)
    )
