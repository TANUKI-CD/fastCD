"""ElementArray, and the real arithmetic on arrays of elements.

An ElementArray holds a batch of Cayley-Dickson elements in one NumPy array.
Its methods whose result depends on the coefficient field compute the real
case here and hand arrays over C and finite fields to
:mod:`pyfastcd._domains`. The module-level functions below, which recognize
real scalars, convert real coefficient arrays, and run the native real
kernels, serve :class:`Algebra` as well as ElementArray.
"""

from __future__ import annotations

import operator
from collections.abc import Iterator
from types import GenericAlias
from typing import (
    TYPE_CHECKING,
    Any,
    NoReturn,
    SupportsFloat,
    SupportsIndex,
    cast,
    overload,
)

import numpy as np
from numpy.lib import NumpyVersion

from . import _core
from ._core import Element
from ._domains import array_dispatch as _domain_array_dispatch
from ._domains import array_operator as _domain_array_operator
from ._typing import _RealScalar
from ._validation import (
    DIFFERENT_ALGEBRA_MESSAGE,
    INTEGER_EXPONENT_MESSAGE,
    MODULAR_POWER_MESSAGE,
)

if TYPE_CHECKING:
    from ._algebra import Algebra


_NUMPY_HAS_EXTENDED_DLPACK = NumpyVersion(np.__version__) >= "2.1.0"
_NDARRAY_DLPACK_PARAMETERS = frozenset(
    {"self", "stream", "max_version", "dl_device", "copy"}
    if _NUMPY_HAS_EXTENDED_DLPACK
    else {"self", "stream"}
)
_FROM_DLPACK_PARAMETERS = frozenset(
    {"x", "device", "copy"} if _NUMPY_HAS_EXTENDED_DLPACK else {"x"}
)
_DLPACK_HOST_DEVICE_TYPES = frozenset({1, 3, 11, 13})
_DLPACK_CPU_CONVERTIBLE_DEVICE_TYPES = frozenset({3, 11, 13})


def _dlpack_pair(value: Any, *, name: str) -> tuple[int, int] | None:
    """Validate an optional DLPack version or device pair."""

    if value is None:
        return None
    if not isinstance(value, tuple) or len(value) != 2:
        raise TypeError(f"{name} must be None or a pair of integers")
    try:
        pair = (operator.index(value[0]), operator.index(value[1]))
    except TypeError as error:
        raise TypeError(f"{name} must be None or a pair of integers") from error
    if pair[0] < 0 or pair[1] < 0:
        raise TypeError(f"{name} entries must be nonnegative")
    return pair


def _is_real_scalar(value: Any) -> bool:
    """Return whether a value has unambiguous real-scalar semantics."""

    # Exact-type checks first, since the protocol checks below are slower
    kind = type(value)
    if kind is float or kind is int:
        return True
    if kind is ElementArray or kind is Element:
        return False
    if isinstance(value, (complex, np.complexfloating)):
        return False
    if isinstance(value, np.ndarray):
        return value.ndim == 0 and value.dtype.kind in "biuf"
    if not isinstance(value, SupportsFloat):
        return False

    # Array containers can define __float__, but only 0-D ones are scalars
    if hasattr(value, "__dlpack__"):
        ndim = getattr(value, "ndim", None)
        if ndim is None:
            shape = getattr(value, "shape", None)
            if shape is None:
                return False
            try:
                ndim = len(shape)
            except TypeError:
                return False
        try:
            normalized_ndim = operator.index(ndim)
        except TypeError:
            return False
        if normalized_ndim != 0:
            return False
        kind = getattr(getattr(value, "dtype", None), "kind", None)
        return kind is None or kind in "biuf"
    if hasattr(value, "__array__"):
        array = np.asarray(value)
        return array.ndim == 0 and array.dtype.kind in "biuf"
    return True


def _validate_source_dtype(array: np.ndarray[Any, Any]) -> None:
    """Require an array to use a supported real numeric dtype."""

    if array.dtype.kind == "c":
        raise TypeError("complex coefficient arrays are unsupported")
    if array.dtype.kind == "O":
        raise TypeError("object coefficient arrays are unsupported")
    if array.dtype.kind not in "biuf":
        raise TypeError("coefficient arrays must contain real numeric values")


def _layout_is_compatible(array: np.ndarray[Any, Any], dimension: int) -> bool:
    """Return whether coefficients can be wrapped without copying."""

    alignment = np.dtype(np.float64).alignment
    return (
        array.dtype == np.dtype(np.float64)
        and array.dtype.isnative
        and array.flags.aligned
        and array.ndim >= 1
        and array.shape[-1] == dimension
        and (
            array.strides[-1] == array.itemsize
            or (dimension == 1 and array.strides[-1] == 0)
            or (array.size == 0 and array.flags.c_contiguous)
        )
        and (
            array.flags.c_contiguous
            or all(
                extent <= 1 or stride % alignment == 0
                for extent, stride in zip(
                    array.shape[:-1], array.strides[:-1], strict=True
                )
            )
        )
    )


def _from_dlpack_if_needed(values: Any, *, copy: bool | None) -> Any:
    """Import a non-NumPy DLPack producer under the requested copy policy."""

    if isinstance(values, (np.ndarray, Element, ElementArray)):
        return values
    if not hasattr(values, "__dlpack__"):
        return values
    if hasattr(values, "__dlpack_device__"):
        device_type, _device_id = values.__dlpack_device__()
        if device_type not in _DLPACK_HOST_DEVICE_TYPES:
            raise ValueError(
                "fastCD is CPU-only; move the array to CPU before conversion"
            )
    if copy is False:
        if "copy" not in _FROM_DLPACK_PARAMETERS:
            raise ValueError(
                "copy=False for a generic DLPack producer requires NumPy 2.1+"
            )
        return np.from_dlpack(values, copy=False)
    if "copy" in _FROM_DLPACK_PARAMETERS:
        return np.from_dlpack(values, copy=None)
    return np.from_dlpack(values)


def _coerce_coefficients(
    algebra: Algebra, values: Any, *, copy: bool | None
) -> np.ndarray[Any, np.dtype[np.float64]]:
    """Return validated coefficient storage under an explicit copy policy."""

    if copy is not None and not isinstance(copy, bool):
        raise TypeError("copy must be True, False, or None")
    if isinstance(values, ElementArray):
        if values.algebra is not algebra:
            raise ValueError(DIFFERENT_ALGEBRA_MESSAGE)
        if copy is True:
            return values._coefficients.copy(order="C")
        return values._coefficients
    if isinstance(values, Element):
        if values.algebra is not algebra:
            raise ValueError(DIFFERENT_ALGEBRA_MESSAGE)
        source = np.asarray(values)
    else:
        source = _from_dlpack_if_needed(values, copy=copy)
        source = np.asarray(source)
    _validate_source_dtype(source)
    if source.ndim < 1 or source.shape[-1] != algebra.dimension:
        raise ValueError(
            f"coefficient array must have a final axis of length {algebra.dimension}"
        )

    compatible = _layout_is_compatible(source, algebra.dimension)
    zero_copy_source = isinstance(values, (np.ndarray, Element)) or hasattr(
        values, "__dlpack__"
    )
    if not zero_copy_source:
        try:
            view = memoryview(values)
        except TypeError:
            pass
        else:
            view.release()
            zero_copy_source = True
    if copy is False and (not compatible or not zero_copy_source):
        raise ValueError(
            "copy=False cannot satisfy native float64 alignment and layout"
        )
    if copy is True:
        return np.array(source, dtype=np.float64, order="C", copy=True)
    if compatible:
        return source
    return np.array(source, dtype=np.float64, order="C", copy=True)


def _array_from_values(
    algebra: Algebra, values: Any, *, copy: bool | None
) -> ElementArray:
    """Construct an ElementArray from validated array-like coefficients."""

    coefficients = _coerce_coefficients(algebra, values, copy=copy)
    return ElementArray._from_coefficients(algebra, coefficients)


class ElementArray:
    """A batch of Cayley-Dickson elements stored in one NumPy array.

    The elements share one parent, an :class:`Algebra` or, for an array of
    field scalars, a :class:`FiniteField`. They are stored in an ndarray of
    dtype ``algebra.dtype`` and shape ``batch_shape + coefficient_shape``,
    whose leading batch axes index the elements and whose trailing axes hold
    the coefficients of each element. An array is created by the parent's
    ``array`` method, which copies, or its ``asarray`` method, which shares
    storage where it can, and calling the class directly raises
    ``TypeError``. An array is writable exactly when its storage is, and an
    assignment through it is visible through every object that shares the
    storage.

    Operators and methods combine an array with elements and arrays of the
    same parent, broadcasting the batch axes by NumPy rules but never the
    coefficient axes. Operators also accept a coefficient-field scalar: a
    real number over R, also a complex number over C, and over a finite
    field an integer, a scalar of the field, or an ElementArray of such
    scalars. ``+`` and ``-`` place it at coordinate zero, and ``*`` and
    ``/`` apply it to every coordinate. A zero-dimensional ndarray with a
    suitable dtype counts as a scalar, and other ndarrays must be wrapped
    with ``asarray`` first. Powers are written ``x ** k``, since ``x ^ k``
    is Python's bitwise XOR and raises ``TypeError``.
    """

    __slots__ = ("_algebra", "_coefficients")
    _algebra: Algebra
    _coefficients: np.ndarray[Any, np.dtype[np.float64]]
    __array_priority__ = 1000.0
    __hash__ = None  # type: ignore[assignment]

    def __class_getitem__(cls, parameters: Any) -> Any:
        """Support optional domain-specific static type annotations."""
        return GenericAlias(cls, parameters)

    if TYPE_CHECKING:

        def __init__(self, _forbidden: NoReturn, /) -> None:
            """Describe the intentionally unavailable public constructor."""

    @classmethod
    def _from_coefficients(
        cls, algebra: Algebra, coefficients: np.ndarray[Any, Any]
    ) -> ElementArray:
        """Wrap validated coefficient storage without copying its data."""

        self = object.__new__(cls)
        self._algebra = algebra
        self._coefficients = coefficients.view()
        return self

    @classmethod
    def _wrap(
        cls, algebra: Algebra, coefficients: np.ndarray[Any, Any]
    ) -> ElementArray:
        """Wrap a newly created ndarray that no other object refers to."""

        self = object.__new__(cls)
        self._algebra = algebra
        self._coefficients = coefficients
        return self

    def __new__(cls, *args: Any, **kwargs: Any) -> ElementArray:
        """Raise TypeError; arrays come from the parent's array or asarray."""

        del args, kwargs
        raise TypeError("ElementArray objects are created by Algebra.array/asarray")

    @property
    def algebra(self) -> Algebra:
        """Algebra or FiniteField: The parent of every element in the array."""

        return self._algebra

    @property
    def dimension(self) -> int:
        """int: The number of coefficients in each element."""

        return self.algebra.dimension

    @property
    def level(self) -> int:
        """int: Parent level ``n`` satisfying ``dimension == 2**n``."""

        return self.algebra.level

    @property
    def dtype(self) -> np.dtype[np.float64]:
        """numpy.dtype: The parent's coefficient dtype, float64 over R."""

        return self._coefficients.dtype

    @property
    def shape(self) -> tuple[int, ...]:
        """tuple[int, ...]: Complete coefficient-storage shape.

        This equals ``batch_shape + algebra.coefficient_shape``. For example,
        100 real quaternions have shape ``(100, 4)``; over F_(p^d) with
        d > 1, their storage has shape ``(100, 4, d)``.
        """

        return tuple(self._coefficients.shape)

    @property
    def batch_shape(self) -> tuple[int, ...]:
        """tuple[int, ...]: Leading shape that indexes complete elements."""

        if self._algebra._ctx is not None:
            return cast("tuple[int, ...]", _domain_array_dispatch("batch_shape", self))

        return tuple(self._coefficients.shape[:-1])

    @property
    def coefficients(self) -> np.ndarray[Any, np.dtype[np.float64]]:
        """numpy.ndarray: A view of the coefficient storage.

        No coefficients are copied, so writes through the view change this
        array and any storage it shares through :meth:`Algebra.asarray`. The
        view is a new ndarray object, so changing its shape or other metadata
        does not affect this array. It is read-only when the storage is, as
        for an array created by :meth:`Algebra.asarray` from an Element.
        """

        return self._coefficients.view()

    @property
    def real(self) -> np.ndarray[Any, np.dtype[np.float64]]:
        """numpy.ndarray or ElementArray: Coordinate zero of every element.

        The result is a view over ``batch_shape``: an ndarray over R and C,
        and over a finite field an ElementArray whose parent is the
        coefficient field, keeping the polynomial axis of an extension field.
        For an array of field scalars it is a view of the whole array.
        """

        if self._algebra._ctx is not None:
            return cast(
                "np.ndarray[Any, np.dtype[np.float64]]",
                _domain_array_dispatch("real", self),
            )

        return self._coefficients[..., 0:1].squeeze(axis=-1)

    @property
    def imag(self) -> ElementArray:
        """ElementArray: Imaginary parts in newly allocated storage.

        This is equivalent to :meth:`imag_part`; it is not a view.
        """

        return self.imag_part()

    def __repr__(self) -> str:
        """Return a representation showing shape, parent, and coefficients."""

        return (
            f"ElementArray(shape={self.shape}, algebra={self.algebra!r}, "
            f"coefficients={self._coefficients!r})"
        )

    def __array__(
        self, dtype: Any | None = None, copy: bool | None = None
    ) -> np.ndarray[Any, Any]:
        """Expose the coefficient storage to NumPy.

        Parameters
        ----------
        dtype : data-type, optional
            The requested dtype. A dtype other than ``self.dtype`` requires a
            converted copy.
        copy : bool or None, optional
            ``True`` always copies, ``False`` forbids a copy, and ``None``
            copies only when a dtype conversion requires it.

        Returns
        -------
        numpy.ndarray
            A view of the storage when no conversion or copy is requested,
            and otherwise a copy. Like :attr:`coefficients`, the view is a
            new ndarray object that shares the data.

        Raises
        ------
        TypeError
            If ``copy`` is not ``True``, ``False``, or ``None``.
        ValueError
            If ``dtype`` requires a conversion and ``copy`` is ``False``.
        """

        if copy is not None and not isinstance(copy, bool):
            raise TypeError("copy must be True, False, or None")
        if dtype is not None and np.dtype(dtype) != self.dtype:
            if copy is False:
                raise ValueError("dtype conversion requires a copy")
            return self._coefficients.astype(dtype, copy=True)
        if copy is True:
            return self._coefficients.copy()
        return self._coefficients.view()

    def __dlpack__(
        self,
        *,
        stream: Any = None,
        max_version: tuple[int, int] | None = None,
        dl_device: tuple[int, int] | None = None,
        copy: bool | None = None,
    ) -> Any:
        """Export the coefficient storage through the DLPack protocol.

        Parameters
        ----------
        stream : None, optional
            Must be ``None``, since the storage is host memory and needs no
            stream synchronization.
        max_version : tuple[int, int], optional
            The newest DLPack version that the consumer supports.
        dl_device : tuple[int, int], optional
            The device to export to: the device that
            :meth:`__dlpack_device__` reports, or the CPU, ``(1, 0)``, when
            the storage is CUDA- or ROCm-pinned host memory or CUDA-managed
            memory.
        copy : bool, optional
            ``True`` always copies, ``False`` forbids a copy, and ``None``
            copies only when the storage cannot be shared.

        Returns
        -------
        object
            A DLPack capsule produced by the storage ndarray.

        Raises
        ------
        TypeError
            If ``max_version`` or ``dl_device`` is neither ``None`` nor a pair
            of nonnegative integers, or ``copy`` is neither a ``bool`` nor
            ``None``.
        ValueError
            If ``stream`` is not ``None``.
        BufferError
            If export to ``dl_device`` is not supported, or a needed copy is
            forbidden.

        Notes
        -----
        Read-only storage is shared only with a consumer whose
        ``max_version`` is at least ``(1, 0)``, since older DLPack versions
        cannot mark it read-only; for other consumers it is copied, or
        ``BufferError`` is raised when ``copy=False``. Before NumPy 2.1,
        whose ndarray export accepts only ``stream``, this method makes the
        copy that ``copy=True``, read-only storage, or a CPU export of
        pinned or managed storage needs before export. Such a copy is
        ordinary CPU memory, so copying pinned or managed storage requires
        ``dl_device=(1, 0)``, and a CPU export of such storage cannot be
        made with ``copy=False``.
        """

        if stream is not None:
            raise ValueError("host DLPack export requires stream=None")
        version = _dlpack_pair(max_version, name="max_version")
        device = _dlpack_pair(dl_device, name="dl_device")
        if copy is not None and not isinstance(copy, bool):
            raise TypeError("copy must be True, False, or None")
        current_device = self.__dlpack_device__()
        cross_host_device_request = (
            device is not None
            and current_device[0] in _DLPACK_CPU_CONVERTIBLE_DEVICE_TYPES
            and device == (1, 0)
        )
        if (
            device is not None
            and device != current_device
            and not cross_host_device_request
        ):
            raise BufferError("fastCD cannot export to the requested device")
        if (
            cross_host_device_request
            and "dl_device" not in _NDARRAY_DLPACK_PARAMETERS
            and copy is False
        ):
            raise BufferError(
                "this NumPy version cannot guarantee no-copy pinned-host export"
            )

        coefficients = self._coefficients
        supports_versioned_readonly = (
            "max_version" in _NDARRAY_DLPACK_PARAMETERS
            and version is not None
            and version >= (1, 0)
        )
        manual_copy_required = (
            (copy is True and "copy" not in _NDARRAY_DLPACK_PARAMETERS)
            or (
                cross_host_device_request
                and "dl_device" not in _NDARRAY_DLPACK_PARAMETERS
            )
            or (
                copy is None
                and not coefficients.flags.writeable
                and not supports_versioned_readonly
            )
        )
        if (
            manual_copy_required
            and current_device[0] in _DLPACK_CPU_CONVERTIBLE_DEVICE_TYPES
            and device != (1, 0)
        ):
            raise BufferError(
                "this NumPy version cannot copy while preserving host device"
            )
        if manual_copy_required:
            coefficients = coefficients.copy()

        arguments: dict[str, Any] = {"stream": stream}
        if "max_version" in _NDARRAY_DLPACK_PARAMETERS:
            arguments["max_version"] = version
        if "dl_device" in _NDARRAY_DLPACK_PARAMETERS:
            arguments["dl_device"] = device
        if "copy" in _NDARRAY_DLPACK_PARAMETERS:
            arguments["copy"] = copy
        return coefficients.__dlpack__(**arguments)

    def __dlpack_device__(self) -> tuple[int, int]:
        """Return the DLPack device tuple for coefficient storage.

        Returns
        -------
        tuple[int, int]
            The host device type and device identifier reported by NumPy.
            Ordinary CPU memory reports ``(1, 0)``; imported pinned or managed
            host-accessible storage can retain its DLPack device type.
        """

        return self._coefficients.__dlpack_device__()

    def copy(self) -> ElementArray:
        """Return an independent copy of the complete coefficient array.

        Returns
        -------
        ElementArray
            A new wrapper with writable, aligned, C-contiguous storage.
        """

        return self.algebra.array(self._coefficients)

    def __copy__(self) -> ElementArray:
        """Return an independent copy for :func:`copy.copy`.

        Although this is the shallow-copy protocol, coefficient storage is
        copied because sharing it would make mutation surprising.
        """

        return self.copy()

    def __deepcopy__(self, memo: dict[int, Any]) -> ElementArray:
        """Return an independent copy for :func:`copy.deepcopy`.

        The copy is stored in ``memo``, so an array that appears several
        times in a deep-copied container is copied once.
        """

        result = self.copy()
        memo[id(self)] = result
        return result

    def __reduce__(self) -> tuple[Any, tuple[Any, ...]]:
        """Return the data that :mod:`pickle` needs to rebuild this array.

        Unpickling copies the coefficients into new storage and resolves the
        parent to the cached Algebra or FiniteField.
        """

        return (_element_array_from_pickle, (self.algebra, self._coefficients))

    def to_numpy(self, *, copy: bool = True) -> np.ndarray[Any, Any]:
        """Return the coefficients as an ndarray.

        Parameters
        ----------
        copy : bool, optional
            If ``True``, return a writable, C-contiguous copy. If ``False``,
            return a view that shares the coefficient data, like
            :attr:`coefficients`.

        Returns
        -------
        numpy.ndarray
            Coefficients of shape ``batch_shape + coefficient_shape``. A view
            keeps the strides and writeability of the storage.

        Raises
        ------
        TypeError
            If ``copy`` is not ``True`` or ``False``.
        """

        if not isinstance(copy, bool):
            raise TypeError("copy must be True or False")
        return self._coefficients.copy() if copy else self._coefficients.view()

    def __getitem__(self, key: Any) -> Element | ElementArray:
        """Index the batch axes, keeping every element whole.

        Parameters
        ----------
        key : object
            A NumPy index for the batch axes. The coefficient axes, including
            the polynomial axis of an extension field, are never indexed.

        Returns
        -------
        Element or ElementArray
            An Element copy when the key selects one element, and otherwise an
            ElementArray, which shares storage for basic indexing and is a
            copy for advanced indexing, as in NumPy.
        """

        if self._algebra._ctx is not None:
            return cast(
                "Element | ElementArray",
                _domain_array_dispatch("__getitem__", self, key),
            )

        full_key = key if isinstance(key, tuple) else (key,)
        result = self._coefficients[full_key + (slice(None),)]
        if result.ndim == 1:
            return self.algebra(result)
        return ElementArray._from_coefficients(self.algebra, result)

    def __len__(self) -> int:
        """Return the length of the first batch axis.

        Raises
        ------
        TypeError
            If ``batch_shape`` is empty.
        """

        if not self.batch_shape:
            raise TypeError("a scalar ElementArray has no len()")
        return self.batch_shape[0]

    def __iter__(self) -> Iterator[Element | ElementArray]:
        """Iterate over the first batch axis.

        Yields
        ------
        Element or ElementArray
            An Element copy of each element when there is one batch axis, and
            otherwise an ElementArray view of each slice along the first axis.

        Raises
        ------
        TypeError
            If ``batch_shape`` is empty.
        """

        if not self.batch_shape:
            raise TypeError("iteration over a scalar ElementArray")
        for index in range(self.batch_shape[0]):
            yield self[index]

    def __setitem__(self, key: Any, value: Any) -> None:
        """Assign whole elements through the batch axes.

        Parameters
        ----------
        key : object
            A NumPy index for the batch axes.
        value : scalar, Element, ElementArray, or array-like
            The values to store, broadcast by NumPy rules to the selected
            elements. A coefficient-field scalar, or over a finite field an
            ElementArray of field scalars, is stored as the element with that
            scalar at coordinate zero and zeros elsewhere, and an array-like
            holds whole elements, with trailing axes ``coefficient_shape``.

        Raises
        ------
        ValueError
            If ``value`` has another parent, does not broadcast to the
            selection, or the storage is read-only.
        TypeError
            If ``value`` holds unsupported coefficients.
        """

        if self._algebra._ctx is not None:
            _domain_array_dispatch("__setitem__", self, key, value)
            return

        full_key = key if isinstance(key, tuple) else (key,)
        destination_key = full_key + (slice(None),)
        if isinstance(value, Element):
            self.algebra._require_element(value)
            converted = np.asarray(value)
        elif isinstance(value, ElementArray):
            if value.algebra is not self.algebra:
                raise ValueError("ElementArray belongs to a different Algebra")
            converted = value._coefficients
        elif _is_real_scalar(value):
            converted = np.zeros(self.dimension, dtype=np.float64)
            converted[0] = float(value)
        else:
            converted = self.algebra.asarray(value)._coefficients
        self._coefficients[destination_key] = converted

    def __bool__(self) -> bool:
        """Reject truth testing, which is ambiguous for an array.

        Raises
        ------
        ValueError
            Always. Reduce the Boolean array that ``==`` returns, or
            :attr:`coefficients`, with ``all()`` or ``any()`` instead.
        """

        raise ValueError("the truth value of an ElementArray is ambiguous")

    def __pos__(self) -> ElementArray:
        """Return an independent copy for unary ``+``."""

        return self.copy()

    def __neg__(self) -> ElementArray:
        """Return coordinatewise negation in newly allocated storage."""

        if self._algebra._ctx is not None:
            return cast("ElementArray", _domain_array_dispatch("__neg__", self))

        return ElementArray._from_coefficients(
            self.algebra, np.negative(self._coefficients)
        )

    def __add__(self, other: Element | ElementArray | _RealScalar) -> ElementArray:
        """Add elements, or a coefficient-field scalar at coordinate zero.

        Elements and arrays of the same parent broadcast over the batch axes.
        A zero-dimensional ndarray counts as a scalar when the parent accepts
        its dtype, and other ndarrays are not accepted.
        """

        if self._algebra._ctx is not None:
            return cast("ElementArray", _domain_array_operator("__add__", self, other))

        if type(other) is ElementArray and other._algebra is self._algebra:
            left = self._coefficients
            right = other._coefficients
            if left.shape == right.shape:
                return ElementArray._wrap(self._algebra, np.add(left, right))
        return cast(
            ElementArray,
            _coordinate_add(self, other, subtract=False, reflected=False),
        )

    def __radd__(self, other: Element | _RealScalar) -> ElementArray:
        """Add this array to an element or a coefficient-field scalar."""

        if self._algebra._ctx is not None:
            return cast("ElementArray", _domain_array_operator("__radd__", self, other))

        return cast(
            ElementArray,
            _coordinate_add(self, other, subtract=False, reflected=True),
        )

    def __sub__(self, other: Element | ElementArray | _RealScalar) -> ElementArray:
        """Subtract elements, or a coefficient-field scalar at coordinate zero.

        Elements and arrays of the same parent broadcast over the batch axes.
        A zero-dimensional ndarray counts as a scalar when the parent accepts
        its dtype, and other ndarrays are not accepted.
        """

        if self._algebra._ctx is not None:
            return cast("ElementArray", _domain_array_operator("__sub__", self, other))

        if type(other) is ElementArray and other._algebra is self._algebra:
            left = self._coefficients
            right = other._coefficients
            if left.shape == right.shape:
                return ElementArray._wrap(self._algebra, np.subtract(left, right))
        return cast(
            ElementArray,
            _coordinate_add(self, other, subtract=True, reflected=False),
        )

    def __rsub__(self, other: Element | _RealScalar) -> ElementArray:
        """Subtract this array from an element or a coefficient-field scalar."""

        if self._algebra._ctx is not None:
            return cast("ElementArray", _domain_array_operator("__rsub__", self, other))

        return cast(
            ElementArray,
            _coordinate_add(self, other, subtract=True, reflected=True),
        )

    def __mul__(self, other: Element | ElementArray | _RealScalar) -> ElementArray:
        """Return the Cayley-Dickson products ``self * other``, or scale.

        Elements and arrays of the same parent broadcast over the batch axes,
        and each product has the element of ``self`` on the left. A
        coefficient-field scalar, or over a finite field an ElementArray of
        field scalars, scales every coordinate. Other ndarrays are not
        accepted; wrap them first or use :meth:`Algebra.multiply`.
        """

        if self._algebra._ctx is not None:
            return cast("ElementArray", _domain_array_operator("__mul__", self, other))

        if type(other) is ElementArray and other._algebra is self._algebra:
            left = self._coefficients
            right = other._coefficients
            if left.shape == right.shape:
                coefficients = np.empty(left.shape, dtype=np.float64)
                if coefficients.size:
                    _core._apply_binary_into(
                        _core._BINARY_MULTIPLY,
                        coefficients,
                        left,
                        right,
                        left.shape[-1],
                    )
                return ElementArray._wrap(self._algebra, coefficients)
        elif type(other) is Element and other.algebra is self._algebra:
            return _element_product(self, self._coefficients, other)
        return cast(
            ElementArray,
            _multiply(self.algebra, self, other, allow_array_like=False),
        )

    def __rmul__(self, other: Element | _RealScalar) -> ElementArray:
        """Return ``other * self``, or scale by a coefficient-field scalar."""

        if self._algebra._ctx is not None:
            return cast("ElementArray", _domain_array_operator("__rmul__", self, other))

        if type(other) is Element and other.algebra is self._algebra:
            return _element_product(self, other, self._coefficients)
        return cast(
            ElementArray,
            _multiply(self.algebra, other, self, allow_array_like=False),
        )

    def __truediv__(self, other: _RealScalar) -> ElementArray:
        """Divide every coordinate by a nonzero coefficient-field scalar.

        Parameters
        ----------
        other : scalar or ElementArray
            A coefficient-field scalar, or over a finite field also an
            ElementArray of field scalars, broadcast over the batch axes.

        Returns
        -------
        ElementArray
            Quotients in newly allocated storage.

        Raises
        ------
        TypeError
            If ``other`` is neither. Division by an element is not defined;
            multiply by its :meth:`reciprocal` instead.
        ZeroDivisionError
            If a divisor is zero.
        """

        if self._algebra._ctx is not None:
            return cast(
                "ElementArray", _domain_array_operator("__truediv__", self, other)
            )

        if not _is_real_scalar(other):
            return NotImplemented
        scalar = float(other)
        if scalar == 0.0:
            raise ZeroDivisionError("division by zero scalar")
        return ElementArray._from_coefficients(
            self.algebra, self._coefficients / scalar
        )

    def __pow__(self, exponent: SupportsIndex, modulus: None = None) -> ElementArray:
        """Raise every element to the same integer power.

        Parameters
        ----------
        exponent : int
            An integer, or an object with ``__index__``. A negative exponent
            raises the :meth:`reciprocal` of each element to ``-exponent``.
        modulus : None, optional
            Must be omitted; modular exponentiation is not defined.

        Returns
        -------
        ElementArray
            Powers in newly allocated storage. Exponent zero gives the
            multiplicative identity for every element, and exponent two gives
            :meth:`square`, which may round differently from ``self * self``.

        Raises
        ------
        TypeError
            If ``exponent`` is not an integer or ``modulus`` is given.
        ZeroDivisionError
            If the exponent is negative and :meth:`reciprocal` raises it for
            some element.
        """

        if self._algebra._ctx is not None:
            return cast(
                "ElementArray",
                _domain_array_dispatch("__pow__", self, exponent, modulus),
            )

        if modulus is not None:
            raise TypeError(MODULAR_POWER_MESSAGE)
        try:
            power = operator.index(exponent)
        except TypeError as error:
            raise TypeError(INTEGER_EXPONENT_MESSAGE) from error
        if power == 0:
            shape = self.batch_shape + (self.dimension,)
            coefficients = np.zeros(shape, dtype=np.float64)
            coefficients[..., 0] = 1.0
            return ElementArray._from_coefficients(self.algebra, coefficients)
        if power == 1:
            return self.copy()
        if power == 2:
            return self.square()
        base = self.reciprocal() if power < 0 else self.copy()
        power = abs(power)
        result: ElementArray | None = None
        while power:
            if power & 1:
                result = base.copy() if result is None else result * base
            power >>= 1
            if power:
                base = base.square()
        assert result is not None
        return result

    def __abs__(self) -> np.ndarray[Any, np.dtype[np.float64]]:
        """Return the Euclidean norms, as :meth:`norm` does."""

        return self.norm()

    # Describe array-valued equality for supported fastCD and scalar operands
    @overload
    def __eq__(  # type: ignore[overload-overlap]
        self, other: Element | ElementArray | _RealScalar
    ) -> np.ndarray[Any, np.dtype[np.bool_]]: ...

    # Describe Boolean equality for arbitrary unsupported operands
    @overload
    def __eq__(self, other: object) -> bool: ...

    def __eq__(self, other: Any) -> Any:
        """Compare whole elements exactly over the broadcast batch axes.

        Return a Boolean ndarray of the broadcast batch shape. Elements of
        the same parent are equal where every coefficient is equal, and a
        field scalar equals the element that has it at coordinate zero in an
        algebra over that field; elements of any other parent are unequal
        everywhere. A coefficient-field scalar operand compares as the
        element with that scalar at coordinate zero, and exactly: a real
        scalar is not rounded to float64, and over a finite field an integer
        is not reduced modulo ``char``. Incompatible batch shapes raise
        ``ValueError``. Any other operand returns ``NotImplemented``, so an
        ordinary object compares unequal and a nonscalar ndarray makes NumPy
        raise ``TypeError``.
        """

        if self._algebra._ctx is not None:
            return _domain_array_dispatch("__eq__", self, other)

        return _coordinate_equal(self, other, invert=False)

    # Describe array-valued inequality for supported fastCD and scalar operands
    @overload
    def __ne__(  # type: ignore[overload-overlap]
        self, other: Element | ElementArray | _RealScalar
    ) -> np.ndarray[Any, np.dtype[np.bool_]]: ...

    # Describe Boolean inequality for arbitrary unsupported operands
    @overload
    def __ne__(self, other: object) -> bool: ...

    def __ne__(self, other: Any) -> Any:
        """Return exact whole-element inequality over broadcast batch axes."""

        if self._algebra._ctx is not None:
            return _domain_array_dispatch("__ne__", self, other)

        return _coordinate_equal(self, other, invert=True)

    def conjugate(self) -> ElementArray:
        """Return the conjugate of every element.

        Returns
        -------
        ElementArray
            New elements with coordinate zero kept and every other coordinate
            negated.

        Notes
        -----
        Only the signs of coordinates change, so complex coefficients are
        not conjugated and the Frobenius map of a finite field is not
        applied.
        """

        if self._algebra._ctx is not None:
            return cast("ElementArray", _domain_array_dispatch("conjugate", self))

        return _unary(self.algebra, self, _core._UNARY_CONJUGATE)

    def imag_part(self) -> ElementArray:
        """Return the imaginary part of every element.

        Returns
        -------
        ElementArray
            New elements with coordinate zero set to zero and the other
            coordinates kept.
        """

        if self._algebra._ctx is not None:
            return cast("ElementArray", _domain_array_dispatch("imag_part", self))

        return _unary(self.algebra, self, _core._UNARY_IMAG_PART)

    def normalized(self) -> ElementArray:
        """Divide every element by its Euclidean norm.

        Returns
        -------
        ElementArray
            The elements ``x / norm(x)`` in newly allocated storage.

        Raises
        ------
        TypeError
            If the coefficients are not real.
        ZeroDivisionError
            If an element has every coefficient exactly zero; no tolerance is
            applied to small elements.

        Notes
        -----
        The norm uses scaled accumulation, which avoids needless overflow and
        underflow. An element with a NaN or infinite coefficient does not
        raise, and its result contains NaN.
        """

        if self._algebra._ctx is not None:
            return cast("ElementArray", _domain_array_dispatch("normalized", self))

        return _unary(self.algebra, self, _core._UNARY_NORMALIZE)

    def reciprocal(self) -> ElementArray:
        """Return the reciprocal of every element.

        Returns
        -------
        ElementArray
            New elements ``conjugate(x) / Q(x)``, where ``Q(x)`` is
            :meth:`quadratic_norm`.

        Raises
        ------
        ZeroDivisionError
            Over R, if an element is zero, and over C and finite fields, if
            the computed ``Q(x)`` of an element is zero, which happens for
            some nonzero elements.

        Notes
        -----
        Over R the division is scaled, which avoids needless overflow and
        underflow, so an element such as ``A.scalar(1e-200)``, whose computed
        ``Q(x)`` underflows to zero, still has a reciprocal.
        """

        if self._algebra._ctx is not None:
            return cast("ElementArray", _domain_array_dispatch("reciprocal", self))

        return _unary(self.algebra, self, _core._UNARY_RECIPROCAL)

    def square(self) -> ElementArray:
        """Square every element with the linear-time square kernel.

        Returns
        -------
        ElementArray
            Newly allocated squares.

        Notes
        -----
        For ``x = alpha + u``, with scalar part ``alpha`` and imaginary part
        ``u``, the kernel evaluates
        ``x**2 = (alpha**2 - inner(u, u)) + 2*alpha*u``, which may round
        differently from ``x * x``.
        """

        if self._algebra._ctx is not None:
            return cast("ElementArray", _domain_array_dispatch("square", self))

        return _unary(self.algebra, self, _core._UNARY_SQUARE)

    def inner(self, other: Any) -> np.ndarray[Any, np.dtype[np.float64]]:
        """Return the coefficient pairing of corresponding elements.

        The pairing of ``x`` and ``y`` is ``sum_i x_i*y_i``: the Euclidean
        inner product over R, and bilinear, without conjugation, over C.

        Parameters
        ----------
        other : Element or ElementArray
            An operand of the same parent, broadcast over the batch axes.

        Returns
        -------
        numpy.ndarray or ElementArray
            One value per pair of elements over the broadcast batch shape: a
            float64 ndarray over R, a complex128 ndarray over C, and over a
            finite field an ElementArray whose parent is the coefficient
            field.

        Raises
        ------
        TypeError
            If ``other`` is not an Element or ElementArray.
        ValueError
            If ``other`` has another parent or an incompatible batch shape, or
            corresponding elements partially overlap in memory.

        Notes
        -----
        Over R the sum is accumulated in order, without compensation or
        scaling, and over a finite field it is exact.
        """

        if self._algebra._ctx is not None:
            return cast(
                "np.ndarray[Any, np.dtype[np.float64]]",
                _domain_array_operator("inner", self, other),
            )

        return _scalar_binary(self.algebra, self, other, _core._SCALAR_INNER)

    def norm_squared(self) -> np.ndarray[Any, np.dtype[np.float64]]:
        """Return the same values as :meth:`quadratic_norm`.

        Over C this is the bilinear ``sum_i x_i**2``, not the Hermitian
        ``sum_i abs(x_i)**2`` that the name might suggest.
        """

        if self._algebra._ctx is not None:
            return cast(
                "np.ndarray[Any, np.dtype[np.float64]]",
                _domain_array_dispatch("norm_squared", self),
            )

        return _scalar_unary(self.algebra, self, _core._SCALAR_NORM_SQUARED)

    def quadratic_norm(self) -> Any:
        """Return the quadratic form ``Q(x) = sum_i x_i**2`` of every element.

        Returns
        -------
        numpy.ndarray or ElementArray
            One value of ``Q(x)`` per element over the batch shape: a float64
            ndarray over R, a complex128 ndarray over C, and over a finite
            field an ElementArray whose parent is the coefficient field.

        Notes
        -----
        Over R the sum uses scaled accumulation, which avoids needless
        overflow and underflow. Over C and finite fields the form can vanish
        on nonzero elements.
        """

        return self.norm_squared()

    def norm(self) -> np.ndarray[Any, np.dtype[np.float64]]:
        """Return the Euclidean norm of every element.

        Returns
        -------
        numpy.ndarray
            One float64 norm per element over the batch shape, computed with
            scaled accumulation, which avoids needless overflow and
            underflow. ``abs(self)`` returns the same array.

        Raises
        ------
        TypeError
            If the coefficients are not real; use :meth:`quadratic_norm`
            instead.
        """

        if self._algebra._ctx is not None:
            return cast(
                "np.ndarray[Any, np.dtype[np.float64]]",
                _domain_array_dispatch("norm", self),
            )

        return _scalar_unary(self.algebra, self, _core._SCALAR_NORM)

    def imag_cross(self, other: Any) -> ElementArray:
        """Return the alternating products of the imaginary parts.

        Parameters
        ----------
        other : Element or ElementArray
            An operand of the same parent, broadcast over the batch axes.

        Returns
        -------
        ElementArray
            New elements ``(X*Y - Y*X)/2``, where ``X`` and ``Y`` are the
            imaginary parts of corresponding elements of ``self`` and
            ``other``. Coordinate zero is zero.

        Raises
        ------
        TypeError
            If ``other`` is not an Element or ElementArray.
        ValueError
            If ``other`` has another parent or an incompatible batch shape, or
            corresponding elements partially overlap in memory.

        Notes
        -----
        At dimension four this is the three-dimensional vector cross product
        in the basis ``e_1, e_2, e_3``. At higher dimensions it need not
        satisfy the identities of that cross product.
        """

        if self._algebra._ctx is not None:
            return cast(
                "ElementArray", _domain_array_operator("imag_cross", self, other)
            )

        return _binary(self.algebra, self, other, _core._BINARY_IMAG_CROSS)

    def commutator(self, other: Any) -> ElementArray:
        """Return the commutators ``self*other - other*self``.

        Parameters
        ----------
        other : Element or ElementArray
            An operand of the same parent, broadcast over the batch axes.

        Returns
        -------
        ElementArray
            New elements ``x*y - y*x`` for corresponding elements ``x`` of
            ``self`` and ``y`` of ``other``.

        Raises
        ------
        TypeError
            If ``other`` is not an Element or ElementArray.
        ValueError
            If ``other`` has another parent or an incompatible batch shape, or
            corresponding elements partially overlap in memory.

        Notes
        -----
        The commutator is computed as twice :meth:`imag_cross`, not from two
        products, so it may round differently from ``x*y - y*x``.
        """

        if self._algebra._ctx is not None:
            return cast(
                "ElementArray", _domain_array_operator("commutator", self, other)
            )

        return _binary(self.algebra, self, other, _core._BINARY_COMMUTATOR)

    def anticommutator(self, other: Any) -> ElementArray:
        """Return the anticommutators ``self*other + other*self``.

        Parameters
        ----------
        other : Element or ElementArray
            An operand of the same parent, broadcast over the batch axes.

        Returns
        -------
        ElementArray
            New elements ``x*y + y*x`` for corresponding elements ``x`` of
            ``self`` and ``y`` of ``other``.

        Raises
        ------
        TypeError
            If ``other`` is not an Element or ElementArray.
        ValueError
            If ``other`` has another parent or an incompatible batch shape, or
            corresponding elements partially overlap in memory.

        Notes
        -----
        The anticommutator is computed with O(N) operations from the scalar
        and imaginary parts, not from two products, so it may round
        differently from ``x*y + y*x``.
        """

        if self._algebra._ctx is not None:
            return cast(
                "ElementArray", _domain_array_operator("anticommutator", self, other)
            )

        return _binary(self.algebra, self, other, _core._BINARY_ANTICOMMUTATOR)

    def associator(self, y: Any, z: Any) -> ElementArray:
        """Return the associators ``(self*y)*z - self*(y*z)``.

        Parameters
        ----------
        y, z : Element or ElementArray
            Operands of the same parent; all batch axes broadcast together.

        Returns
        -------
        ElementArray
            New elements ``(x*y)*z - x*(y*z)`` for corresponding elements of
            ``self``, ``y``, and ``z``.

        Raises
        ------
        TypeError
            If ``y`` or ``z`` is not an Element or ElementArray.
        ValueError
            If an operand has another parent or an incompatible batch shape,
            or corresponding elements partially overlap in memory.
        """

        if self._algebra._ctx is not None:
            return cast(
                "ElementArray", _domain_array_dispatch("associator", self, y, z)
            )

        return _associator(self.algebra, self, y, z)

    def __array_ufunc__(
        self, ufunc: Any, method: str, *inputs: Any, **kwargs: Any
    ) -> Any:
        """Apply a supported NumPy ufunc with its algebraic meaning.

        The supported ufuncs, called directly, are ``add``, ``subtract``,
        ``multiply``, ``true_divide``, ``power``, ``negative``, ``positive``,
        ``square``, ``conjugate``, ``absolute``, ``equal``, and
        ``not_equal``. Each does what the matching operator or method does,
        so ``multiply`` is the Cayley-Dickson product, never a coordinatewise
        product. Only ``multiply`` accepts ``out=``, which follows the rules
        of :meth:`Algebra.multiply`; with an ndarray ``out`` it returns that
        ndarray. Any other ufunc, ufunc method such as ``reduce``, keyword
        option, or operand, such as a nonscalar ndarray, returns
        ``NotImplemented``, so NumPy raises ``TypeError`` unless another
        operand handles the call.
        """

        if self._algebra._ctx is not None:
            return _domain_array_dispatch(
                "__array_ufunc__", self, ufunc, method, *inputs, **kwargs
            )

        return _operators._dispatch_array_ufunc(self, ufunc, method, inputs, kwargs)


def _element_product(array: ElementArray, left: Any, right: Any) -> ElementArray:
    """Multiply every element of a real array by one Element of its algebra."""

    shape = array._coefficients.shape
    coefficients = np.empty(shape, dtype=np.float64)
    if coefficients.size:
        _core._apply_binary_into(
            _core._BINARY_MULTIPLY, coefficients, left, right, shape[-1]
        )
    return ElementArray._wrap(array._algebra, coefficients)


def _element_array_from_pickle(algebra: Algebra, coefficients: Any) -> ElementArray:
    """Rebuild a pickled ElementArray in new storage."""

    return algebra.array(coefficients)


def _strict_operand(algebra: Algebra, value: Any) -> np.ndarray[Any, Any] | None:
    """Return coefficients for a same-parent fastCD operand when supported."""

    if isinstance(value, ElementArray):
        if value.algebra is not algebra:
            raise ValueError(DIFFERENT_ALGEBRA_MESSAGE)
        return value._coefficients
    if isinstance(value, Element):
        algebra._require_element(value)
        return np.asarray(value)
    return None


def _general_operand(algebra: Algebra, value: Any) -> np.ndarray[Any, Any]:
    """Coerce a same-parent fastCD value or general array-like operand."""

    strict = _strict_operand(algebra, value)
    if strict is not None:
        return strict
    return _coerce_coefficients(algebra, value, copy=None)


def _broadcast_coefficients(
    algebra: Algebra, *operands: np.ndarray[Any, Any]
) -> tuple[tuple[int, ...], list[np.ndarray[Any, Any]]]:
    """Broadcast the batch axes of real coefficient arrays.

    The last axis of each operand holds the coefficients of one element and
    never broadcasts. The native kernels and NumPy repeat an operand with no
    batch axes, so operands are expanded only when two different batch
    shapes meet.
    """

    batch_shape: tuple[int, ...] = ()
    for value in operands:
        candidate = value.shape[:-1]
        if candidate:
            if batch_shape and candidate != batch_shape:
                break
            batch_shape = candidate
    else:
        return batch_shape, list(operands)
    batch_shape = np.broadcast_shapes(*(value.shape[:-1] for value in operands))
    full_shape = batch_shape + (algebra.dimension,)
    return batch_shape, [np.broadcast_to(value, full_shape) for value in operands]


def _element_output(
    algebra: Algebra,
    full_shape: tuple[int, ...],
    out: Any | None,
    inputs: tuple[np.ndarray[Any, Any], ...],
) -> tuple[np.ndarray[Any, Any], ElementArray]:
    """Allocate the output of an element-valued operation, or check ``out``.

    ``out``, an ElementArray of ``algebra`` or an ndarray, must have exactly
    ``full_shape``, native float64 dtype, and writable, aligned, C-contiguous
    storage that shares no memory with ``inputs``. The inputs themselves may
    share memory, since the native kernels only read them and reject
    partially overlapping elements. Return the storage to write and the
    ElementArray to return.
    """

    if out is None:
        coefficients = np.empty(full_shape, dtype=np.float64)
        return coefficients, ElementArray._wrap(algebra, coefficients)
    if isinstance(out, ElementArray):
        if out.algebra is not algebra:
            raise ValueError("out belongs to a different algebra")
        coefficients = out._coefficients
        result = out
    elif isinstance(out, np.ndarray):
        coefficients = out
        result = ElementArray._from_coefficients(algebra, coefficients)
    else:
        raise TypeError("out must be an ElementArray or numpy.ndarray")
    if coefficients.shape != full_shape:
        raise ValueError(f"out must have shape {full_shape}")
    if coefficients.dtype != np.dtype(np.float64) or not coefficients.dtype.isnative:
        raise TypeError("out must have native float64 dtype")
    if not coefficients.flags.writeable or not coefficients.flags.aligned:
        raise ValueError("out must be writable and aligned")
    if not coefficients.flags.c_contiguous:
        raise ValueError("out must be C-contiguous")
    if any(np.shares_memory(coefficients, source) for source in inputs):
        raise ValueError("out must not overlap an input")
    return coefficients, result


def _unary(algebra: Algebra, value: Any, operation: int) -> ElementArray:
    """Apply one native unary operation to an array-like coefficient batch."""

    source = _general_operand(algebra, value)
    coefficients = np.empty(source.shape, dtype=np.float64)
    if coefficients.size:
        _core._apply_unary_into(operation, coefficients, source, algebra.dimension)
    return ElementArray._wrap(algebra, coefficients)


def _binary(
    algebra: Algebra,
    left: Any,
    right: Any,
    operation: int,
    *,
    out: Any | None = None,
    allow_array_like: bool = False,
    algorithm: int | None = None,
) -> ElementArray:
    """Apply one native binary operation over broadcast coefficient batches.

    A non-None ``algorithm``, a code from ``_core._algorithm``, replaces
    ``operation`` with multiplication by that algorithm, so it is passed only
    with ``_core._BINARY_MULTIPLY``.
    """

    operand = _general_operand if allow_array_like else _strict_operand
    left_values = operand(algebra, left)
    right_values = operand(algebra, right)
    if left_values is None or right_values is None:
        raise TypeError("array arithmetic requires Element or ElementArray operands")
    batch_shape, (left_broadcast, right_broadcast) = _broadcast_coefficients(
        algebra, left_values, right_values
    )
    coefficients, result = _element_output(
        algebra,
        batch_shape + (algebra.dimension,),
        out,
        (left_broadcast, right_broadcast),
    )
    if not coefficients.size:
        return result
    if algorithm is None:
        _core._apply_binary_into(
            operation,
            coefficients,
            left_broadcast,
            right_broadcast,
            algebra.dimension,
        )
    else:
        _core._apply_multiply_into(
            algorithm,
            coefficients,
            left_broadcast,
            right_broadcast,
            algebra.dimension,
        )
    return result


def _multiply(
    algebra: Algebra,
    left: Any,
    right: Any,
    *,
    out: Any | None = None,
    allow_array_like: bool = False,
    algorithm: int | None = None,
) -> Any:
    """Scale by a real scalar, or multiply Cayley-Dickson elements.

    A real scalar on either side scales the other operand, and
    ``algorithm``, as in :func:`_binary`, applies only to a product, with
    ``None`` for the automatic choice. Without ``allow_array_like``,
    operands other than Element, ElementArray, and real scalars give
    ``NotImplemented``.
    """

    if _is_real_scalar(left):
        right_values = (
            _general_operand(algebra, right)
            if allow_array_like
            else _strict_operand(algebra, right)
        )
        if right_values is None:
            return NotImplemented
        if out is not None:
            coefficients, result = _element_output(
                algebra, right_values.shape, out, (right_values,)
            )
            np.multiply(right_values, float(left), out=coefficients)
            return result
        return ElementArray._from_coefficients(algebra, right_values * float(left))
    if _is_real_scalar(right):
        left_values = (
            _general_operand(algebra, left)
            if allow_array_like
            else _strict_operand(algebra, left)
        )
        if left_values is None:
            return NotImplemented
        if out is not None:
            coefficients, result = _element_output(
                algebra, left_values.shape, out, (left_values,)
            )
            np.multiply(left_values, float(right), out=coefficients)
            return result
        return ElementArray._from_coefficients(algebra, left_values * float(right))
    if not allow_array_like and not (
        isinstance(left, (Element, ElementArray))
        and isinstance(right, (Element, ElementArray))
    ):
        return NotImplemented
    return _binary(
        algebra,
        left,
        right,
        _core._BINARY_MULTIPLY,
        out=out,
        allow_array_like=allow_array_like,
        algorithm=algorithm,
    )


def _coordinate_add(
    array: ElementArray, other: Any, *, subtract: bool, reflected: bool
) -> Any:
    """Add or subtract an element array, element, or embedded real scalar."""

    if _is_real_scalar(other):
        coefficients = array._coefficients.copy()
        scalar = float(other)
        if reflected and subtract:
            coefficients *= -1.0
            coefficients[..., 0] += scalar
        else:
            coefficients[..., 0] += -scalar if subtract else scalar
        return ElementArray._from_coefficients(array.algebra, coefficients)
    other_values = _strict_operand(array.algebra, other)
    if other_values is None:
        return NotImplemented
    _batch_shape, (left, right) = _broadcast_coefficients(
        array.algebra,
        other_values if reflected else array._coefficients,
        array._coefficients if reflected else other_values,
    )
    coefficients = np.subtract(left, right) if subtract else np.add(left, right)
    return ElementArray._from_coefficients(array.algebra, coefficients)


def _coordinate_equal(array: ElementArray, other: Any, *, invert: bool) -> Any:
    """Compare complete broadcast elements for equality or inequality."""

    if _is_real_scalar(other):
        scalar = _core._comparison_scalar(other)
        if scalar is NotImplemented:
            return NotImplemented
        real = array._coefficients[..., 0]
        # NumPy promotion can round non-float scalars, so compare Python objects
        values = real if isinstance(scalar, float) else real.astype(object)
        comparison = values == scalar
        if array.dimension > 1:
            comparison &= np.all(array._coefficients[..., 1:] == 0.0, axis=-1)
    elif (
        isinstance(other, (Element, ElementArray))
        and other.algebra is not array.algebra
    ):
        # As NumPy does for incomparable operands, every pair is unequal
        other_shape = other.batch_shape if isinstance(other, ElementArray) else ()
        shape = np.broadcast_shapes(array.batch_shape, other_shape)
        comparison = np.zeros(shape, dtype=bool)
    else:
        other_values = _strict_operand(array.algebra, other)
        if other_values is None:
            return NotImplemented
        _batch_shape, (left, right) = _broadcast_coefficients(
            array.algebra, array._coefficients, other_values
        )
        comparison = (left == right).all(axis=-1)
    result = np.logical_not(comparison) if invert else comparison
    return np.asarray(result)


def _scalar_unary(algebra: Algebra, value: Any, operation: int) -> np.ndarray[Any, Any]:
    """Apply a native scalar-valued unary operation over a coefficient batch."""

    source = _general_operand(algebra, value)
    result = np.empty(source.shape[:-1], dtype=np.float64)
    if result.size:
        _core._apply_scalar_into(operation, result, source, None, algebra.dimension)
    return result


def _scalar_binary(
    algebra: Algebra, left: Any, right: Any, operation: int
) -> np.ndarray[Any, Any]:
    """Apply a native scalar-valued binary operation over broadcast batches."""

    left_values = _strict_operand(algebra, left)
    right_values = _strict_operand(algebra, right)
    if left_values is None or right_values is None:
        raise TypeError("array arithmetic requires Element or ElementArray operands")
    batch_shape, (left_broadcast, right_broadcast) = _broadcast_coefficients(
        algebra, left_values, right_values
    )
    result = np.empty(batch_shape, dtype=np.float64)
    if result.size:
        _core._apply_scalar_into(
            operation, result, left_broadcast, right_broadcast, algebra.dimension
        )
    return result


def _associator(algebra: Algebra, x: Any, y: Any, z: Any) -> ElementArray:
    """Apply the native associator over three broadcast fastCD operands."""

    operands = [_strict_operand(algebra, value) for value in (x, y, z)]
    if any(value is None for value in operands):
        raise TypeError("array arithmetic requires Element or ElementArray operands")
    operand_arrays = cast(list[np.ndarray[Any, Any]], operands)
    batch_shape, broadcast = _broadcast_coefficients(algebra, *operand_arrays)
    coefficients = np.empty(batch_shape + (algebra.dimension,), dtype=np.float64)
    if coefficients.size:
        _core._apply_associator_into(
            coefficients,
            broadcast[0],
            broadcast[1],
            broadcast[2],
            algebra.dimension,
        )
    return ElementArray._wrap(algebra, coefficients)


def _basis_action(
    algebra: Algebra, index: int, x: Any, *, left: bool, out: Any | None
) -> ElementArray:
    """Apply left or right basis multiplication to an array-like batch."""

    source = _general_operand(algebra, x)
    coefficients, result = _element_output(algebra, source.shape, out, (source,))
    if coefficients.size:
        _core._apply_basis_into(left, index, coefficients, source, algebra.dimension)
    return result


def _operator_commutator(
    algebra: Algebra,
    a: Any,
    b: Any,
    x: Any,
    *,
    left: bool,
    out: Any | None,
) -> ElementArray:
    """Apply a multiplication-operator commutator to broadcast batches."""

    operands = [_general_operand(algebra, value) for value in (a, b, x)]
    batch_shape, broadcast = _broadcast_coefficients(algebra, *operands)
    coefficients, result = _element_output(
        algebra, batch_shape + (algebra.dimension,), out, tuple(broadcast)
    )
    if coefficients.size:
        _core._apply_operator_into(
            left,
            coefficients,
            broadcast[0],
            broadcast[1],
            broadcast[2],
            algebra.dimension,
        )
    return result


# The ufunc dispatcher imports ElementArray while it loads, so it is bound
# here only after the class exists
from . import _operators  # noqa: E402
