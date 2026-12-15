"""Immutable polynomial-basis coefficient fields for exact CD arithmetic."""

from __future__ import annotations

import operator
from typing import Any, final

import numpy as np

from . import _domains_core

_UINT32 = np.dtype(np.uint32)


def _integer(value: Any, name: str) -> int:
    """Validate a selector with the integer protocol, rejecting booleans."""

    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be an integer, not bool")
    try:
        return operator.index(value)
    except TypeError as error:
        raise TypeError(f"{name} must be an integer") from error


@final
class FiniteField:
    """An immutable coefficient parent for the finite field F_(char**deg).

    Parameters
    ----------
    char : int
        Odd prime in ``3..2**31-1``.
    deg : int, optional
        Extension degree in ``1..12``, defaulting to the prime field.
        This is independent of a containing algebra's CD level.

    Attributes
    ----------
    char, deg : int
        The characteristic and extension degree.
    order : int
        The field order ``char**deg``, as an exact Python integer.
    modulus : tuple[int, ...]
        The monic irreducible polynomial that defines the basis, constant
        coefficient first.
    dtype : numpy.dtype
        Native ``uint32`` storage for canonical prime-field coordinates.
    coefficient_shape : tuple[int, ...]
        ``()`` at degree one, otherwise ``(deg,)`` for one field scalar.

    Raises
    ------
    TypeError
        If either selector is not integer-like or is a boolean.
    ValueError
        If the characteristic is not a supported odd prime or the degree
        is outside the supported range.

    Notes
    -----
    The constructor chooses a deterministic modulus, and
    :meth:`from_modulus` accepts an explicit one. Fields are cached by
    characteristic and modulus, so each presentation is one object, and
    pickles store the modulus. Isomorphic fields with different moduli are
    different parents, and their elements never convert implicitly.

    Calling the field constructs a scalar, an ``Element`` whose parent is
    the field, and :meth:`array` and :meth:`asarray` construct
    ``ElementArray`` objects of scalars. An integer is reduced modulo
    ``char`` and embeds in the prime subfield, while floats are rejected;
    any other scalar of an extension is given by its ``deg`` polynomial
    coordinates. ``quadratic_norm()`` of a scalar ``c`` is ``c*c``, not the
    norm from this field to its prime subfield.

    Examples
    --------
    >>> import pyfastcd as fcd
    >>> F = fcd.FiniteField(char=13, deg=5)
    >>> c = F([1, 2, 0, 0, 0])
    >>> c * c.reciprocal() == F.one()
    True
    """

    __slots__ = ("char", "deg", "order", "modulus", "_native", "_ctx")
    char: int
    deg: int
    order: int
    modulus: tuple[int, ...]
    _native: Any
    _ctx: Any
    _cache: dict[tuple[int, tuple[int, ...]], FiniteField] = {}
    _defaults: dict[tuple[int, int], FiniteField] = {}

    def __new__(cls, *, char: Any, deg: Any = 1) -> FiniteField:
        """Validate selectors and return the cached default field."""

        if cls is not FiniteField:
            raise TypeError("FiniteField cannot be subclassed")
        p, d = _integer(char, "char"), _integer(deg, "deg")
        if not 3 <= p <= 2**31 - 1 or not 1 <= d <= 12:
            raise ValueError(
                "char must be an odd prime in 3..2**31-1 and deg must be in 1..12"
            )
        if (p, d) not in cls._defaults:
            cls._defaults[p, d] = _make_field(p, d, None)
        return cls._defaults[p, d]

    def __init__(self, *, char: Any, deg: Any = 1) -> None:
        """Initialization is completed once by the cached constructor."""

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Reject subclasses so cached field identity remains unambiguous."""

        raise TypeError("FiniteField cannot be subclassed")

    def __setattr__(self, name: str, value: Any) -> None:
        """Reject mutation of a field that scalars and algebras share."""

        raise AttributeError("FiniteField objects are immutable")

    def __delattr__(self, name: str) -> None:
        """Reject deletion of immutable cached field state."""

        raise AttributeError("FiniteField objects are immutable")

    @classmethod
    def from_modulus(cls, *, char: Any, modulus: Any) -> FiniteField:
        """Return the field defined by an explicit modulus, constant term first.

        ``modulus`` is an ordered integer sequence of ``deg + 1``
        coefficients, which are reduced modulo ``char``, and its leading
        coefficient must be one. ``char`` and ``deg`` have the bounds of the
        default constructor, and a reducible modulus raises ``ValueError``.
        The result is the cached field of that modulus, which is
        ``FiniteField(char=char, deg=deg)`` itself when the default
        constructor chooses the same modulus. Every monic linear modulus
        gives the prime field ``FiniteField(char=char)``, since coordinates
        over a prime field do not depend on the modulus.
        """

        p = _integer(char, "char")
        if not 3 <= p <= 2**31 - 1:
            raise ValueError("char must be an odd prime in 3..2**31-1")
        if isinstance(modulus, (set, dict, str, bytes)):
            raise TypeError("modulus must be an ordered integer sequence")
        mod = tuple(_integer(v, "modulus coefficient") % p for v in modulus)
        if not 2 <= len(mod) <= 13:
            raise ValueError("modulus degree must lie in 1..12")
        if len(mod) == 2:
            if mod[1] != 1:
                raise ValueError("modulus must be monic")
            return cls(char=p)
        return _make_field(p, len(mod) - 1, mod)

    @property
    def dtype(self) -> np.dtype[np.uint32]:
        """Native uint32 storage for prime-field polynomial coordinates."""

        return _UINT32

    @property
    def coefficient_shape(self) -> tuple[int, ...]:
        """Storage axes of one field scalar."""

        return () if self.deg == 1 else (self.deg,)

    @property
    def dimension(self) -> int:
        """One coefficient over this field itself."""

        return 1

    @property
    def level(self) -> int:
        """A coefficient-field scalar is at CD level zero."""

        return 0

    @property
    def field(self) -> FiniteField:
        """The coefficient field of a field scalar is this parent."""

        return self

    def __repr__(self) -> str:
        """Show the constructor call that recreates this field."""

        # A field made by from_modulus with the default modulus is the
        # default field itself and prints as the constructor call
        if self is FiniteField(char=self.char, deg=self.deg):
            return f"FiniteField(char={self.char}, deg={self.deg})"
        return f"FiniteField.from_modulus(char={self.char}, modulus={self.modulus!r})"

    def __reduce__(self) -> Any:
        """Pickle the modulus itself rather than rerun default selection."""

        return (_restore_field, (self.char, self.modulus))

    def __call__(self, value: Any = 0) -> Any:
        """Copy a matching scalar or construct polynomial coordinates."""

        return _domains.element(self, value)

    def scalar(self, value: Any) -> Any:
        """Construct one coefficient-field scalar."""

        return self(value)

    def zero(self) -> Any:
        """Return the additive identity."""

        return self(0)

    def one(self) -> Any:
        """Return the multiplicative identity."""

        return self(1)

    def array(self, values: Any) -> Any:
        """Copy values into writable canonical coefficient storage."""

        return _domains.array(self, values, copy=True)

    def asarray(self, values: Any, *, copy: bool | None = None) -> Any:
        """Construct a field array under the requested copy policy.

        ``copy=None`` shares compatible native canonical storage, ``True``
        always copies, and ``False`` requires sharing or raises
        ``ValueError``. Only leading batch axes may be broadcast or strided,
        and the polynomial axis of an extension stays contiguous. Arithmetic
        on shared storage raises ``ValueError`` if the storage no longer
        holds canonical residues.
        """

        return _domains.array(self, values, copy=copy)

    def multiply(self, x: Any, y: Any, *, out: Any = None) -> Any:
        """Multiply field scalars or broadcast field arrays.

        Return an ``Element`` for scalar operands, otherwise an
        ``ElementArray``. ``out`` must have the exact broadcast shape and
        writable, native, C-contiguous storage that overlaps no input, and a
        supplied ``ElementArray`` is itself returned.
        """

        return _domains.multiply(self, x, y, out=out)


def _make_field(p: int, d: int, mod: tuple[int, ...] | None) -> FiniteField:
    """Return the one field object for a characteristic and modulus.

    Fields are cached by characteristic and modulus, so parents can be
    compared by identity. With ``mod`` None the native code chooses the
    default modulus first; an explicit modulus is looked up before the
    native code validates it, so only a new presentation is validated.
    """

    if mod is not None and (p, mod) in FiniteField._cache:
        return FiniteField._cache[p, mod]
    native, actual = _domains_core.field(p, d, mod)
    key = (p, actual)
    cached = FiniteField._cache.get(key)
    if cached is not None:
        return cached
    obj = object.__new__(FiniteField)
    for name, value in {
        "char": p,
        "deg": d,
        "order": p**d,
        "modulus": actual,
        "_native": native,
        "_ctx": _domains_core.context(native, 1, True),
    }.items():
        object.__setattr__(obj, name, value)
    FiniteField._cache[key] = obj
    return obj


def _restore_field(p: int, mod: tuple[int, ...]) -> FiniteField:
    """Reconstruct a pickle through validation of its explicit presentation."""

    return FiniteField.from_modulus(char=p, modulus=mod)


# The adapters import FiniteField while they load, so they are bound here only
# after the class exists
from . import _domains  # noqa: E402
