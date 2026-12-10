"""Array backend and precision selection

PsDNS performs its array numerics through a backend namespace, which
is selected at import time by environment variables:

``PSDNS_BACKEND``
    ``numpy`` (default)
        NumPy on the CPU.
    ``cupy``
        CuPy on NVIDIA GPUs.

``PSDNS_PRECISION``
    ``double`` (default) or ``single``.

Modules that do array math import the backend in place of NumPy::

    from psdns.backend import xp as numpy

so that the numerical code reads exactly like NumPy code.  Plain
``import numpy as np`` is reserved for data that must be NumPy arrays:
grid metadata, MPI buffers, and diagnostic output.

The :data:`xp` namespace differs from the raw backend module in two
ways:

1. Arguments that are :class:`~psdns.bases.PhysicalArray` or
   :class:`~psdns.bases.SpectralArray` objects are unwrapped to their
   underlying backend arrays.  NumPy does this implicitly through
   ``__array__``; other array libraries do not.  As with NumPy, ufuncs
   return a wrapped array, and other functions return a raw array.
2. :class:`numpy.ndarray` arguments are converted to backend arrays,
   so user-supplied NumPy data can be mixed with backend arrays.

Use :func:`to_numpy` and :func:`to_backend` to convert data
explicitly between NumPy and the backend.  For the NumPy backend,
both are no-ops.
"""
import contextlib
import functools
import os
import types

import numpy as np
from mpi4py import MPI


#: The selected array backend.
BACKEND = os.environ.get("PSDNS_BACKEND", "numpy").lower()

#: The selected floating point precision.
PRECISION = os.environ.get("PSDNS_PRECISION", "double").lower()

if PRECISION == "double":
    real_dtype, complex_dtype, mpi_complex = \
        np.float64, np.complex128, MPI.DOUBLE_COMPLEX
elif PRECISION == "single":
    real_dtype, complex_dtype, mpi_complex = \
        np.float32, np.complex64, MPI.COMPLEX
else:
    raise ValueError(
        f"PSDNS_PRECISION must be 'double' or 'single', not {PRECISION!r}"
        )


if BACKEND == "numpy":
    import scipy.special as _special
    _module = np
    _ufunc_types = (np.ufunc,)
    #: True if the backend is NumPy, so no conversions are needed.
    is_numpy = True

    def to_numpy(a):
        """Return *a* as NumPy data (a no-op for NumPy data)."""
        return getattr(a, '_data', a)

    def to_backend(a):
        """Return *a* as a backend array."""
        return np.asarray(a)

elif BACKEND == "cupy":
    import cupy as _module
    import cupyx.scipy.special as _special
    _ufunc_types = (_module.ufunc,)
    is_numpy = False

    def to_numpy(a):
        """Return *a* as NumPy data (a no-op for NumPy data)."""
        a = getattr(a, '_data', a)
        if isinstance(a, _module.ndarray):
            a = _module.asnumpy(a)
            return a[()] if a.ndim == 0 else a
        return a

    def to_backend(a):
        """Return *a* as a backend array."""
        return _module.asarray(getattr(a, '_data', a))

else:
    raise ValueError(
        f"PSDNS_BACKEND must be 'numpy' or 'cupy', not {BACKEND!r}"
        )


def _is_wrapper(a):
    # PhysicalArray and SpectralArray, without importing psdns.bases
    return hasattr(a, '_data') and hasattr(a, 'grid')


def _unwrap(a):
    if _is_wrapper(a):
        return a._data
    if not is_numpy and type(a) is np.ndarray:
        return to_backend(a)
    if isinstance(a, (list, tuple)):
        return type(a)(_unwrap(i) for i in a)
    return a


def _first_wrapper(args):
    for a in args:
        if _is_wrapper(a):
            return a
        if isinstance(a, (list, tuple)):
            w = _first_wrapper(a)
            if w is not None:
                return w
    return None


def ufunc(np_ufunc):
    """Return the backend ufunc corresponding to a NumPy ufunc.

    Used by the ``__array_ufunc__`` methods of the array classes,
    which are always called with NumPy ufuncs (for example, from
    operators via :class:`numpy.lib.mixins.NDArrayOperatorsMixin`).
    """
    if is_numpy:
        return np_ufunc
    return getattr(_module, np_ufunc.__name__)


def unwrap(args):
    """Unwrap array classes and convert NumPy arrays to the backend.

    Applies to a sequence of arguments, recursing into lists and
    tuples.
    """
    return _unwrap(args)


def _wrap_function(f):
    @functools.wraps(f)
    def wrapper(*args, **kwargs):
        return f(*_unwrap(args), **{k: _unwrap(v) for k, v in kwargs.items()})
    return wrapper


class _UfuncWrapper:
    """A backend ufunc which, like a NumPy ufunc, returns a wrapped
    array when called with a wrapped array."""
    def __init__(self, f):
        self._f = f
        functools.update_wrapper(self, f)

    def __call__(self, *args, **kwargs):
        w = _first_wrapper(args)
        ret = self._f(*_unwrap(args), **{k: _unwrap(v) for k, v in kwargs.items()})
        return type(w)(w.grid, ret) if w is not None else ret

    def __getattr__(self, name):
        # ufunc methods (reduce, outer, ...) and attributes
        attr = getattr(self._f, name)
        return _wrap_function(attr) if callable(attr) else attr


class _Namespace(types.ModuleType):
    """A proxy for a backend module (or submodule) that unwraps
    arguments.  Attributes are resolved lazily and cached."""
    def __init__(self, module, overrides={}):
        super().__init__(module.__name__)
        self._module = module
        self._overrides = overrides

    def __getattr__(self, name):
        if name.startswith('__'):
            raise AttributeError(name)
        if name in self._overrides:
            attr = self._overrides[name]
        else:
            attr = getattr(self._module, name)
            if isinstance(attr, types.ModuleType):
                attr = _Namespace(attr)
            elif isinstance(attr, _ufunc_types):
                attr = _UfuncWrapper(attr)
            elif callable(attr) and not isinstance(attr, type):
                attr = _wrap_function(attr)
        setattr(self, name, attr)
        return attr

    def __dir__(self):
        return dir(self._module)


def _errstate(**kwargs):
    # Device libraries do not trap floating point errors.
    return contextlib.nullcontext()


#: The backend array namespace, which mirrors the NumPy API.
xp = _Namespace(
    _module,
    overrides={} if BACKEND == "numpy" else {'errstate': _errstate},
    )

#: Backend special functions, mirroring :mod:`scipy.special`.
special = _Namespace(_special)
