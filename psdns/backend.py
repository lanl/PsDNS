"""Array backend and precision selection

This module is an implementation detail of :mod:`psdns.bases`.  Code
outside :mod:`psdns.bases` should not need it: the array classes
there accept the usual NumPy functions and operators, and dispatch
them to the backend.

The backend is selected at import time by environment variables:

``PSDNS_BACKEND``
    ``numpy`` (default)
        NumPy on the CPU.
    ``cupy``
        CuPy on NVIDIA GPUs.

``PSDNS_PRECISION``
    ``double`` (default) or ``single``.
"""
import os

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
    #: The backend array module, with a NumPy-compatible API.
    xp = np
    _special = None
    #: True if the backend is NumPy, so no conversions are needed.
    is_numpy = True

elif BACKEND == "cupy":
    import cupy as xp
    import cupyx.scipy.special as _special
    is_numpy = False

else:
    raise ValueError(
        f"PSDNS_BACKEND must be 'numpy' or 'cupy', not {BACKEND!r}"
        )

#: The backend array type.
array_type = xp.ndarray


def to_numpy(a):
    """Return backend array *a* as NumPy data.

    0-d arrays are returned as NumPy scalars.  Anything that is not a
    backend array is returned unchanged.  For the NumPy backend, this
    is a no-op.
    """
    if is_numpy or not isinstance(a, array_type):
        return a
    a = xp.asnumpy(a)
    return a[()] if a.ndim == 0 else a


def to_backend(a):
    """Return *a* as a backend array (a no-op for backend arrays)."""
    return xp.asarray(a)


_lookup_cache = {}


def _lookup(name, namespaces):
    key = (name, tuple(id(n) for n in namespaces))
    if key not in _lookup_cache:
        _lookup_cache[key] = next(
            (getattr(n, name) for n in namespaces
             if n is not None and hasattr(n, name)),
            None
            )
    return _lookup_cache[key]


def ufunc(np_ufunc):
    """Return the backend equivalent of a NumPy (or SciPy) ufunc.

    Returns ``None`` if the backend has no equivalent.
    """
    if is_numpy:
        return np_ufunc
    return _lookup(np_ufunc.__name__, (xp, _special))


def function(np_func):
    """Return the backend equivalent of a NumPy function.

    The function is looked up by name in the corresponding backend
    submodule (for example, :func:`numpy.fft.rfft` maps to
    ``xp.fft.rfft``).  Returns ``None`` if the backend has no
    equivalent.
    """
    if is_numpy:
        return np_func
    module = xp
    for part in np_func.__module__.split('.')[1:]:
        module = getattr(module, part, None)
    return _lookup(np_func.__name__, (module,))
