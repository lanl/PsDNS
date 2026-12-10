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
    ``torch``
        PyTorch, on the CPU or on NVIDIA or Apple GPUs.

``PSDNS_PRECISION``
    ``double`` (default) or ``single``.  Apple GPUs support only
    ``single``.

``PSDNS_DEVICE``
    The device for backends which support more than one:

    ``cpu``
        The CPU (the only choice for ``numpy``).
    ``cuda``
        NVIDIA GPUs (the only choice for ``cupy``).  When several GPUs
        share a node, MPI ranks on that node are assigned to them in
        round-robin order.
    ``mps``
        The Apple GPU.

    The default is the only device for ``numpy`` and ``cupy``.  For
    ``torch``, it is ``cuda`` if available, else ``mps`` if available,
    else ``cpu``.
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


_device = os.environ.get("PSDNS_DEVICE")


def _local_rank():
    """Return the rank of this process among the ranks on its node."""
    node = MPI.COMM_WORLD.Split_type(MPI.COMM_TYPE_SHARED)
    rank = node.Get_rank()
    node.Free()
    return rank


def _check_device(allowed):
    if _device is not None and _device not in allowed:
        raise ValueError(
            f"PSDNS_DEVICE={_device!r} is not supported by the "
            f"{BACKEND} backend (use one of {allowed})"
            )


if BACKEND == "numpy":
    _check_device(("cpu",))
    #: The backend array module, with a NumPy-compatible API.
    xp = np
    _special = None
    #: True if the backend is NumPy, so no conversions are needed.
    is_numpy = True
    #: The device arrays are allocated on.
    device = "cpu"
    #: The backend array type.
    array_type = np.ndarray

elif BACKEND == "cupy":
    _check_device(("cuda",))
    import cupy as xp
    import cupyx.scipy.special as _special
    is_numpy = False
    _gpu = _local_rank() % xp.cuda.runtime.getDeviceCount()
    xp.cuda.Device(_gpu).use()
    device = f"cuda:{_gpu}"
    array_type = xp.ndarray

elif BACKEND == "torch":
    _check_device(("cpu", "cuda", "mps"))
    import torch
    from psdns import _torch as xp
    _special = None
    is_numpy = False
    if _device is None:
        _device = "cuda" if torch.cuda.is_available() \
            else "mps" if torch.backends.mps.is_available() else "cpu"
    if _device == "cuda":
        device = f"cuda:{_local_rank() % torch.cuda.device_count()}"
    else:
        device = _device
    if device == "mps" and PRECISION == "double":
        raise ValueError(
            "Apple GPUs (PSDNS_DEVICE=mps) do not support double "
            "precision: set PSDNS_PRECISION=single, or use "
            "PSDNS_DEVICE=cpu"
            )
    xp.configure(device, PRECISION)
    array_type = torch.Tensor

else:
    raise ValueError(
        f"PSDNS_BACKEND must be 'numpy', 'cupy' or 'torch', not {BACKEND!r}"
        )


def to_numpy(a):
    """Return backend array *a* as NumPy data.

    0-d arrays are returned as NumPy scalars.  Anything that is not a
    backend array is returned unchanged.  For the NumPy backend, this
    is a no-op.
    """
    if is_numpy or not isinstance(a, array_type):
        return a
    if BACKEND == "torch":
        return xp.to_numpy(a)
    a = xp.asnumpy(a)
    return a[()] if a.ndim == 0 else a


def to_backend(a):
    """Return *a* as a backend array (a no-op for backend arrays)."""
    return xp.asarray(a)


def attribute(a, name):
    """Return the NumPy-style attribute or method *name* of backend
    array *a*.

    Raises :class:`AttributeError` if the backend does not provide it.
    """
    if BACKEND == "torch":
        return xp.attribute(a, name)
    return getattr(a, name)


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
