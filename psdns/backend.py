"""Array backend and precision selection

The array backend, floating point precision and device can be chosen
in the code, with :func:`use`, or by environment variables.  Settings
passed to :func:`use` override the environment variables, which
override the defaults::

    import psdns
    psdns.use("torch", precision="single", device="mps")

The settings are applied when the backend is first needed, normally
when the first :class:`~psdns.bases.SpectralGrid` is created.  After
that they cannot be changed, since existing arrays and MPI datatypes
depend on them, so :func:`use` must be called before then.

``backend`` (environment variable ``PSDNS_BACKEND``)
    ``numpy`` (default)
        NumPy on the CPU.
    ``cupy``
        CuPy on NVIDIA GPUs.
    ``torch``
        PyTorch, on the CPU or on NVIDIA or Apple GPUs.

``precision`` (``PSDNS_PRECISION``)
    ``double`` (default) or ``single``.  Apple GPUs support only
    ``single``.

``device`` (``PSDNS_DEVICE``)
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

Apart from :func:`use` and :func:`get_backend`, this module is an
implementation detail of :mod:`psdns.bases`.  Code outside
:mod:`psdns.bases` should not need it: the array classes there accept
the usual NumPy functions and operators, and dispatch them to the
backend.
"""
import os

import numpy as np
from mpi4py import MPI


_BACKENDS = ("numpy", "cupy", "torch")
_PRECISIONS = ("double", "single")
_DEVICES = ("cpu", "cuda", "mps")

# Settings passed to use(), which override the environment variables.
_requested = {}

# Set by _load().
_loaded = False

# The attributes set by _load().  Accessing any of them loads the
# backend (see __getattr__).
_LAZY = (
    "BACKEND", "PRECISION", "xp", "is_numpy", "device", "array_type",
    "real_dtype", "complex_dtype", "mpi_complex",
    )


def _check(name, value, allowed):
    if value is not None and value not in allowed:
        raise ValueError(
            f"PsDNS {name} must be one of {allowed}, not {value!r}"
            )
    return value


def _setting(name, env, default, allowed):
    """Return a setting: from use(), else the environment, else the
    default."""
    value = _requested.get(name)
    if value is None:
        value = os.environ.get(env)
        value = value.lower() if value else default
    return _check(name, value, allowed)


def use(backend=None, *, precision=None, device=None):
    """Select the array *backend*, *precision* and *device*.

    See :mod:`psdns.backend` for the choices.  Arguments which are
    ``None`` are not changed (so they come from the environment
    variables, or the defaults, unless set by an earlier call).

    This must be called before the backend is first used, normally
    when the first :class:`~psdns.bases.SpectralGrid` is created.
    After that, a :class:`RuntimeError` is raised if the settings
    differ from the ones in use.
    """
    new = {
        "backend": _check("backend", backend, _BACKENDS),
        "precision": _check("precision", precision, _PRECISIONS),
        "device": _check("device", device, _DEVICES),
        }
    new = {k: v for k, v in new.items() if v is not None}
    if _loaded:
        current = {
            "backend": BACKEND, "precision": PRECISION, "device": _device,
            }
        changed = {k: v for k, v in new.items() if current[k] != v}
        if changed:
            raise RuntimeError(
                f"Cannot change the PsDNS backend settings to {changed} "
                f"after the backend is in use (current settings: "
                f"{current}); call psdns.use() before creating grids"
                )
        return
    _requested.update(new)


def get_backend():
    """Return the name of the selected array backend."""
    if _loaded:
        return BACKEND
    return _setting("backend", "PSDNS_BACKEND", "numpy", _BACKENDS)


def _local_rank():
    """Return the rank of this process among the ranks on its node."""
    node = MPI.COMM_WORLD.Split_type(MPI.COMM_TYPE_SHARED)
    rank = node.Get_rank()
    node.Free()
    return rank


def _load():
    """Load and configure the backend."""
    global _loaded, BACKEND, PRECISION, _device, xp, _special, is_numpy, \
        device, array_type, real_dtype, complex_dtype, mpi_complex
    if _loaded:
        return

    backend = _setting("backend", "PSDNS_BACKEND", "numpy", _BACKENDS)
    precision = _setting("precision", "PSDNS_PRECISION", "double", _PRECISIONS)
    dev = _setting("device", "PSDNS_DEVICE", None, _DEVICES)

    def check_device(allowed):
        if dev is not None and dev not in allowed:
            raise ValueError(
                f"PsDNS device {dev!r} is not supported by the {backend} "
                f"backend (use one of {allowed})"
                )

    if precision == "double":
        rd, cd, mc = np.float64, np.complex128, MPI.DOUBLE_COMPLEX
    else:
        rd, cd, mc = np.float32, np.complex64, MPI.COMPLEX

    if backend == "numpy":
        check_device(("cpu",))
        module, special, numpy_, devname, atype = \
            np, None, True, "cpu", np.ndarray

    elif backend == "cupy":
        check_device(("cuda",))
        import cupy as module
        import cupyx.scipy.special as special
        numpy_ = False
        gpu = _local_rank() % module.cuda.runtime.getDeviceCount()
        module.cuda.Device(gpu).use()
        devname = f"cuda:{gpu}"
        atype = module.ndarray

    else:
        check_device(("cpu", "cuda", "mps"))
        import torch
        from psdns import _torch as module
        special, numpy_ = None, False
        if dev is None:
            dev = "cuda" if torch.cuda.is_available() \
                else "mps" if torch.backends.mps.is_available() else "cpu"
        if dev == "cuda":
            devname = f"cuda:{_local_rank() % torch.cuda.device_count()}"
        else:
            devname = dev
        if dev == "mps" and precision == "double":
            raise ValueError(
                "Apple GPUs (device 'mps') do not support double "
                "precision: use precision 'single', or device 'cpu'"
                )
        module.configure(devname, precision)
        atype = torch.Tensor

    #: The selected array backend.
    BACKEND = backend
    #: The selected floating point precision.
    PRECISION = precision
    _device = dev
    #: The backend array module, with a NumPy-compatible API.
    xp = module
    _special = special
    #: True if the backend is NumPy, so no conversions are needed.
    is_numpy = numpy_
    #: The device arrays are allocated on.
    device = devname
    #: The backend array type.
    array_type = atype
    #: The NumPy real, complex, and MPI complex types for the precision.
    real_dtype, complex_dtype, mpi_complex = rd, cd, mc
    _loaded = True


def __getattr__(name):
    # Load the backend on first access to its attributes (PEP 562).
    # After loading they are module globals, so this is not called
    # again for them.
    if name in _LAZY:
        _load()
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def to_numpy(a):
    """Return backend array *a* as NumPy data.

    0-d arrays are returned as NumPy scalars.  Anything that is not a
    backend array is returned unchanged.  For the NumPy backend, this
    is a no-op.
    """
    _load()
    if is_numpy or not isinstance(a, array_type):
        return a
    if BACKEND == "torch":
        return xp.to_numpy(a)
    a = xp.asnumpy(a)
    return a[()] if a.ndim == 0 else a


def to_backend(a):
    """Return *a* as a backend array (a no-op for backend arrays)."""
    _load()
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
