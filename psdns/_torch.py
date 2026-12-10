"""NumPy-compatible namespace over PyTorch

This module is the PyTorch backend for :mod:`psdns.backend`.  It
provides, under NumPy names and with NumPy argument conventions
(``axis`` rather than ``dim``, NumPy dtypes, and so on), the subset
of the NumPy API used by :mod:`psdns.bases`, plus the NumPy functions
and array methods that are performance relevant in PsDNS.  Anything
not provided here is evaluated by NumPy on a copy of the data (see
:class:`psdns.bases.BackendArray`), so this module only needs to cover
the functions that matter for speed.

Call :func:`configure` before use.
"""
import builtins
import types

import numpy as np
import torch

#: The torch device for all arrays.
device = None
_single = False

_np_to_torch = {
    np.dtype(np.bool_): torch.bool,
    np.dtype(np.int8): torch.int8,
    np.dtype(np.int16): torch.int16,
    np.dtype(np.int32): torch.int32,
    np.dtype(np.int64): torch.int64,
    np.dtype(np.uint8): torch.uint8,
    np.dtype(np.float32): torch.float32,
    np.dtype(np.float64): torch.float64,
    np.dtype(np.complex64): torch.complex64,
    np.dtype(np.complex128): torch.complex128,
    }
_torch_to_np = {v: k for k, v in _np_to_torch.items()}
_downcast = {torch.float64: torch.float32, torch.complex128: torch.complex64}


def configure(dev, precision):
    """Set the torch *dev* (a :class:`torch.device` or string) and the
    PsDNS *precision* (``'single'`` or ``'double'``)."""
    global device, _single
    device = torch.device(dev)
    _single = precision == "single"
    # Floating point Python scalars and lists become tensors of the
    # working precision.
    torch.set_default_dtype(torch.float32 if _single else torch.float64)


def _dtype(d):
    """Map a NumPy (or torch) dtype to the torch dtype to use.

    In single precision, double precision types are mapped to single
    precision, so that NumPy data can be mixed with backend data.
    """
    if d is None:
        return None
    t = d if isinstance(d, torch.dtype) else _np_to_torch[np.dtype(d)]
    return _downcast.get(t, t) if _single else t


def numpy_dtype(a):
    """Return the NumPy dtype of tensor *a*."""
    return _torch_to_np[a.dtype]


def to_numpy(a):
    """Return tensor *a* as NumPy data (0-d tensors as NumPy scalars)."""
    if not isinstance(a, torch.Tensor):
        return a
    a = a.detach().resolve_conj().cpu().numpy()
    return a[()] if a.ndim == 0 else a


def _scalar(a):
    # NumPy scalars on the left of a tensor operator would take
    # NumPy's path, so use the equivalent Python scalar.
    return a.item() if isinstance(a, np.generic) else a


def _common(*arrays):
    """Cast tensors to a common dtype (torch.einsum, cat, etc. do not
    promote mixed real and complex inputs)."""
    dt = arrays[0].dtype
    for a in arrays[1:]:
        dt = torch.promote_types(dt, a.dtype)
    return [a.to(dt) for a in arrays]


# ---------------------------------------------------------------- creation

def asarray(a, dtype=None):
    dt = _dtype(dtype)
    if isinstance(a, torch.Tensor):
        if dt is None:
            dt = _downcast.get(a.dtype, a.dtype) if _single else a.dtype
        return a.to(device=device, dtype=dt)
    if isinstance(a, np.ndarray):
        if dt is None:
            dt = _dtype(a.dtype)
        a = np.require(a, requirements=['C', 'W'])
        return torch.from_numpy(a).to(device=device, dtype=dt)
    return torch.as_tensor(_scalar(a), dtype=dt, device=device)


def array(a, dtype=None):
    return asarray(a, dtype).clone()


def ascontiguousarray(a, dtype=None):
    return asarray(a, dtype).contiguous()


def zeros(shape, dtype=None):
    shape = (shape,) if isinstance(shape, int) else tuple(shape)
    return torch.zeros(shape, dtype=_dtype(dtype), device=device)


def ones(shape, dtype=None):
    shape = (shape,) if isinstance(shape, int) else tuple(shape)
    return torch.ones(shape, dtype=_dtype(dtype), device=device)


def empty(shape, dtype=None):
    shape = (shape,) if isinstance(shape, int) else tuple(shape)
    return torch.empty(shape, dtype=_dtype(dtype), device=device)


def zeros_like(a, dtype=None):
    return torch.zeros_like(a, dtype=_dtype(dtype))


def ones_like(a, dtype=None):
    return torch.ones_like(a, dtype=_dtype(dtype))


def empty_like(a, dtype=None):
    return torch.empty_like(a, dtype=_dtype(dtype))


def copy(a):
    return a.clone()


# ---------------------------------------------------------------- ufuncs
#
# Named after the NumPy ufuncs.  Each accepts an *out* tuple, as passed
# by psdns.bases for in-place operators.

def _ufunc(name, fn):
    def ufunc(*args, out=None, **kwargs):
        if kwargs:
            raise TypeError(f"{name}: unsupported arguments {list(kwargs)}")
        ret = fn(*[_scalar(a) for a in args])
        if out is not None:
            out[0].copy_(ret)
            return out[0]
        return ret
    ufunc.__name__ = name
    return ufunc


def _tensors(fn):
    # For torch functions which require tensor (not scalar) arguments.
    def f(*args):
        ref = next(a for a in args if isinstance(a, torch.Tensor))
        return fn(*[a if isinstance(a, torch.Tensor)
                    else torch.as_tensor(a, dtype=ref.dtype, device=ref.device)
                    for a in args])
    return f


_ufuncs = {
    'add': lambda a, b: a + b,
    'subtract': lambda a, b: a - b,
    'multiply': lambda a, b: a * b,
    'true_divide': lambda a, b: a / b,
    'divide': lambda a, b: a / b,
    'floor_divide': lambda a, b: a // b,
    'remainder': lambda a, b: a % b,
    'power': lambda a, b: a ** b,
    'matmul': lambda a, b: a @ b,
    'negative': lambda a: -a,
    'positive': lambda a: +a,
    'equal': lambda a, b: a == b,
    'not_equal': lambda a, b: a != b,
    'less': lambda a, b: a < b,
    'less_equal': lambda a, b: a <= b,
    'greater': lambda a, b: a > b,
    'greater_equal': lambda a, b: a >= b,
    'logical_and': _tensors(torch.logical_and),
    'logical_or': _tensors(torch.logical_or),
    'logical_xor': _tensors(torch.logical_xor),
    'logical_not': torch.logical_not,
    'maximum': _tensors(torch.maximum),
    'minimum': _tensors(torch.minimum),
    'arctan2': _tensors(torch.atan2),
    'hypot': _tensors(torch.hypot),
    'absolute': torch.abs,
    'conjugate': torch.conj_physical,
    'sign': torch.sgn,
    'sqrt': torch.sqrt,
    'square': torch.square,
    'reciprocal': torch.reciprocal,
    'exp': torch.exp,
    'expm1': torch.expm1,
    'log': torch.log,
    'log10': torch.log10,
    'log2': torch.log2,
    'log1p': torch.log1p,
    'sin': torch.sin,
    'cos': torch.cos,
    'tan': torch.tan,
    'arcsin': torch.asin,
    'arccos': torch.acos,
    'arctan': torch.atan,
    'sinh': torch.sinh,
    'cosh': torch.cosh,
    'tanh': torch.tanh,
    'floor': torch.floor,
    'ceil': torch.ceil,
    'rint': torch.round,
    'isnan': torch.isnan,
    'isinf': torch.isinf,
    'isfinite': torch.isfinite,
    # scipy.special ufuncs
    'erf': torch.special.erf,
    'erfc': torch.special.erfc,
    }
globals().update({n: _ufunc(n, f) for n, f in _ufuncs.items()})


# ---------------------------------------------------------------- functions

def _dim(axis):
    return tuple(axis) if isinstance(axis, list) else axis


def sum(a, axis=None, dtype=None, keepdims=False):
    if axis is None:
        return torch.sum(a, dtype=_dtype(dtype))
    return torch.sum(a, dim=_dim(axis), keepdim=keepdims, dtype=_dtype(dtype))


def mean(a, axis=None, keepdims=False):
    if axis is None:
        return torch.mean(a)
    return torch.mean(a, dim=_dim(axis), keepdim=keepdims)


def amax(a, axis=None, keepdims=False):
    if axis is None:
        return torch.amax(a)
    return torch.amax(a, dim=_dim(axis), keepdim=keepdims)


def amin(a, axis=None, keepdims=False):
    if axis is None:
        return torch.amin(a)
    return torch.amin(a, dim=_dim(axis), keepdim=keepdims)


max = amax
min = amin


def _parse_einsum(subscripts, operands):
    """Parse an einsum in which every operand, and the output, has the
    ellipsis (if any) trailing.  Returns (input letters, output letters)
    or ``None`` for other forms."""
    s = subscripts.replace(' ', '')
    ins, out = s.split('->') if '->' in s else (s, None)
    ins = ins.split(',')
    if len(ins) != len(operands):
        return None
    terms = []
    for term, op in zip(ins, operands):
        letters = term[:-3] if term.endswith('...') else term
        if not letters.isalpha() and letters or len(set(letters)) != len(letters):
            return None
        if not term.endswith('...') and len(letters) != op.ndim:
            return None
        terms.append(letters)
    if out is None:
        # NumPy implicit mode: letters appearing once, in sorted order,
        # after the ellipsis.  Only the case without letters keeps the
        # ellipsis trailing.
        counts = {}
        for t in terms:
            for c in t:
                counts[c] = counts.get(c, 0) + 1
        out_letters = ''.join(sorted(c for c, n in counts.items() if n == 1))
        if out_letters:
            return None
    else:
        out_letters = out[:-3] if out.endswith('...') else out
        if '.' in out_letters or not set(out_letters) <= set(''.join(terms)):
            return None
    return terms, out_letters


def einsum(subscripts, *operands):
    """einsum, evaluated by broadcasting and summing where possible.

    For the small contracted dimensions (vector and tensor indices)
    typical of PsDNS, broadcasting is much faster on GPUs than
    :func:`torch.einsum`, which maps the contraction onto batched
    matrix products.  It also handles mixed real and complex operands
    without casting.
    """
    parsed = _parse_einsum(subscripts, operands)
    if parsed is None:
        return torch.einsum(subscripts, *_common(*operands))
    terms, out_letters = parsed
    letters = []
    for t in terms:
        letters += [c for c in t if c not in letters]
    nell = builtins.max(op.ndim - len(t) for t, op in zip(terms, operands))
    product = None
    for t, op in zip(terms, operands):
        # Order this operand's letter axes as in *letters*, insert size 1
        # axes for the letters it lacks, then left-pad the ellipsis axes.
        order = sorted(range(len(t)), key=lambda i: letters.index(t[i]))
        op = op.permute(*order, *range(len(t), op.ndim))
        shape = list(op.shape)
        it = iter(shape[:len(t)])
        full = [next(it) if c in t else 1 for c in letters]
        ell = shape[len(t):]
        op = op.reshape(full + [1] * (nell - len(ell)) + ell)
        product = op if product is None else product * op
    summed = [i for i, c in enumerate(letters) if c not in out_letters]
    if summed:
        product = product.sum(dim=summed)
    kept = [c for c in letters if c in out_letters]
    return product.permute(
        *[kept.index(c) for c in out_letters],
        *range(len(kept), product.ndim)
        )


def tensordot(a, b, axes=2):
    return torch.tensordot(*_common(a, b), dims=axes)


def cross(a, b, axis=-1):
    a, b = _common(*torch.broadcast_tensors(a, b))
    return torch.linalg.cross(a, b, dim=axis)


def where(condition, x, y):
    return torch.where(condition, _scalar(x), _scalar(y))


def concatenate(arrays, axis=0):
    return torch.cat(_common(*arrays), dim=axis)


def stack(arrays, axis=0):
    return torch.stack(_common(*arrays), dim=axis)


def bincount(x, weights=None, minlength=0):
    return torch.bincount(x, weights=weights, minlength=minlength)


def real(a):
    return a.real if a.is_complex() else a


def imag(a):
    return a.imag if a.is_complex() else torch.zeros_like(a)


def transpose(a, axes=None):
    return a.permute(*(reversed(range(a.ndim)) if axes is None else axes))


def clip(a, a_min=None, a_max=None):
    return torch.clamp(a, a_min, a_max)


def reshape(a, newshape):
    return a.reshape(newshape)


def ravel(a):
    return a.reshape(-1)


def shape(a):
    return tuple(a.shape)


def ndim(a):
    return a.ndim


# ---------------------------------------------------------------- fft

def _fft(name):
    torch_fn = getattr(torch.fft, name)
    def f(a, n=None, axis=-1, norm=None):
        return torch_fn(a, n=n, dim=axis, norm=norm)
    f.__name__ = name
    return f


def _fft2(name):
    torch_fn = getattr(torch.fft, name)
    def f(a, s=None, axes=(-2, -1), norm=None):
        return torch_fn(a, s=s, dim=axes, norm=norm)
    f.__name__ = name
    return f


fft = types.SimpleNamespace(
    fft=_fft('fft'), ifft=_fft('ifft'),
    rfft=_fft('rfft'), irfft=_fft('irfft'),
    rfft2=_fft2('rfft2'), irfft2=_fft2('irfft2'),
    fftn=_fft2('fftn'), ifftn=_fft2('ifftn'),
    rfftn=_fft2('rfftn'), irfftn=_fft2('irfftn'),
    fftfreq=lambda n, d=1.0: torch.fft.fftfreq(n, d, device=device),
    rfftfreq=lambda n, d=1.0: torch.fft.rfftfreq(n, d, device=device),
    )


# ---------------------------------------------------------------- array methods

def attribute(a, name):
    """Return the NumPy array attribute or method *name* for tensor *a*.

    Raises :class:`AttributeError` for anything not provided, in which
    case the caller falls back to NumPy.
    """
    if name == 'dtype':
        return numpy_dtype(a)
    if name == 'ndim':
        return a.ndim
    if name == 'size':
        return a.numel()
    if name == 'real':
        return real(a)
    if name == 'imag':
        return imag(a)
    if name == 'T':
        return transpose(a)
    methods = {
        'astype': lambda dtype, copy=True: (
            a.to(_dtype(dtype)).clone() if copy else a.to(_dtype(dtype))),
        'conjugate': lambda: torch.conj_physical(a),
        'conj': lambda: torch.conj_physical(a),
        'copy': lambda: a.clone(),
        'ravel': lambda: a.reshape(-1),
        'flatten': lambda: a.reshape(-1).clone(),
        'reshape': lambda *shape: a.reshape(
            shape[0] if len(shape) == 1 and not isinstance(shape[0], int)
            else shape),
        'transpose': lambda *axes: transpose(
            a, (axes[0] if len(axes) == 1 and not isinstance(axes[0], int)
                else axes) or None),
        'clip': lambda min=None, max=None: clip(a, min, max),
        'sum': lambda axis=None, keepdims=False: sum(a, axis, keepdims=keepdims),
        'mean': lambda axis=None, keepdims=False: mean(a, axis, keepdims),
        'max': lambda axis=None, keepdims=False: amax(a, axis, keepdims),
        'min': lambda axis=None, keepdims=False: amin(a, axis, keepdims),
        'item': lambda: a.item(),
        'tolist': lambda: a.tolist(),
        }
    if name in methods:
        return methods[name]
    raise AttributeError(name)
