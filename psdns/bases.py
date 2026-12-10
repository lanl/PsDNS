"""Spectral bases for solvers

Psuedo-spectral data has two representations, one in physical space,
and one in spectral space, forming a Fourier transform pair.  For MPI
parallel computation, this data must be distributed across ranks.
PsDNS provides simple support for Fourier data using three classes.
The :class:`SpectralGrid` class contains all the information about the
physical space grid, the spectral wavenumber grid, and the domain
decomposition.  :class:`PhysicalArray` and :class:`SpectralArray` are
MPI distributed array classes that are grid aware, and provide methods
to Fourier transform between them.

The PDEs implemented in PsDNS make use of scalar, vector, and rank-2
tensor field data.  To do this, the array classes allow for arbitrary
rank tensor fields.  The dimensionality of a data array for a rank-n
tensor is n+3: the first n dimensions corresponding to the tensor
indicies (rank-0 for scalars, rank-1 for vectors) and the last three
for the spatial or wavenumber coordinate.

For parallel runs, the mesh is decomposed across multiple MPI ranks.
The code uses a pencil decomposition, where the physical space data is
decomposed along the first two indicies, and the spectral mesh along
the second and third.  Grid information about the entire grid will be
referred to as *global*, whereas information about a specific rank is
*local*.
"""
from functools import cached_property
import numbers
import pickle
import textwrap
import warnings

import numpy as np

from mpi4py import MPI

from psdns import backend
from psdns.backend import to_numpy, to_backend


class SpectralGrid(object):
    """Grid information for spectral arrays

    The :class:`SpectralGrid` class holds a description of data arrays
    for psuedo-spectral data in physical and in spectral space,
    including how the data is decomposed across multiple MPI ranks.
    Normally, the code creates a single instance of this class which
    is shared among all the data arrays.
    """
    def __init__(
            self, sdims, pdims=None, box_size=2*np.pi,
            cpu_dims=(0,0), aliasing_strategy='truncate',
            comm=MPI.COMM_WORLD
            ):
        r"""Return a new :class:`SpectralGrid` object.

        A :class:`SpectralGrid` has dimensions in both physical space,
        and in spectral space.  These can be different, to allow for
        anti-aliasing by filtering.  The global spectral dimensions of
        the grid are given by *sdims*.  This can be a 3-tuple or a
        scalar if all the dimensions are equal in size.  If the
        physical dimensions are different, they are specified by
        *pdims*.  The size of the computational box is fixed at
        :math:`2 \pi`.

        Note that the shape of the physical mesh is *pdims*.  However,
        since the spectral representation is Hermitian symmetric, only
        half the modes are retained.  So the shape of the wavenumber
        grid is::

            [ sdims[0], sdims[1], sdims[2]//2+1 ]

        Also, keep in mind that the actual fast Fourier transforms are
        performed on a padded grid of shape *pdims*.  FFT routines
        typically perform better when the length is a power of small
        primes, that consideration should be applied to the choice of
        *pdims*, *sdims* can be arbitrary as far as FFT performance.

        The domain is decomposed into pencils.  By default, the code
        attempts an optimal decomposition, but users can specify the
        number of domains in each direction using the *cpu_dims*
        parameter.  This is a 2-tuple of dimensions, with any
        dimension set to zero to be computed automatically by the
        code.  Note, the axes for the decomposition change as the FFT
        transform progresses, so the optimal choice may not be obvious
        (see :ref:`Computing Three-Dimensional FFTs with Distributed
        Arrays` for a description of the domain decomposition).

        The default MPI communicator for the grid is ``COMM_WORLD``,
        but this can be changed by providing a communitcator to the
        *comm* argument.

        For a more detailed discussion of anti-aliasing, including
        recommended sizes for *pdims* and choices for the
        *aliasing_stragegy*, see :ref:`Keeping It Real`.  As a good
        rule of thumb, for anti-aliasing, *sdims* should be odd, and
        *pdims* should be 3/2 *sdims* (rounded up).

        Grids which are even and untruncated (*sdims* = *pdims*) in any
        direction are not recommended, and issue a warning: use *sdims*
        = *pdims* - 1 instead.
        """
        if aliasing_strategy!='truncate':
            warnings.warn(
                "Aliasing strategies other than truncate are "
                "not supported except for testing purposes.  See "
                "the manual for why you don't want to do this."
                )
        self._aliasing_strategy = aliasing_strategy
        #: The MPI communicator to use for array operations
        self.comm = comm
        #: The global size of the mesh in spectral space
        self.sdims = np.broadcast_to(np.atleast_1d(sdims), (3,))
        #: The global size of the mesh in physical space
        self.pdims = np.broadcast_to(np.atleast_1d(pdims), (3,)) \
            if pdims else self.sdims
        self.box_size = np.broadcast_to(np.atleast_1d(box_size), (3,))
        if self.sdims[0] < self.pdims[0] and self.sdims[0] % 2 == 0:
            warnings.warn(
                "Truncating to an even number of modes in x: "
                "see the manual for why you don't want to do this"
                )
        if self.sdims[1] < self.pdims[1] and self.sdims[1] % 2 == 0:
            warnings.warn(
                "Truncating to an even number of modes in y: "
                "see the manual for why you don't want to do this"
                )
        if self.sdims[0] == self.pdims[0] and self.sdims[0] % 2 == 0:
            warnings.warn(
                "An even, untruncated grid in x (sdims = pdims = "
                f"{self.sdims[0]}) is not recommended: use sdims = "
                f"{self.sdims[0]-1}, pdims = {self.pdims[0]} instead.  "
                "See the manual for why.",
                stacklevel=2,
                )
        if self.sdims[1] == self.pdims[1] and self.sdims[1] % 2 == 0:
            warnings.warn(
                "An even, untruncated grid in y (sdims = pdims = "
                f"{self.sdims[1]}) is not recommended: use sdims = "
                f"{self.sdims[1]-1}, pdims = {self.pdims[1]} instead.  "
                "See the manual for why.",
                stacklevel=2,
                )
        if self.sdims[2] == self.pdims[2] and self.sdims[2] % 2 == 0:
            warnings.warn(
                "An even, untruncated grid in z (sdims = pdims = "
                f"{self.sdims[2]}) is not recommended: use sdims = "
                f"{self.sdims[2]-1}, pdims = {self.pdims[2]} instead.  "
                "See the manual for why.",
                stacklevel=2,
                )
        self.setup(cpu_dims)

    def __getstate__(self):
        return {
            'sdims' : self.sdims,
            'pdims' : self.pdims,
            'box_size' : self.box_size,
            }

    def _to_json(self):
        return {
            'sdims' : self.sdims.tolist(),
            'pdims' : self.pdims.tolist(),
            'box_size' : self.box_size.tolist(),
            }
        
    
    def checkpoint(self, filename):
        with open(filename, "wb") as chkpt:
            pickle.dump(self, chkpt)
        return self

    @staticmethod
    def read_checkpoint(
            filename, cpu_dims=(0,0), aliasing_strategy='truncate',
            comm=MPI.COMM_WORLD
            ):
        with open(filename, "rb") as chkpt:
            grid = pickle.load(chkpt)
        grid._aliasing_strategy = aliasing_strategy
        grid.comm = comm
        grid.setup(cpu_dims)
        return grid

    def setup(self, cpu_dims):
        self.decomp = MPI.Compute_dims(self.comm.size, cpu_dims)
        if self.decomp[0]*self.decomp[1] != self.comm.size:
            raise ValueError(
                "Domain decomposition does not match the number of available processors."
                )

        #: Communicator for swapping the z pencils to y pencils.
        self.comm_zy = self.comm.Split(self.comm.rank % self.decomp[0])
        #: Communicator for swapping the y pencils to x pencils.
        self.comm_yx = self.comm.Split(self.comm.rank // self.decomp[0])
        
        x_slices = self.decompose(self.pdims[0], self.decomp[0], even=True)
        y_slices = self.decompose(self.pdims[1], self.decomp[1], even=True)

        # Get local ranks. Due to the communicator split, we have more "local" slices
        zy_rank = self.comm_zy.Get_rank()
        yx_rank = self.comm_yx.Get_rank()
        self._local_x_slice = x_slices[yx_rank]
        self._local_y_slice = y_slices[zy_rank]

        self.local_physical_slice = (
            self._local_x_slice,
            self._local_y_slice,
            slice(0, self.pdims[2])
            )
        
        ky_slices = self.decompose(self.sdims[1], self.decomp[0])
        kz_slices = self.decompose(self.sdims[2] // 2 + 1, self.decomp[1], even=True)
        
        #: The slice of the global spectral mesh stored by this process
        #: loal on comm_zy
        self._local_ky_slice = ky_slices[yx_rank]
        self._local_kz_slice = kz_slices[zy_rank]

        self.local_spectral_slice = (
            slice(0, self.sdims[0]),
            self._local_ky_slice,
            self._local_kz_slice
            )
        #: A 3-tuple with the physical mesh spacing in each dimension
        self.dx = self.box_size/self.pdims
        #: The local physical space mesh
        # The meshes are computed with NumPy, then converted to the backend.
        self.x = BackendArray((
            self.dx[:, np.newaxis, np.newaxis, np.newaxis]
            * np.mgrid[self.local_physical_slice]
            ).astype(backend.real_dtype))
        k = np.mgrid[self.local_spectral_slice]
        fftfreq0 = np.fft.fftfreq(self.pdims[0], self.dx[0])[
            [*range(0, (self.sdims[0]+1)//2), *range(-(self.sdims[0]//2), 0)]
            ]
        fftfreq1 = np.fft.fftfreq(self.pdims[1], self.dx[1])[
            [*range(0, (self.sdims[1]+1)//2), *range(-(self.sdims[1]//2), 0)]
            ]
        rfftfreq = np.fft.rfftfreq(
            self.pdims[2], self.dx[2]
            )[:self.sdims[2]//2+1]
        #: The local spectral space mesh (wavenumbers)
        k = (2*np.pi)*np.array([
            fftfreq0[k[0]],
            fftfreq1[k[1]],
            rfftfreq[k[2]]
            ]).astype(backend.real_dtype)
        self.k = BackendArray(k)
        # Note, the factor of 2 pi is to get radial frequencies, rather
        # than circular frequencies.
        #: The local wavenumber magnitude squared.
        self.k2 = BackendArray(np.sum(k*k, axis=0))
        #: The local wavenumber magnitude.
        self.kmag = np.sqrt(self.k2)
        #: The global maximum wavenumber magnitude.
        self.kmax = 2*np.pi*np.sqrt(
            np.amax(fftfreq0**2) + np.amax(fftfreq1**2)
            + np.amax(rfftfreq**2)
            )
        self.dk = 2*np.pi/self.box_size
        s1 = self.sdims[1] // 2 + 1
        aliased_size = self.pdims[1] - self.sdims[1]
        #: A list of MPI data types decomposing z pencils for
        #: transform to y pencils.  See :ref:`3d-fft`.
        self._kz_pencils = [
            backend.mpi_complex.Create_subarray(
                [self._local_x_slice.stop 
                 - self._local_x_slice.start,
                 self._local_y_slice.stop 
                 - self._local_y_slice.start,
                 self.pdims[2]//2 + 1
                ],
                [self._local_x_slice.stop 
                 - self._local_x_slice.start,
                 self._local_y_slice.stop 
                 - self._local_y_slice.start,
                 s.stop - s.start
                ],
                [0, 0, s.start]
                ).Commit()
            for s in kz_slices
            ]
        #: A list of MPI data types decomposing y pencils for
        #: transform from z pencils.  See :ref:`3d-fft`.
        self._y_pencils = [
            backend.mpi_complex.Create_subarray(
                [self._local_x_slice.stop 
                 - self._local_x_slice.start,
                 self.pdims[1],                
                 self._local_kz_slice.stop
                 - self._local_kz_slice.start
                ],
                [self._local_x_slice.stop
                 - self._local_x_slice.start,
                 p.stop - p.start,
                 self._local_kz_slice.stop
                 - self._local_kz_slice.start
                ],
                [0, p.start, 0]
                ).Commit()
            for p in y_slices
            ]
        #: A list of MPI data types decomposing ky pencils for
        #: transform to x pencils.  See :ref:`3d-fft`.
        self._ky_pencils = [
            backend.mpi_complex.Create_subarray(
                [self._local_x_slice.stop 
                 - self._local_x_slice.start,
                 self.pdims[1],
                 self._local_kz_slice.stop
                 - self._local_kz_slice.start
                ],
                [self._local_x_slice.stop 
                 - self._local_x_slice.start,
                 s.stop - s.start,
                 self._local_kz_slice.stop
                 - self._local_kz_slice.start
                ],
                [0, s.start + (aliased_size if s.start >= s1 else 0), 0]
                ).Commit()
            if s.stop <= s1 or s.start >= s1 or self.pdims[1] == self.sdims[1] else
            backend.mpi_complex.Create_indexed(
                [ self._local_kz_slice.stop - self._local_kz_slice.start ],
                [ 0 ],
                ).Create_resized(0, (self._local_kz_slice.stop - self._local_kz_slice.start)*np.dtype(backend.complex_dtype).itemsize).Create_indexed(
                    [ s1 - s.start, s.stop - s1 ],
                    [ s.start, s1 + aliased_size ],
                    ).Create_resized(0, self.pdims[1]*(self._local_kz_slice.stop - self._local_kz_slice.start)*np.dtype(backend.complex_dtype).itemsize).Create_indexed(
                        [ self._local_x_slice.stop - self._local_x_slice.start ],
                        [ 0 ]
                        ).Commit()
            for s in ky_slices
            ]
        #: A list of MPI data types decomposing x pencils for
        #: transform from ky pencils.  See :ref:`3d-fft`.
        self._x_pencils = [
            backend.mpi_complex.Create_subarray(
                [self.pdims[0],
                 self._local_ky_slice.stop
                 - self._local_ky_slice.start, 
                 self._local_kz_slice.stop 
                 - self._local_kz_slice.start
                ],
                [p.stop - p.start,
                 self._local_ky_slice.stop
                 - self._local_ky_slice.start, 
                 self._local_kz_slice.stop 
                 - self._local_kz_slice.start
                ],
                [p.start, 0, 0]
                ).Commit()
            for p in x_slices
            ]

    #: When a transpose communicator has a single rank, the data
    #: exchange is performed locally with array copies, rather than
    #: with MPI.  For GPU backends, this keeps the data on the
    #: GPU.  Setting this to ``False`` forces the MPI path (for
    #: testing).
    local_transpose = True

    def _alltoall(self, comm, send, sendtypes, recv_shape, recvtypes):
        """Exchange *send* across *comm*, staged through NumPy buffers.

        Returns a backend array of shape *recv_shape*.
        """
        send = np.ascontiguousarray(to_numpy(send))
        recv = np.zeros(recv_shape, dtype=backend.complex_dtype)
        count = int(np.prod(send.shape[:-3]))
        # Open MPI (at least 4.1 and 5.0) copies the part a rank sends
        # to itself incorrectly, when count > 1 and the datatypes are
        # not contiguous: the end of the last element is not copied.
        # So exclude that part from the Alltoallw, and exchange it
        # with Sendrecv, which is not affected.  (MPICH is fine.)
        me = comm.rank
        counts = [0 if i == me else count for i in range(comm.size)]
        displs = [0] * comm.size
        comm.Alltoallw(
            [send, counts, displs, sendtypes],
            [recv, counts, displs, recvtypes],
            )
        comm.Sendrecv(
            [send, count, sendtypes[me]], me, 0,
            [recv, count, recvtypes[me]], me, 0,
            )
        return to_backend(recv)

    def _ky_truncate(self, a):
        """Local equivalent of the ky pencil exchange on one rank.

        Keep the retained (positive and negative) ky modes along axis
        -2 of *a*, dropping the padding modes.
        """
        s1 = self.sdims[1] // 2 + 1
        n2 = self.pdims[1] - (self.sdims[1] - s1)
        return backend.xp.concatenate((a[..., :s1, :], a[..., n2:, :]), axis=-2)

    def _ky_pad(self, a):
        """Inverse of :meth:`_ky_truncate`: zero pad along axis -2."""
        s1 = self.sdims[1] // 2 + 1
        n2 = self.pdims[1] - (self.sdims[1] - s1)
        out = backend.xp.zeros(
            a.shape[:-2] + (self.pdims[1], a.shape[-1]), dtype=a.dtype
            )
        out[..., :s1, :] = a[..., :s1, :]
        out[..., n2:, :] = a[..., s1:, :]
        return out

    def __del__(self):
        self.comm_zy.Free()
        self.comm_yx.Free()

    def __str__(self):
        return textwrap.dedent(f"""\
                 SpectralGrid
                   Global Physical Size: {self.pdims}
                   Global Spectral Size: {self.sdims}
                   Box size: {self.box_size}
                   Delta x: {self.dx}
                   Delta k: {self.k[:, 1, 1, 1]}
                   Rank decomposition: {self.decomp}
                   Local Physical Slice: {self.local_physical_slice}
                   Local Spectral Slice: {self.local_spectral_slice}\
                 """)

    @cached_property
    def P(self):
        r"""Navier-Stokes pressure projection operator.

        The pressure projection operator used in the spectral form of
        the incompressible Navier-Stokes equations,

        .. math::

            P_{ij} = \delta_{ij} - \frac{k_i k_j}{k^2}

        where :math:`k_i` is the wavevector.

        Since this is only used by Navier-Stokes operators, it is
        implemented as a cached property.
        """
        return (np.eye(3)[:, :, None, None, None]
                - self.k[None, ...] * self.k[:, None, ...]
                / np.where(self.k2 == 0, 1, self.k2)).astype(backend.real_dtype)

    @staticmethod
    def decompose(nmodes, ncpus, even=True):
        """Decompose *nmodes* across *ncpus*."""
        if even:
            return [
                slice(i*nmodes//ncpus, (i+1)*nmodes//ncpus)
                for i in range(ncpus)
                ]
        else:
            # Note, this may be too much work.  Just divide ncpus in two, and then handle the specuial
            # case of ncpus == nmodes if necessary.  This is already suboptimal for large odd ncpus.
            if ncpus == 1:
                raise ValueError("Even decomposition is impossible across one processor")
            nmodes1 = nmodes // 2 + 1
            nmodes2 = ( nmodes - 1 ) // 2
            ncpus1 = ncpus * nmodes1 // nmodes
            ncpus2 = ncpus - ncpus1
            return [
                slice(i*nmodes1//ncpus1, (i+1)*nmodes1//ncpus1)
                for i in range(ncpus1)
                ] + [
                slice(i*nmodes2//ncpus2 + nmodes1, (i+1)*nmodes2//ncpus2 + nmodes1)
                for i in range(ncpus2)
                ]
                
            
def _unwrap(a):
    """Return *a* with array class instances replaced by backend arrays.

    Recurses into lists, tuples and dicts.  NumPy arrays are converted
    to backend arrays, so that NumPy data can be mixed freely with
    backend data.
    """
    if isinstance(a, BackendArray):
        return a._data
    if isinstance(a, np.ndarray):
        return a if backend.is_numpy else to_backend(a)
    if isinstance(a, (list, tuple)):
        return type(a)(_unwrap(i) for i in a)
    if isinstance(a, dict):
        return {k: _unwrap(v) for k, v in a.items()}
    return a


def _as_numpy(a):
    """Return *a* with array class instances and backend arrays
    replaced by NumPy arrays (recursing into lists, tuples and dicts)."""
    if isinstance(a, BackendArray):
        return to_numpy(a._data)
    if isinstance(a, (list, tuple)):
        return type(a)(_as_numpy(i) for i in a)
    if isinstance(a, dict):
        return {k: _as_numpy(v) for k, v in a.items()}
    return to_numpy(a)


def _as_backend(a):
    """Inverse of :func:`_as_numpy` for the results of NumPy calls."""
    if isinstance(a, np.ndarray):
        return to_backend(a)
    if isinstance(a, (list, tuple)):
        return type(a)(_as_backend(i) for i in a)
    return a


class BackendArray(np.lib.mixins.NDArrayOperatorsMixin):
    """Array of backend data, which behaves like a NumPy array

    A :class:`BackendArray` holds an array of the selected backend
    (see :mod:`psdns.backend`), and accepts NumPy operators,
    ufuncs (including :mod:`scipy.special` ufuncs) and functions,
    which are dispatched to the backend.  So code that uses
    :class:`BackendArray` objects (and the :class:`PhysicalArray` and
    :class:`SpectralArray` subclasses) can be written with plain NumPy,
    whatever the backend.

    Results of operations are returned by :meth:`_wrap`: by default
    as a :class:`BackendArray`, or as a NumPy scalar for 0-d results.
    NumPy data mixed with a :class:`BackendArray` is converted to the
    backend.  Conversion back to NumPy happens through ``__array__``,
    for example in :func:`numpy.asarray`.

    Functions which the backend does not provide are evaluated by
    NumPy, on copies of the data.

    The arrays describing a :class:`SpectralGrid`, such as
    :attr:`SpectralGrid.x` and :attr:`SpectralGrid.k`, are of this
    type.
    """
    def __init__(self, data):
        #: The backend data array
        self._data = to_backend(_unwrap(data))

    def _wrap(self, ret):
        """Return a backend result as the appropriate type."""
        if isinstance(ret, (list, tuple)):
            return type(ret)(self._wrap(r) for r in ret)
        if not isinstance(ret, backend.array_type):
            return ret
        if ret.ndim == 0:
            return to_numpy(ret)[()]
        return BackendArray(ret)

    @property
    def shape(self):
        """The shape of the local data array"""
        return self._data.shape

    def __array__(self, dtype=None, copy=None):
        """Return the data as a :class:`numpy.ndarray`."""
        return np.array(to_numpy(self._data), dtype=dtype, copy=copy)

    def __str__(self):
        return str(to_numpy(self._data))

    def __repr__(self):
        return f"{type(self).__name__}({str(self)})"

    def __len__(self):
        return len(self._data)

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]

    def __bool__(self):
        return bool(self._data)

    def __float__(self):
        return float(to_numpy(self._data))

    def __int__(self):
        return int(to_numpy(self._data))

    def __complex__(self):
        return complex(to_numpy(self._data))

    def __getitem__(self, key):
        return self._wrap(self._data[_unwrap(key)])

    def __setitem__(self, key, value):
        self._data[_unwrap(key)] = _unwrap(value)

    def __getattr__(self, name):
        # Forward other NumPy array attributes and methods (dtype,
        # astype, ravel, ...) to the backend, or, if the backend does
        # not provide them, to NumPy, on a copy of the data.
        if name.startswith('__') or name in ('_data', 'grid'):
            raise AttributeError(name)
        try:
            attr = backend.attribute(self._data, name)
            convert, args_to = (lambda r: r), _unwrap
        except AttributeError:
            if backend.is_numpy:
                raise
            attr = getattr(to_numpy(self._data), name)
            convert, args_to = _as_backend, _as_numpy
        if callable(attr):
            def method(*args, **kwargs):
                return self._wrap(
                    convert(attr(*args_to(args), **args_to(kwargs)))
                    )
            return method
        return self._wrap(convert(attr))

    # __array_ufunc__ and __array_function__ follow the pattern in the
    # NumPy documentation (the ArrayLike example for
    # numpy.lib.mixins.NDArrayOperatorsMixin, and "Writing custom array
    # containers"), including returning NotImplemented for operands of
    # unknown types, so that other array types can handle the
    # operation instead.  They differ from it in that:
    #
    # * the ufunc or function is looked up in the backend, with NumPy
    #   (on copies of the data) as the fallback;
    # * results are returned by _wrap, which subclasses override, rather
    #   than always as type(self);
    # * in-place operations (out=...) return the output objects
    #   themselves, as for NumPy arrays.

    #: Types, besides BackendArray and the backend array type, which
    #: may be mixed with BackendArray in ufuncs.
    _HANDLED_TYPES = (np.ndarray, np.generic, numbers.Number)

    def _handles(self, x):
        return isinstance(
            x, self._HANDLED_TYPES + (BackendArray, backend.array_type)
            )

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        if not all(self._handles(x)
                   for x in inputs + kwargs.get('out', ())):
            return NotImplemented
        out = kwargs.pop('out', None)
        f = backend.ufunc(ufunc)
        # Outputs that are backend arrays are written in place by the
        # backend.  Otherwise (NumPy output arrays with another
        # backend, or ufuncs evaluated by NumPy) the result is copied
        # into the outputs.
        native = out is not None and f is not None and all(
            isinstance(o, BackendArray)
            or (backend.is_numpy and isinstance(o, np.ndarray))
            for o in out
            )
        if native:
            kwargs['out'] = _unwrap(out)
        if f is None:
            ret = _as_backend(
                getattr(ufunc, method)(*_as_numpy(inputs), **_as_numpy(kwargs))
                )
        else:
            ret = getattr(f, method)(*_unwrap(inputs), **_unwrap(kwargs))
        if out is None:
            return self._wrap(ret)
        if not native:
            for o, r in zip(out, ret if isinstance(ret, tuple) else (ret,)):
                if isinstance(o, BackendArray):
                    o._data[...] = r
                else:
                    o[...] = to_numpy(r)
        # In-place operation: return the output arrays themselves.
        return out[0] if len(out) == 1 else out

    def __array_function__(self, func, types, args, kwargs):
        # *types* are the types of the arguments which implement
        # __array_function__ (torch tensors do not).
        if not all(issubclass(t, (BackendArray, np.ndarray, backend.array_type))
                   for t in types):
            return NotImplemented
        f = backend.function(func)
        if f is None:
            ret = _as_backend(func(*_as_numpy(args), **_as_numpy(kwargs)))
        else:
            ret = f(*_unwrap(args), **_unwrap(kwargs))
        return self._wrap(ret)


class PhysicalArray(BackendArray):
    """Array of physical space data

    A :class:`PhysicalArray` is a specialized distributed array class
    that holds a tensor data field in its physical space representation.
    """
    def __init__(self, grid, shape_or_data=(), dtype=None):
        """Create a new physical space distributed array

        There are two ways to create a :class:`PhysicalArray`.  In both
        cases, the user must provide a *grid* of type
        :class:`SpectralGrid`.  To create a new, empty array, the
        optional *shape_or_data* argument should be a tuple with the
        shape of the data tensor.  So ``shape_or_data=()`` (the default)
        will result in a scalar array, ``shape_or_data=(3,)`` a vector
        of length 3, etc.  A data type can be provided in the *dtype*
        argument (the default is the real type of the selected precision,
        see :mod:`psdns.backend`).

        For example, the call::

            p = PhysicalArray(SpectralGrid(sdims=7, pdims=8), (3,))

        will return a new data object with ``p.shape == (3,8,8,8)``
        (when run on a single MPI rank).

        In the second method, *shape_or_data* is an existing data array,
        or any type that can be converted to a :class:`numpy.ndarray`,
        which is used for the data field, and *dtype* is ignored.  In
        this case, the shape of the data passed must be consistent with
        the *grid*.  That is, the last three dimensions of
        *shape_or_data* must have the same shape as the local (not
        global) physical grid, and any remaining leading dimensions are
        used to determine the dimensionality of the tensor data.

        For a single MPI rank, the following is equivalent to the
        previous example::

            p = PhysicalArray(SpectralGrid(sdims=7, pdims=8), numpy.zeros((3,8,8,8))

        With more than one MPI rank, this code will not work, because
        the passed data is sized to the global mesh, not the local
        mesh.  Normally, users will use the first method, and the second
        is for internal use within the :mod:`psdns` package.
        """
        try:
            if shape_or_data.shape[-3:] != grid.x.shape[1:]:
                raise ValueError(
                    "data array shape {} does not match grid shape {}".format(
                        shape_or_data.shape[-3:], grid.x.shape[1:]
                        )
                    )
            super().__init__(shape_or_data)
        except AttributeError:
            super().__init__(backend.xp.zeros(
                shape=list(shape_or_data)+list(grid.x.shape[1:]),
                dtype=backend.real_dtype if dtype is None else dtype,
                ))
        #: The :class:`SpectralGrid` describing the data
        self.grid = grid

    def _wrap(self, ret):
        """Return a backend result as the appropriate type.

        Results with the shape of a physical field (that is, whose
        last three dimensions match the local physical grid) are
        returned as a :class:`PhysicalArray`.  Other results (scalars,
        profiles, and so on) are returned as NumPy data.
        """
        if isinstance(ret, (list, tuple)):
            return type(ret)(self._wrap(r) for r in ret)
        if not isinstance(ret, backend.array_type):
            return ret
        if ret.ndim >= 3 and ret.shape[-3:] == self.grid.x.shape[1:]:
            return PhysicalArray(self.grid, ret)
        return to_numpy(ret)[()] if ret.ndim == 0 else to_numpy(ret)

    def transpose(self, *indicies):
        """Returns a view of the array with axes transposed

        This method returns a new view of the array with the axes
        transposed.  For a rank-2 tensor, ``p.transpose()`` returns the
        standard matrix transpose.  For higher rank tensors, the
        *indicies* behave the same as for the
        :meth:`numpy.ndarray.transpose` method.  Note that transposing
        any of the last three dimensions does not make sense.
        """
        return PhysicalArray(self.grid, backend.xp.transpose(self._data, indicies or None))

    def clip(self, min=None, max=None):
        """Returns a copy of the array limited to the specified range

        This method returns a copy of the array with the data clipped to
        the range specified by *min* and *max*.
        """
        return PhysicalArray(self.grid, backend.xp.clip(self._data, min, max))
 
    def to_spectral(self):
        """Transform to spectral space.

        This method returns a :class:`SpectralArray` containing the
        Fourier transform of the data.  For details of the algorithm,
        see :ref:`Computing Three-Dimensional FFTs with Distributed
        Arrays`.
        """
        # Index array which picks out retained modes in a complex transform
        N = self.grid.sdims
        M = self.grid.pdims
        i0 = backend.xp.array([*range(0, N[0]//2+1), *range(-((N[0]-1)//2), 0)])
        t1 = backend.xp.fft.rfft(
                 self._data,
                 axis=-1,
                 norm='forward',
                 )
        if self.grid._aliasing_strategy == 'truncate':
            # The kz Nyquist mode (only stored if z is untruncated).  The
            # Nyquist modes in x and y are removed below.
            if M[2] == N[2] and N[2] % 2 == 0:
                t1[..., N[2]//2] = 0
        t1 = backend.xp.ascontiguousarray(t1, dtype=backend.complex_dtype)
        # Note:
        # 1. The length of count and disp correspond to the number of slabs we
        #    are transferring between (which is the MPI rank).
        # 2. The value of count is the size of the tensor (which is the same
        #    for all slabs.
        # 3. The value of disp is the offset of the portion of the array we are
        #    transferring.  Since the MPI datatype is a subarray, the offset is
        #    always zero, with the datatype itself containing the true offset.
        # 4. The offset between each of the count items to be transferred,
        #    which is *count*, is also already embedded in the subarray MPI
        #    datatype.
        if self.grid.local_transpose and self.grid.comm_zy.size == 1:
            t2 = t1[..., :self.grid._local_kz_slice.stop]
        else:
            t2 = self.grid._alltoall(
                self.grid.comm_zy, t1, self.grid._kz_pencils,
                t1.shape[:-3]
                + (self.grid._local_x_slice.stop
                   - self.grid._local_x_slice.start,
                   self.grid.pdims[1],
                   self.grid._local_kz_slice.stop
                   - self.grid._local_kz_slice.start),
                self.grid._y_pencils,
                )
        t3 = backend.xp.fft.fft(
                 t2,
                 axis=-2,
                 norm='forward',
            )
        if self.grid._aliasing_strategy == 'mpi4py':
            if M[1] > N[1] and N[1] % 2 == 0:
                t3[..., :, N[1]//2, :] = \
                  t3[..., :, N[1]//2, :] + t3[..., :, -(N[1]//2), :]
        elif self.grid._aliasing_strategy == 'truncate':
            if N[1] % 2 == 0:
                t3[..., :, N[1]//2, :] = 0
        if self.grid.local_transpose and self.grid.comm_yx.size == 1:
            t4 = self.grid._ky_truncate(t3)
        else:
            t4 = self.grid._alltoall(
                self.grid.comm_yx, t3, self.grid._ky_pencils,
                t3.shape[:-3]
                + (self.grid.pdims[0],
                   self.grid._local_ky_slice.stop
                   - self.grid._local_ky_slice.start,
                   self.grid._local_kz_slice.stop
                   - self.grid._local_kz_slice.start),
                self.grid._x_pencils,
                )

        t5 = backend.xp.fft.fft(
            t4,
            axis=-3,
            norm='forward',
            )
        if self.grid._aliasing_strategy == 'mpi4py':
            if M[0] > N[0] and N[0] % 2 == 0:
                t5[..., N[0]//2, :, :] = \
                  t5[..., N[0]//2, :, :] + t5[..., -(N[0]//2), :, :]
        if self.grid._aliasing_strategy == 'truncate':
            if N[0] % 2 == 0:
                t5[..., N[0]//2, :, :] = 0
        t5 = t5[..., i0, :, :]
        return SpectralArray(self.grid, backend.xp.ascontiguousarray(t5))

    def norm(self):
        """Return the :math:`L_2` norm of the data."""
        n = self.grid.comm.reduce(np.sum(self*self))
        if self.grid.comm.rank == 0:
            n /= np.prod(self.grid.pdims)
        return n

    def average(self):
        """Return the average of the data."""
        n = self.grid.comm.reduce(np.sum(self))
        if self.grid.comm.rank == 0:
            n /= np.prod(self.grid.pdims)
        return n

    def avg_xy(self, axis=()):
        """Return the data averaged in x-y planes."""
        n = self.grid.comm.reduce(np.sum(self, axis=axis+(-3, -2)))
        if self.grid.comm.rank == 0:
            n /= np.prod([self.shape[d] for d in axis])*self.grid.pdims[0]*self.grid.pdims[1]
        return n

    def disturbance(self):
        """Return the mean and disturbance.

        The mean is a 1-d array, and the disturbance is 3-d.  This is
        always relative to the xy average.
        """
        bar = self.avg_xy()
        bar = self.grid.comm.bcast(bar)
        prime = self - bar[..., np.newaxis, np.newaxis, :]
        return bar, prime


class SpectralArray(BackendArray):
    """Array of spectral space data

    A :class:`SpectralArray` is a specialized distributed array class
    that holds a tensor data field in its spectral space representation.
    """
    def __init__(self, grid, shape_or_data=(), dtype=None):
        """Create a new physical space distributed array

        :class:`SpectralArray` supports the same two methods of object
        creation as :class:`PhysicalArray`, with the differences that
        the data shape will be be determined by the local spectral
        dimensions, and the default data type is the complex type of
        the selected precision.

        So, for example, the normal way to create a
        :class:`SpectralArray` would be::

            s = SpectralArray(SpectralGrid(sdims=7, pdims=8), (3,))

        which, on a single MPI rank, will return a new data object with
        ``s.shape == (3,7,7,4)``.
        """
        try:
            if shape_or_data.shape[-3:] != grid.k.shape[1:]:
                raise ValueError(
                    "data array shape {} does not match grid shape {}".format(
                        shape_or_data.shape[-3:], grid.k.shape[1:]
                        )
                    )
            super().__init__(shape_or_data)
        except AttributeError:
            super().__init__(backend.xp.zeros(
                shape=list(shape_or_data)+list(grid.k.shape[1:]),
                dtype=backend.complex_dtype if dtype is None else dtype
                ))
        #: The :class:`SpectralGrid` describing the data
        self.grid = grid

    def _wrap(self, ret):
        """Return a backend result as the appropriate type.

        Results with the shape of a spectral field (that is, whose
        last three dimensions match the local spectral grid) are
        returned as a :class:`SpectralArray`.  Other results (scalars,
        single modes, and so on) are returned as NumPy data.
        """
        if isinstance(ret, (list, tuple)):
            return type(ret)(self._wrap(r) for r in ret)
        if not isinstance(ret, backend.array_type):
            return ret
        if ret.ndim >= 3 and ret.shape[-3:] == self.grid.k.shape[1:]:
            return SpectralArray(self.grid, ret)
        return to_numpy(ret)[()] if ret.ndim == 0 else to_numpy(ret)

    @cached_property
    def _mpi_file_view(self):
        """Return MPI file view

        Return a MPI data type which represents the view of the local
        spectral data in a MPI data file.
        """
        return backend.mpi_complex.Create_subarray(
            [ self.grid.sdims[0],
              self.grid.sdims[1],
              self.grid.sdims[2]//2+1 ],
            [ self.grid.sdims[0],
              self.grid._local_ky_slice.stop - self.grid._local_ky_slice.start,
              self.grid._local_kz_slice.stop - self.grid._local_kz_slice.start ],
            [ 0,
              self.grid._local_ky_slice.start,
              self.grid._local_kz_slice.start ]
            ).Commit()

    def checkpoint(self, filename):
        """Write a checkpoint file

        Use MPI parallel file routines to write the
        :class:`SpectralData` to a file named *filename*.
        """
        fh = MPI.File.Open(
            self.grid.comm, filename, MPI.MODE_WRONLY | MPI.MODE_CREATE
            )
        # MODE_CREATE does not truncate an existing file.
        fh.Set_size(0)
        fh.Set_view(0, filetype=self._mpi_file_view)
        fh.Write_all(np.ascontiguousarray(to_numpy(self._data), dtype=backend.complex_dtype))
        fh.Close()
        return self
    
    def read_checkpoint(self, filename):
        """Read a checkpoint file

        Use MPI parallel file routines to read the
        :class:`SpectralData` from a file named *filename*.
        """
        fh = MPI.File.Open(self.grid.comm, filename, MPI.MODE_RDONLY)
        fh.Set_view(0, filetype=self._mpi_file_view)
        buf = self._data if backend.is_numpy \
            else np.empty(self.shape, dtype=backend.complex_dtype)
        fh.Read_all(buf)
        fh.Close()
        if not backend.is_numpy:
            self._data[...] = to_backend(buf)
        return self

    def copy(self):
        """Return a copy of the array"""
        return SpectralArray(self.grid, backend.xp.copy(self._data))

    def conjugate(self):
        """Return a new array containing the complex conjugate of the data"""
        return SpectralArray(self.grid, backend.xp.conjugate(self._data))

    @property
    def real(self):
        """Return a new array containing the real part of the data

        Return a new array containing the real part of the data.

        .. note::

            The return value is a :class:`BackendArray`, not a
            :class:`SpectralArray`, because a :class:`SpectralArray` with
            real data does not make sense.
        """
        return BackendArray(backend.xp.real(self._data))

    def transpose(self, *indicies):
        """Returns a view of the array with axes transposed

        This method returns a new view of the array with the axes
        transposed.  For a rank-2 tensor, ``p.transpose()`` returns the
        standard matrix transpose.  For higher rank tensors, the
        *indicies* behave the same as for the
        :meth:`numpy.ndarray.transpose` method.  Note that transposing
        any of the last three dimensions does not make sense.
        """
        return SpectralArray(self.grid, backend.xp.transpose(self._data, indicies or None))

    def to_physical(self):
        """Transform to physical space.

        This method returns a :class:`PhysicalArray` containing the
        Fourier transform of the data.  For details of the algorithm,
        see :ref:`Computing Three-Dimensional FFTs with Distributed
        Arrays`.
        """
        N = self.grid.sdims
        M = self.grid.pdims
        i0 = backend.xp.array([*range(0, N[0]//2+1), *range(-((N[0]-1)//2), 0)])
        s = backend.xp.zeros(
            self.shape[:-3]
            + (self.grid.pdims[0], 
               self.grid._local_ky_slice.stop
               - self.grid._local_ky_slice.start, 
               self.grid._local_kz_slice.stop
               - self.grid._local_kz_slice.start),
            dtype=backend.complex_dtype
            )
        s[..., i0, :, :] = self._data
        if self.grid._aliasing_strategy == 'mpi4py':
            if M[0] > N[0] and N[0] % 2 == 0:
                s[..., N[0]//2, :, :] *= 0.5
                s[..., -(N[0]//2), :, :] = s[..., N[0]//2, :, :]
        t1 = backend.xp.ascontiguousarray(backend.xp.fft.ifft(s, axis=-3, norm='forward'))
        if self.grid.local_transpose and self.grid.comm_yx.size == 1:
            t2 = self.grid._ky_pad(t1)
        else:
            t2 = self.grid._alltoall(
                self.grid.comm_yx, t1, self.grid._x_pencils,
                self.shape[:-3]
                + (self.grid._local_x_slice.stop
                   - self.grid._local_x_slice.start,
                   self.grid.pdims[1],
                   self.grid._local_kz_slice.stop
                   - self.grid._local_kz_slice.start),
                self.grid._ky_pencils,
                )
        if self.grid._aliasing_strategy == 'mpi4py':
            if M[1] > N[1] and N[1] % 2 == 0:
                t2[..., :, N[1]//2, :] *= 0.5
                t2[..., :, -(N[1]//2), :] = t2[..., :, N[1]//2, :]
        t3 = backend.xp.ascontiguousarray(backend.xp.fft.ifft(
            t2,
            axis=-2,
            norm='forward',
            ))
        t4_shape = (
            self.shape[:-3]
            + (self.grid._local_x_slice.stop
               - self.grid._local_x_slice.start,
               self.grid._local_y_slice.stop
               - self.grid._local_y_slice.start,
               self.grid.pdims[2] // 2 + 1)
            )
        if self.grid.local_transpose and self.grid.comm_zy.size == 1:
            t4 = backend.xp.zeros(t4_shape, dtype=backend.complex_dtype)
            t4[..., :self.grid._local_kz_slice.stop] = t3
        else:
            t4 = self.grid._alltoall(
                self.grid.comm_zy, t3, self.grid._y_pencils,
                t4_shape, self.grid._kz_pencils,
                )
        t5 = backend.xp.fft.irfft(
            t4,
            n=self.grid.x.shape[3],
            axis=-1,
            norm='forward',
            )
        return PhysicalArray(self.grid, t5)

    def grad(self):
        """Return a new array containing the gradient of the data

        This method returns a new array with the gradient of the data.
        The operation increases the number of dimensions by one, so if
        the source array has the shape ``[i,j,...,kx,ky,kz]``, the
        returned array has the shape ``[i,j,...,3,kx,ky,kz]``.
        """
        return 1j*self[..., np.newaxis, :, :, :]*self.grid.k

    def div(self):
        """Return a new array containing the divergence of the data

        This method returns a new array with the divergence of the data
        along the first axis of the data.  The opeartion decreases the
        number of dimensions by one, so if the source array has the
        shape ``[3,i,j,...,kx,ky,kz]``, the returned array will have the
        shape ``[i,j,...,kx,ky,kz]``.

        """
        return SpectralArray(
            self.grid,
            1j*np.einsum("i...,i...->...", self.grid.k, self),
            )

    def curl(self):
        """Return the curl of the data.
        """
        return SpectralArray(
            self.grid,
            1j*np.cross(self.grid.k, self, axis=0),
            )

    def norm(self):
        r"""Return the :math:`L_2` norm of the data

        For a discrete Fourier transform, Parseval's Theorem states
        that the square of the :math:`L_2` norm in physical space and
        spectral space are the same.  Since only the :math:`k_z \ge 0`
        half of the modes is stored, the modes with :math:`k_z > 0` are
        weighted by two to account for their conjugates at :math:`-k_z`:

        .. math::

            \frac{1}{N} \sum_{\mathbf{x}} \left| f(\mathbf{x}) \right|^2
            = \sum_{k_z = 0} \left| \hat{f}_{\mathbf{k}} \right|^2
            + 2 \sum_{k_z > 0} \left| \hat{f}_{\mathbf{k}} \right|^2

        If *sdims* = *pdims* is even in z (which is not recommended, see
        :ref:`Keeping It Real`), the :math:`k_z = N_z/2` Nyquist mode is
        its own conjugate, so it is weighted by one, like :math:`k_z = 0`.
        """
        w = 2*np.ones(
            self.grid._local_kz_slice.stop
            - self.grid._local_kz_slice.start,
            dtype=int
            )

        if self.grid._local_kz_slice.start == 0:
            w[0] = 1

        if (self.grid.pdims[2] == self.grid.sdims[2]
            and self.grid.pdims[2] % 2 == 0
            and self.grid._local_kz_slice.stop == self.grid.sdims[2] // 2 + 1):
            w[-1] = 1

        return self.grid.comm.reduce(
                np.sum(
                    + np.sum(
                        w*(self*np.conjugate(self)).real,
                        axis=-1
                        )
                    )
                )

    def set_mode(self, mode, val):
        """Set a mode based on global array indicies.

        Indexing for the :class:`SpectralGrid` class is relative to the
        locally distributed array data.  Sometimes it is necessary to
        set a specific mode in global mode space, the :meth:`set_mode`
        method is provided for this purpose.  This method sets the
        global *mode* (a 3-tuple of indicies) in wavenumber space to the
        specified *val*.
        """
        mode[1] %= self.grid.sdims[1]
        if (mode[1] >= self.grid._local_ky_slice.start and
                mode[1] < self.grid._local_ky_slice.stop and 
                mode[2] >= self.grid._local_kz_slice.start and
                mode[2] < self.grid._local_kz_slice.stop):
            self._data[
                mode[0],
                mode[1]-self.grid._local_ky_slice.start,
                mode[2]-self.grid._local_kz_slice.start
                ] = val

    def get_mode(self, mode):
        """Get a mode based on global array indicies.

        This method returns the value of the global *mode* (a 3-tuple of
        indicies) in wavenumber space.
        """
        # The following is a hack, but it makes communication
        # simpler.  A cleaner approach would to be to have the
        # processor that finds the mode send the data to the root,
        # instead of a global reduce.
        mode[1] %= self.grid.sdims[1]
        if (mode[1] >= self.grid._local_ky_slice.start and
                mode[1] < self.grid._local_ky_slice.stop and 
                mode[2] >= self.grid._local_kz_slice.start and
                mode[2] < self.grid._local_kz_slice.stop):
            val = self._data[
                ...,
                mode[0],
                mode[1]-self.grid._local_ky_slice.start,
                mode[2]-self.grid._local_kz_slice.start
                ]
        else:
            val = 0
        return self.grid.comm.reduce(to_numpy(val))

    def disturbance(self):
        """Returns the disturbance.

        """
        prime = self.copy()
        # In spectral space, u' is uhat with the zero modes in x & y set to zero.
        if (prime.grid.local_spectral_slice[0].start == 0 and
            prime.grid.local_spectral_slice[1].start == 0):
            prime[...,0,0,:] = 0
        return prime
