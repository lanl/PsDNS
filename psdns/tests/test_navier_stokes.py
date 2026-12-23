"""Tests of the Navier-Stokes equations

Direct-numerical simulation (DNS) of the incompressible Navier-Stokes
equation is the key capability of PsDNS.  This module contains tests
of the equations in :mod:`psdns.equations.navier_stokes`: validation
of the DNS solver against data in the literature, tests of the initial
conditions, and code verification by the method of manufactured
solutions (see :mod:`~psdns.tests.mms`).
"""
import functools
import unittest

import numpy
from numpy import testing as nptest

from mpi4py import MPI

from psdns import *
from psdns import backend
from psdns.equations.navier_stokes import NavierStokes, RotationalNavierStokes
from psdns.tests.convergence import TestConvergence, exponential
from psdns.tests.mms import ManufacturedSolution, sympy_loaded

if sympy_loaded:
    import sympy
    import sympy.vector

#: :meta hide-value:
#:
#: Dissipation versus time data from [Brachet1983]_ for code
#: comparision.
brachet_data = numpy.array([
    [0.04939965322977513, 0.007515479870643941],
    [0.18744323150022435, 0.0074550578313179825],
    [0.32539614217164736, 0.0074492781316720935],
    [0.4633274653194921, 0.00745650851290241],
    [0.6011853908871727, 0.00750797316911183],
    [0.7390433164548531, 0.0075594378253212476],
    [0.8768235269376534, 0.0076577387726850105],
    [1.0145562448685834, 0.007784661897976429],
    [1.1522501052570728, 0.007935003168845017],
    [1.2899094256078376, 0.008106160569115537],
    [1.4275428409303093, 0.008292930066437505],
    [1.5651503512244873, 0.00849531166081092],
    [1.702680146433786, 0.008744529546338682],
    [1.8402444816808088, 0.00897293130246451],
    [1.977752689366529, 0.009235159268868476],
    [2.1152522620428185, 0.009502591267622925],
    [2.2527129771766683, 0.009793441411954545],
    [2.390208232348242, 0.010063475426884237],
    [2.5276991700151004, 0.010336111457989168],
    [2.665194425186675, 0.010606145472918858],
    [2.80270695037711, 0.010865771423147583],
    [2.9402367455864082, 0.011114989308675343],
    [3.0777751758051375, 0.01135900316185262],
    [3.2153222410332987, 0.011597812982679413],
    [3.352903846299184, 0.011815806674104277],
    [3.490507039088646, 0.012020790284652935],
    [3.628166359439411, 0.012191947684923455],
    [3.7658472673137533, 0.012350095004317767],
    [3.9035583977211052, 0.012490028210485392],
    [4.032691185946739, 0.012603977234106566],
    [4.165285533578067, 0.012710105817519631],
    [4.303074379070299, 0.012803202732532909],
    [4.440897764600256, 0.01287548351814426],
    [4.578747055158504, 0.012932152206704161],
    [4.716630885754478, 0.012968004765862132],
    [4.840763463831408, 0.012977894729997233],
    [4.992502167059599, 0.012977261495972284],
    [5.130498252778178, 0.01294546163457398],
    [5.268507291010902, 0.012905855724649952],
    [5.4065638217954985, 0.012837627636798271],
    [5.54466352762725, 0.012743379387194177],
    [5.682811788433499, 0.01261986867295962],
    [5.820940654375634, 0.012508046596831643],
    [5.959143980320558, 0.012351349959021755],
    [6.097377528798492, 0.012176439207985178],
    [6.235632664800003, 0.011988518376072396],
    [6.373918023334524, 0.011782383430932925],
    [6.512242239411485, 0.01155283034021628],
    [6.650566455488446, 0.011323277249499636],
    [6.788899306574836, 0.01108852012643251],
    [6.913940708092023, 0.010864076610406464],
    [7.0656211363089225, 0.01058517967002012],
    [7.204031702480193, 0.010303586255798651],
    [7.342420681127888, 0.010035002922453387],
    [7.480723309681271, 0.00981845991261295],
    [7.5915752432531525, 0.009518767518623872],
    [7.695646671297676, 0.009305459789123272],
    [7.840695265340693, 0.009023348244196287],
    [7.979088561493103, 0.008752162894675784],
    [8.117516397683236, 0.008460161415753346],
    [8.255901058826215, 0.008194180098583324],
    [8.394298672483341, 0.007920392732887579],
    [8.532687651131031, 0.007651809399542315],
    [8.671055042255148, 0.0073962361470732586],
    [8.809400845855688, 0.007153672975480408],
    [8.947763919475086, 0.0069007017391865925],
    [9.086096770561479, 0.006665944616119466],
    [9.224429621647872, 0.00643118749305234],
    [9.362771107743693, 0.00619122633763473],
    [9.501086688811224, 0.005966877279268567],
    [9.639397952374036, 0.0057451302370776485],
    [9.77767035839441, 0.005546801340463902],
    [9.902109479306144, 0.005371948156156867], ]).T


class TestDiagnostics(Diagnostic):
    """Diagnostics for DNS testing

    The normal diagnostics provided in :mod:`~psdns.diagnostics`
    output information to a file.  This class saves diagnostics data
    to an internal data structure so it can easily be used for
    assertion tests.
    """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        #: A list of output data.  Each element is a tuple containing
        #: the simulation time and dissipation rate.
        self.dumps = []

    def diagnostic(self, time, equations, uhat):
        eps = [(1j*uhat.grid.k[i]*uhat[j]).to_physical().norm()
               for i in range(3) for j in range(3)]
        if uhat.grid.comm.rank == 0:
            self.dumps.append((time, equations.nu*sum(eps)))


class TestDNS(tests.TestCase):
    """DNS testing by validation against data in the literature.
    """
    def test_Brachet_Re100(self):
        """Comparision of DNS to Brachet (1983) data, Re=100

        Perform a code-to-code comparison to the Taylor-Green vortex
        simulations of [Brachet1983]_.  In order to obtain convergence
        at a very low resolution, the Reynolds number 100 case is
        used.  This is a low-Reynolds number case run at coarse
        resolution and high tolerance.  It is at about the limit of
        the acceptable run time for a unit test (currently about 16
        seconds on a 2.8 GHz Intel i7).

        It is worth noting that this test uses 15 spectral modes, an odd
        number, consistent with the discussion in :ref:`Keeping It
        Real`.  If 16 modes are used instead, the results are slightly
        worse, but the test will still pass with the current tolerances.
        If :class:`~psdns.bases.SpectralGrid` is created with
        ``aliasing_strategy='mpi4py'``, and an even number of modes,
        then many more modes are needed to acheive convergence.

        .. figure:: fig/test_navier_stokes.TestDNS.test_Brachet_Re100.*

          PsDNS results for a 3-d DNS of the Taylor-Green vortex
          compared to the results reported by [Brachet1983]_.
        """
        grid = SpectralGrid(sdims=2**4-1, pdims=3*2**3)
        equations = NavierStokes(Re=100)
        solver = RungeKutta(
            dt=0.01,
            tfinal=10.0,
            equations=equations,
            ic=equations.taylor_green_vortex(
                grid
                ),
            diagnostics=[
                TestDiagnostics(tdump=0.1, grid=grid)
                ]
        )
        solver.run()
        if solver.uhat.grid.comm.rank == 0:
            output = numpy.array(solver.diagnostics_list[0].dumps).T
            with self.subplots() as (fig, ax):
                ax.plot(
                    brachet_data[0],
                    brachet_data[1],
                    label="Brachet (1993)"
                    )
                ax.plot(output[0], output[1], label="This code")
                ax.set_title("Comparision to published data")
                ax.set_xlabel("Time")
                ax.set_ylabel("Dissiapation Rate")
                ax.legend()
            nptest.assert_allclose(
                output[1],
                numpy.interp(output[0], brachet_data[0], brachet_data[1]),
                rtol=0.06, atol=0
                )


class TestRogallo(tests.TestCase):
    """Tests of the :meth:`NavierStokes.rogallo` initial condition.

    The random-phase initial condition must correspond to a real,
    divergence-free velocity field with exactly the prescribed energy in
    every mode: it must be unchanged by a round trip through physical
    space, and spectral and physical space statistics must agree.  Earlier
    versions drew the :math:`k_z=0` plane modes at :math:`\\pm(k_x,k_y)`
    independently, giving an anti-Hermitian part that was invisible in
    physical space but counted by the spectral diagnostics.
    """
    #: (sdims, pdims): a padded odd grid, an untruncated odd grid, an
    #: untruncated even grid (with a kz Nyquist plane), and a grid
    #: truncated to an even number of modes.
    grids = [(15, 24), (15, 16), (16, 16), (16, 24)]

    def test_round_trip(self):
        """rogallo() output is unchanged by a physical-space round trip"""
        for sdims, pdims in self.grids:
            with self.subTest(sdims=sdims, pdims=pdims):
                grid = SpectralGrid(sdims, pdims)
                u = NavierStokes(Re=100).rogallo(
                    grid, params={'q2': 3, 'sigma': 4, 'kp': 3})
                v = u.to_physical().to_spectral()
                nptest.assert_allclose(
                    numpy.asarray(v), numpy.asarray(u), rtol=0,
                    atol=100*self.eps*numpy.max(abs(numpy.asarray(u))))

    def test_energy(self):
        """Spectral and physical kinetic energy of rogallo() agree"""
        for sdims, pdims in self.grids:
            with self.subTest(sdims=sdims, pdims=pdims):
                grid = SpectralGrid(sdims, pdims)
                u = NavierStokes(Re=100).rogallo(
                    grid, params={'q2': 3, 'sigma': 2, 'kp': 3})
                ks = u.norm()
                x = u.to_physical()
                # average() is collective; the result is only on rank 0.
                kp = [PhysicalArray(grid, x[i]*x[i]).average()
                      for i in range(3)]
                with self.rank_zero(grid.comm):
                    self.assertAlmostEqual(
                        ks, sum(kp), delta=100*self.eps*ks
                        )

    def test_mode_energy(self):
        """Every rogallo() mode has the prescribed energy

        Nyquist modes (:math:`|k_i| = N/2` for even *sdims*; in z, only
        if z is also untruncated) should be zero.
        """
        for sdims, pdims in self.grids:
            with self.subTest(sdims=sdims, pdims=pdims):
                grid = SpectralGrid(sdims, pdims)
                params = {'q2': 3, 'sigma': 4, 'kp': 3}
                u = NavierStokes(Re=100).rogallo(grid, params=params)
                kmag = numpy.sqrt(grid.k2)
                nyquist = (abs(grid.k[0]) == sdims/2) \
                    | (abs(grid.k[1]) == sdims/2) \
                    | ((grid.k[2] == sdims/2) & (sdims == pdims))
                with numpy.errstate(divide='ignore', invalid='ignore'):
                    expected = numpy.where(
                        (kmag == 0) | nyquist, 0,
                        numpy.prod(grid.dk)
                        * NavierStokes.mansour(kmag, **params)
                        / (2*numpy.pi*kmag**2))
                # Compare each mode, relative to its own energy.
                nptest.assert_allclose(
                    numpy.sum(abs(numpy.asarray(u))**2, axis=0), expected,
                    rtol=100*self.eps, atol=0)

    def test_divergence(self):
        """rogallo() output is divergence-free"""
        for sdims, pdims in self.grids:
            with self.subTest(sdims=sdims, pdims=pdims):
                grid = SpectralGrid(sdims, pdims)
                u = NavierStokes(Re=100).rogallo(
                    grid, params={'q2': 3, 'sigma': 4, 'kp': 3})
                # The divergence is a sum of terms of order k u.
                nptest.assert_allclose(
                    numpy.asarray(u.div()), 0, rtol=0,
                    atol=100*self.eps*numpy.max(
                        numpy.sqrt(grid.k2)*abs(numpy.asarray(u))))


class ManufacturedNavierStokes(ManufacturedSolution, NavierStokes):
    r"""Manufactured solution of the Navier-Stokes equations

    A manufactured solution (see :mod:`~psdns.tests.mms`) of the
    :class:`~psdns.equations.navier_stokes.NavierStokes` equations.  We
    choose smooth velocity and pressure fields, :math:`\boldsymbol{u}_m`
    and :math:`p_m`, with :math:`\nabla \cdot \boldsymbol{u}_m = 0`, and
    add to the momentum equation the source term

    .. math::

        \boldsymbol{S}
        = \frac{\partial \boldsymbol{u}_m}{\partial t}
        + \boldsymbol{u}_m \cdot \nabla \boldsymbol{u}_m
        + \nabla p_m
        - \nu \nabla^2 \boldsymbol{u}_m

    so that :math:`(\boldsymbol{u}_m, p_m)` is the solution of the
    forced Navier-Stokes equations,

    .. math::

        \frac{\partial \boldsymbol{u}}{\partial t}
        + \boldsymbol{u} \cdot \nabla \boldsymbol{u}
        = - \nabla p + \nu \nabla^2 \boldsymbol{u} + \boldsymbol{S}

    The pressure is eliminated from the equations by the projection,
    :math:`\mathsf{P}`, onto divergence-free fields, which must also
    be applied to the source, so :meth:`forcing` returns
    :math:`\mathsf{P} \hat{\boldsymbol{S}}`, using the projection
    operator of the grid,
    :attr:`~psdns.bases.SpectralGrid.P`, which is also used by
    :meth:`~psdns.equations.navier_stokes.NavierStokes.rhs`.  Since
    the projection is linear, this is the same as projecting the sum of
    the non-linear term and the source.  The source contains the
    gradient :math:`\nabla p_m`, which the projection must remove, so
    the manufactured pressure must not be zero: with :math:`p_m = 0`,
    the manufactured solution would also satisfy the equations without
    any projection, and an error in the projection would not be
    detected.

    The velocity is the curl of a vector potential, so it is
    divergence-free by construction,

    .. math::

        \boldsymbol{u}_m & = \nabla \times \boldsymbol{\psi} \\
        \boldsymbol{\psi} & = \left(
          g_1(t) F_y(y) F_z(z), \;
          g_2(t) F_z(z) F_x(x), \;
          g_3(t) F_x(x) F_y(y)
          \right) \\
        p_m & = h(t) G_x(x) G_y(y) G_z(z)

    with

    .. math::

        F_i(s) = \frac{A}{a_i + \cos(s + \phi_i)}, \quad
        G_i(s) = \frac{B}{b_i + \cos(s + \theta_i)}, \quad
        g_i(t) = 1 + \tfrac{1}{2} \sin(\omega_i t + \alpha_i), \quad
        h(t) = 1 + \tfrac{1}{2} \cos(\omega_p t)

    The parameters differ in each direction, so errors that exchange
    directions or components are not hidden by symmetry, and the time
    factors :math:`g_i` differ, so that
    :math:`\partial \boldsymbol{u}_m / \partial t` is not parallel to
    :math:`\boldsymbol{u}_m`.

    These functions are analytic and periodic, but, unlike a single
    Fourier mode, have content at every wavenumber, so the spectral
    truncation error is not zero.  For :math:`a > 1` the Fourier
    coefficients of :math:`1/(a + \cos s)` decay as :math:`r^{|k|}`,
    with

    .. math::

        r = a - \sqrt{a^2 - 1}

    so with modes up to :math:`|k_i| \le K = (N-1)/2` retained, the
    error is expected to decrease as :math:`r^K`, where :math:`r` is the
    largest of the values for the :math:`a_i` and :math:`b_i`.  This
    rate is asymptotic: derivatives of the manufactured fields add
    algebraic factors of :math:`k`, so it is only approached on finer
    grids.

    Other Navier-Stokes classes can be tested by combining this class
    with them, for example::

        class ManufacturedRotationalNavierStokes(
                ManufacturedNavierStokes, RotationalNavierStokes):
            pass
    """
    def __init__(
            self,
            A=0.5, a=(1.6, 1.8, 2.0), phi=(0.3, 1.1, 2.3),
            B=0.5, b=(1.9, 2.1, 2.3), theta=(0.7, 1.9, 2.9),
            omega=(1.0, 1.3, 1.7), alpha=(0.0, 0.5, 1.0), omega_p=1.1,
            **kwargs):
        """Return a manufactured solution equation object.

        The arguments are the parameters of the manufactured solution,
        each a sequence of three values, one for each direction, except
        for the scalars *A*, *B* and *omega_p*.  The remaining arguments
        are passed to the constructor of the equation class.
        """
        self.A, self.a, self.phi = A, a, phi
        self.B, self.b, self.theta = B, b, theta
        self.omega, self.alpha, self.omega_p = omega, alpha, omega_p
        #: The decay ratio of the Fourier coefficients of the slowest
        #: decaying factor in the solution
        self.r = max(c - numpy.sqrt(c*c - 1) for c in (*a, *b))
        super().__init__(**kwargs)
        self._pressure = self.lambdify(self.manufactured_pressure())

    def manufactured(self):
        """Return the manufactured velocity"""
        x, t = self.x, self.t
        F = [self.A/(self.a[i] + sympy.cos(x[i] + self.phi[i]))
             for i in range(3)]
        g = [1 + sympy.sin(self.omega[i]*t + self.alpha[i])/2
             for i in range(3)]
        e = self.coordinates.base_vectors()
        psi = g[0]*F[1]*F[2]*e[0] + g[1]*F[2]*F[0]*e[1] + g[2]*F[0]*F[1]*e[2]
        return sympy.vector.curl(psi).to_matrix(self.coordinates)

    def manufactured_pressure(self):
        """Return the manufactured pressure"""
        x, t = self.x, self.t
        G = [self.B/(self.b[i] + sympy.cos(x[i] + self.theta[i]))
             for i in range(3)]
        h = 1 + sympy.cos(self.omega_p*t)/2
        return h*G[0]*G[1]*G[2]

    def source(self, u):
        """Return the source term of the momentum equation"""
        x, t = self.x, self.t
        p = self.manufactured_pressure()
        return [
            sympy.diff(u[i], t)
            + sum(u[j]*sympy.diff(u[i], x[j]) for j in range(3))
            + sympy.diff(p, x[i])
            - self.nu*sum(sympy.diff(u[i], x[j], 2) for j in range(3))
            for i in range(3)
            ]

    def exact_pressure(self, grid, t):
        """Return the manufactured pressure.

        Return a :class:`~psdns.bases.PhysicalArray` containing the
        manufactured pressure on the grid *grid* at time *t*.
        """
        return self.evaluate(self._pressure, grid, t)

    def forcing(self, time, grid):
        """Return the projected source term

        Return the transform of the source term, projected onto
        divergence-free fields with the projection operator of the
        *grid*.
        """
        return numpy.einsum(
            "ij...,j...->i...", grid.P, super().forcing(time, grid)
            )

    def pressure(self, time, uhat):
        r"""Return the pressure of the forced equations

        The pressure computed by the equation class is that of the
        unforced equations.  The pressure of the forced equations also
        includes the part of the source term which is removed by the
        projection, :math:`\nabla^2 p_S = \nabla \cdot \boldsymbol{S}`.
        For the manufactured velocity, this is the manufactured
        pressure (up to a constant).
        """
        S = super().forcing(time, uhat.grid)
        return super().pressure(time, uhat) \
            - S.div()/numpy.where(uhat.grid.k2 == 0, 1, uhat.grid.k2)


class ManufacturedRotationalNavierStokes(
        ManufacturedNavierStokes, RotationalNavierStokes):
    """Manufactured solution for the
    :class:`~psdns.equations.navier_stokes.RotationalNavierStokes`
    class"""


@unittest.skipIf(
    not sympy_loaded,
    "sympy is required for manufactured solutions"
    )
class TestMMSNavierStokes(TestConvergence):
    """Manufactured-solution verification of the Navier-Stokes solver

    Other Navier-Stokes classes can be tested by subclassing this class
    and setting :attr:`equations`.
    """
    #: The equation class under test, which must provide the
    #: interface of :class:`ManufacturedNavierStokes`
    equations = ManufacturedNavierStokes

    #: The relative tolerance on the rate in
    #: :meth:`test_spatial_convergence`, which is looser than the
    #: default (see the discussion there)
    velocity_tolerance = 0.15

    def test_spatial_convergence(self):
        r"""Spatial convergence of the velocity

        Run the manufactured solution with :math:`\nu = 0.05` to
        :math:`t = 1` on grids with :math:`N = 9, 13, \ldots, 33`
        modes (:math:`N \le 21` in single precision, since the error
        on finer grids reaches round-off), with a time step small
        enough that the time discretization error is negligible.  The
        expected convergence rate is :math:`\ln r`, where :math:`r` is
        the decay ratio of the Fourier coefficients of the manufactured
        solution (see :class:`ManufacturedNavierStokes`).  Typical
        results are shown in :numref:`fig-mms-spatial`.

        .. note::

            The velocity is the curl of the vector potential, so its
            Fourier coefficients are those of the potential multiplied
            by the wavenumber, and the error decreases as :math:`K
            r^K`, rather than :math:`r^K`.  The local rate, :math:`\ln r
            + 1/K`, approaches :math:`\ln r` only slowly, and the
            fitted rate is typically 8% less than :math:`\ln r` in
            magnitude.  This is not improved by refinement: the rate on
            finer grids is still 5% low at :math:`N = 41`, where the
            error approaches the time discretization error, and within
            2% would require :math:`N \approx 101`, where the error is
            below round-off.  So the rate is tested with the looser
            tolerance :attr:`velocity_tolerance`.  In
            :numref:`fig-mms-spatial`, the line with the expected rate
            is drawn through the finest point, so the extra factor of
            :math:`K` appears as the error falling increasingly below
            that line on coarser grids.

        .. _fig-mms-spatial:

        .. figure:: fig/test_navier_stokes.TestMMSNavierStokes.test_spatial_convergence.*

            Grid convergence for the manufactured solution.  The
            expected rate is :math:`\ln r` (see
            :class:`ManufacturedNavierStokes`).  The error decreases as
            :math:`K r^K`, so it falls below the line with the expected
            rate, drawn through the finest point, on coarser grids (see
            the note above).
        """
        equations = self.equations(Re=20)
        nmax = {'double': 33, 'single': 21}[backend.PRECISION]
        self.spatial_convergence_test(
            equations=equations,
            grids=[
                SpectralGrid(sdims=n, pdims=3*(n+1)//2)
                for n in range(9, nmax+1, 4)
                ],
            integrator_args={'dt': 0.02, 'tfinal': 1.0},
            rate=numpy.log(equations.r),
            tolerance=self.velocity_tolerance,
            )

    def test_temporal_convergence(self):
        r"""Temporal convergence of the velocity

        Run a smoother, faster-varying manufactured solution, with
        :math:`\nu = 0.02`, to :math:`t = 1` on a grid with
        :math:`N = 29`, on which the spatial error is negligible, with
        time steps :math:`\Delta t = 0.1, 0.05, 0.025, 0.0125`.  In
        single precision, the errors for these time steps are close to
        round-off, so the frequencies of the solution are increased by
        a factor of 3, and the time steps are :math:`\Delta t = 1/10,
        1/14, 1/20, 1/28, 1/40`, which keeps :math:`\omega \Delta t`
        small enough to be in the asymptotic range.  The
        expected rate is 4, the order of the
        :class:`~psdns.integrators.RungeKutta` integrator.  Since the
        source term is time-dependent, this also tests the times at
        which the integrator evaluates the intermediate stages.
        Typical results are shown in :numref:`fig-mms-temporal`.

        .. _fig-mms-temporal:

        .. figure:: fig/test_navier_stokes.TestMMSNavierStokes.test_temporal_convergence.*

            Time step convergence for the manufactured solution.  The
            expected rate is 4, the order of the
            :class:`~psdns.integrators.RungeKutta` integrator.
        """
        if backend.PRECISION == "double":
            scale, dts = 1, [0.1, 0.05, 0.025, 0.0125]
        else:
            scale, dts = 3, [1/10, 1/14, 1/20, 1/28, 1/40]
        self.temporal_convergence_test(
            equations=self.equations(
                Re=50,
                a=(3.0, 3.25, 3.5),
                b=(3.1, 3.3, 3.6),
                omega=(4.0*scale, 5.2*scale, 6.8*scale),
                omega_p=4.4*scale,
                ),
            grid=SpectralGrid(sdims=29, pdims=45),
            dts=dts,
            tfinal=1.0,
            rate=4,
            )

    def test_temporal_convergence_integrating_factor(self):
        r"""Temporal convergence with an integrating factor

        As for :meth:`test_temporal_convergence`, but with the
        :class:`~psdns.integrators.IntegratingFactorRungeKutta`
        integrator, which is also fourth order, and with
        :math:`\nu = 1`, so that the viscous term is stiff.  The time
        steps, :math:`\Delta t = 0.05, 0.025, 0.0125, 0.00625`, are
        all beyond the stability limit of
        :class:`~psdns.integrators.RungeKutta` for this case
        (:math:`\nu k_{max}^2 \Delta t` is between 3.7 and 29), which
        diverges for all of them.  The linear operator is the viscous
        term, :math:`-\nu k^2`.  In single precision, the errors for
        these time steps are close to round-off, so, as for
        :meth:`test_temporal_convergence`, the frequencies of the
        solution are increased, by a factor of 2, and the time steps
        are :math:`\Delta t = 1/8, 1/10, 1/14, 1/20, 1/28`, which are
        still beyond the stability limit of
        :class:`~psdns.integrators.RungeKutta`.
        """
        if backend.PRECISION == "double":
            scale, dts = 1, [0.05, 0.025, 0.0125, 0.00625]
        else:
            scale, dts = 2, [1/8, 1/10, 1/14, 1/20, 1/28]
        equations = self.equations(
            Re=1,
            a=(3.0, 3.25, 3.5),
            b=(3.1, 3.3, 3.6),
            omega=(4.0*scale, 5.2*scale, 6.8*scale),
            omega_p=4.4*scale,
            )
        grid = SpectralGrid(sdims=29, pdims=45)
        self.temporal_convergence_test(
            equations=equations,
            grid=grid,
            dts=dts,
            tfinal=1.0,
            rate=4,
            integrator=functools.partial(
                IntegratingFactorRungeKutta, linear=-equations.nu*grid.k2
                ),
            )

    def test_pressure(self):
        r"""Spatial convergence of the pressure

        The :meth:`pressure` method of the manufactured solution
        equations should return the manufactured pressure (up to a
        constant, since the pressure is returned with zero mean).
        Compute the pressure for the manufactured velocity at
        :math:`t = 0.4` on grids with :math:`N = 9, 13, \ldots, 33`
        modes (:math:`N \le 25` in single precision, since the error
        on finer grids reaches round-off).  The rate must be within 5%
        of :math:`\ln r`.  The two coarsest grids are not yet in the
        asymptotic range, and are omitted from the fit.  Typical results
        are shown in :numref:`fig-mms-pressure`.

        .. _fig-mms-pressure:

        .. figure:: fig/test_navier_stokes.TestMMSNavierStokes.test_pressure.*

            Grid convergence of the pressure for the manufactured
            solution.  The expected rate is :math:`\ln r` (see
            :class:`ManufacturedNavierStokes`).  The open circles are
            omitted from the fit.
        """
        equations = self.equations(Re=20)
        nmax = {'double': 33, 'single': 25}[backend.PRECISION]
        grids = [
            SpectralGrid(sdims=n, pdims=3*(n+1)//2)
            for n in range(9, nmax+1, 4)
            ]
        t = 0.4
        errs = []
        for grid in grids:
            p = equations.pressure(t, equations.exact(grid, t).to_spectral())
            exact = equations.exact_pressure(grid, t)
            # The pressure is returned with zero mean, so remove the
            # mean, which is the k=0 mode, from the exact pressure.
            exact -= grid.comm.allreduce(
                numpy.sum(numpy.where(grid.k2 == 0, exact.to_spectral(), 0)).real
                )
            errs.append((p.to_physical() - exact).norm())
        if MPI.COMM_WORLD.rank != 0:
            return
        errs = numpy.sqrt(errs)
        with self.subplots() as (fig, ax):
            self.rate_test(
                ax, [(grid.sdims[0] - 1)//2 for grid in grids], errs,
                numpy.log(equations.r), skip=2,
                form=exponential,
                )
            ax.set_xscale("linear")
            ax.set_xlabel("Maximum wavenumber, $K$")
            ax.set_ylabel("Pressure error")


class TestMMSRotationalNavierStokes(TestMMSNavierStokes):
    r"""Manufactured-solution verification of the rotational form

    The tests of :class:`TestMMSNavierStokes`, for the
    :class:`~psdns.equations.navier_stokes.RotationalNavierStokes`
    class.  The rotational form of the non-linear term differs from
    the convective form by the gradient :math:`\nabla \frac{1}{2} u^2`,
    which the projection removes, so the velocity is the same, but
    :meth:`test_pressure` checks that the static, not the dynamic,
    pressure is returned.  Typical results for the pressure are shown
    in :numref:`fig-mms-rotational-pressure`.

    .. _fig-mms-rotational-pressure:

    .. figure:: fig/test_navier_stokes.TestMMSRotationalNavierStokes.test_pressure.*

        Grid convergence of the pressure for the manufactured solution,
        with the rotational form
    """
    equations = ManufacturedRotationalNavierStokes
