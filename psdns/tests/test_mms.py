r"""Code verification by the method of manufactured solutions

The method of manufactured solutions [Oberkampf2010]_ verifies a
solver against an exact solution of a modified problem.  We choose
smooth velocity and pressure fields, :math:`\boldsymbol{u}_m` and
:math:`p_m`, with :math:`\nabla \cdot \boldsymbol{u}_m = 0`, and add
to the momentum equation the source term

.. math::

    \boldsymbol{S}
    = \frac{\partial \boldsymbol{u}_m}{\partial t}
    + \boldsymbol{u}_m \cdot \nabla \boldsymbol{u}_m
    + \nabla p_m
    - \nu \nabla^2 \boldsymbol{u}_m

so that :math:`(\boldsymbol{u}_m, p_m)` is the solution of the forced
Navier-Stokes equations,

.. math::

    \frac{\partial \boldsymbol{u}}{\partial t}
    + \boldsymbol{u} \cdot \nabla \boldsymbol{u}
    = - \nabla p + \nu \nabla^2 \boldsymbol{u} + \boldsymbol{S}

The solver started from :math:`\boldsymbol{u}_m(t=0)` should converge
to :math:`\boldsymbol{u}_m` under grid and time step refinement, at the
rate expected of the method.

The source is added non-intrusively, by subclassing the equation
class and subtracting :math:`\hat{\boldsymbol{S}}` from the value of
its :meth:`~psdns.equations.navier_stokes.NavierStokes.nonlinear`
method (see :class:`ManufacturedSolution`).  The rest of the right-hand side,
including the projection that eliminates the pressure, is the
unmodified PsDNS code.  The source contains the gradient
:math:`\nabla p_m`, which the projection must remove, so the
manufactured pressure must not be zero: with :math:`p_m = 0`, the
manufactured solution would also satisfy the equations without any
projection, and an error in the projection would not be detected.

The manufactured solution
-------------------------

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
coefficients of :math:`1/(a + \cos s)` decay as :math:`r^{|k|}`, with

.. math::

    r = a - \sqrt{a^2 - 1}

so with modes up to :math:`|k_i| \le K = (N-1)/2` retained, the error
is expected to decrease as :math:`r^K`, where :math:`r` is the largest
of the values for the :math:`a_i` and :math:`b_i`.  This rate is
asymptotic: derivatives of the manufactured fields add algebraic
factors of :math:`k`, so it is only approached on finer grids.

The source term is derived symbolically with :mod:`sympy`, which is
required for these tests.
"""
import unittest

import numpy
try:
    import sympy
    sympy_loaded = True
except ImportError:
    sympy_loaded = False

from mpi4py import MPI

from psdns import *
from psdns.equations.navier_stokes import NavierStokes, RotationalNavierStokes


class ManufacturedSolution(object):
    r"""Manufactured solution of the forced Navier-Stokes equations

    This mixin class adds the manufactured solution described in the
    module documentation to a Navier-Stokes equation class, without
    modifying the original class, for example::

        class ManufacturedNavierStokes(ManufacturedSolution, NavierStokes):
            pass

    The source term is subtracted from the non-linear term returned by
    the :meth:`nonlinear` method of the original class, so the
    projection in its :meth:`rhs` method is applied to the source, as
    it must be for the forced equations, and the :meth:`pressure`
    method returns the pressure of the forced equations.
    """
    def __init__(
            self,
            A=0.5, a=(1.6, 1.8, 2.0), phi=(0.3, 1.1, 2.3),
            B=0.5, b=(1.9, 2.1, 2.3), theta=(0.7, 1.9, 2.9),
            omega=(1.0, 1.3, 1.7), alpha=(0.0, 0.5, 1.0), omega_p=1.1,
            **kwargs):
        """Return a manufactured solution equation object.

        The arguments are the parameters of the manufactured solution
        defined in the module documentation, each a sequence of three
        values, one for each direction, except for the scalars *A*,
        *B* and *omega_p*.  The remaining arguments are passed to the
        constructor of the equation class.
        """
        super().__init__(**kwargs)

        #: The decay ratio of the Fourier coefficients of the slowest
        #: decaying factor in the solution
        self.r = max(c - numpy.sqrt(c*c - 1) for c in (*a, *b))

        x = sympy.symbols("x y z", real=True)
        t = sympy.Symbol("t", real=True)
        F = [A/(a[i] + sympy.cos(x[i] + phi[i])) for i in range(3)]
        G = [B/(b[i] + sympy.cos(x[i] + theta[i])) for i in range(3)]
        g = [1 + sympy.sin(omega[i]*t + alpha[i])/2 for i in range(3)]
        h = 1 + sympy.cos(omega_p*t)/2

        psi = [g[0]*F[1]*F[2], g[1]*F[2]*F[0], g[2]*F[0]*F[1]]
        u = [
            sympy.diff(psi[2], x[1]) - sympy.diff(psi[1], x[2]),
            sympy.diff(psi[0], x[2]) - sympy.diff(psi[2], x[0]),
            sympy.diff(psi[1], x[0]) - sympy.diff(psi[0], x[1]),
            ]
        p = h*G[0]*G[1]*G[2]
        S = [
            sympy.diff(u[i], t)
            + sum(u[j]*sympy.diff(u[i], x[j]) for j in range(3))
            + sympy.diff(p, x[i])
            - self.nu*sum(sympy.diff(u[i], x[j], 2) for j in range(3))
            for i in range(3)
            ]
        #: The divergence of the manufactured velocity (which should
        #: be zero)
        self.divergence = sympy.simplify(
            sum(sympy.diff(u[i], x[i]) for i in range(3))
            )
        # Use common subexpression elimination, since the source term
        # is evaluated at every stage of every time step.
        self._u = sympy.lambdify((*x, t), u, "numpy", cse=True)
        self._p = sympy.lambdify((*x, t), p, "numpy", cse=True)
        self._S = sympy.lambdify((*x, t), S, "numpy", cse=True)

    def exact(self, grid, t):
        """Return the manufactured velocity.

        Return a :class:`~psdns.bases.PhysicalArray` containing the
        manufactured velocity on the grid *grid* at time *t*.
        """
        return PhysicalArray(
            grid, numpy.array(self._u(*numpy.asarray(grid.x), t))
            )

    def exact_pressure(self, grid, t):
        """Return the manufactured pressure.

        Return a :class:`~psdns.bases.PhysicalArray` containing the
        manufactured pressure on the grid *grid* at time *t*.
        """
        return PhysicalArray(
            grid, numpy.array(self._p(*numpy.asarray(grid.x), t))
            )

    def source(self, grid, t):
        """Return the source term.

        Return a :class:`~psdns.bases.PhysicalArray` containing the
        source term on the grid *grid* at time *t*.
        """
        return PhysicalArray(
            grid, numpy.array(self._S(*numpy.asarray(grid.x), t))
            )

    def nonlinear(self, time, uhat, u):
        return super().nonlinear(time, uhat, u) \
            - self.source(uhat.grid, time).to_spectral()


class ManufacturedNavierStokes(ManufacturedSolution, NavierStokes):
    """Manufactured solution for the
    :class:`~psdns.equations.navier_stokes.NavierStokes` class"""


@unittest.skipIf(
    not sympy_loaded,
    "sympy is required for manufactured solutions"
    )
class TestMMS(tests.TestCase):
    r"""Manufactured-solution verification of the Navier-Stokes solver

    The equation class under test is :attr:`equations`, which must be
    created with the :class:`ManufacturedSolution` mixin.  Other
    Navier-Stokes classes can be tested by subclassing this class and
    setting :attr:`equations`.

    The error in the velocity is measured in the retained modes,

    .. math::

        e = \left\| \hat{\boldsymbol{u}} - \hat{\boldsymbol{u}}_m \right\|

    where :math:`\hat{\boldsymbol{u}}_m` is the transform of the
    manufactured solution on the same grid.  This is the error
    generated by the solver.  The total error also includes the
    truncation error of the representation of the manufactured
    solution on the grid, which does not depend on the solver, and
    dominates the total for these cases, so it is reported in the
    plots, but not tested.
    """
    #: The equation class under test
    equations = ManufacturedNavierStokes

    def test_spatial_convergence(self):
        r"""Spatial convergence of the velocity

        Run the manufactured solution with :math:`\nu = 0.05` to
        :math:`t = 1` on grids with :math:`N = 9, 13, \ldots, 33`
        modes, with a time step small enough that the time
        discretization error is negligible.  The error must decrease
        monotonically, and the convergence rate per mode on the two
        finest grids, :math:`\Delta \ln e / \Delta K`, must be within
        10% of the expected :math:`\ln r`.  Typically it is within 2%.
        """
        equations = self.equations(Re=20)
        grids = [
            SpectralGrid(sdims=n, pdims=3*(n+1)//2) for n in range(9, 34, 4)
            ]
        errs = []
        totals = []
        for grid in grids:
            solver = RungeKutta(
                equations=equations,
                ic=equations.exact(grid, 0).to_spectral(),
                dt=0.02,
                tfinal=1.0,
                )
            solver.run()
            exact = equations.exact(grid, solver.time)
            errs.append(
                (solver.uhat - exact.to_spectral()).to_physical().norm()
                )
            totals.append((solver.uhat.to_physical() - exact).norm())
        if MPI.COMM_WORLD.rank != 0:
            return
        # norm() returns the mean square.
        errs = numpy.sqrt(errs)
        totals = numpy.sqrt(totals)
        ns = numpy.array([grid.sdims[0] for grid in grids])
        Ks = (ns-1)//2
        rate = numpy.log(errs[-1]/errs[-2])/(Ks[-1]-Ks[-2])
        expected = numpy.log(equations.r)
        with self.subplots() as (fig, ax):
            ax.semilogy(ns, errs, 'ko', label="Solver (retained modes)")
            ax.semilogy(ns, totals, 'k^', mfc='none', label="Total")
            ax.semilogy(
                ns,
                errs[-1]*equations.r**(Ks-Ks[-1]),
                'r-',
                label=f"Expected, $\\ln r = {expected:.3f}$",
                )
            ax.set_xlabel("Number of modes")
            ax.set_ylabel("Error")
            ax.set_title(f"Observed rate {rate:.3f}")
            ax.legend()
        self.assertTrue(all(numpy.diff(errs) < 0), errs)
        self.assertLess(abs(rate/expected-1), 0.1, f"rate = {rate}")

    def test_temporal_convergence(self):
        r"""Temporal convergence of the velocity

        Run a smoother, faster-varying manufactured solution, with
        :math:`\nu = 0.02`, to :math:`t = 1` on a grid with
        :math:`N = 29`, on which the spatial error is negligible, with
        time steps :math:`\Delta t = 0.1, 0.05, 0.025, 0.0125`.  The
        observed order of accuracy between each pair of time steps must
        be within 5% of 4, the order of the
        :class:`~psdns.integrators.RungeKutta` integrator.  Since the
        source term is time-dependent, this also tests the times at
        which the integrator evaluates the intermediate stages.
        """
        equations = self.equations(
            Re=50,
            a=(3.0, 3.25, 3.5),
            b=(3.1, 3.3, 3.6),
            omega=(4.0, 5.2, 6.8),
            omega_p=4.4,
            )
        grid = SpectralGrid(sdims=29, pdims=45)
        dts = numpy.array([0.1, 0.05, 0.025, 0.0125])
        errs = []
        for dt in dts:
            solver = RungeKutta(
                equations=equations,
                ic=equations.exact(grid, 0).to_spectral(),
                dt=dt,
                tfinal=1.0,
                )
            solver.run()
            exact = equations.exact(grid, solver.time)
            errs.append(
                (solver.uhat - exact.to_spectral()).to_physical().norm()
                )
        if MPI.COMM_WORLD.rank != 0:
            return
        errs = numpy.sqrt(errs)
        orders = numpy.diff(numpy.log(errs))/numpy.diff(numpy.log(dts))
        with self.subplots() as (fig, ax):
            ax.loglog(dts, errs, 'ko', label="Solver")
            ax.loglog(
                dts,
                errs[-1]*(dts/dts[-1])**4,
                'r-',
                label="Fourth order",
                )
            ax.set_xlabel("Time step")
            ax.set_ylabel("Error")
            ax.set_title(
                "Observed orders " + ", ".join(f"{p:.3f}" for p in orders)
                )
            ax.legend()
        for order in orders:
            self.assertLess(abs(order/4-1), 0.05, f"order = {order}")

    def test_pressure(self):
        r"""Spatial convergence of the pressure

        The :meth:`pressure` method of the manufactured solution
        equations should return the manufactured pressure (up to a
        constant, since the pressure is returned with zero mean).
        Compute the pressure for the manufactured velocity at
        :math:`t = 0.4` on grids with :math:`N = 9, 13, \ldots, 33`
        modes.  As for :meth:`test_spatial_convergence`, the error must
        decrease monotonically, with a rate on the two finest grids
        within 10% of :math:`\ln r`.
        """
        equations = self.equations(Re=20)
        grids = [
            SpectralGrid(sdims=n, pdims=3*(n+1)//2) for n in range(9, 34, 4)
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
        ns = numpy.array([grid.sdims[0] for grid in grids])
        Ks = (ns-1)//2
        rate = numpy.log(errs[-1]/errs[-2])/(Ks[-1]-Ks[-2])
        expected = numpy.log(equations.r)
        with self.subplots() as (fig, ax):
            ax.semilogy(ns, errs, 'ko', label="pressure()")
            ax.semilogy(
                ns,
                errs[-1]*equations.r**(Ks-Ks[-1]),
                'r-',
                label=f"Expected, $\\ln r = {expected:.3f}$",
                )
            ax.set_xlabel("Number of modes")
            ax.set_ylabel("Error")
            ax.set_title(f"Observed rate {rate:.3f}")
            ax.legend()
        self.assertTrue(all(numpy.diff(errs) < 0), errs)
        self.assertLess(abs(rate/expected-1), 0.1, f"rate = {rate}")


class ManufacturedRotationalNavierStokes(
        ManufacturedSolution, RotationalNavierStokes):
    """Manufactured solution for the
    :class:`~psdns.equations.navier_stokes.RotationalNavierStokes`
    class"""


class TestMMSRotational(TestMMS):
    r"""Manufactured-solution verification of the rotational form

    The tests of :class:`TestMMS`, for the
    :class:`~psdns.equations.navier_stokes.RotationalNavierStokes`
    class.  The rotational form of the non-linear term differs from
    the convective form by the gradient :math:`\nabla \frac{1}{2} u^2`,
    which the projection removes, so the velocity is the same, but
    :meth:`test_pressure` checks that the static, not the dynamic,
    pressure is returned.
    """
    equations = ManufacturedRotationalNavierStokes
