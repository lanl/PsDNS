"""Code verificcation tests

Code verification is the process of showing the correctness of a
solver by demonstrating that it converges to the exact analytic
solution under grid and time step refinement.  For PsDNS, this
formally needs to be done individually for each combination of
equations and integrator.  This module provides sample studies for
some basic equations, with standard schemes.  This partly serves as an
integration test for the psuedo-spectral implementation in the context
of a full solver.  It also can be used as a template from which users
can build tests for other solvers.

A more detailed discussion of how to perform code verification is
beyond the scope of this documentations.  For a good discussion, see
[Oberkampf2010]_.
"""
from mpi4py import MPI

import numpy
import scipy.optimize

from psdns import *
from psdns.equations.basic import Wave, Burgers


class ExactWave(Wave):
    a = (1.5, 1.7, 2.0)
    phi = (0.3, 1.1, 2.3)

    def exact(self, grid, t):
        r"""An exact solution to be used for testing purposes

        Potentially any function can be used as a solution for the
        wave equation.  For purposes of code verification, we wish to
        use a solution which is periodic, mathematically simple,
        :math:`C^\infty`, and has spectral content at all wave
        numbers.  We chose

        .. math::

            f(\boldsymbol{\eta})
            = \prod_{i=1}^3 \frac{1}{a_i + \cos(\eta_i + \phi_i)}

        where :math:`\boldsymbol{\eta} = \boldsymbol{x} - \boldsymbol{c} t`,
        with different parameters :math:`a_i > 1` and :math:`\phi_i` in
        each direction.
        """
        eta = grid.x - self.c[:, numpy.newaxis, numpy.newaxis, numpy.newaxis]*t
        u = 1/(self.a[0] + numpy.cos(eta[0] + self.phi[0])) \
            / (self.a[1] + numpy.cos(eta[1] + self.phi[1])) \
            / (self.a[2] + numpy.cos(eta[2] + self.phi[2]))
        return PhysicalArray(grid, u)

    def rate(self, t):
        r"""The expected spatial convergence rate

        The Fourier series of each factor of the exact solution is

        .. math::

            \frac{1}{a + \cos s}
            = \frac{1}{\sqrt{a^2 - 1}}
              \left[ 1 + 2 \sum_{k=1}^\infty (-r)^k \cos k s \right],
            \quad r = a - \sqrt{a^2 - 1}

        so the Fourier coefficients decay geometrically, as
        :math:`r^{|k|}`.  The wave equation translates the solution
        without changing the magnitude of its Fourier coefficients, and
        the spectral discretization is exact for the retained modes, so
        the error is the truncation of these series, and decreases as
        :math:`r^K`, where :math:`K` is the highest retained mode.  The
        expected rate, :math:`\ln r`, is set by the slowest decaying
        factor, with the smallest :math:`a_i`.  It does not depend on
        the time *t*.
        """
        a = min(self.a)
        return numpy.log(a - numpy.sqrt(a*a - 1))


class ExactBurgers(Burgers):
    A = 2
    
    def exact(self, grid, t):
        r"""An exact solution for testing purposes

        Utilizing the Cole-Hopf transformation, we pick a solution of the
        Burgers equation such that

        .. math::

            u = - \frac{2 \nu}{\phi} \frac{\partial \phi}{\partial x}

        where :math:`\phi` is a solution to the diffusion equation,

        .. math::

            \frac{\partial \phi}{\partial t}
            = \nu \frac{\partial^2 \phi}{\partial x^2}

        We could pick any solution to this equation, but we want one that
        is simple and periodic, so we choose

        .. math::

            \phi = A + \exp - \nu t \cos x

        or

        .. math::

            u = \frac{2 \nu}{A \exp \nu t + \cos x} \sin x
        """
        return PhysicalArray(
            grid,
            2*self.nu*numpy.sin(grid.x[0])
            / (self.A*numpy.exp(self.nu*t)+numpy.cos(grid.x[0])),
            )

    def rate(self, t):
        r"""The expected spatial convergence rate at time *t*

        With :math:`a(t) = A \exp \nu t`, and using

        .. math::

            a + \cos x = \frac{1}{2r} \left( 1 + r e^{ix} \right)
                                       \left( 1 + r e^{-ix} \right),
            \quad r = a - \sqrt{a^2 - 1}

        the logarithm of :math:`\phi` is

        .. math::

            \ln \left( a + \cos x \right)
            = - \ln 2r + 2 \sum_{k=1}^\infty
              \frac{(-1)^{k+1}}{k} r^k \cos k x

        so the Fourier series of the exact solution is

        .. math::

            u = - 2 \nu \frac{\partial}{\partial x} \ln \phi
              = 4 \nu \sum_{k=1}^\infty (-1)^{k+1} r(t)^k \sin k x

        The Fourier coefficients decay geometrically, as
        :math:`r(t)^k`, but :math:`r` decreases in time, as viscosity
        smooths the solution (for the default :math:`A = 2` and
        :math:`\nu = 1`, from 0.268 at :math:`t = 0` to 0.093 at
        :math:`t = 1`).  The error at time *t* is dominated by the
        truncation of the exact solution at that time: errors in the
        high modes generated earlier, when the solution was less
        smooth, are damped by viscosity, as :math:`\exp(- \nu k^2 t)`.
        So the expected rate is :math:`\ln r(t)`, at the final time.
        This was confirmed numerically: on grids with :math:`N = 5` to
        :math:`21` modes, the observed rate at :math:`t = 1` converges
        to :math:`-2.3778`, against :math:`\ln r(1) = -2.3777` (and
        :math:`\ln r(0) = -1.317`), and the truncation error of the
        exact solution is more than 99% of the total error for
        :math:`N \ge 9`.
        """
        a = self.A*numpy.exp(self.nu*t)
        return numpy.log(a - numpy.sqrt(a*a - 1))
    

class TestConvergence(tests.TestCase):
    """Generic convergence tests

    An abstract base class for convergence tests.  It does not contain
    any tests itself.  Instead, it provides the generic
    :meth:`spatial_convergence_test` and
    :meth:`temporal_convergence_test` methods, which are called by the
    tests in subclasses, such as :class:`TestWave` and
    :class:`TestBurgers`, for specific equations and exact solutions.

    In addition to the interface described in :mod:`~psdns.equations`,
    the *equations* object passed to these methods must include a
    method :meth:`exact` which takes two arguments, a grid and a
    time, and returns the exact solution of the equations at the
    specified grid locations and time.  This exact solution is used
    both to generate the initial conditions, and to compute the error
    in the simulated solution.
    """
    def error(self, equations, grid, solver_args, integrator=RungeKutta):
        """Return the error in a simulation

        Run the *equations* on *grid* using the *integrator* class
        (by default :class:`~psdns.integrators.RungeKutta`), with
        additional arguments *solver_args*, and return the
        root-mean-square difference between the simulated solution and
        the exact solution at the grid points.  Since the exact
        solution is not truncated to the modes of the grid, this is
        the total error of the simulation.  The error is only returned
        on the root rank (other ranks return ``None``).
        """
        solver = integrator(
            equations=equations,
            ic=equations.exact(grid, 0).to_spectral(),
            **solver_args,
            )
        solver.run()
        err = (
            solver.uhat.to_physical()
            - equations.exact(grid, solver.time)
            ).norm()
        if MPI.COMM_WORLD.rank == 0:
            # norm() returns the mean square.
            return numpy.sqrt(err)

    def spatial_convergence_test(
            self, equations, grids, solver_args, rate,
            integrator=RungeKutta):
        r"""Generic grid convergence test

        Run the *equations* on each grid in the list *grids* with the
        *integrator* (see :meth:`error`) and test the convergence of the
        error.

        The error must decrease monotonically, and the convergence rate
        per mode on the two finest grids, :math:`\Delta \ln e / \Delta
        K`, where :math:`K = (N - 1)/2` and :math:`N` is the number of
        modes in the first direction, must be within 10% of the
        expected *rate*.  For a solution with Fourier coefficients that
        decay as :math:`r^{|k|}`, the expected rate is :math:`\ln r`.
        """
        errs = [
            self.error(equations, grid, solver_args, integrator)
            for grid in grids
            ]
        if MPI.COMM_WORLD.rank != 0:
            return
        ns = numpy.array([grid.sdims[0] for grid in grids])
        Ks = (ns-1)//2
        observed = numpy.log(errs[-1]/errs[-2])/(Ks[-1]-Ks[-2])
        with self.subplots() as (fig, ax):
            ax.semilogy(ns, errs, 'ko', label="Error")
            ax.semilogy(
                ns,
                errs[-1]*numpy.exp(rate*(Ks-Ks[-1])),
                'r-',
                label=f"Expected rate {rate:.3f}",
                )
            ax.set_xlabel("Number of modes")
            ax.set_ylabel("Error")
            ax.set_title(f"Observed rate {observed:.3f}")
            ax.legend()
        self.assertTrue(all(numpy.diff(errs) < 0), errs)
        self.assertLess(abs(observed/rate-1), 0.1, f"rate = {observed}")

    def temporal_convergence_test(
            self, equations, grid, dts, tfinal, order,
            integrator=RungeKutta):
        """Generic time step convergence test

        Run the *equations* on *grid*, which should be fine enough that
        the spatial error is negligible, to time *tfinal* with each of
        the time steps in the list *dts*, using the *integrator* (see
        :meth:`error`).  The
        observed order of accuracy between each pair of time steps must
        be within 5% of *order*.
        """
        errs = [
            self.error(
                equations, grid, {'dt': dt, 'tfinal': tfinal}, integrator
                )
            for dt in dts
            ]
        if MPI.COMM_WORLD.rank != 0:
            return
        dts = numpy.asarray(dts)
        orders = numpy.diff(numpy.log(errs))/numpy.diff(numpy.log(dts))
        with self.subplots() as (fig, ax):
            ax.loglog(dts, errs, 'ko', label="Error")
            ax.loglog(
                dts,
                errs[-1]*(dts/dts[-1])**order,
                'r-',
                label=f"Order {order}",
                )
            ax.set_xlabel("Time step")
            ax.set_ylabel("Error")
            ax.set_title(
                "Observed orders " + ", ".join(f"{p:.3f}" for p in orders)
                )
            ax.legend()
        for p in orders:
            self.assertLess(abs(p/order-1), 0.05, f"order = {p}")


class TestWave(TestConvergence):
    def test_spatial_convergence(self):
        r"""Grid convergence for the wave equation

        Run the wave equation with the solution of :class:`ExactWave`
        for a single time step on grids with :math:`N = 9, 13, \ldots,
        33` modes.  The expected rate is given by
        :meth:`ExactWave.rate`.  Typical results are shown in
        :numref:`fig-wave`.  The observed rate is typically within
        0.1% of the expected rate.

        .. _fig-wave:

        .. figure:: fig/test_convergence.TestWave.test_spatial_convergence.png

            Grid convergence of the wave equation
        """
        equations = ExactWave(c=[1, 1, 1])
        self.spatial_convergence_test(
            equations=equations,
            grids=[
                SpectralGrid(sdims=n, pdims=3*(n+1)//2)
                for n in range(9, 34, 4)
                ],
            solver_args={'dt': 0.001, 'tfinal': 0.001},
            rate=equations.rate(0.001),
            )

    def test_integrating_factor(self):
        """The integrating factor integrates the wave equation exactly

        The wave equation is linear, and its whole right-hand side is
        returned by :meth:`~psdns.equations.basic.Wave.linear`, so
        :class:`~psdns.integrators.IntegratingFactorRungeKutta`
        integrates it exactly, for any time step.  Advance the solution
        of :class:`ExactWave` to :math:`t = 1` in a single step, far
        beyond the stability limit of
        :class:`~psdns.integrators.RungeKutta`, and compare to the
        transform of the exact solution.  The modes of the exact
        solution beyond the grid alias differently after a translation,
        so the physical grid is made fine enough (:math:`r^{M-K}
        \approx 10^{-16}`) that this does not affect the comparison.
        """
        equations = ExactWave(c=[1, 1, 1])
        grid = SpectralGrid(sdims=21, pdims=48)
        solver = IntegratingFactorRungeKutta(
            equations=equations,
            ic=equations.exact(grid, 0).to_spectral(),
            dt=1.0,
            tfinal=1.0,
            )
        solver.run()
        err = (solver.uhat - equations.exact(grid, 1.0).to_spectral()).norm()
        if MPI.COMM_WORLD.rank != 0:
            return
        self.assertLess(numpy.sqrt(err), 1e-13)


class TestBurgers(TestConvergence):
    def test_spatial_convergence(self):
        r"""Grid convergence for Burgers equation

        Run Burgers equation with the solution of :class:`ExactBurgers`
        to :math:`t = 1` on grids with :math:`N = 5, 7, \ldots, 15`
        modes in the :math:`x` direction.  The solution is
        one-dimensional, so the smallest odd number of points that can
        be decomposed is used in :math:`y` and :math:`z`.  The expected
        rate is given by :meth:`ExactBurgers.rate` at the final time.
        Typical results are shown in :numref:`fig-burgers`.

        .. _fig-burgers:

        .. figure:: fig/test_convergence.TestBurgers.test_spatial_convergence.png

           Grid convergence for Burgers equation
        """
        equations = ExactBurgers()
        n = MPI.COMM_WORLD.size | 1
        self.spatial_convergence_test(
            equations=equations,
            grids=[
                SpectralGrid(sdims=[m, n, n], pdims=[3*(m+1)//2, n, n])
                for m in range(5, 16, 2)
                ],
            solver_args={'dt': 0.001, 'tfinal': 1.0},
            rate=equations.rate(1.0),
            )
