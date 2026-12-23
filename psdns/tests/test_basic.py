"""Tests of the basic equations

Tests of the equations in :mod:`psdns.equations.basic`: grid
convergence of the wave equation and of Burgers equation, using exact
solutions (see :mod:`~psdns.tests.convergence`).
"""
from mpi4py import MPI

import numpy

from psdns import *
from psdns import backend
from psdns.equations.basic import Wave, Burgers
from psdns.tests.convergence import TestConvergence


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
    

class TestWave(TestConvergence):
    def test_spatial_convergence(self):
        r"""Grid convergence for the wave equation

        Run the wave equation with the solution of :class:`ExactWave`
        for a single time step on grids with :math:`N = 9, 13, \ldots,
        33` modes (:math:`N \le 21` in single precision, since the
        error on finer grids reaches round-off).  The expected rate is
        given by :meth:`ExactWave.rate`.  Typical results are shown in
        :numref:`fig-wave`.  The observed rate is typically within 1% of
        the expected rate.

        .. _fig-wave:

        .. figure:: fig/test_basic.TestWave.test_spatial_convergence.*

            Grid convergence of the wave equation.  The expected rate
            is :math:`\ln r`, where the Fourier coefficients of the
            exact solution decay as :math:`r^{|k|}` (see
            :meth:`ExactWave.rate`).
        """
        equations = ExactWave(c=[1, 1, 1])
        nmax = {'double': 33, 'single': 21}[backend.PRECISION]
        self.spatial_convergence_test(
            equations=equations,
            grids=[
                SpectralGrid(sdims=n, pdims=3*(n+1)//2)
                for n in range(9, nmax+1, 4)
                ],
            integrator_args={'dt': 0.001, 'tfinal': 0.001},
            rate=equations.rate(0.001),
            )

    def test_integrating_factor(self):
        r"""The integrating factor integrates the wave equation exactly

        The wave equation is linear, so with its whole right-hand side,
        :math:`-i \boldsymbol{c} \cdot \boldsymbol{k}`, as the linear
        operator,
        :class:`~psdns.integrators.IntegratingFactorRungeKutta`
        integrates it exactly, for any time step.  Advance the solution
        of :class:`ExactWave` to :math:`t = 1` in a single step, far
        beyond the stability limit of
        :class:`~psdns.integrators.RungeKutta`, and compare to the
        transform of the exact solution.  The modes of the exact
        solution beyond the grid alias differently after a translation,
        so the physical grid is made fine enough (:math:`r^{M-K}
        \approx 10^{-16}`) that this does not affect the comparison.
        The root-mean-square error must be within round-off of the
        root-mean-square of the solution.
        """
        equations = ExactWave(c=[1, 1, 1])
        grid = SpectralGrid(sdims=21, pdims=48)
        solver = IntegratingFactorRungeKutta(
            equations=equations,
            ic=equations.exact(grid, 0).to_spectral(),
            dt=1.0,
            tfinal=1.0,
            linear=-1j*numpy.tensordot(equations.c, grid.k, 1),
            )
        solver.run()
        err = (solver.uhat - equations.exact(grid, 1.0).to_spectral()).norm()
        scale = equations.exact(grid, 1.0).norm()
        if MPI.COMM_WORLD.rank != 0:
            return
        self.assertLess(numpy.sqrt(err), 100*self.eps*numpy.sqrt(scale))


class TestBurgers(TestConvergence):
    def test_spatial_convergence(self):
        r"""Grid convergence for Burgers equation

        Run Burgers equation with the solution of :class:`ExactBurgers`
        to :math:`t = 1` on grids with :math:`N = 5, 7, \ldots, 15`
        modes in the :math:`x` direction (:math:`N \le 9` in single
        precision, since the error on finer grids reaches round-off).
        The solution is one-dimensional, so the smallest odd number of
        points that can be decomposed is used in :math:`y` and
        :math:`z`.  The expected
        rate is given by :meth:`ExactBurgers.rate` at the final time.
        Typical results are shown in :numref:`fig-burgers`.

        .. _fig-burgers:

        .. figure:: fig/test_basic.TestBurgers.test_spatial_convergence.*

           Grid convergence for Burgers equation.  The expected rate
           is :math:`\ln r(t)` at the final time, where the Fourier
           coefficients of the exact solution decay as :math:`r(t)^k`
           (see :meth:`ExactBurgers.rate`).
        """
        equations = ExactBurgers()
        n = MPI.COMM_WORLD.size | 1
        mmax = {'double': 15, 'single': 9}[backend.PRECISION]
        self.spatial_convergence_test(
            equations=equations,
            grids=[
                SpectralGrid(sdims=[m, n, n], pdims=[3*(m+1)//2, n, n])
                for m in range(5, mmax+1, 2)
                ],
            integrator_args={'dt': 0.001, 'tfinal': 1.0},
            rate=equations.rate(1.0),
            )
