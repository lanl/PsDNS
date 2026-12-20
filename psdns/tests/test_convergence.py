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
    A = 0.9
    
    def exact(self, grid, t):
        r"""An exact solution to be used for testing purposes

        Potentially any function can be used as a solution for the
        wave equation.  For purposes of code verification, we wish to
        use a solution which is periodic, mathematically simple,
        :math:`C^\infty`, and has spectral content at all wave
        numbers.  We chose

        .. math::

            f(x, y, z) = \frac{\sin(x)}{2+\cos(x)}
        """
        eta = grid.x - self.c[:, numpy.newaxis, numpy.newaxis, numpy.newaxis]*t
        #u = 1/(1+self.A*numpy.sin(eta[0])*numpy.sin(eta[1])*numpy.sin(eta[2]))
        u = numpy.cos(6*eta[0])
        return PhysicalArray(grid, u)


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
    def error(self, equations, grid, solver_args):
        """Return the error in a simulation

        Run the *equations* on *grid* using a
        :class:`~psdns.integrators.RungeKutta` integrator, with
        additional arguments *solver_args*, and return the
        root-mean-square difference between the simulated solution and
        the exact solution at the grid points.  Since the exact
        solution is not truncated to the modes of the grid, this is
        the total error of the simulation.  The error is only returned
        on the root rank (other ranks return ``None``).
        """
        solver = RungeKutta(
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

    def spatial_convergence_test(self, equations, grids, solver_args, rate=None):
        r"""Generic grid convergence test

        Run the *equations* on each grid in the list *grids* (see
        :meth:`error`) and test the convergence of the error.

        If the expected *rate* is given, the error must decrease
        monotonically, and the convergence rate per mode on the two
        finest grids, :math:`\Delta \ln e / \Delta K`, where :math:`K =
        (N - 1)/2` and :math:`N` is the number of modes in the first
        direction, must be within 10% of *rate*.  For a solution with
        Fourier coefficients that decay as :math:`r^{|k|}`, the
        expected rate is :math:`\ln r`.  If *rate* is not given, the
        slope of a least squares fit of :math:`\ln e` versus the log of
        the number of grid points must be less than -1.
        """
        errs = [self.error(equations, grid, solver_args) for grid in grids]
        if MPI.COMM_WORLD.rank != 0:
            return
        if rate is None:
            ns = [grid.pdims[0] for grid in grids]
            fit = numpy.poly1d(
                numpy.polyfit(numpy.log(ns), numpy.log(errs), 1)
                )
            with self.subplots() as (fig, ax):
                ax.loglog(
                    ns,
                    errs,
                    'ko',
                    )
                ax.plot(
                    ns,
                    numpy.exp(fit(numpy.log(ns))),
                    'r-',
                    label=f"p={fit.coeffs[0]:0.2g}",
                    )
                ax.set_xlabel("Number of points")
                ax.set_ylabel("Error")
                ax.legend()
            self.assertLess(fit.coeffs[0], -1)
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

    def temporal_convergence_test(self, equations, grid, dts, tfinal, order):
        """Generic time step convergence test

        Run the *equations* on *grid*, which should be fine enough that
        the spatial error is negligible, to time *tfinal* with each of
        the time steps in the list *dts* (see :meth:`error`).  The
        observed order of accuracy between each pair of time steps must
        be within 5% of *order*.
        """
        errs = [
            self.error(equations, grid, {'dt': dt, 'tfinal': tfinal})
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
        """Grid convergence for the wave equation

        Typical results for the grid convergence of the wave equation
        are shown in :numref:`fig-wave`.  Note that the convergence rate
        is absurdly high compared to a standard finite-difference or
        finite-volume scheme.  The developers are not aware of a
        theoretical estimate for how the convergence of a spectral
        scheme should behave.  The roll-off for very fine grids is
        presumably due to reaching the level of round-off error.

        .. _fig-wave:

        .. figure:: fig/test_convergence.TestWave.test_spatial_convergence.png

            Grid convergence of the wave equation
        """
        self.spatial_convergence_test(
            equations=ExactWave(c=[1, 1, 1]),
            grids=[SpectralGrid(sdims=2**n-1, pdims=2**n) for n in range(3, 9)],
            solver_args={'dt': 0.001, 'tfinal': 0.001},
            )


class TestBurgers(TestConvergence):
    def test_spatial_convergence(self):
        """Grid convergence for Burgers equation

        Typical results for the grid convergence of Burgers equation
        are shown in :numref:`fig-burgers`.  The results are very
        similar to those seen for :meth:`TestWave.test_spatial_convergence`.

        .. _fig-burgers:

        .. figure:: fig/test_convergence.TestBurgers.test_spatial_convergence.png

           Grid convergence for Burgers equation
        """
        self.spatial_convergence_test(
            equations=ExactBurgers(),
            grids=[SpectralGrid(sdims=2**n-1, pdims=2**n) for n in range(3, 7)],
            solver_args={'dt': 0.001, 'tfinal': 1.0},
            )
