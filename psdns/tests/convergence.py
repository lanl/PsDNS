r"""Code verification by convergence tests

Code verification is the process of showing the correctness of a
solver by demonstrating that it converges to the exact analytic
solution under grid and time step refinement.  For PsDNS, this
formally needs to be done individually for each combination of
equations and integrator that the user wishes to exercise.  This
module provides sample studies for some basic equations, with standard
schemes.  This partly serves as an integration test for the
psuedo-spectral implementation in the context of a full solver.  It
also can be used as a template from which users can build tests for
other solvers.

The expected rates differ for the two kinds of refinement.  Time
integration schemes converge algebraically, with the error
proportional to :math:`\Delta t^p`, so the rate, the slope of
:math:`\ln e` as a function of :math:`\ln \Delta t`, is the order of
accuracy, :math:`p`, an integer property of the scheme.  Spectral
methods converge exponentially for smooth solutions.  If the Fourier
coefficients of the solution decay as :math:`r^{|k|}`, the error
decreases as :math:`r^K`, where :math:`K` is the highest retained
wavenumber, so the rate, the slope of :math:`\ln e` as a function of
:math:`K`, is :math:`\ln r`.  This is a property of the solution, not
of the method, and is not, in general, an integer.  The expected rate
for each exact solution is derived in its documentation.

This module provides the generic :class:`TestConvergence` base class.
The convergence tests for specific equations are with the other tests
of those equations, for example in :mod:`~psdns.tests.test_basic` and
:mod:`~psdns.tests.test_navier_stokes`.

A more detailed discussion of how to perform code verification is
beyond the scope of this documentations.  For a good discussion, see
[Oberkampf2010]_.
"""
from mpi4py import MPI

import matplotlib.ticker
import numpy
import scipy.optimize

from psdns import *


def power_law(x, a, rate):
    r"""Power law convergence, :math:`\ln e = a + \mathrm{rate} \ln x`

    A fitting form for :meth:`TestConvergence.rate_test`, for algebraic
    convergence, such as that of the time discretization.
    """
    return a + rate*numpy.log(x)


def exponential(x, a, rate):
    r"""Exponential convergence, :math:`\ln e = a + \mathrm{rate} x`

    A fitting form for :meth:`TestConvergence.rate_test`, for spectral
    convergence of the spatial discretization.
    """
    return a + rate*x


class TestConvergence(tests.TestCase):
    """Generic convergence tests

    An abstract base class for convergence tests.  It does not contain
    any tests itself.  Instead, it provides the generic
    :meth:`spatial_convergence_test` and
    :meth:`temporal_convergence_test` methods, which are called by the
    tests in subclasses, such as
    :class:`~psdns.tests.test_basic.TestWave`, for specific equations
    and exact solutions.

    In addition to the interface described in :mod:`~psdns.equations`,
    the *equations* object passed to these methods must include a
    method :meth:`exact` which takes two arguments, a grid and a
    time, and returns the exact solution of the equations at the
    specified grid locations and time.  This exact solution is used
    both to generate the initial conditions, and to compute the error
    in the simulated solution.
    """
    def error(self, equations, grid, integrator_args,
              integrator=RungeKutta):
        """Return the error in a simulation

        Run the *equations* on *grid* using the *integrator* class (by
        default :class:`~psdns.integrators.RungeKutta`), with
        additional arguments *integrator_args*, and return the
        root-mean-square difference between the simulated solution and
        the exact solution at the grid points.  Since the exact
        solution is not truncated to the modes of the grid, this is
        the total error of the simulation.  The error is only returned
        on the root rank (other ranks return ``None``).
        """
        solver = integrator(
            equations=equations,
            ic=equations.exact(grid, 0).to_spectral(),
            **integrator_args,
            )
        solver.run()
        err = (
            solver.uhat.to_physical()
            - equations.exact(grid, solver.time)
            ).norm()
        if MPI.COMM_WORLD.rank == 0:
            # norm() returns the mean square.
            return numpy.sqrt(err)

    def rate_test(
            self, ax, x, errs, expected, skip=0, tolerance=0.05,
            form=power_law):
        r"""Generic convergence rate test

        Fit the logarithm of the errors *errs*, :math:`\ln e`, as a
        function of *x*, by least squares, omitting the first *skip*
        points, which should be the coarsest, from the fit.  The fitting
        form is *form*, a function of *x* and two parameters, an
        additive constant, :math:`a`, and the rate, for example,
        :func:`power_law` (the default) or :func:`exponential`.  The
        observed rate must be within a relative *tolerance* of the
        *expected* rate.

        The fit is to :math:`\ln e`, rather than :math:`e`, so that all
        the points are weighted equally, even though the errors may
        span many orders of magnitude.

        The errors are plotted on the :mod:`matplotlib` axes *ax*, on
        log-log axes, with the points omitted from the fit shown as open
        circles, along with the fitted curve, and a curve with the
        expected rate through the finest point.  The caller can then
        customize the plot, for example, by changing the scale or
        labeling the axes.  The observed rate is returned.
        """
        x = numpy.asarray(x, dtype=float)
        errs = numpy.asarray(errs)
        (a, observed), _ = scipy.optimize.curve_fit(
            form, x[skip:], numpy.log(errs[skip:])
            )
        ax.plot(x[skip:], errs[skip:], 'ko', label="Fitted")
        if skip:
            ax.plot(
                x[:skip], errs[:skip], 'ko', mfc='none', label="Not fitted"
                )
        ax.plot(
            x[skip:],
            numpy.exp(form(x[skip:], a, observed)),
            'r-',
            label=f"Fit, rate {observed:.3f}",
            )
        ax.plot(
            x,
            errs[-1]*numpy.exp(
                form(x, 0, expected) - form(x[-1], 0, expected)
                ),
            'b--',
            label=f"Expected rate {expected:.3f}",
            )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylabel("Error")
        ax.set_title(f"Observed rate {observed:.3f}")
        ax.legend()
        self.assertLess(
            abs(observed/expected - 1), tolerance, f"rate = {observed}"
            )
        return observed

    def spatial_convergence_test(
            self, equations, grids, integrator_args, rate, skip=0,
            tolerance=0.05, integrator=RungeKutta):
        r"""Generic grid convergence test

        Run the *equations* on each grid in the list *grids* with the
        *integrator* (see :meth:`error`) and test the convergence of
        the error.  The
        convergence rate per mode, the slope of :math:`\ln e` as a
        function of :math:`K = (N - 1)/2`, where :math:`N` is the
        number of modes in the first direction, must be within the
        relative *tolerance* of the expected *rate* (see
        :meth:`rate_test`, which also describes *skip*).  For a solution
        with Fourier coefficients that decay as :math:`r^{|k|}`, the
        expected rate is :math:`\ln r`.
        """
        errs = [
            self.error(equations, grid, integrator_args, integrator)
            for grid in grids
            ]
        if MPI.COMM_WORLD.rank != 0:
            return
        K = [(grid.sdims[0] - 1)//2 for grid in grids]
        with self.subplots() as (fig, ax):
            self.rate_test(
                ax, K, errs, rate, skip=skip, tolerance=tolerance,
                form=exponential,
                )
            ax.set_xscale("linear")
            ax.set_xlabel("Maximum wavenumber, $K$")

    def temporal_convergence_test(
            self, equations, grid, dts, tfinal, rate, skip=0,
            tolerance=0.05, integrator=RungeKutta):
        """Generic time step convergence test

        Run the *equations* on *grid*, which should be fine enough that
        the spatial error is negligible, to time *tfinal* with each of
        the time steps in the list *dts*, from the largest to the
        smallest, using the *integrator* (see :meth:`error`).  The
        observed rate, the slope of
        the error as a function of the time step on a log-log scale,
        which is the order of accuracy, must be within the relative
        *tolerance* of the expected *rate* (see :meth:`rate_test`, which
        also describes *skip*).
        """
        errs = [
            self.error(
                equations, grid, {'dt': dt, 'tfinal': tfinal}, integrator
                )
            for dt in dts
            ]
        if MPI.COMM_WORLD.rank != 0:
            return
        with self.subplots() as (fig, ax):
            self.rate_test(
                ax, dts, errs, rate, skip=skip, tolerance=tolerance
                )
            # Label the time steps themselves, rather than powers of ten.
            ax.set_xticks(dts, [f"{dt:.3g}" for dt in dts])
            ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
            ax.set_xlabel("Time step")
