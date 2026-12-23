r"""Code verification by the method of manufactured solutions

The method of manufactured solutions [Oberkampf2010]_ verifies a
solver against an exact solution of a modified problem.  Since an
exact solution of a general PDE may be unavailable, instead we modify
the problem by adding a source term.  The source term is chosen so
that the equation is satisfied exactly by an arbitrary smooth field of
our choice.  The advantage of this approach is that the source term
can easily be obtained by plugging in any specified solution and
solving for the residual.  The solver, started from the manufactured
solution, should converge to it under grid and time step refinement,
at the rate expected of the method.

This module provides the parts of the method which do not depend on
the equations in the form of a :class:`ManufacturedSolution` mixin, which adds a
manufactured solution and its source term to an equation class.  The
manufactured fields, and the source term for a specific
set of equations, are defined in a concrete subclass, which inherits
from both :class:`ManufacturedSolution` and the equation class, and is
placed with the tests of those equations (for example,
:class:`~psdns.tests.test_navier_stokes.ManufacturedNavierStokes`).
The equation class itself does not need to know about the manufactured
solution.

The fields and source term are defined symbolically with :mod:`sympy`,
which is required for these tests.  The module attribute
:data:`sympy_loaded` indicates whether it is available, so that tests
can be skipped if it is not.
"""
import numpy
try:
    import sympy
    import sympy.vector
    sympy_loaded = True
except ImportError:
    sympy_loaded = False

from psdns import *


class ManufacturedSolution(object):
    """Add a manufactured solution to an equation class

    This mixin class adds a manufactured solution, and the source term
    which makes it an exact solution, to an equation class, without
    modifying the original class, for example::

        class ManufacturedWave(ManufacturedSolution, Wave):
            def manufactured(self):
                ...

            def source(self, u):
                ...

    Concrete subclasses must define :meth:`manufactured` and
    :meth:`source`, which return the manufactured solution and the
    source term as :mod:`sympy` expressions in the coordinates
    :attr:`x` and the time :attr:`t`.  The source term is added to the
    right-hand side of the equations returned by the :meth:`rhs`
    method of the original class.  It is added as returned by
    :meth:`forcing`, which concrete subclasses can override, for
    example to project the source term onto the space of solutions.
    """
    def __init__(self, **kwargs):
        """Return a manufactured solution equation object.

        The arguments are passed to the constructor of the equation
        class.  The constructor of a concrete subclass should set any
        parameters used by :meth:`manufactured` and :meth:`source`
        before calling this constructor.
        """
        super().__init__(**kwargs)
        #: The coordinate system, a :class:`sympy.vector.CoordSys3D`,
        #: for use with the vector calculus functions of
        #: :mod:`sympy.vector`
        self.coordinates = sympy.vector.CoordSys3D("C")
        #: The coordinates, :mod:`sympy` symbols
        self.x = self.coordinates.base_scalars()
        #: The time, a :mod:`sympy` symbol
        self.t = sympy.Symbol("t", real=True)
        #: The manufactured solution, a list of :mod:`sympy`
        #: expressions (see :meth:`manufactured`)
        self.u = list(self.manufactured())
        self._exact = self.lambdify(self.u)
        self._source = self.lambdify(self.source(self.u))

    def manufactured(self):
        """Return the manufactured solution

        Return the manufactured solution of the equations, a sequence
        of :mod:`sympy` expressions in the coordinates :attr:`x` and the
        time :attr:`t`, one for each component of the solution.  This
        routine must be implemented in each concrete subclass.
        """
        raise NotImplementedError

    def source(self, u):
        """Return the source term

        Return the source term which makes the manufactured solution
        *u*, as returned by :meth:`manufactured`, an exact solution of
        the equations, as a sequence of :mod:`sympy` expressions, one
        for each component of the solution.  This routine must be
        implemented in each concrete subclass.
        """
        raise NotImplementedError

    def lambdify(self, expr):
        """Return a function which evaluates a :mod:`sympy` expression

        Convert *expr*, a :mod:`sympy` expression, or a sequence of
        them, in the coordinates :attr:`x` and the time :attr:`t`, into
        a function which can be evaluated by :meth:`evaluate`.
        """
        # Use common subexpression elimination, since the source term
        # is evaluated at every stage of every time step.
        return sympy.lambdify((*self.x, self.t), expr, "numpy", cse=True)

    def evaluate(self, f, grid, t):
        """Evaluate a function on a grid

        Return a :class:`~psdns.bases.PhysicalArray` containing the
        values of *f*, a function returned by :meth:`lambdify`, on the
        grid *grid* at time *t*.
        """
        return PhysicalArray(
            grid, numpy.array(f(*numpy.asarray(grid.x), t))
            )

    def exact(self, grid, t):
        """Return the manufactured solution

        Return a :class:`~psdns.bases.PhysicalArray` containing the
        manufactured solution on the grid *grid* at time *t*.
        """
        return self.evaluate(self._exact, grid, t)

    def forcing(self, time, grid):
        """Return the forcing

        Return a :class:`~psdns.bases.SpectralArray` containing the
        term which is added to the right-hand side of the equations at
        time *time* on the grid *grid*.  By default, this is the
        transform of the source term (see :meth:`source`).
        """
        return self.evaluate(self._source, grid, time).to_spectral()

    def rhs(self, time, uhat):
        """The modified right-hand side with the source terms"""
        return super().rhs(time, uhat) + self.forcing(time, uhat.grid)
