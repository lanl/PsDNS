r"""Psuedo-spectral implementations of some useful equations

In PsDNS, equations are represented as class objects that implement a
:meth:`rhs` method.  The :meth:`rhs` method takes two arguments, the
simulation time, *time*, and *uhat*, which is the solution vector,
normally in spectral space expressed as a
:class:`~psdns.bases.SpectralArray`, and it returns the right-hand
side vector.  That is, for the PDE

.. math::

   \frac{\partial}{\partial t} \boldsymbol{U}(t)
   = \boldsymbol{F}[\boldsymbol{U}]

the :meth:`rhs` method takes :math:`\boldsymbol{U}` and returns
:math:`\boldsymbol{F}[\boldsymbol{U}]`.

Since normally only a single equation is needed in a given script,
no equations are imported by default when importing :mod:`psdns`.

Users can also implement their own equations.  The :class:`Equation`
class is provided as a base class for equation classes.

Equations may also implement a :meth:`linear` method, which returns
the coefficients of a diagonal linear operator, :math:`L`, such that
the right-hand side can be written

.. math::

   \boldsymbol{F}[\boldsymbol{U}]
   = L \boldsymbol{U} + \boldsymbol{N}[\boldsymbol{U}]

This is used by integrating-factor integrators, such as
:class:`~psdns.integrators.IntegratingFactorRungeKutta`, which treat
the :math:`L \boldsymbol{U}` term exactly.  The equations do not need
to provide :math:`\boldsymbol{N}` separately: integrators compute it
as :math:`\boldsymbol{F} - L \boldsymbol{U}`, so :meth:`rhs` remains
the only definition of the equations, and any choice of :math:`L`
gives a consistent scheme.  :math:`L` should contain the stiff terms,
typically the viscous terms, and must not depend on time.

The :mod:`~psdns.equations` sub-module also includes some functions
that return initial conditions for certain canonical problems, either
in the form of stand-alone functions, or class methods.
"""
class Equation(object):
    """A generic equation base class."""
    def rhs(self, time, uhat):
        """The :meth:`rhs` needs to be implemented in sub-classes."""
        return NotImplemented

    def linear(self, uhat):
        """Return the diagonal linear operator for the solution *uhat*

        This is optional, and only needed for integrating-factor
        integrators.  It returns an array of the same shape as *uhat*
        containing the diagonal coefficients of the linear operator.
        """
        return NotImplemented

    def _to_json(self):
        return vars(self)
