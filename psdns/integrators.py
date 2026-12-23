r"""Time integrators

The top level object in PsDNS is an :class:`Integrator`.  Integrators
take an equation class, and some initial conditions, and numerically
integrate the equations in time.  A typical PsDNS script simply
instantiates a conrete integrator subclass, and then invokes the
:meth:`~Integrator.run` method to run the simulation.

For the remainder of this section, in describing time integration
schemes, we adopt the convention that the PDE we wish to solve can be
written as

.. math::

    \frac{\partial}{\partial t} \boldsymbol{U}(t)
    = \boldsymbol{F}[\boldsymbol{U}]

where :math:`\boldsymbol{U}(t)` is the solution vector, which is discretized
as :math:`u^i`.  The index :math:`i` is the discrete time step,
:math:`t=t^i`, and the discrete vector :math:`u^i` will be of of some
dimension higher than three, corresponding to three space dimensions and
then the dimensionality of the solution vector.
"""
import json
import sys
import time

import numpy


class ExtendableEncoder(json.JSONEncoder):
    """An extended JSON encoder that checks for a _to_json() method for classes."""
    def default(self, obj):
        try:
            return obj._to_json()
        except:
            return super().default(obj)


class Integrator(object):
    """Base class for integrators

    The base class for explicit integrators, which provides
    functionality that is common to all integrators.  Users should not
    instantiate this class directly, as it does not define an acutal
    time advancement scheme.  Instead, use one of the concrete base
    classes.

    Developers should override the :meth:`step` method to implement a
    new time advancement scheme.
    """
    def __init__(self, equations, ic, dt, tfinal, t0=0.0, diagnostics=[]):
        """Initialize an Integrator

        Instantiating an integrator returns an object which will
        integrate the given *equations* from time *t0* to *tfinal* with
        a timestep *dt*.

        The *equations* must be an object that implements a :meth:`rhs`
        method, as described in :mod:`~psdns.equations`.

        The *diagnostics* are a list of objects, typically instances of
        child classes of :class:`~psdns.diagnostics.Diagnostic`, which
        implement a :meth:`~psdns.diagnostics.Diagnostic.diagnostic`
        method, as described in :mod:`~psdns.diagnostics`.

        The *ic* is a :class:`~psdns.bases.SpectralArray` holding the
        initial conditions in spectral space.
        """
        #: The equation object that implements the right-hand side of
        #: the PDE.
        self.equations = equations
        #: The current value of the dependent variable.
        self.uhat = ic
        #: The timestep for the time advancement scheme.
        self.dt = dt
        #: The time at which the simulations should terminate.
        self.tfinal = tfinal
        #: The current value of the simulation time.
        self.time = t0
        #: A list of :class:`~psdns.diagnostics.Diagnostic` objects to
        #: produce diagnostics output for the current simulation.
        self.diagnostics_list = diagnostics

    def diagnostics(self):
        """Run the diagnostics for the current time step.
        """
        for diagnostic in self.diagnostics_list:
            diagnostic(self.time, self.equations, self.uhat)

    def run(self):
        """Run a simulation to completion.

        Advance the timestep repeatedly, performing diagnostic output at
        each step, until the simulation time reaches :attr:`tfinal`.
        """
        self.diagnostics()
        time0 = time.perf_counter()
        ptime0 = time.process_time()
        while self.time < self.tfinal - 1e-8:
            self.step()
            self.diagnostics()
        self.total_wall_time = self.uhat.grid.comm.reduce(
            time.perf_counter() - time0
            )
        self.total_proc_time = self.uhat.grid.comm.reduce(
            time.process_time() - ptime0
            )
        
    def step(self):
        """Advance a single timestep.
        """
        raise NotImplementedError

    def print_statistics(self):
        """Print the run statistics.
        """
        if self.uhat.grid.comm.rank == 0:
            print(
                "Total wall time = ", self.total_wall_time,
                "\nTotal process time = ", self.total_proc_time,
                file=sys.stderr
                )

    def _to_json(self):
        return {
            'dt': self.dt,
            'time': self.time,
            'tfinal': self.tfinal,
            'total_wall_time': self.total_wall_time,
            'total_proc_time': self.total_proc_time,
            'equations': self.equations,
            }

    def json(self, filename="case.json"):
        """Save state to JSON file.

        Writes the key state information to *filename* in JSON format for reading by
        post-processing tools.
        """
        if self.uhat.grid.comm.rank == 0:
            with open(filename, "w") as fp:
                json.dump(
                    (self, self.uhat.grid),
                    fp,
                    cls=ExtendableEncoder,
                    indent="  ",
                    )


class Reader(Integrator):
    """Reads data for post processing.

    This is a dummy integrator that does not actually advance the
    timesteps.  Instead it inputs a new dump file at each step and
    then passes the results to the specified diagnostics.  This is
    useful for creating post-processing scripts.
    """
    def __init__(self, equations=lambda uhat: uhat, filename="data{:04g}", *args, **kwargs):
        super().__init__(equations, *args, **kwargs)
        self.filename = filename

    def run(self):
        self.read()
        super().run()
        
    def step(self):
        self.time += self.dt
        self.read()

    def read(self):
        self.uhat.read_checkpoint(self.filename.format(self.time))
        self.equations(self.uhat)

    
class Euler(Integrator):
    """Forward Euler integrator."""
    def step(self):
        r"""Perform a single forward-Euler step.

        The :class:`Euler` integrator implements the forward Euler time
        advancement scheme,

        .. math::

            u^{n+1} = u^n + \Delta t F[u^n]
        """
        self.uhat += self.dt*self.equations.rhs(self.time, self.uhat)
        self.time += self.dt


class ImplicitEuler(Integrator):
    """Implicit-Euler with fixed point iteration.

    The backward-Euler scheme is a first-order in time implicit method
    that is chosen for its stability properties.  The implicit solve is
    performed using an iterative relaxation scheme.
    """

    def __init__(
            self, alpha=0.5, niter=100, tol=1e-6,
            resfile="residual.dat", **kwargs):
        r"""Return an :class:`ImplicitEuler` integrator.

        The integrator returned will use a relaxation factor of
        *alpha*.  Iteration will terminate when the residual is less
        than *tol* or after *niter* iteration loops.

        Residual information will be dumped to *resfile*.

        The remaining arguments are the same as for
        :class:`Integrator`.
        """
        super().__init__(**kwargs)
        #: The relaxation factor.
        self.alpha = alpha
        #: The maximum number of iteration loops.
        self.niter = niter
        #: The tolerance for the iteration residual.
        self.tol = tol
        self.uhat0 = self.uhat.copy()
        self.resfile = open(resfile, 'w')

    def __del__(self):
        self.resfile.close()

    def step(self):
        r"""Advance one backward-Euler time step.

        An implementation of the implicit Euler method, which uses a
        fixed-point iteration with a relaxation factor.  The backward,
        or implicit, Euler scheme is

        .. math::
            u^{n+1} = u^n + \Delta t F[u^{n+1}]

        This is implemented as an iteration loop,

        .. math::

            u_{0} = u^n

            u^* = u^n + \Delta t F[u_i]

            u_{i+1} = \alpha u^* + ( 1 - \alpha ) u_i

        where the subscript index :math:`i` is the iteration step, and the loop
        terminates when the residual
        :math:`\left|| u^* - u^n \right||_2` is smaller than :attr:`niter`.

        This can be re-written in delta form, by defining
        :math:`\Delta u^* = u^* - u^n`, and writing

        .. math::

           \Delta u^* = u^n - u_{i} + \Delta t F[u_i]

           u_{i+1} = u_i + \alpha \Delta u^*
        """
        self.resfile.write("# Time = {}\n".format(self.time))
        self.uhat0[...] = self.uhat
        self.time += self.dt
        for i in range(self.niter):
            dU = self.uhat0 - self.uhat + \
              self.dt*self.equations.rhs(self.time, self.uhat)
            self.uhat += self.alpha*dU
            res = numpy.sqrt(self.uhat.grid.comm.bcast(dU.norm(), root=0))
            if self.uhat.grid.comm.rank == 0:
                self.resfile.write("{} {}\n".format(i, res))
                self.resfile.flush()
            if res < self.tol:
                break
        if self.uhat.grid.comm.rank == 0:
            self.resfile.write("\n\n")


class RungeKutta(Integrator):
    """An Runge-Kutta integrator

    This version of the Runge-Kutta method is that implemented by the
    `spectralDNS <https://github.com/spectralDNS/spectralDNS>`_
    package.  It is neither the full arbitrary Runge-Kutta, nor least
    memory optimized version.  I believe that with the default
    coefficient settings, it is intended to be a reduced memory
    equivalent of the standard fourth-order Runge-Kutta.
    """
    def __init__(
            self,
            a=[1/6, 1/3, 1/3, 1/6],
            b=[1/2, 1/2, 1, 0],
            c=[0, 1/2, 1/2, 1],
            **kwargs):
        """Return a RungeKutta integrator.

        Returns an ``N`` step integrator, where ``N == len(a)`` and
        *a* and *b* are the weights for the integrator and accumulator,
        respectively.

        The remainging arguments are the same as for :class:`Integrator`.
        """
        super().__init__(**kwargs)
        #: Coefficients of the integrator
        self.a = a
        #: Coefficients of the accumulator (This must be of the same length
        #: as :attr:`a`.  The last, and only the last, element must be
        #: zero.)
        self.b = b
        #: Coefficients for the time levels.
        self.c = c
        #: First intermediate storage array
        self.uhat0 = self.uhat.copy()
        #: Second intermediate storage array
        self.uhat1 = self.uhat.copy()

    def step(self):
        r"""Advance one Runge-Kutta time step.

        The method is (in psuedo-code):

        .. code-block:: python

          U[0] := U
          U[1] := U
          for i in [0, ... N]
            U := U[0] + b[i] dt F(U)
            U1[1] := U[1] + a[i] dt F(U)
          U = U[1]

        N is the number of sub-steps, and is determined by the length
        of :attr:`a`.

        The right-hand side of each sub-step is evaluated at the time
        ``t + c[i] dt``, so time-dependent terms, such as a forcing, are
        evaluated at the correct intermediate times.
        """
        self.uhat1[...] = self.uhat0[...] = self.uhat
        for a, b, c in zip(self.a, self.b, self.c):
            self.dU = self.equations.rhs(self.time+c*self.dt, self.uhat)
            if b:
                self.uhat[...] = self.uhat0 + b*self.dt*self.dU
            self.uhat1 += a*self.dt*self.dU
        self.uhat[...] = self.uhat1
        self.time += self.dt


class IntegratingFactorRungeKutta(RungeKutta):
    r"""A Runge-Kutta integrator with an integrating factor

    For equations with a stiff linear term, such as the viscous term of
    the Navier-Stokes equations,

    .. math::

        \frac{\partial \boldsymbol{U}}{\partial t}
        = L \boldsymbol{U} + \boldsymbol{N}[\boldsymbol{U}]

    where :math:`L` is diagonal, the time step of an explicit
    integrator is limited by the stability of the linear term.  The
    integrating factor :math:`e^{-Lt}` transforms the equations to

    .. math::

        \frac{\partial}{\partial t} \left( e^{-Lt} \boldsymbol{U} \right)
        = e^{-Lt} \boldsymbol{N}[\boldsymbol{U}]

    so the linear term is integrated exactly, and the stability limit
    is that of the remaining terms.  This class applies the Runge-Kutta
    method of :class:`RungeKutta`, with the same coefficients, to the
    transformed equations (a Lawson method).  With the default
    coefficients, this is the fourth-order integrating-factor
    Runge-Kutta method (IFRK4).

    The coefficients of :math:`L` are passed to the integrator, so the
    equations need no changes to be used with it.  The term
    :math:`\boldsymbol{N}` is computed as the difference between the
    value returned by the :meth:`rhs` method of the equations and
    :math:`L \boldsymbol{U}`, so the equations do not need to be split,
    and any diagonal :math:`L` gives a consistent method.  For example,
    for the :class:`~psdns.equations.navier_stokes.NavierStokes`
    equations without scalars, the viscous operator is::

        solver = IntegratingFactorRungeKutta(
            equations=equations,
            linear=-equations.nu*grid.k2,
            ...
            )

    :math:`L` should contain the stiff terms, typically the viscous
    terms, and must not depend on time.

    .. warning::

        This integrator is mainly for testing purposes.  Since the
        linear term is added to and subtracted from the right-hand
        side, the implementation performs unnecessary additional
        operations.  For performance, a proper implementation would
        use a modified version of the equation class that does not
        include the linear term in the
        :meth:`~psdns.equations.Equation.rhs` routine, and a
        correspondingly modified integrator.
    """
    def __init__(self, linear, **kwargs):
        """Return an integrating-factor Runge-Kutta integrator.

        *linear* is an array of the diagonal coefficients of the linear
        operator, :math:`L`, which must broadcast to the shape of the
        solution.  The other arguments are the same as for
        :class:`RungeKutta`.  The stage times *c* must satisfy
        ``c[i+1] == b[i]``, which is the case for the default
        coefficients.
        """
        super().__init__(**kwargs)
        if any(c != b for c, b in zip(self.c[1:], self.b)):
            raise ValueError(
                "IntegratingFactorRungeKutta requires c[i+1] == b[i]"
                )
        #: The coefficients of the linear operator
        self.L = linear
        self._factors = {}

    def factor(self, tau):
        r"""Return the integrating factor, :math:`e^{L \tau}`

        The factors are cached, since only a few values of *tau* are
        used for a given time step.
        """
        if tau not in self._factors:
            self._factors[tau] = numpy.exp(self.L*tau)
        return self._factors[tau]

    def step(self):
        r"""Advance one integrating-factor Runge-Kutta time step.

        In terms of the stage values :math:`U_i` and right-hand sides
        :math:`N_i = F(U_i) - L U_i`, the method is

        .. math::

            U_{i+1} & = e^{b_i L \Delta t} U^n
                + b_i \Delta t e^{(b_i - c_i) L \Delta t} N_i \\
            U^{n+1} & = e^{L \Delta t} U^n
                + \Delta t \sum_i a_i e^{(1 - c_i) L \Delta t} N_i

        Only factors with non-negative exponents of :math:`L \Delta t`
        appear, so the factors decay for a dissipative :math:`L`, and
        cannot overflow.
        """
        dt = self.dt
        self.uhat0[...] = self.uhat
        self.uhat1[...] = self.factor(dt)*self.uhat0
        for a, b, c in zip(self.a, self.b, self.c):
            self.dU = self.equations.rhs(self.time+c*dt, self.uhat) \
                - self.L*self.uhat
            if b:
                self.uhat[...] = self.factor(b*dt)*self.uhat0 \
                    + b*dt*self.factor((b-c)*dt)*self.dU
            self.uhat1 += a*dt*self.factor((1-c)*dt)*self.dU
        self.uhat[...] = self.uhat1
        self.time += self.dt
