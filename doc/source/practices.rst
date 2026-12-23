.. _Best Practices:

Best Practices
==============

PsDNS can be run in several ways: on a CPU or a GPU, in single or
double precision, with or without dealiasing, with the convective or
rotational form of the non-linear term, and with an explicit or an
integrating-factor time integrator.  This section summarizes how
these choices affect the accuracy and cost of a simulation, based on
the Taylor-Green vortex at :math:`\mathrm{Re} = 400` (as in
:file:`examples/tgv.py`), run to :math:`t = 10`.  The accuracy of the
kinetic energy, the dissipation rate, the palinstrophies :math:`G_2`
and :math:`G_3`, and :math:`H_1` and :math:`H_2`, computed by
:class:`~psdns.diagnostics.StandardDiagnostics` is measured as the
maximum over time of the error relative to a reference solution with
:math:`N = 255` modes, normalized by the maximum of the reference
value.  The tests which generate these results, and which can be used
to repeat the comparison on other hardware, are in
:mod:`psdns.tests.test_practices`.

In summary:

* Choose the number of modes for the quantity of interest.  The
  higher moments of the velocity gradient need much more resolution
  than the energy and dissipation.
* Choose the time step from the Courant number,
  :math:`C = u_{max} k_{max} \Delta t \approx 1.5`.
* Use single precision, on a GPU if possible, unless relative errors
  below :math:`10^{-5}` are needed.
* Dealias with the 3/2 rule, and use the rotational form of the
  non-linear term.
* Use the integrating factor only when the viscous term is stiff.

Resolution
----------

The spatial discretization error dominates all the other errors
considered here.  With dealiasing, the errors are

=========  ======  ===========  ===========  ===========  ===========  ===========
:math:`N`  energy  dissipation  :math:`G_2`  :math:`G_3`  :math:`H_1`  :math:`H_2`
=========  ======  ===========  ===========  ===========  ===========  ===========
63         5.0e-4  5.6e-3       4.4e-2       2.5e-1       4.4e-2       2.4e-1
95         1.0e-5  1.5e-4       6.7e-3       7.3e-2       7.1e-3       7.2e-2
127        1.0e-6  9.1e-6       8.5e-4       1.7e-2       8.8e-4       1.7e-2
191        1.2e-6  2.7e-6       2.0e-5       6.6e-4       2.0e-5       6.6e-4
=========  ======  ===========  ===========  ===========  ===========  ===========

(for :math:`N \ge 127`, the energy errors are the round-off error of
the single precision reference).  The resolution of
:file:`examples/tgv.py`, :math:`N = 63`, gives the dissipation rate to
better than 1%, but :math:`G_3` and :math:`H_2` have errors of 25%.
For 2% accuracy in the higher moments, :math:`N = 127` is needed.

Time step
---------

The fourth-order Runge-Kutta integrator,
:class:`~psdns.integrators.RungeKutta`, is limited by the advective
Courant number, :math:`C = u_{max} k_{max} \Delta t`, where
:math:`k_{max} = (N-1)/2`.  For the Taylor-Green vortex,
:math:`u_{max} = 1`.  At :math:`C = 1.5` (:math:`\Delta t = 0.05` for
:math:`N = 63`), the time stepping error is less than 0.2% of the
spatial error in all the quantities, and decreases as
:math:`\Delta t^4`, so there is nothing to be gained from smaller time
steps.  The integration is unstable at about :math:`C = 3`:
:math:`\Delta t = 0.1` (used in :file:`examples/tgv.py`) is just
stable with :math:`N = 63`, but :math:`\Delta t = 0.05` diverges with
:math:`N = 127`.  So the time step must be reduced in proportion to
the number of modes.

Precision
---------

The round-off error in single precision is about :math:`10^{-6}`
relative in all the quantities, growing slowly with the number of
time steps (from :math:`1 \times 10^{-6}` with 200 steps to
:math:`3 \times 10^{-6}` with 1000).  This is much smaller than the
spatial error on any practical grid.  The numpy and torch backends
agree to round-off (:math:`10^{-16}`) in double precision.

The speed-up from single precision depends on the backend (see
:ref:`Cost`): with the torch backend on a CPU it is about 1.6, but
with the numpy backend there is no speed-up.

Dealiasing
----------

It is sometimes assumed that the 3/2 rule, since it acts as a filter,
destroys the energy conservation of the non-linear term.  This is not
the case.  Truncating the non-linear term to the retained modes makes
the scheme a Galerkin method, which conserves energy exactly.  For the
inviscid Taylor-Green vortex with :math:`N = 31`, the energy at
:math:`t = 4` changes by :math:`4 \times 10^{-11}` with dealiasing
(the time integration error), in either form of the non-linear term
(see :class:`~psdns.tests.test_practices.TestEnergyConservation`).
Without dealiasing, the convective form,
:class:`~psdns.equations.navier_stokes.NavierStokes`, does not conserve
energy: the energy increases by 1%.  The rotational form,
:class:`~psdns.equations.navier_stokes.RotationalNavierStokes`,
conserves energy even without dealiasing.

Without dealiasing, the same physical grid holds more modes (for
example, :math:`N = 127` instead of 83 on 128 points), but the
aliasing error falls on the high wavenumbers that dominate
:math:`G_3` and :math:`H_2`.  On a marginal grid, aliasing is much
worse: with :math:`N = 63` on 64 points, the errors in the
dissipation and :math:`H_1` are 6 to 8 times those of the dealiased
simulation with the same number of modes.  On a well resolved grid,
the extra modes make the aliased simulation more accurate on the same
physical grid: with 192 points, :math:`N = 191` without dealiasing
gives :math:`G_3` to 0.4% (convective form) or 1.2% (rotational form),
compared to 1.7% for :math:`N = 127` with dealiasing.  However, the
extra modes are not free.  The spectral operations are done on more
modes, and the time step must be smaller, in proportion to
:math:`k_{max}`.  For a given cost, the dealiased simulations are more
accurate in all of the quantities (see :ref:`Cost`).

With dealiasing, the rotational form,
:class:`~psdns.equations.navier_stokes.RotationalNavierStokes`, gives
the same results as the convective form (to :math:`10^{-15}` in double
precision), since the two differ by a gradient, which is removed by the
projection.  It needs fewer transforms, so it is 20% to 40% cheaper.
Without dealiasing, it is less accurate than the convective form.

Integrating factor
------------------

The :class:`~psdns.integrators.IntegratingFactorRungeKutta`
integrator treats the viscous term exactly, which removes the
viscous limit on the time step.  At :math:`\mathrm{Re} = 400`, the
time step is limited by advection, not viscosity, on adequately
resolved grids, so the integrating factor has no benefit: with
:math:`N = 63`, its error is the same as that of
:class:`~psdns.integrators.RungeKutta` for the same time step (within
a factor of 2 to 4).  It does help on finer grids, where the viscous
term, :math:`\nu k_{max}^2 \Delta t`, is no longer small: with
:math:`N = 127`, it is stable with :math:`\Delta t = 0.05`
(:math:`C = 3.15`) where :class:`~psdns.integrators.RungeKutta`
diverges, with a time stepping error 3% of the spatial error.  It is
essential for low Reynolds number flows, where the viscous term
limits the time step (see
:meth:`~psdns.tests.test_navier_stokes.TestMMSNavierStokes.test_temporal_convergence_integrating_factor`).

.. _Cost:

Cost
----

The cost of each option, measured by
:class:`~psdns.tests.test_practices.TestCost` on an Apple M4 Pro (14
CPU cores, with the torch backend using its default number of
threads), is given below as the wall time for a simulation to
:math:`t = 10`, with the time step for :math:`C = 1.5`.  The errors
are relative to the reference solution.  Dealiased simulations use the
rotational form.  Diagnostics are not included in the times.

=========  =========  ==========  =======  =======  =======  ===========  ===========  ===========
:math:`N`  :math:`M`  form        GPU (s)  CPU (s)  CPU (s)  dissipation  :math:`G_3`  :math:`H_2`
                                  single   single   double
=========  =========  ==========  =======  =======  =======  ===========  ===========  ===========
63         96         rotational  4        22       34       5.6e-3       2.5e-1       2.4e-1
95         144        rotational  17       109      174      1.5e-4       7.3e-2       7.2e-2
127        192        rotational  48       403      591      9.1e-6       1.7e-2       1.7e-2
191        288        rotational  235      2107     3221     2.7e-6       6.6e-4       6.6e-4
63         64         convective  3        13       22       4.8e-2       2.5e-1       5.7e-1
95         96         convective  13       63       109      4.0e-3       1.2e-1       2.1e-1
127        128        convective  32       214      355      4.2e-4       4.7e-2       6.5e-2
191        192        convective  192      1060     1804     6.2e-6       4.0e-3       4.5e-3
127        128        rotational  21       167      267      4.9e-4       1.5e-1       1.2e-1
191        192        rotational  123      879      1361     5.2e-6       1.2e-2       6.9e-3
=========  =========  ==========  =======  =======  =======  ===========  ===========  ===========

The GPU (MPS, with the torch backend in single precision) is 7 to 14
times faster than the CPU in double precision.  In double precision,
the numpy backend is 10% to 25% slower than torch, except on the
smallest grids, and it is no faster in single precision.  The
integrating factor adds 3% to 7% to the cost of a time step.

Interpolating between the dealiased simulations, for the same cost
they are more accurate than the aliased simulations in all the
quantities.  For example, the aliased simulation with :math:`N = 191`
on 192 points in the rotational form costs about half as much as the
dealiased simulation with :math:`N = 191`, but the dealiased
simulations give :math:`G_3` to 0.25% for the same cost, compared to
1.2%.
