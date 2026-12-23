.. _Best Practices:

Best Practices
==============

PsDNS can be run in several ways: on a CPU or a GPU, in single or
double precision, and with or without dealiasing.  For the specific
case of incompressible Navier-Stokes, the equations can be evaluated
in the convective or rotational form, and with an explicit or an
integrating-factor time integrator.  This section summarizes how these
choices affect the accuracy and cost of a simulation, based on the
Taylor-Green vortex at :math:`\mathrm{Re} = 400` (as in
:file:`examples/tgv.py`), run to :math:`t = 10`.  The accuracy of the
kinetic energy, the dissipation rate, the palinstrophies :math:`G_2`
and :math:`G_3`, and :math:`H_1` and :math:`H_2`, computed by
:class:`~psdns.diagnostics.StandardDiagnostics`, is measured as the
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
* Use the integrating factor only when the viscous term is stiff: at
  low Reynolds numbers, or on grids much finer than needed to resolve
  the dissipation.

Resolution
----------

The spatial discretization error dominates all the other errors
considered here.  The errors with dealiasing are shown below, from
the simulations on the GPU of :ref:`Cost`.

.. figure:: fig/practices_resolution.*

   The error in each quantity as a function of the number of modes,
   for the Taylor-Green vortex at :math:`\mathrm{Re} = 400`, with
   dealiasing, the rotational form, and :math:`C = 1.5`.  The errors
   in :math:`H_1` and :math:`H_2` are almost the same as those in
   :math:`G_2` and :math:`G_3`.

For :math:`N \ge 127`, the energy errors, and for :math:`N = 191`
the dissipation error, are the round-off error of the single
precision simulations.  The resolution of
:file:`examples/tgv.py`, :math:`N = 63`, gives the dissipation rate to
better than 1%, but :math:`G_3` and :math:`H_2` have errors of 25%.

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
steps.  The stability limit is lower than often assumed, and
decreases with the resolution and the Reynolds number, since the
viscous term, :math:`\nu k_{max}^2 \Delta t`, also contributes:

=======================  =========  ================  ================
:math:`\mathrm{Re}`      :math:`N`  stable at         unstable at
=======================  =========  ================  ================
400                      63         :math:`C = 3.1`
400                      127        :math:`C = 2.42`  :math:`C = 2.86`
400                      191        :math:`C = 1.98`  :math:`C = 2.50`
1600                     191        :math:`C = 1.48`  :math:`C = 2.26`
1600                     255        :math:`C = 1.48`  :math:`C = 2.54`
=======================  =========  ================  ================

(the :math:`\mathrm{Re} = 1600` results are from single precision
runs on the GPU).  So :math:`\Delta t = 0.1`, used in
:file:`examples/tgv.py`, is just stable with :math:`N = 63`, but the
time step must be reduced in proportion to the number of modes, and
somewhat more on fine grids and at high Reynolds numbers.
:math:`C = 1.5` is accurate and stable in all of these cases, though
with little margin at :math:`\mathrm{Re} = 1600`.

Precision
---------

The round-off error in single precision is about :math:`10^{-6}`
relative in all the quantities, growing slowly with the number of
time steps (from :math:`1 \times 10^{-6}` with 200 steps to
:math:`3 \times 10^{-6}` with 1000).  This is much smaller than the
spatial error on any practical grid.  The numpy and torch backends
agree to round-off (:math:`10^{-16}`) in double precision.

The speed-up from single precision depends on the backend (see
:ref:`Cost`).

Dealiasing
----------

For the inviscid Taylor-Green vortex with :math:`N = 31`, the energy
at :math:`t = 4` changes by :math:`4 \times 10^{-11}` with dealiasing
(the time integration error), in either form of the non-linear term.
Without dealiasing, the convective form,
:class:`~psdns.equations.navier_stokes.NavierStokes`, does not
conserve energy: the energy increases by 1%.  The rotational form,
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
integrator treats a diagonal linear term, such as the viscous term,
exactly, which removes its contribution to the stability limit.
Its stability limit is set by the advective term.  It is only worth
using if the viscous term, :math:`\nu k_{max}^2 \Delta t`, is a
significant part of the stability limit of
:class:`~psdns.integrators.RungeKutta`, which, for a fixed Courant
number, is the case on grids which resolve the dissipative scales
very finely, :math:`k_{max} \eta \gtrsim 2` to 3, or at low Reynolds
numbers.  At :math:`\mathrm{Re} = 400`, it is stable up to
:math:`C = 3.15` with :math:`N = 127`, and :math:`C = 3.39` with
:math:`N = 191`, compared to :math:`C = 2.42` and 1.98 for
:class:`~psdns.integrators.RungeKutta`, so, with each at its
stability limit, it is 1.25 to 1.6 times cheaper.  For a fixed
:math:`k_{max} \eta`, :math:`\nu k_{max}^2 \Delta t` decreases as
:math:`\mathrm{Re}^{-1/4}`, so the advantage decreases with the
Reynolds number.  At :math:`\mathrm{Re} = 1600`, with :math:`N = 191`,
it is stable at :math:`C = 2.26`, where
:class:`~psdns.integrators.RungeKutta` diverges, but its time stepping
error there is 35% of the spatial error, and it is unstable at
:math:`C = 2.5`.  With :math:`N = 255`, it is unstable at
:math:`C = 2.54`, as is :class:`~psdns.integrators.RungeKutta`.  So at
this Reynolds number it has no advantage.

.. _Cost:

Cost
----

The figure below shows the error against the cost, the wall time for
a simulation to :math:`t = 10`, for each option on an Apple M4 Pro (14
CPU cores, with the torch backend using its default number of
threads).  It is produced by
:class:`~psdns.tests.test_practices.TestErrorCost`, which accumulates
its results in a file, so the comparison can be repeated, and
extended, on other hardware, or at higher Reynolds numbers with the
corresponding resolutions.  Diagnostics are not included in the
times.  The top row compares the options, run on the GPU (MPS, with
the torch backend in single precision), for :math:`N = 63`, 95, 127,
and 191.  The time step is the largest which gives a whole number of
steps between the diagnostic outputs and a Courant number no more than
the :math:`C` in the legend (for example, :math:`C = 2.58` to 2.97 for
:math:`C = 3`).  The bottom row compares the backends, for the
dealiased rotational form with :math:`C = 1.5`; the CPU times are
measured on 10 time steps, with the errors of the GPU simulations.

.. figure:: fig/practices_error_cost.*

   The error in the dissipation (left) and :math:`G_3` (right)
   against the wall time for the Taylor-Green vortex at
   :math:`\mathrm{Re} = 400`.

The GPU is 9 to 13 times faster than torch on the CPU in double
precision, and 12 to 17 times faster than numpy.  In double precision,
the numpy backend is about 25% slower than torch.  The dealiased
convective form costs 1.3 to 1.7 times as much as the rotational form,
for the same errors.
