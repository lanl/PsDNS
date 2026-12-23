r"""Comparison of ways to run the Navier-Stokes solver

PsDNS can be run on different backends (CPU or GPU), in single or
double precision, with or without dealiasing, and with different time
integrators.  This module compares these options for the Taylor-Green
vortex at :math:`\mathrm{Re} = 400`, in terms of the accuracy of
integral quantities and the cost of obtaining it.  The results are
summarized in :ref:`Best Practices`.

The quantities compared are computed by
:class:`~psdns.diagnostics.StandardDiagnostics`: the kinetic energy
(``tke``), the dissipation rate (``dissipation``), the palinstrophy
:math:`G_2` (``G``) and the generalized palinstrophy :math:`G_3`
(``G3``), and :math:`H_1` (``H``) and :math:`H_2` (``H2``) (see
:meth:`~psdns.diagnostics.StandardDiagnostics.H`).  The error in each is
the maximum over time of the difference from the reference solution,
:data:`reference`, relative to the maximum of the reference value.

The backend and precision cannot be changed once PsDNS is running
(see :mod:`psdns.backend`), so the tests use whatever backend is
selected, and record it with the results.  To compare backends, run
the tests once for each, for example::

  PSDNS_TEST_PRACTICES=1 PSDNS_PRECISION=single \
    PYTHONPATH=. python -m unittest -v psdns.tests.test_practices
  PSDNS_TEST_PRACTICES=1 PSDNS_BACKEND=torch PSDNS_DEVICE=mps \
    PSDNS_PRECISION=single \
    PYTHONPATH=. python -m unittest -v psdns.tests.test_practices

The tests of :class:`TestTGV` append their errors to
``test_results/practices.csv``, and :class:`TestCost` appends the cost
of each option to ``test_results/practices_cost.csv``, so that results
from different machines can be collected and compared.  These tests
take several minutes each, so they only run if the environment
variable ``PSDNS_TEST_PRACTICES`` is set.  The tests of
:class:`TestEnergyConservation` are faster, and always run.
"""
import csv
import io
import os
import time
import unittest

import numpy

from mpi4py import MPI

from psdns import *
from psdns import backend
from psdns.equations.navier_stokes import NavierStokes, RotationalNavierStokes

#: The quantities which are compared
fields = ['tke', 'dissipation', 'G', 'G3', 'H', 'H2']

#: :meta hide-value:
#:
#: The reference solution, computed with :math:`N = 255` modes
#: (:math:`M = 384` points) and :math:`\Delta t = 0.01`, in single
#: precision.  Compared to :math:`N = 191`, the largest difference
#: is :math:`7 \times 10^{-4}`, in :math:`G_3` and :math:`H_2`, so the
#: error in the reference is negligible for the grids in these tests.
reference = dict(
    time=numpy.linspace(0, 10, 21),
    tke=numpy.array([
        1.2499999e-01, 1.2405786e-01, 1.2307309e-01,
        1.2198990e-01, 1.2074152e-01, 1.1925059e-01,
        1.1743682e-01, 1.1521967e-01, 1.1249693e-01,
        1.0911645e-01, 1.0493874e-01, 1.0004463e-01,
        9.4755590e-02, 8.9313418e-02, 8.3840594e-02,
        7.8415342e-02, 7.3060796e-02, 6.7671806e-02,
        6.2196717e-02, 5.6909006e-02, 5.2002672e-02,
        ]),
    dissipation=numpy.array([
        1.8749998e-03, 1.9097276e-03, 2.0477700e-03,
        2.3074867e-03, 2.7124363e-03, 3.2781707e-03,
        4.0030056e-03, 4.8980927e-03, 6.0457313e-03,
        7.5305118e-03, 9.1572953e-03, 1.0294877e-02,
        1.0782124e-02, 1.0948545e-02, 1.0916379e-02,
        1.0773273e-02, 1.0682953e-02, 1.0913793e-02,
        1.0862731e-02, 1.0232606e-02, 9.3531739e-03,
        ]),
    G=numpy.array([
        2.2500014e+00, 2.4555218e+00, 3.2352641e+00,
        5.1076655e+00, 9.4481182e+00, 1.9016121e+01,
        3.6637486e+01, 6.7546577e+01, 1.4211028e+02,
        2.8748233e+02, 4.3267776e+02, 5.0965567e+02,
        5.1374652e+02, 5.1511920e+02, 5.2855029e+02,
        5.5662506e+02, 5.8859650e+02, 6.5737970e+02,
        7.3213550e+02, 6.9062897e+02, 6.4019794e+02,
        ]),
    G3=numpy.array([
        6.7768459e+00, 8.8121471e+00, 1.8887480e+01,
        6.1498737e+01, 2.9466022e+02, 1.4947209e+03,
        5.0011934e+03, 1.3248757e+04, 6.0317398e+04,
        2.0827784e+05, 3.1609419e+05, 3.1926109e+05,
        2.7310741e+05, 2.5042547e+05, 2.5754586e+05,
        2.8242122e+05, 3.3090194e+05, 3.8772647e+05,
        4.7634206e+05, 4.0357422e+05, 3.8180725e+05,
        ]),
    H=numpy.array([
        3.2598914e-11, -3.9842517e-02, -8.6103574e-02,
        -1.4418325e-01, -2.1731248e-01, -3.0613172e-01,
        -4.1307649e-01, -5.6916534e-01, -8.8071817e-01,
        -1.3717480e+00, -1.6770234e+00, -1.5793831e+00,
        -1.3989914e+00, -1.3100290e+00, -1.2804972e+00,
        -1.3249559e+00, -1.4960350e+00, -1.7527517e+00,
        -1.6618145e+00, -1.4199970e+00, -1.2049111e+00,
        ]),
    H2=numpy.array([
        4.2406387e-09, -4.6901344e-01, -1.2388776e+00,
        -2.9208800e+00, -7.1333916e+00, -1.6979181e+01,
        -3.4949255e+01, -7.7188391e+01, -2.6457604e+02,
        -6.8099899e+02, -9.1028075e+02, -8.3076374e+02,
        -6.7434634e+02, -6.3624172e+02, -6.6219729e+02,
        -7.4126949e+02, -8.6133239e+02, -1.0795685e+03,
        -1.1899758e+03, -9.5543442e+02, -8.7649312e+02,
        ]),
    )


#: :meta hide-value:
#:
#: The baseline solution, computed with the default configuration of
#: :func:`run_tgv` (:math:`N = 63`, :math:`M = 96`, :math:`\Delta t =
#: 0.01`, :class:`~psdns.integrators.RungeKutta` and
#: :class:`~psdns.equations.navier_stokes.NavierStokes`) in double
#: precision, using the torch backend on a CPU.
baseline = dict(
    time=numpy.linspace(0, 10, 21),
    tke=numpy.array([
        1.2500000000e-01, 1.2405790133e-01, 1.2307313511e-01,
        1.2198988245e-01, 1.2074140039e-01, 1.1925052375e-01,
        1.1743676653e-01, 1.1521966430e-01, 1.1249702973e-01,
        1.0911718533e-01, 1.0493795203e-01, 1.0003876427e-01,
        9.4737612442e-02, 8.9292106161e-02, 8.3824554289e-02,
        7.8394758896e-02, 7.3027795172e-02, 6.7623482535e-02,
        6.2134287238e-02, 5.6860618617e-02, 5.1987814034e-02,
        ]),
    dissipation=numpy.array([
        1.8750000000e-03, 1.9097283448e-03, 2.0477712319e-03,
        2.3074878672e-03, 2.7124363669e-03, 3.2781603356e-03,
        4.0029481310e-03, 4.8979834498e-03, 6.0447301800e-03,
        7.5302457236e-03, 9.1633863859e-03, 1.0311744323e-02,
        1.0805904259e-02, 1.0939232492e-02, 1.0911969013e-02,
        1.0794110813e-02, 1.0710572143e-02, 1.0946658561e-02,
        1.0873641326e-02, 1.0171591571e-02, 9.2949278324e-03,
        ]),
    G=numpy.array([
        2.2500000000e+00, 2.4555225797e+00, 3.2352673972e+00,
        5.1076739672e+00, 9.4477231874e+00, 1.8989443410e+01,
        3.6439343736e+01, 6.7024375673e+01, 1.3771485101e+02,
        2.6751752480e+02, 4.0827549087e+02, 4.9059523032e+02,
        5.0450935157e+02, 5.0003130755e+02, 5.0875255509e+02,
        5.4111791264e+02, 5.6931293695e+02, 6.3423359082e+02,
        7.1618211819e+02, 6.6653438991e+02, 6.0778944649e+02,
        ]),
    G3=numpy.array([
        6.7500000000e+00, 8.8121493380e+00, 1.8887516591e+01,
        6.1498825399e+01, 2.9383116403e+02, 1.4353671570e+03,
        4.5182421788e+03, 1.1862054472e+04, 4.5692927228e+04,
        1.2472312728e+05, 1.9930030240e+05, 2.2985737103e+05,
        2.1822368837e+05, 2.0249605305e+05, 2.0165570391e+05,
        2.2207247577e+05, 2.4078558604e+05, 2.7214239468e+05,
        3.6409724762e+05, 3.1853181990e+05, 2.8512679160e+05,
        ]),
    H=numpy.array([
        1.3129010682e-19, -3.9842590600e-02, -8.6103812216e-02,
        -1.4418362674e-01, -2.1731120699e-01, -3.0605287500e-01,
        -4.1256291896e-01, -5.6779636484e-01, -8.6903613182e-01,
        -1.3239713140e+00, -1.6183357699e+00, -1.5398306486e+00,
        -1.3662968787e+00, -1.2646154954e+00, -1.2407255545e+00,
        -1.2921485414e+00, -1.4502564575e+00, -1.6955346953e+00,
        -1.5936312524e+00, -1.3430267389e+00, -1.1413805182e+00,
        ]),
    H2=numpy.array([
        2.6113712048e-19, -4.6901435437e-01, -1.2388814882e+00,
        -2.9208891679e+00, -7.1289385380e+00, -1.6754449691e+01,
        -3.3484633398e+01, -7.3134516641e+01, -2.1772048177e+02,
        -4.5843774758e+02, -6.1955022282e+02, -6.1641187883e+02,
        -5.4043504281e+02, -5.0764982205e+02, -5.2301454213e+02,
        -5.9272727287e+02, -6.3044002347e+02, -7.8891533183e+02,
        -9.1139806307e+02, -7.3334964575e+02, -6.3773498397e+02,
        ]),
    )


def linear_args(integrator, equations, grid):
    """Return the linear operator argument for an integrator

    Return a dictionary of the additional arguments needed by the
    *integrator* class for the *equations* object on *grid*: the
    viscous operator for
    :class:`~psdns.integrators.IntegratingFactorRungeKutta`, and none
    for other integrators.
    """
    if issubclass(integrator, IntegratingFactorRungeKutta):
        return {'linear': -equations.nu*grid.k2}
    return {}


def run_tgv(
        N, M=None, dt=0.01, integrator=RungeKutta, equations=NavierStokes,
        Re=400, tfinal=10.0, tdump=0.5):
    """Run the Taylor-Green vortex and return its diagnostics

    Run the Taylor-Green vortex at Reynolds number *Re* to time
    *tfinal* on a grid with *N* modes and *M* points in each direction
    (by default, *M* satisfies the 3/2 rule), using the *equations*
    class and the *integrator* class with time step *dt*.  Return a
    dictionary containing the configuration, the times at which the
    diagnostics were computed (every *tdump*), the value of each of the
    :data:`fields` at those times, and the wall time spent in time
    steps, which excludes the time spent computing diagnostics.  The
    diagnostics are only returned on the root rank.
    """
    if M is None:
        M = 3*(N+1)//2
    grid = SpectralGrid(sdims=N, pdims=M)
    eq = equations(Re=Re)
    solver = integrator(
        dt=dt,
        tfinal=tfinal,
        equations=eq,
        ic=eq.taylor_green_vortex(grid),
        **linear_args(integrator, eq, grid),
        )
    diagnostics = StandardDiagnostics(
        tdump=tdump, grid=grid, fields=fields, outfile=io.StringIO()
        )
    results = dict(
        backend=backend.BACKEND,
        device=backend.device,
        precision=backend.PRECISION,
        N=N,
        M=M,
        dt=dt,
        integrator=integrator.__name__,
        equations=equations.__name__,
        Re=Re,
        ranks=MPI.COMM_WORLD.size,
        time=[],
        step_time=0.0,
        steps=0,
        **{field: [] for field in fields}
        )

    def record():
        values = [getattr(diagnostics, field)(eq, solver.uhat) for field in fields]
        if MPI.COMM_WORLD.rank == 0:
            results['time'].append(solver.time)
            for field, value in zip(fields, values):
                results[field].append(float(numpy.real(value)))

    record()
    while solver.time < tfinal - 1e-8:
        t0 = time.perf_counter()
        tnext = solver.time + tdump
        while solver.time < tnext - 1e-8:
            solver.step()
            results['steps'] += 1
        # Copying a value to the host synchronizes asynchronous devices.
        numpy.asarray(solver.uhat[0, 0, 0, 0])
        results['step_time'] += time.perf_counter() - t0
        record()
    results['step_time'] = MPI.COMM_WORLD.allreduce(
        results['step_time'], MPI.MAX
        )
    return results


def errors(results, reference):
    """Return the relative error of each of the :data:`fields`

    The error is the maximum over the times in *results* of the
    difference from the *reference* results, relative to the maximum
    absolute value of the reference.  The times of the *results* must
    be a subset of those of the *reference*.
    """
    t = numpy.array(reference['time'])
    index = [numpy.argmin(abs(t - s)) for s in results['time']]
    return {
        field: numpy.amax(abs(
            numpy.array(results[field]) - numpy.array(reference[field])[index]
            ))/numpy.amax(abs(numpy.array(reference[field])))
        for field in fields
        }


class TestEnergyConservation(tests.TestCase):
    r"""Energy conservation with and without dealiasing

    For inviscid flow, the kinetic energy of the exact solution is
    conserved.  With the 3/2 rule, the non-linear term is computed
    exactly for the retained modes, so the truncated system is a
    Galerkin method, and also conserves energy.  Without dealiasing,
    the aliasing error in the convective form of the non-linear term
    does not conserve energy.  The rotational form,
    :math:`\boldsymbol{u} \times \boldsymbol{\omega}`, conserves energy
    even with aliasing, since :math:`\boldsymbol{u} \cdot
    (\boldsymbol{u} \times \boldsymbol{\omega}) = 0` holds exactly at
    each grid point.

    Energy is conserved to within :attr:`tolerance`, which is set by
    round-off in single precision, and by the time integration error in
    double precision.
    """
    #: The tolerance for conservation of energy
    tolerance = 1e-5 if backend.PRECISION == "single" else 1e-9

    def energy_drift(self, M, equations):
        """Return the relative change in energy of the inviscid TGV

        Run the inviscid Taylor-Green vortex to :math:`t = 4` on a grid
        with :math:`N = 31` modes and *M* points with the *equations*
        class, and return :math:`E(t)/E(0) - 1`.
        """
        grid = SpectralGrid(sdims=31, pdims=M)
        equations = equations(Re=numpy.inf)
        solver = RungeKutta(
            dt=0.01,
            tfinal=4.0,
            equations=equations,
            ic=equations.taylor_green_vortex(grid),
            )
        E0 = solver.uhat.norm()
        solver.run()
        E = solver.uhat.norm()
        if MPI.COMM_WORLD.rank == 0:
            return E/E0 - 1

    def test_dealiased(self):
        """Dealiased simulations conserve energy

        With the 3/2 rule, both the convective and rotational forms
        conserve energy to the accuracy of the time integration
        (typically :math:`4 \\times 10^{-11}` at :math:`t = 4`, decreasing
        as :math:`\\Delta t^4`).
        """
        for equations in (NavierStokes, RotationalNavierStokes):
            drift = self.energy_drift(48, equations)
            with self.rank_zero(MPI.COMM_WORLD):
                self.assertLess(abs(drift), self.tolerance, equations.__name__)

    def test_aliased_rotational(self):
        """Aliased simulations in rotational form conserve energy"""
        drift = self.energy_drift(32, RotationalNavierStokes)
        with self.rank_zero(MPI.COMM_WORLD):
            self.assertLess(abs(drift), self.tolerance)

    def test_aliased_convective(self):
        """Aliased simulations in convective form do not conserve energy

        Without dealiasing, the energy of the convective form grows,
        by about 1% at :math:`t = 4`, independent of the time step.
        This test checks that the growth is detected, so a change that
        made the aliased convective form conservative would be noticed.
        """
        drift = self.energy_drift(32, NavierStokes)
        with self.rank_zero(MPI.COMM_WORLD):
            self.assertGreater(drift, 1e-3)


def write_csv(filename, rows):
    """Append the dictionaries in *rows* to the CSV file *filename*

    The file is in the directory :attr:`~psdns.tests.TestCase.testdir`.
    A header is written if the file is new.
    """
    if MPI.COMM_WORLD.rank != 0:
        return
    os.makedirs(tests.TestCase.testdir, exist_ok=True)
    filename = os.path.join(tests.TestCase.testdir, filename)
    new = not os.path.exists(filename)
    with open(filename, "a", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0].keys()))
        if new:
            writer.writeheader()
        writer.writerows(rows)


@unittest.skipUnless(
    os.environ.get("PSDNS_TEST_PRACTICES"),
    "set PSDNS_TEST_PRACTICES to run the comparison of practices"
    )
class TestCost(tests.TestCase):
    """Cost per time step of the different options

    Measure the wall time per time step for the Taylor-Green vortex on
    the selected backend, for the integrators, equation forms, and
    dealiased and aliased grids compared in :class:`TestTGV`, and
    append the results to ``test_results/practices_cost.csv``.  The
    time does not include diagnostics.  These measurements should be
    made on an otherwise idle machine.
    """
    def test_cost(self):
        """Wall time per time step"""
        configurations = [
            dict(N=N, M=M, integrator=integrator, equations=equations)
            for N, M in [
                (31, 48), (47, 72), (63, 96), (95, 144), (127, 192),
                (191, 288),
                (63, 64), (95, 96), (127, 128), (191, 192),
                ]
            for integrator in (RungeKutta, IntegratingFactorRungeKutta)
            for equations in (NavierStokes, RotationalNavierStokes)
            ]
        rows = []
        for c in configurations:
            grid = SpectralGrid(sdims=c['N'], pdims=c['M'])
            eq = c['equations'](Re=400)
            solver = c['integrator'](
                dt=0.01,
                tfinal=1.0,
                equations=eq,
                ic=eq.taylor_green_vortex(grid),
                **linear_args(c['integrator'], eq, grid),
                )
            # Warm up (for example, plan caching and device startup).
            solver.step()
            solver.step()
            numpy.asarray(solver.uhat[0, 0, 0, 0])
            steps = 10
            t0 = time.perf_counter()
            for i in range(steps):
                solver.step()
            numpy.asarray(solver.uhat[0, 0, 0, 0])
            t = MPI.COMM_WORLD.allreduce(time.perf_counter() - t0, MPI.MAX)
            rows.append(dict(
                backend=backend.BACKEND,
                device=backend.device,
                precision=backend.PRECISION,
                ranks=MPI.COMM_WORLD.size,
                N=c['N'],
                M=c['M'],
                integrator=c['integrator'].__name__,
                equations=c['equations'].__name__,
                time_per_step=t/steps,
                ))
        write_csv("practices_cost.csv", rows)


@unittest.skipUnless(
    os.environ.get("PSDNS_TEST_PRACTICES"),
    "set PSDNS_TEST_PRACTICES to run the comparison of practices"
    )
class TestTGV(tests.TestCase):
    """Accuracy of the different options for the Taylor-Green vortex

    Each test runs the Taylor-Green vortex with :func:`run_tgv`,
    appends the configuration and the errors relative to the
    :data:`reference` and :data:`baseline` solutions to
    ``test_results/practices.csv``, and checks the accuracy expected
    from the recommendations in :ref:`Best Practices`.
    """
    def record(self, results):
        """Return the errors of *results*, and save them

        Return the errors of *results* relative to the
        :data:`reference` solution, and append them, and the errors
        relative to the :data:`baseline` solution, to
        ``test_results/practices.csv``.  Only the root rank returns the
        errors.
        """
        if MPI.COMM_WORLD.rank != 0:
            return
        err = errors(results, reference)
        base = errors(results, baseline)
        row = {
            key: value for key, value in results.items()
            if key not in fields and key != 'time'
            }
        row['test'] = self.id()
        row.update({f"{field}_error": err[field] for field in fields})
        row.update({f"{field}_baseline": base[field] for field in fields})
        write_csv("practices.csv", [row])
        return err

    def assert_time_step(self, results):
        """Check that the time step error is negligible

        The difference between *results* and the :data:`baseline`
        solution, which is computed on the same grid with a smaller
        time step, must be less than 1% of the spatial discretization
        error of the baseline, plus the round-off tolerance of
        :meth:`test_reproducibility`.
        """
        self.record(results)
        if MPI.COMM_WORLD.rank != 0:
            return
        spatial = errors(baseline, reference)
        temporal = errors(results, baseline)
        for field in fields:
            self.assertLess(
                temporal[field], 0.01*spatial[field] + 1e-5, field
                )

    def test_reproducibility(self):
        """The baseline is reproduced on the selected backend

        Run the :data:`baseline` configuration.  The results must agree
        with the :data:`baseline` to :math:`10^{-5}`, which is larger
        than the round-off error in single precision (about
        :math:`3 \\times 10^{-6}`).
        """
        results = run_tgv(63)
        self.record(results)
        with self.rank_zero(MPI.COMM_WORLD):
            for field, err in errors(results, baseline).items():
                self.assertLess(err, 1e-5, field)

    def test_time_step(self):
        """A larger time step does not reduce the accuracy

        Run the :data:`baseline` configuration with time steps
        :math:`\\Delta t = 0.02` and :math:`0.05`, which correspond to
        Courant numbers, :math:`u_{max} k_{max} \\Delta t`, of 0.62 and
        1.55.  The time stepping error must be negligible compared to
        the spatial error (see :meth:`assert_time_step`).
        """
        for dt in (0.02, 0.05):
            with self.subTest(dt=dt):
                self.assert_time_step(run_tgv(63, dt=dt))

    def test_integrating_factor(self):
        """The integrating factor does not reduce the accuracy

        As for :meth:`test_time_step`, using the
        :class:`~psdns.integrators.IntegratingFactorRungeKutta`
        integrator with :math:`\\Delta t = 0.05`.
        """
        self.assert_time_step(
            run_tgv(63, dt=0.05, integrator=IntegratingFactorRungeKutta)
            )

    def test_resolution(self):
        """The error decreases with resolution

        Run the Taylor-Green vortex with :math:`N = 95` modes, with a
        time step, :math:`\\Delta t = 0.025`, which keeps the Courant
        number below 1.5 (the time step must divide the interval
        between diagnostics, so that the times match those of the
        reference).  The error in each quantity must be less
        than that of the :data:`baseline`, and less than 10%.
        """
        err = self.record(run_tgv(95, dt=0.025))
        with self.rank_zero(MPI.COMM_WORLD):
            spatial = errors(baseline, reference)
            for field in fields:
                self.assertLess(err[field], spatial[field], field)
                self.assertLess(err[field], 0.1, field)

    def test_rotational(self):
        """The rotational form gives the same results

        With dealiasing, the rotational and convective forms of the
        non-linear term differ only by a gradient, which is removed by
        the projection.  As for :meth:`test_time_step`, using the
        :class:`~psdns.equations.navier_stokes.RotationalNavierStokes`
        equations with :math:`\\Delta t = 0.05`.
        """
        self.assert_time_step(
            run_tgv(63, dt=0.05, equations=RotationalNavierStokes)
            )

    def test_aliased(self):
        """Aliasing increases the error on marginal grids

        Run the :data:`baseline` configuration, with :math:`\\Delta t =
        0.05`, without dealiasing (:math:`M = 64`), in each form of the
        non-linear term.  The error in the dissipation must be more
        than twice that of the dealiased :data:`baseline`.
        """
        spatial = errors(baseline, reference)
        for equations in (NavierStokes, RotationalNavierStokes):
            with self.subTest(equations=equations.__name__):
                err = self.record(
                    run_tgv(63, 64, dt=0.05, equations=equations)
                    )
                with self.rank_zero(MPI.COMM_WORLD):
                    self.assertGreater(
                        err['dissipation'], 2*spatial['dissipation']
                        )
