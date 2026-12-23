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

The tests of :class:`TestTGV` check the accuracy expected from the
recommendations, and :class:`TestErrorCost` measures the error and
cost of each option, at any Reynolds number and resolution.  All of
them append their results to ``test_results/practices.csv`` (see
:data:`results_file`), labeled with the machine, backend and version
of the code, so that results from different runs can be collected and
compared.  :class:`TestErrorCost` plots the error as a function of the
cost, and tabulates the results, from all the results for the current
machine.  These tests take several minutes to hours, so they only run
if the environment variable ``PSDNS_TEST_PRACTICES`` is set.
"""
import csv
import io
import json
import math
import os
import platform
import subprocess
import time
import unittest

import matplotlib.pyplot as plt
import matplotlib.ticker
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


def courant_dt(N, courant, tdump=0.5):
    r"""Return the time step for a Courant number

    Return the largest time step, :math:`\Delta t`, for which the
    Courant number, :math:`u_{max} k_{max} \Delta t`, is at most
    *courant*, on a grid with *N* modes, and which divides the interval
    between diagnostics, *tdump*, so that the diagnostics are computed
    at the times of the reference solution.  For the Taylor-Green
    vortex, :math:`u_{max} = 1`, and :math:`k_{max} = (N-1)/2`.
    """
    kmax = (N-1)//2
    return tdump/math.ceil(tdump*kmax/courant)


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

    If the solution becomes unstable, which is detected when the
    diagnostics are computed, as a kinetic energy which is not finite,
    or which has doubled, the run is stopped (the energy of the
    aliased convective form grows slightly, but an unstable solution
    grows exponentially), and ``stable`` is false in the returned
    dictionary.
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
        courant=(N-1)//2*dt,
        stable=True,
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
        if MPI.COMM_WORLD.rank == 0:
            tke = results['tke']
            stable = bool(
                numpy.isfinite(tke[-1]) and tke[-1] <= 2*tke[0]
                )
        else:
            stable = None
        if not MPI.COMM_WORLD.bcast(stable):
            results['stable'] = False
            break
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


def version():
    """Return the version of PsDNS

    Return the output of ``git describe --always --dirty`` for the
    source directory, or ``"unknown"`` if that is not available, so that
    results from different versions of the code can be distinguished.
    """
    try:
        return subprocess.run(
            ["git", "describe", "--always", "--dirty"],
            cwd=os.path.dirname(os.path.abspath(__file__)),
            capture_output=True, text=True, check=True,
            ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def machine():
    """Return a label for the machine

    Timings can only be compared on the same machine, so the results
    are labeled with the model of the CPU, or the value of the
    environment variable ``PSDNS_PRACTICES_MACHINE``, if it is set.
    """
    if os.environ.get("PSDNS_PRACTICES_MACHINE"):
        return os.environ["PSDNS_PRACTICES_MACHINE"]
    try:
        return subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True, text=True, check=True,
            ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        pass
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine() or "unknown"


#: The file, in :attr:`~psdns.tests.TestCase.testdir`, to which the
#: results of all the tests in this module are appended
results_file = "practices.csv"

#: The columns of :data:`results_file`.  Each row is either a complete
#: run (``kind`` is ``"run"``), which has errors, or a short run to
#: measure the cost of a time step (``kind`` is ``"timing"``).
columns = [
    'version', 'machine', 'test', 'kind', 'backend', 'device',
    'precision', 'ranks', 'Re', 'N', 'M', 'equations', 'integrator',
    'courant', 'dt', 'stable', 'steps', 'step_time', 'time_per_step',
    ] + [f"{field}_error" for field in fields] \
    + [f"{field}_baseline" for field in fields]


def write_results(rows):
    """Append the dictionaries in *rows* to :data:`results_file`

    Keys which are not in :data:`columns` are ignored, and missing keys
    are left empty.  A header is written if the file is new.  The
    version of the code and the machine are added to each row.
    """
    if MPI.COMM_WORLD.rank != 0:
        return
    os.makedirs(tests.TestCase.testdir, exist_ok=True)
    filename = os.path.join(tests.TestCase.testdir, results_file)
    new = not os.path.exists(filename)
    if not new:
        with open(filename, newline="") as f:
            if next(csv.reader(f), None) != columns:
                raise RuntimeError(
                    f"{filename} has different columns, from an older "
                    "version of these tests: move it out of the way"
                    )
    with open(filename, "a", newline="") as f:
        writer = csv.DictWriter(
            f, columns, restval="", extrasaction="ignore"
            )
        if new:
            writer.writeheader()
        for row in rows:
            writer.writerow(dict(row, version=version(), machine=machine()))


def read_results():
    """Return the rows of :data:`results_file`

    Return a list of dictionaries, with numerical values converted to
    numbers.  If a configuration was run more than once, only the most
    recent row is returned.
    """
    filename = os.path.join(tests.TestCase.testdir, results_file)
    if not os.path.exists(filename):
        return []
    text = {'version', 'machine', 'test', 'kind', 'backend', 'device',
            'precision', 'equations', 'integrator', 'stable'}
    rows = {}
    with open(filename, newline="") as f:
        for row in csv.DictReader(f):
            for key, value in row.items():
                if key not in text:
                    row[key] = float(value) if value != "" else math.nan
            row['stable'] = row['stable'] != "False"
            key = tuple(row[k] for k in (
                'machine', 'kind', 'backend', 'device', 'precision',
                'ranks', 'Re', 'N', 'M', 'equations', 'integrator', 'dt',
                ))
            # Later rows replace earlier ones.
            rows.pop(key, None)
            rows[key] = row
    return list(rows.values())


def reference_solution(Re, N):
    """Return the reference solution

    Return the reference solution for the Taylor-Green vortex at
    Reynolds number *Re* with *N* modes.  For :math:`\\mathrm{Re} =
    400` and :math:`N = 255`, this is :data:`reference`.  Otherwise, it
    is computed with :class:`~psdns.integrators.RungeKutta` at a
    Courant number of 1 and saved in
    :attr:`~psdns.tests.TestCase.testdir`, so that it only needs to be
    computed once for each machine.  The solution is only returned on
    the root rank.
    """
    if (Re, N) == (400, 255):
        return reference
    filename = os.path.join(
        tests.TestCase.testdir, f"practices_reference_Re{Re:g}_N{N}.json"
        )
    if not os.path.exists(filename):
        results = run_tgv(
            N, dt=courant_dt(N, 1.0), equations=RotationalNavierStokes,
            Re=Re
            )
        if MPI.COMM_WORLD.rank == 0:
            if not results['stable']:
                raise RuntimeError("the reference solution is unstable")
            os.makedirs(tests.TestCase.testdir, exist_ok=True)
            with open(filename, "w") as f:
                json.dump(
                    {k: results[k] for k in ['time'] + fields}, f
                    )
    if MPI.COMM_WORLD.rank == 0:
        with open(filename) as f:
            return json.load(f)


#: The colors of the curves of :func:`report`, in order
colors = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac',
          '#7b61d1', '#191919']



def run_backend(runs):
    """Return the backend whose complete runs are reported

    This is the current backend, if it has complete runs in *runs*, or
    otherwise the backend with the most complete runs, as a tuple of the
    backend, device and precision.
    """
    current = (backend.BACKEND, backend.device, backend.PRECISION)
    counts = {}
    for r in runs:
        b = (r['backend'], r['device'], r['precision'])
        counts[b] = counts.get(b, 0) + 1
    if current in counts or not counts:
        return current
    return max(counts, key=counts.get)


def report(Re, curves):
    r"""Plot the error as a function of cost, and tabulate the results

    From the results for the current machine and Reynolds number *Re*
    in :data:`results_file`, plot the errors in the dissipation and in
    :math:`G_3` as a function of the wall time of a simulation to
    :math:`t = 10`, plot the errors in all the :data:`fields` as a
    function of the number of modes, and write the tables of the
    errors and costs of :ref:`Best Practices`.  The figures are written
    to ``practices_error_cost.pdf`` and ``practices_resolution.pdf``
    (and the corresponding ``.png`` files), and the tables to
    ``practices_tables.rst``, in :attr:`~psdns.tests.TestCase.testdir`.

    The error-cost figure has two rows.  The first compares the
    options in *curves* (see :class:`TestErrorCost`) on the backend
    with complete runs (see :func:`run_backend`).  The second compares
    the backends, for the first option.  The resolution figure is for
    the first option, on the backend with complete runs.  The cost on a backend with only timing results is
    the cost per time step times the number of time steps, and the
    errors are those of the same configuration on another backend,
    which are the same to round-off.  Unstable runs are omitted.
    """
    if MPI.COMM_WORLD.rank != 0:
        return
    rows = [r for r in read_results()
            if r['machine'] == machine() and r['Re'] == Re]
    runs = [r for r in rows if r['kind'] == "run"]
    current = run_backend(runs)

    def config(r):
        return (r['N'], r['M'], r['equations'], r['integrator'], r['dt'])

    def points(N, curve, courant):
        M = mesh(N, curve['dealiased'])
        return (N, M, curve['equations'].__name__,
                curve['integrator'].__name__, courant_dt(N, courant))

    def find(rows, key, backends):
        for b in backends:
            for r in rows:
                if config(r) == key \
                   and (r['backend'], r['device'], r['precision']) == b:
                    return r

    Ns = sorted({int(r['N']) for r in runs})
    backends = sorted({(r['backend'], r['device'], r['precision'])
                       for r in rows})
    quantities = [('dissipation', "dissipation"), ('G3', "$G_3$")]
    names = ["energy", "dissipation", "$G_2$", "$G_3$", "$H_1$", "$H_2$"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    for i, curve in enumerate(curves):
        courant = curve['courant']
        found = [find(runs, points(N, curve, courant), [current])
                 for N in Ns]
        found = [r for r in found if r is not None and r['stable']]
        if not found:
            continue
        for ax, (field, name) in zip(axes[0], quantities):
            ax.loglog(
                [r['step_time'] for r in found],
                [r[f"{field}_error"] for r in found],
                '-', color=colors[i], marker='o',
                label=f"{curve['label']}, $C = {courant:g}$",
                )
    base, courant = curves[0], curves[0]['courant']
    for i, b in enumerate(backends):
        times, errs = [], {field: [] for field, name in quantities}
        for N in Ns:
            key = points(N, base, courant)
            run = find(runs, key, [b])
            # Errors from any run of the same configuration, preferring
            # the same backend, then the same precision.
            other = run or find(
                runs, key,
                [c for c in backends if c[2] == b[2]] + backends
                )
            # The cost of a time step does not depend on its size.
            timing = next((
                r for r in rows if r['kind'] == "timing"
                and config(r)[:4] == key[:4]
                and (r['backend'], r['device'], r['precision']) == b
                ), None)
            if other is None or not other['stable']:
                continue
            if run is not None:
                t = run['step_time']
            elif timing is not None:
                t = timing['time_per_step']*round(10/key[4])
            else:
                continue
            times.append(t)
            for field, name in quantities:
                errs[field].append(other[f"{field}_error"])
        if times:
            for ax, (field, name) in zip(axes[1], quantities):
                ax.loglog(
                    times, errs[field], '-', color=colors[i],
                    marker='o', label=f"{b[0]}, {b[1]}, {b[2]}",
                    )
    for row, title in [
            (0, f"Options, {current[0]} {current[1]} {current[2]}"),
            (1, f"Backends, {base['label']}, $C = {courant:g}$")]:
        for ax, (field, name) in zip(axes[row], quantities):
            ax.set_title(f"{title}: {name}", loc='left', fontsize=10)
            ax.set_xlabel("Wall time to $t = 10$ (s)")
            ax.set_ylabel(f"Relative error in {name}")
            ax.grid(True, which='major', color='#e5e5e5')
            ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            ax.legend(fontsize=7, frameon=False)
    fig.suptitle(
        f"Taylor-Green vortex, Re = {Re:g}, {machine()}", x=0.01,
        ha='left'
        )
    fig.tight_layout()
    os.makedirs(tests.TestCase.testdir, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(
            os.path.join(tests.TestCase.testdir, f"practices_error_cost.{ext}"),
            dpi=150,
            )
    plt.close(fig)
    found = [find(runs, points(N, base, courant), [current]) for N in Ns]
    found = [r for r in found if r is not None and r['stable']]
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for i, (field, name) in enumerate(zip(fields, names)):
        # H_1 and H_2 are close to G_2 and G_3, so they are drawn with
        # dashed lines and open markers to show both.
        H = field.startswith('H')
        ax.semilogy(
            [r['N'] for r in found], [r[f"{field}_error"] for r in found],
            '--' if H else '-', color=colors[i], marker='o',
            markerfacecolor='none' if H else colors[i], label=name,
            )
    ax.set_xticks([r['N'] for r in found])
    ax.set_xlabel("$N$")
    ax.set_ylabel("Relative error")
    ax.set_title(
        f"{base['label']}, $C = {courant:g}$, "
        f"{current[0]} {current[1]} {current[2]}",
        loc='left', fontsize=9,
        )
    ax.grid(True, which='major', color='#e5e5e5')
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(
            os.path.join(tests.TestCase.testdir, f"practices_resolution.{ext}"),
            dpi=150,
            )
    plt.close(fig)
    write_tables(Re, curves, runs, rows, Ns, backends)


def write_tables(Re, curves, runs, rows, Ns, backends):
    """Write the tables of :func:`report`

    Write, in reStructuredText, the errors in all the :data:`fields`
    for the first option of *curves*, and the cost on each of the
    *backends* and the errors of each option, to
    ``practices_tables.rst``.  The errors
    are those of the backend with complete runs (see
    :func:`run_backend`).
    """
    current = run_backend(runs)

    def table(header, body):
        widths = [max(len(str(x)) for x in col)
                  for col in zip(header, *body)]
        rule = "  ".join("="*w for w in widths)
        line = lambda cells: "  ".join(
            str(c).ljust(w) for c, w in zip(cells, widths)
            ).rstrip()
        return "\n".join(
            [rule, line(header), rule] + [line(b) for b in body] + [rule]
            )

    def find(N, curve, courant, b, kind="run"):
        key = (N, mesh(N, curve['dealiased']), curve['equations'].__name__,
               curve['integrator'].__name__)
        dt = courant_dt(N, courant)
        for r in rows:
            if r['kind'] == kind \
               and (r['N'], r['M'], r['equations'], r['integrator']) == key \
               and (kind == "timing" or r['dt'] == dt) \
               and (r['backend'], r['device'], r['precision']) == b:
                return r

    out = [f"Re = {Re:g}, {machine()}, errors on "
           f"{current[0]} {current[1]} {current[2]}", ""]
    base = curves[0]
    body = []
    for N in Ns:
        r = find(N, base, base['courant'], current)
        if r is not None and r['stable']:
            body.append([N] + [f"{r[f'{f}_error']:.1e}" for f in fields])
    out += [f"{base['label']}, C = {base['courant']:g}", "",
            table(["N"] + fields, body), ""]
    body = []
    for curve in curves:
        courant = curve['courant']
        for N in Ns:
            r = find(N, curve, courant, current)
            if r is None or not r['stable']:
                continue
            costs = []
            for b in backends:
                run = find(N, curve, courant, b)
                timing = find(N, curve, courant, b, "timing")
                if run is not None and run['stable']:
                    costs.append(f"{run['step_time']:.3g}")
                elif timing is not None:
                    costs.append(
                        f"{timing['time_per_step']*round(10/r['dt']):.3g}"
                        )
                else:
                    costs.append("")
            body.append(
                [N, int(r['M']), curve['label'], f"{courant:g}"] + costs
                + [f"{r[f'{f}_error']:.1e}" for f in ('dissipation', 'G3', 'H2')]
                )
    out += ["Wall time (s) to t = 10, and errors", "",
            table(["N", "M", "option", "C"]
                  + [" ".join(b) for b in backends]
                  + ['dissipation', 'G3', 'H2'], body), ""]
    with open(os.path.join(tests.TestCase.testdir, "practices_tables.rst"),
              "w") as f:
        f.write("\n".join(out))


def mesh(N, dealiased):
    """Return the number of points for *N* modes

    With dealiasing, the number of points satisfies the 3/2 rule;
    without, it is the smallest even number larger than *N*.
    """
    return 3*(N+1)//2 if dealiased else N + 1


def environment_list(name, default, convert):
    """Return a list from an environment variable

    Return the comma separated values of the environment variable
    *name*, converted by *convert*, or *default* if it is not set.
    """
    if os.environ.get(name):
        return [convert(x) for x in os.environ[name].split(",")]
    return default


@unittest.skipUnless(
    os.environ.get("PSDNS_TEST_PRACTICES"),
    "set PSDNS_TEST_PRACTICES to run the comparison of practices"
    )
class TestErrorCost(tests.TestCase):
    r"""Error as a function of cost for the different options

    Run the Taylor-Green vortex for each of the options in
    :attr:`curves`, on grids with each of the numbers of modes in
    :attr:`Ns`, on the selected backend, and append the results to
    :data:`results_file`.  Then plot the error as a function of the cost
    of the simulation, and write tables of the results, from all the
    results for the current machine (see :func:`report`).  To compare
    backends, run :meth:`test_runs` on one backend, and
    :meth:`test_timing` on each of the others.

    The Reynolds number, the numbers of modes, and the number of modes
    of the reference solution are set by :attr:`Re`, :attr:`Ns` and
    :attr:`Nref`, which can be set with the environment variables
    ``PSDNS_PRACTICES_RE``, ``PSDNS_PRACTICES_N`` (a comma separated
    list) and ``PSDNS_PRACTICES_NREF``.  For example, at
    :math:`\mathrm{Re} = 1600`::

      PSDNS_TEST_PRACTICES=1 PSDNS_PRACTICES_RE=1600 \
        PSDNS_PRACTICES_N=127,191,255 PSDNS_PRACTICES_NREF=383 \
        PYTHONPATH=. python -m unittest -v \
        psdns.tests.test_practices.TestErrorCost

    The reference solution is computed the first time it is needed,
    except at :math:`\mathrm{Re} = 400` with :math:`N = 255` (see
    :func:`reference_solution`).  The stability limit of each
    integrator depends on the resolution and Reynolds number, so the
    runs which are unstable are omitted from the plot.  The
    measurements should be made on an otherwise idle machine.
    """
    #: The Reynolds number
    Re = float(os.environ.get("PSDNS_PRACTICES_RE", 400))

    #: The numbers of modes
    Ns = environment_list("PSDNS_PRACTICES_N", [63, 95, 127, 191], int)

    #: The number of modes of the reference solution
    Nref = int(os.environ.get("PSDNS_PRACTICES_NREF", 255))

    #: The options compared.  Each is a dictionary with a ``label``,
    #: whether the grid is ``dealiased``, the ``equations`` and
    #: ``integrator`` classes, and the Courant number, ``courant``.
    #: The first option is the one compared between backends.
    curves = [
        dict(label="Dealiased, rotational, RK4", dealiased=True,
             equations=RotationalNavierStokes, integrator=RungeKutta,
             courant=1.5),
        dict(label="Dealiased, rotational, IF", dealiased=True,
             equations=RotationalNavierStokes,
             integrator=IntegratingFactorRungeKutta,
             courant=3.0),
        dict(label="Dealiased, convective, RK4", dealiased=True,
             equations=NavierStokes, integrator=RungeKutta,
             courant=1.5),
        dict(label="Aliased, rotational, RK4", dealiased=False,
             equations=RotationalNavierStokes, integrator=RungeKutta,
             courant=1.5),
        dict(label="Aliased, convective, RK4", dealiased=False,
             equations=NavierStokes, integrator=RungeKutta,
             courant=1.5),
        ]

    def configurations(self):
        """Return the configurations to run

        Return a list of dictionaries of the arguments of
        :func:`run_tgv` for each option and number of modes.
        """
        return [
            dict(N=N, M=mesh(N, c['dealiased']),
                 dt=courant_dt(N, c['courant']),
                 equations=c['equations'], integrator=c['integrator'],
                 Re=self.Re)
            for c in self.curves for N in self.Ns
            ]

    def test_runs(self):
        """Error and cost of complete simulations

        Run each configuration to :math:`t = 10`, and append its cost
        and errors to :data:`results_file`.  Configurations which have
        already been run on this machine and backend with this version
        of the code are skipped, so an interrupted run can be resumed.
        """
        ref = reference_solution(self.Re, self.Nref)
        done = {
            (r['N'], r['M'], r['equations'], r['integrator'], r['dt'])
            for r in read_results()
            if r['kind'] == "run" and r['version'] == version()
            and r['machine'] == machine() and r['Re'] == self.Re
            and (r['backend'], r['device'], r['precision'])
            == (backend.BACKEND, backend.device, backend.PRECISION)
            } if MPI.COMM_WORLD.rank == 0 else None
        done = MPI.COMM_WORLD.bcast(done)
        for c in self.configurations():
            key = (c['N'], c['M'], c['equations'].__name__,
                   c['integrator'].__name__, c['dt'])
            if key in done:
                continue
            results = run_tgv(**c)
            if MPI.COMM_WORLD.rank != 0:
                continue
            row = dict(results, kind="run", test=self.id())
            if results['stable']:
                err = errors(results, ref)
                row.update({f"{f}_error": err[f] for f in fields})
            write_results([row])
        report(self.Re, self.curves)

    def test_timing(self):
        """Cost of a time step

        Measure the wall time of a time step for each configuration,
        without diagnostics, and append it to :data:`results_file`.
        This is much faster than :meth:`test_runs`, and is enough to
        add a backend to the comparison.
        """
        rows = []
        seen = set()
        for c in self.configurations():
            key = (c['N'], c['M'], c['equations'], c['integrator'])
            if key in seen:
                continue
            seen.add(key)
            grid = SpectralGrid(sdims=c['N'], pdims=c['M'])
            eq = c['equations'](Re=self.Re)
            solver = c['integrator'](
                dt=c['dt'],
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
                kind="timing",
                test=self.id(),
                backend=backend.BACKEND,
                device=backend.device,
                precision=backend.PRECISION,
                ranks=MPI.COMM_WORLD.size,
                Re=self.Re,
                N=c['N'],
                M=c['M'],
                integrator=c['integrator'].__name__,
                equations=c['equations'].__name__,
                dt=c['dt'],
                time_per_step=t/steps,
                ))
        write_results(rows)
        report(self.Re, self.curves)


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
        row = dict(results, kind="run", test=self.id())
        row.update({f"{field}_error": err[field] for field in fields})
        row.update({f"{field}_baseline": base[field] for field in fields})
        write_results([row])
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
