Using PsDNS
===========

Running Examples
----------------

PsDNS includes implementations for several PDEs, along with standard
integrators and diagnostics.  To perform a simulation, you must create
a script which instantiates the solver and runs it.  Simple example
scripts are in the :file:`examples` directory.

To run an example script without installing the pacakge::

  PYTHONPATH=. python examples/dns.py

Writing a PsDNS script is pretty self-explanatory, using one of the
examples as a template.  Refer to :ref:`psdns package` for details on
all the available classes and options.

Adding Diagnostics
------------------

PsDNS provides a number of diagnostics.  One of the arguments to the
:class:`~psdns.integrators.Integrator` class is a list of the
diagnostics.  Each diagnostic has its own output file, and its own
dump interval.  You can add as many instances of each diagnostic as
you want to the list.  Documentation for the available diagnostics are
in the :mod:`~psdns.diagnostics` module.

You can also create new diagnostics classes, by subclassing
:class:`~psdns.diagnostics.Diagnostic`.  Look at some of the provided
diagnostics to see how to do that.

Implementing Equations
----------------------

The :mod:`~psdns.equations` module includes implementation of several
important equations, including the incompressible Navier-Stokes
equations, and the simple Smagorinsky LES model.  Note that, since
only one equation is used in a given simulation, the
:mod:`~psdns.equations` module does not import anything by default,
and users should import the specific equation they want.

Equations are primarily written in `Numpy <https://numpy.org>`_.
Implementing new equations should be simple by following the pattern
of some of those distributed with PsDNS. 

Backends
--------

PsDNS supports several :mod:`backends <psdns.backend>` for
implementing the numerics: :mod:`numpy`, :mod:`cupy`, and
:mod:`torch` (PyTorch).  The default is to run in double precision on
the CPU using numpy.  To select another option, use environment
variables, or call the :func:`~psdns.backend.use` function after
importing PsDNS, and before creating any grids.  For example::

    import psdns
    psdns.use("cupy", precision="double", device="cuda")

Troubleshooting
---------------

Scripts finish but never exit (macOS)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Symptom:** A PsDNS script runs to completion and writes all of its
output files, but the Python process never exits.  Instead it keeps
running indefinitely, typically using several CPU cores, mostly in
system time.

**Cause:** This is not a bug in PsDNS.  The process is stuck inside
``MPI_Finalize()``, which :mod:`mpi4py` calls automatically when the
interpreter exits.  It has been observed on macOS with the conda-forge
build of MPICH 4.3.1 linked against libfabric 2.2.0.  MPICH sends
messages through `libfabric <https://ofiwg.github.io/libfabric/>`_,
which supports several network backends ("providers").  On a machine
without a high-performance interconnect, libfabric selects its
``sockets`` provider by default, and with this combination of versions
the finalize step loops forever.  An older MPICH (4.1.1, with its
bundled libfabric) does not show the problem.

You can confirm that you are affected, independent of PsDNS, by
running::

  python -c "from mpi4py import MPI; print('ok')"

If this prints ``ok`` and then does not return, you have this problem.

**Workaround:** Tell libfabric to use a different provider by setting
the ``FI_PROVIDER`` environment variable, for example::

  FI_PROVIDER=tcp PYTHONPATH=. python examples/tgv.py

To make the setting permanent for a conda environment::

  conda env config vars set FI_PROVIDER=tcp -n <environment name>

and then re-activate the environment.  Excluding only the faulty
provider, with ``FI_PROVIDER=^sockets``, also works.  Alternatively,
use an environment with a version of MPICH that does not show the
problem.

.. warning::

   Only use this setting on a workstation.  Do not set
   ``FI_PROVIDER=tcp`` on HPC systems: it forces MPI to use plain TCP
   instead of the system's high-performance interconnect, which can
   severely degrade performance.
