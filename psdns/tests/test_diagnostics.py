"""Tests of the diagnostics

Tests of the diagnostic routines in :mod:`psdns.diagnostics`.
"""
import io

import numpy
from numpy import testing as nptest

from psdns import *


class RecordTimes(Diagnostic):
    """A diagnostic which records the times at which it is triggered."""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.times = []

    def diagnostic(self, time, equations, uhat):
        self.times.append(time)


def exceeds():
    """A trigger which yields true when the time exceeds *uhat*."""
    dump = None
    while True:
        time, uhat = yield dump
        dump = time > uhat


class TestDiagnostic(tests.TestCase):
    """Tests of the :class:`~psdns.diagnostics.Diagnostic` base class."""
    def test_tdump(self):
        """*tdump* triggers output at a constant interval"""
        d = RecordTimes(tdump=0.1, grid=SpectralGrid(7, 8),
                        outfile=io.StringIO())
        for time in 0.05*numpy.arange(11):
            d(time, None, None)
        nptest.assert_allclose(d.times, 0.1*numpy.arange(6))

    def test_times(self):
        """:func:`times` triggers at the first call at or after each time"""
        d = RecordTimes(trigger=times([0, 0.1, 0.12, 0.3]),
                        grid=SpectralGrid(7, 8), outfile=io.StringIO())
        for time in 0.05*numpy.arange(11):
            d(time, None, None)
        nptest.assert_allclose(d.times, [0, 0.1, 0.15, 0.3])

    def test_trigger(self):
        """The trigger is sent the time and the solution"""
        d = RecordTimes(trigger=exceeds(), grid=SpectralGrid(7, 8),
                        outfile=io.StringIO())
        for time in 0.05*numpy.arange(11):
            d(time, None, 0.32)
        nptest.assert_allclose(d.times, 0.05*numpy.arange(7, 11))

    def test_tdump_or_trigger(self):
        """Exactly one of *tdump* and *trigger* is required"""
        with self.assertRaises(ValueError):
            Diagnostic(grid=SpectralGrid(7, 8), outfile=io.StringIO())
        with self.assertRaises(ValueError):
            Diagnostic(tdump=0.1, trigger=interval(0.1),
                       grid=SpectralGrid(7, 8), outfile=io.StringIO())


class TestSpectra(tests.TestCase):
    """Tests of the :class:`~psdns.diagnostics.Spectra` diagnostic."""
    def test_integrate_shell(self):
        r"""Shell integration matches an analytic spectrum

        The mode energy :math:`k + 3 k_z^2/k` has the spectrum
        :math:`E(k) = 8 \pi k^3`.  It is linear in :math:`k`, so the
        shell average is exact at the mean :math:`k` of each bin, and by
        symmetry :math:`k_z^2/k` averages to exactly :math:`k/3` if the
        unstored :math:`k_z < 0` modes are accounted for.
        """
        grid = SpectralGrid(15, 24)
        s = SpectralArray(grid)
        with numpy.errstate(divide='ignore', invalid='ignore'):
            e = numpy.where(
                grid.kmag == 0, 0, grid.kmag + 3*grid.k[2]**2/grid.kmag
                )
        s[...] = numpy.sqrt(2*e)

        k, spectrum = Spectra(
            tdump=1, grid=grid, outfile=io.StringIO()
            ).integrate_shell((s*s.conjugate()).real/2, 1.0, grid)
        with self.rank_zero(grid.comm):
            nptest.assert_allclose(
                spectrum, 8*numpy.pi*k**3, rtol=100*self.eps
                )
            n = numpy.arange(len(k))
            self.assertTrue(numpy.all((k >= n) & (k < n+1)))
