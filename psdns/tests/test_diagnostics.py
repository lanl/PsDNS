"""Tests of the diagnostics

Tests of the diagnostic routines in :mod:`psdns.diagnostics`.
"""
import io

import numpy
from numpy import testing as nptest

from psdns import *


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
