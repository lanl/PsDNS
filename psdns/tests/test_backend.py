"""Tests for backend selection

The backend is configured once per process, so each test runs in a
fresh Python interpreter.
"""
import os
import subprocess
import sys
import textwrap
import unittest

from mpi4py import MPI


@unittest.skipIf(
    MPI.COMM_WORLD.size > 1,
    "backend selection tests start their own (single rank) processes"
    )
class TestBackendSelection(unittest.TestCase):
    def run_python(self, code, **env):
        """Run *code* in a new interpreter, with *env* added to the
        environment (and the PSDNS_* and MPI launcher variables
        removed), and return its standard output."""
        clean = {
            k: v for k, v in os.environ.items()
            if not k.startswith(("PSDNS_", "OMPI_", "PMIX_", "PRTE_"))
            }
        clean.update(env)
        result = subprocess.run(
            [sys.executable, "-W", "ignore", "-c", textwrap.dedent(code)],
            env=clean, capture_output=True, text=True,
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout.split()

    def test_import_does_not_load(self):
        """Importing psdns does not load the backend"""
        self.assertEqual(
            self.run_python("""
                import psdns
                from psdns import backend
                print(backend._loaded, psdns.get_backend(), backend._loaded)
                """),
            ["False", "numpy", "False"]
            )

    def test_use(self):
        """psdns.use() selects the precision"""
        self.assertEqual(
            self.run_python("""
                import psdns
                psdns.use(precision="single")
                g = psdns.SpectralGrid(sdims=7, pdims=8)
                print(psdns.PhysicalArray(g).dtype, psdns.SpectralArray(g).dtype)
                """),
            ["float32", "complex64"]
            )

    def test_environment(self):
        """The environment variables select the precision"""
        self.assertEqual(
            self.run_python("""
                import psdns
                g = psdns.SpectralGrid(sdims=7, pdims=8)
                print(psdns.PhysicalArray(g).dtype, psdns.SpectralArray(g).dtype)
                """, PSDNS_PRECISION="single"),
            ["float32", "complex64"]
            )

    def test_use_overrides_environment(self):
        """psdns.use() overrides the environment variables"""
        self.assertEqual(
            self.run_python("""
                import psdns
                psdns.use(precision="double")
                g = psdns.SpectralGrid(sdims=7, pdims=8)
                print(psdns.PhysicalArray(g).dtype, psdns.SpectralArray(g).dtype)
                """, PSDNS_PRECISION="single"),
            ["float64", "complex128"]
            )

    def test_no_change_after_load(self):
        """Settings cannot be changed once the backend is in use"""
        self.assertEqual(
            self.run_python("""
                import psdns
                g = psdns.SpectralGrid(sdims=7, pdims=8)
                psdns.use("numpy", precision="double")  # unchanged: allowed
                try:
                    psdns.use(precision="single")
                except RuntimeError:
                    print("RuntimeError")
                """),
            ["RuntimeError"]
            )

    def test_invalid(self):
        """Invalid settings are rejected"""
        self.assertEqual(
            self.run_python("""
                import psdns
                for kwargs in ({"backend": "jax"}, {"precision": "half"},
                               {"device": "tpu"}):
                    try:
                        psdns.use(**kwargs)
                    except ValueError:
                        print("ValueError")
                """),
            ["ValueError"] * 3
            )
