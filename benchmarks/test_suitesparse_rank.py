"""Regression tests for the matched-tolerance benchmark, without native libraries."""
import argparse
import csv
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import benchmark_suitesparse as bench


class MatchedToleranceTest(unittest.TestCase):
    def run_case(self, thresholds, reference_threshold=None):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            matrix = root / "matrix.mtx"
            matrix.write_text("test matrix")
            args = argparse.Namespace(
                output=root / "results", solver="qr", orderings=["colamd", "nd"],
                threads=[1], spqr=Path("spqr"), spqr_orderings=["colamd", "default"],
                spqr_tol=["same", "default"], binary=Path("femf"), repeat=2,
                supernode=96, leaf=128, verify_qr=True, static_pivots=False,
                rank_tolerance=None, local_pivot_quality=None, cache=root, base_url="", offline=True,
                timeout=1, memory_gib=1, max_gflops=1)
            case = dict(matrix="Test/A", category="test", rows="3", cols="3",
                        nnz="3", catalog_numerical_rank="2")
            reference_calls = []

            def invoke(cmd, threads, timeout, memory, log):
                if "--analyze-only" in cmd:
                    return "ok", "factor_flops_structural=100\n", 0.1
                if cmd[0] == "femf":
                    order = cmd[cmd.index("--ordering") + 1]
                    tol = thresholds[order]
                    extra = f" absolute_rank_tolerance={tol}"
                else:
                    tol = cmd[cmd.index("--tol") + 1]
                    reference_calls.append(tol)
                    extra = "" if tol == "default" else (
                        f" absolute_rank_tolerance={reference_threshold or tol}")
                out = "factor_flops_structural=100 symbolic_s=0.1\n"
                for i in (1, 2):
                    out += (f"trial={i} rank=2 factor_s=0.1 solve_s=0.1 symbolic_s=0.1 "
                            f"analyze_factor_s=0.2 relative_residual=1e-15{extra}\n"
                            f"verification={i} factorization_error=1e-15 orthogonality_error=1e-15\n")
                return "ok", out, 0.1

            with patch.object(bench, "get_matrix", return_value=matrix), patch.object(
                    bench, "invoke", side_effect=invoke), patch("builtins.print"):
                bench.benchmark(args, [case])
            with (args.output / "results.csv").open() as f:
                rows = list(csv.DictReader(f))
            return rows, reference_calls

    def test_roundtrip(self):
        tol = "1.2345678901234567e-09"
        rows, calls = self.run_case(dict(colamd=tol, nd=tol))
        self.assertEqual(calls, [repr(float(tol)), "default", repr(float(tol)), "default"])
        self.assertTrue(all(r["status"] == "ok" for r in rows))
        self.assertEqual([float(r["absolute_rank_tolerance"]) for r in rows
                          if r["ordering"].endswith("-same")], [float(tol), float(tol)])

    def test_inconsistent_femf_cutoffs(self):
        rows, calls = self.run_case(dict(colamd="1e-9", nd="2e-9"))
        self.assertEqual(calls, ["default", "default"])
        self.assertTrue(all(r["status"] == "missing_or_inconsistent_femf_tolerance"
                            for r in rows if r["ordering"].endswith("-same")))

    def test_reference_cutoff_mismatch(self):
        rows, _ = self.run_case(dict(colamd="1e-9", nd="1e-9"), "2e-9")
        self.assertTrue(all(r["status"] == "validation_error"
                            for r in rows if r["ordering"].endswith("-same")))

    def test_repeat_rank_disagreement(self):
        metrics, _ = bench.summarize("trial=1 rank=2\ntrial=2 rank=3\n", "qr")
        self.assertIsNone(metrics["rank"])
        self.assertIn("inconsistent rank", metrics["message"])


if __name__ == "__main__":
    unittest.main()
