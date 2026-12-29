#!/usr/bin/env python3
"""Reproducible, general sparse QR benchmark matrices (real Matrix Market).

Requirements: Python 3, numpy, scipy.
Default scale targets ~10k columns for structured cases. Runtime is NOT
guaranteed: ordering and fill dominate. Start with --scale 0.25 if needed.

All full-rank cases have a construction-based mathematical rank guarantee.
Numerical rank need not equal mathematical rank in finite precision.
The deliberately rank-deficient case is for correctness, not speed ranking.
For current FEMF: use --minimum-norm on least_squares_wide (the basic
fixed-order solve may be ill-conditioned). Check constraints_dependent
against expected_rank with --rank-tolerance 1e-12 (diagnostic only).
The manifest records expected mathematical ranks and SHA-256 checksums.
"""

import argparse
import csv
import hashlib
from itertools import product
from pathlib import Path
import time

import numpy as np
from scipy import sparse
from scipy.io import mmwrite

VERSION = "1"
CASES = (
    "grid2d_block",
    "grid3d_block",
    "random_general",
    "disconnected",
    "least_squares_tall",
    "least_squares_wide",
    "constraints_local",
    "constraints_distributed",
    "constraints_dependent",
)


def canonical(a):
    a = sparse.csc_matrix(a, dtype=np.float64)
    a.sum_duplicates()
    a.eliminate_zeros()
    a.sort_indices()
    return a


def dominant(a):
    """Strict row diagonal dominance: square, nonsingular, not symmetric."""
    a = canonical(a)
    a.setdiag(0)
    a.eliminate_zeros()
    diagonal = np.asarray(abs(a).sum(axis=1)).ravel() + 1.0
    return canonical(a + sparse.diags(diagonal, format="csc"))


def block_grid(shape, dofs, rng):
    """Independent random values on a generic local block-stencil graph."""
    sites = np.arange(np.prod(shape), dtype=np.int64).reshape(shape)
    n = int(sites.size) * dofs
    dof_r = np.repeat(np.arange(dofs), dofs)
    dof_c = np.tile(np.arange(dofs), dofs)
    rows, cols, values = [], [], []
    for offset in product((-1, 0, 1), repeat=len(shape)):
        source = tuple(slice(max(0, -d), min(s, s - d)) for s, d in zip(shape, offset))
        target = tuple(slice(max(0, d), min(s, s + d)) for s, d in zip(shape, offset))
        a = sites[source].ravel()
        b = sites[target].ravel()
        rr = (a[:, None] * dofs + dof_r).ravel()
        cc = (b[:, None] * dofs + dof_c).ravel()
        vv = rng.uniform(-1.0, 1.0, rr.size)
        keep = rr != cc
        rows.append(rr[keep])
        cols.append(cc[keep])
        values.append(vv[keep])
    a = sparse.coo_matrix(
        (np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n, n),
    )
    return dominant(a)


def random_square(n, degree, rng):
    """Global random graph, deliberately less separator-friendly than a mesh."""
    r = np.repeat(np.arange(n), degree)
    c = rng.integers(0, n, size=r.size)
    v = rng.uniform(-1.0, 1.0, size=r.size)
    return dominant(sparse.coo_matrix((v, (r, c)), shape=(n, n)))


def least_squares(scale, rng):
    # The upper square block is nonsingular; arbitrary extra observations
    # preserve full column rank. No normal equations are formed.
    k = max(3, round(71 * scale ** 0.5))
    a = block_grid((k, k), 2, rng)
    n = a.shape[1]
    obs = n
    degree = 7
    r = np.repeat(np.arange(obs), degree)
    center = (r * n) // obs
    c = (center + rng.integers(-12, 13, r.size)) % n
    v = rng.uniform(-1.0, 1.0, r.size)
    b = sparse.coo_matrix((v, (r, c)), shape=(obs, n))
    return canonical(sparse.vstack((a, b), format="csc"))


def constraints(n, masters, degree_low, degree_high, radius, rng):
    """C^T: each constraint has its own slave and a set of shared masters.

    The first n rows form an identity block, guaranteeing full column
    rank. Master coupling is local but not disjoint; its values are random.
    These are synthetic generic multi-point constraint patterns, not FEM data.
    """
    rows, cols, values = [np.arange(n)], [np.arange(n)], [np.ones(n)]
    for j in range(n):
        center = j * masters // n
        lo, hi = max(0, center - radius), min(masters, center + radius + 1)
        count = min(hi - lo, int(rng.integers(degree_low, degree_high + 1)))
        target = rng.choice(hi - lo, size=count, replace=False) + lo
        rows.append(n + target)
        cols.append(np.full(count, j, dtype=np.int64))
        values.append(rng.uniform(-1.0, 1.0, count) / max(1, count) ** 0.5)
    return canonical(sparse.coo_matrix(
        (np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n + masters, n),
    ))


def generate(name, scale, seed):
    # Independent RNG per case: --only and case execution order do not affect
    # matrix contents. Wide is deliberately the exact transpose of tall.
    case_id = CASES.index("least_squares_tall" if name == "least_squares_wide" else name)
    rng = np.random.default_rng(np.random.SeedSequence([seed, case_id]))
    size = lambda n: max(8, round(n * scale))
    if name == "grid2d_block":
        k = max(3, round(64 * scale ** 0.5))
        a = block_grid((k, k), 3, rng)
        return a, a.shape[1], "2D local block graph, nonsymmetric"
    if name == "grid3d_block":
        k = max(3, round(16 * scale ** (1 / 3)))
        a = block_grid((k, k, k), 3, rng)
        return a, a.shape[1], "3D local block graph, nonsymmetric"
    if name == "random_general":
        a = random_square(size(5000), 12, rng)
        return a, a.shape[1], "global sparse random graph"
    if name == "disconnected":
        a = canonical(sparse.block_diag(
            [random_square(size(1800), 8, rng) for _ in range(6)], format="csc"))
        return a, a.shape[1], "six independent components; parallelism"
    if name in ("least_squares_tall", "least_squares_wide"):
        a = least_squares(scale, rng)
        rank = a.shape[1]
        if name == "least_squares_wide":
            a = canonical(a.T)
        return a, rank, "full-rank tall/wide transpose pair"
    if name == "constraints_local":
        a = constraints(size(10000), size(14000), 4, 12, 64, rng)
        return a, a.shape[1], "local multipoint constraints, C^T"
    if name == "constraints_distributed":
        a = constraints(size(3000), size(21000), 60, 160, 260, rng)
        return a, a.shape[1], "many master DOFs per constraint, C^T"
    if name == "constraints_dependent":
        a = constraints(size(3200), size(5000), 4, 12, 64, rng)
        rank = a.shape[1]
        duplicate = min(rank, max(2, round(24 * scale)))
        cols = rng.choice(rank, size=duplicate, replace=False)
        zero = sparse.csc_matrix((a.shape[0], 5))
        a = canonical(sparse.hstack([a, a[:, cols], zero]))
        return a, rank, f"exact duplicate ({duplicate}) and empty (5) columns"
    raise ValueError(f"Unknown matrix: {name}")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("qr_matrices"))
    parser.add_argument("--scale", type=float, default=1.0,
                        help="approximately multiply row/column counts by this factor")
    parser.add_argument("--seed", type=int, default=20261229)
    parser.add_argument("--only", nargs="+", choices=CASES,
                        help="generate only the selected named cases")
    parser.add_argument("--list", action="store_true", help="list case names and exit")
    parser.add_argument("--force", action="store_true", help="allow replacing matrix files")
    args = parser.parse_args()
    if args.list:
        print("\n".join(CASES))
        return
    if not np.isfinite(args.scale) or args.scale <= 0 or args.seed < 0:
        parser.error("--scale must be finite and positive; --seed nonnegative")
    names = list(dict.fromkeys(args.only or CASES))
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.force:
        for name in names:
            if (args.out / (name + ".mtx")).exists():
                parser.error(f"{name}.mtx already exists (use --force or a different --out)")
    fields = ("name", "rows", "cols", "nnz", "expected_rank", "seed", "scale",
              "version", "sha256", "description")
    entries = []
    for name in names:
        start = time.perf_counter()
        a, rank, description = generate(name, args.scale, args.seed)
        path = args.out / (name + ".mtx")
        tmp = args.out / (name + ".mtx.tmp")
        # Give mmwrite a stream: some SciPy versions infer extensions from paths.
        with tmp.open("wb") as stream:
            mmwrite(stream, a, field="real", precision=17, symmetry="general")
        tmp.replace(path)
        row = dict(name=name, rows=a.shape[0], cols=a.shape[1], nnz=a.nnz,
                   expected_rank=rank, seed=args.seed, scale=args.scale, version=VERSION,
                   sha256=sha256(path), description=description)
        entries.append(row)
        print(f"{name:25s} {a.shape[0]:7d} x {a.shape[1]:7d} "
              f"nnz={a.nnz:10d} rank={rank:7d}  {time.perf_counter()-start:.2f} s",
              flush=True)
    # This manifest describes precisely the files generated by this invocation.
    with (args.out / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(entries)


if __name__ == "__main__":
    main()
