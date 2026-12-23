#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Structure / numerics fingerprints of square sparse matrices, and the
near-duplicate rule of the literature corpus.

    python3 -I tools/literature/fingerprint.py OUT.json FILE.mtx...
        [--jobs N] [--max-nnz-kappa 3000000]

Per matrix: n, nnz, pattern / value symmetry, zero diagonal count,
structural rank, number of BTF blocks (maximum matching + strongly
connected components) and the largest block, diagonal dominance (share
of rows), dense columns, kappa_1 estimate (SuperLU + Hager-Higham via
scipy onenormest) and the element growth max|U| / max|A| of GEPP
(SuperLU, diag_pivot_thresh 1, no equilibration), and the failure tags
derived from them.  scipy only; reads Matrix Market (.mtx, .mtx.gz).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import scipy.io
import scipy.sparse as sp
import scipy.sparse.csgraph as csg
import scipy.sparse.linalg as spla

EPS = np.finfo(float).eps


def read(path: str) -> sp.csc_matrix:
    a = scipy.io.mmread(path)
    return sp.csc_matrix(a, dtype=float)


def matched_rows(a: sp.csc_matrix) -> np.ndarray:
    """The row matched to each column by a maximum matching, -1 if none.

    A unit-capacity maximum flow source -> columns -> rows -> sink with
    scipy's Dinic: `maximum_bipartite_matching` runs for minutes on some
    of the corpus (Hamrle2, hydr1, av41092, cont-201)."""
    m, n = a.shape
    entries = sp.coo_matrix(a)
    cols, rows = np.arange(n), n + np.arange(m)
    source, sink = n + m, n + m + 1
    tail = np.concatenate([np.full(n, source), entries.col, rows])
    head = np.concatenate([cols, n + entries.row, np.full(m, sink)])
    arcs = sp.csr_matrix(
        (np.ones(tail.size, dtype=np.int32), (tail, head)), shape=(sink + 1, sink + 1)
    )
    flow = csg.maximum_flow(arcs, source, sink, method="dinic").flow
    used = sp.coo_matrix(flow[:n, n : n + m])
    pairs = used.data > 0
    row_of = np.full(n, -1, dtype=np.int64)
    row_of[used.row[pairs]] = used.col[pairs]
    return row_of


def btf(a: sp.csc_matrix) -> tuple[int, int, int]:
    """(structural rank, #BTF blocks, largest block) of a square matrix."""
    match = matched_rows(a)
    n = a.shape[0]
    srank = int((match >= 0).sum())
    if srank < n:
        return srank, 0, 0
    # column j is matched to row match[j]: permute rows so the matched
    # entry sits on the diagonal, then SCC of the directed graph
    a_perm = sp.csc_matrix(a)[match, :]
    nblk, labels = csg.connected_components(a_perm, directed=True, connection="strong")
    sizes = np.bincount(labels)
    return srank, int(nblk), int(sizes.max())


def kappa_growth(a: sp.csc_matrix, max_nnz: int) -> dict:
    out: dict = {}
    if a.nnz > max_nnz:
        return {"kappa1_est": None, "growth_gepp": None, "skipped": "size"}
    try:
        lu = spla.splu(
            a,
            permc_spec="COLAMD",
            diag_pivot_thresh=1.0,
            options={"Equil": False, "SymmetricMode": False},
        )
    except RuntimeError as e:  # exactly singular
        return {"kappa1_est": math.inf, "growth_gepp": None, "lu_error": str(e)}
    amax = float(abs(a).max())
    umax = float(abs(lu.U).max()) if lu.U.nnz else 0.0
    out["growth_gepp"] = umax / amax if amax > 0 else None
    out["fill_ratio"] = (lu.L.nnz + lu.U.nnz - a.shape[0]) / max(a.nnz, 1)
    n = a.shape[0]
    op = spla.LinearOperator(
        (n, n),
        matvec=lambda x: lu.solve(np.asarray(x, dtype=float).ravel()),
        rmatvec=lambda x: lu.solve(np.asarray(x, dtype=float).ravel(), trans="T"),
        dtype=float,
    )
    try:
        inv_norm = float(spla.onenormest(op))
    except (ValueError, RuntimeError):
        inv_norm = math.inf
    out["kappa1_est"] = float(spla.norm(a, 1)) * inv_norm
    if not math.isfinite(out["kappa1_est"]):
        out["kappa1_est"] = math.inf
    return out


def fingerprint(path: str, max_nnz: int = 3_000_000) -> dict:
    a = read(path)
    m, n = a.shape
    fp: dict = {"file": path, "n": n, "m": m, "nnz": int(a.nnz)}
    if m != n:
        fp["square"] = False
        return fp
    a.sum_duplicates()
    a.eliminate_zeros()
    pat = sp.csc_matrix((np.ones(a.nnz), a.indices, a.indptr), shape=a.shape)
    pt = pat.T.tocsc()
    both = pat.multiply(pt).nnz
    offd = a.nnz - int((a.diagonal() != 0).sum())
    diag_both = int((a.diagonal() != 0).sum())
    fp["pattern_symmetry"] = (both - diag_both) / offd if offd > 0 else 1.0
    diff = abs(a - a.T)
    fp["numeric_symmetric"] = bool(diff.nnz == 0 or diff.max() <= 1e-14 * abs(a).max())
    d = np.abs(a.diagonal())
    fp["zero_diagonal"] = int((d == 0).sum())
    rowsum = np.asarray(abs(a).sum(axis=1)).ravel() - d
    fp["diag_dominant_rows"] = float((d >= rowsum).mean())
    colcnt = np.diff(a.indptr)
    rowcnt = np.bincount(a.indices, minlength=n)
    fp["max_col_count"] = int(colcnt.max())
    fp["max_row_count"] = int(rowcnt.max())
    dense_lim = max(10.0 * a.nnz / n, math.sqrt(n), 10.0)
    fp["dense_columns"] = int((colcnt > dense_lim).sum())
    fp["dense_rows"] = int((rowcnt > dense_lim).sum())
    absv = np.abs(a.data)
    absv = absv[absv > 0]
    fp["value_range"] = float(absv.max() / absv.min()) if absv.size else 1.0
    fp["unit_columns"] = int(
        sum(1 for j in range(n) if colcnt[j] == 1 and abs(a.data[a.indptr[j]]) == 1.0)
    )
    srank, nblk, big = btf(a)
    fp["structural_rank"] = srank
    fp["btf_blocks"] = nblk
    fp["btf_largest"] = big
    fp.update(kappa_growth(a, max_nnz))
    fp["tags"] = tags(fp)
    return fp


def tags(fp: dict) -> list[str]:
    t = []
    n = fp["n"]
    if fp.get("structural_rank", n) < n:
        t.append("structurally_singular")
    if fp.get("zero_diagonal", 0) > 0:
        t.append("needs_matching")
    k = _num(fp.get("kappa1_est"))
    if k is not None and k > 1e10:
        t.append("ill_conditioned")
    g = _num(fp.get("growth_gepp"))
    if g is not None and g > 1e3:
        t.append("high_growth")
    if fp.get("dense_columns", 0) > 0 or fp.get("dense_rows", 0) > 0:
        t.append("dense_column")
    if fp.get("value_range", 1.0) > 1e8:
        t.append("badly_scaled")
    if fp.get("btf_blocks", 0) > 0.5 * n:
        t.append("btf_many_blocks")
    if fp.get("unit_columns", 0) > 0.3 * n:
        t.append("hypersparse_rhs")
    if fp.get("numeric_symmetric") and fp.get("zero_diagonal", 0) > 0:
        t.append("saddle_point")
    return t


def _num(v) -> float | None:
    """A fingerprint number (JSON keeps inf / nan as strings)."""
    if v is None:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def near_duplicate(a: dict, b: dict) -> bool:
    """Same structure class within tolerance: n and nnz/n within 15 %,
    pattern symmetry within 0.05, BTF share within 0.1, kappa within 10x,
    growth within 10x, same tag set."""
    if a.get("n", 0) == 0 or b.get("n", 0) == 0:
        return False

    def close(x, y, rel):
        return abs(x - y) <= rel * max(abs(x), abs(y), 1e-300)

    if not close(a["n"], b["n"], 0.15):
        return False
    if not close(a["nnz"] / a["n"], b["nnz"] / b["n"], 0.15):
        return False
    if abs(a.get("pattern_symmetry", 0) - b.get("pattern_symmetry", 0)) > 0.05:
        return False
    sa = a.get("btf_blocks", 0) / a["n"]
    sb = b.get("btf_blocks", 0) / b["n"]
    if abs(sa - sb) > 0.1:
        return False
    for key in ("kappa1_est", "growth_gepp"):
        x, y = _num(a.get(key)), _num(b.get(key))
        if (
            x
            and y
            and math.isfinite(x)
            and math.isfinite(y)
            and abs(math.log10(x) - math.log10(y)) > 1.0
        ):
            return False
    return set(a.get("tags", [])) == set(b.get("tags", []))


def _finite(v):
    if isinstance(v, float) and not math.isfinite(v):
        return "inf" if v > 0 else "nan"
    return v


def _safe(path: str, max_nnz: int) -> dict:
    try:
        fp = fingerprint(path, max_nnz)
    except (ValueError, RuntimeError, MemoryError) as e:
        return {"file": path, "error": str(e)}
    return {k: _finite(v) for k, v in fp.items()}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("out")
    ap.add_argument("files", nargs="+")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--max-nnz-kappa", type=int, default=3_000_000)
    args = ap.parse_args()
    with ProcessPoolExecutor(args.jobs) as ex:
        res = list(ex.map(_safe, args.files, [args.max_nnz_kappa] * len(args.files)))
    Path(args.out).write_text(
        json.dumps(res, indent=1, default=float) + "\n", encoding="utf-8"
    )
    bad = [r for r in res if "error" in r]
    for r in bad:
        print(f"error {r['file']}: {r['error']}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
