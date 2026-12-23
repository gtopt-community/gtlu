#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Build lu_replay for a gtopt-lu tree and replay a set of recordings.

    run_replay.py --cases DIR --highs-src DIR --highs-build DIR \
        --gtlu TREE --build DIR --out DIR [--filter S] [--reps N]

DIR/index.json: {"cases": [{"name", "class", "mat", "ops"}, ...]}, paths
relative to DIR.  Prints, per case and per class (geometric mean), the
ratio gtlu / HFactor of time, cycles and instructions; below 1 gtlu wins.
"""

import argparse
import json
import math
import os
import pathlib
import subprocess
import sys

PHASES = (
    "factor",
    "ftran_aq",
    "ftran_dse",
    "ftran_other",
    "btran_ep",
    "btran_other",
    "update",
)


def build(args):
    """Configure (once) and build the replay binary; return its path."""
    bdir = pathlib.Path(args.build)
    bdir.mkdir(parents=True, exist_ok=True)
    here = pathlib.Path(__file__).resolve().parent
    if not (bdir / "build.ninja").exists():
        cmd = [
            "cmake",
            "-S",
            str(here),
            "-B",
            str(bdir),
            "-G",
            "Ninja",
            "-DCMAKE_BUILD_TYPE=Release",
            f"-DCMAKE_C_COMPILER={args.cc}",
            f"-DCMAKE_CXX_COMPILER={args.cxx}",
            f"-DGTLU_SOURCE_DIR={pathlib.Path(args.gtlu).resolve()}",
            f"-DHIGHS_SOURCE_DIR={args.highs_src}",
            f"-DHIGHS_BUILD_DIR={args.highs_build}",
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    subprocess.run(
        ["cmake", "--build", str(bdir), "-j2", "--target", "lu_replay"],
        check=True,
        stdout=sys.stderr,
    )
    return bdir / "lu_replay"


def geomean(values):
    """Geometric mean of positive numbers."""
    return math.exp(sum(math.log(v) for v in values) / len(values))


def ratio(case, key):
    """gtlu / HFactor of a total."""
    return case["gtlu"][key] / max(case["hfactor"][key], 1e-30)


def phase_sum(cases, side, phase, key="cycles"):
    """Sum over the cases of one phase, each case scaled to HFactor's
    total, so that every case weighs the same."""
    return sum(c[side]["phases"][phase][key] / c["hfactor"][key] for c in cases) / len(
        cases
    )


def show(results):
    """Tables per case and per class."""
    print(
        f"{'case':34s} {'rows':>7s} {'upd':>5s} | {'hf ms':>8s} {'gtlu ms':>8s}"
        f" | {'time':>5s} {'cyc':>5s} {'instr':>5s} | {'fill hf/gt':>11s}"
        f" {'refac':>7s} | {'max err hf / gt':>17s} | {'MB hf/gt':>11s}"
    )
    classes = {}
    for r in results:
        classes.setdefault(r["class"], []).append(r)
        h, g = r["hfactor"], r["gtlu"]
        err = [
            f"{x['check']['max_backward_error']:.1e}" if "check" in x else "-"
            for x in (h, g)
        ]
        print(
            f"{r['name']:34s} {r['rows']:7d} {r['updates']:5d} |"
            f" {1e3 * h['sec_median']:8.1f} {1e3 * g['sec_median']:8.1f} |"
            f" {ratio(r, 'sec_median'):5.2f} {ratio(r, 'cycles'):5.2f}"
            f" {ratio(r, 'instructions'):5.2f} |"
            f" {h['fill_ratio']:5.2f} {g['fill_ratio']:5.2f}"
            f" {h['refactors']:3d} {g['refactors']:3d} |"
            f" {err[0]:>8s} {err[1]:>8s} |"
            f" {h['memory_mb']:5.1f} {g['memory_mb']:5.1f}"
        )
    summary = {}
    print("\nclass geometric means, gtlu / HFactor (< 1: gtlu wins)")
    for name, cs in classes.items():
        row = {
            k: geomean([ratio(c, k) for c in cs])
            for k in ("sec_median", "sec_min", "cycles", "instructions")
        }
        row["worst_cycles"] = max(ratio(c, "cycles") for c in cs)
        summary[name] = row
        print(
            f"  {name:22s} n={len(cs)} time {row['sec_median']:.3f}"
            f" (min {row['sec_min']:.3f}) cycles {row['cycles']:.3f}"
            f" instr {row['instructions']:.3f}"
            f" worst case {row['worst_cycles']:.3f}"
        )
    print("\ncycles per phase, share of HFactor's total: HFactor > gtlu")
    print(" " * 24 + "".join(f"{p:>14s}" for p in PHASES))
    for name, cs in classes.items():
        cells = "".join(
            f"{phase_sum(cs, 'hfactor', p):7.3f}>{phase_sum(cs, 'gtlu', p):.3f}{' ':1s}"
            for p in PHASES
        )
        print(f"  {name:22s}{cells}")
    return summary


def main():
    """Command line."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cases", required=True)
    ap.add_argument("--highs-src", required=True)
    ap.add_argument("--highs-build", required=True)
    ap.add_argument("--gtlu", required=True)
    ap.add_argument("--build", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--filter", default="", help="substring of name or class")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--check", type=int, default=0)
    ap.add_argument("--cadence", default="own", choices=("own", "recorded"))
    ap.add_argument("--update-limit", default="5000", help="of BasisLu")
    ap.add_argument("--tick-scale", default="8")
    ap.add_argument("--core", default="", help="taskset core list")
    ap.add_argument("--build-only", action="store_true")
    ap.add_argument("--no-build", action="store_true")
    ap.add_argument("--cc", default="gcc-15")
    ap.add_argument("--cxx", default="g++-15")
    ap.add_argument("replay_args", nargs="*")
    args = ap.parse_args()
    if args.no_build:
        exe = pathlib.Path(args.build) / "lu_replay"
    else:
        exe = build(args)
    if args.build_only:
        return
    root = pathlib.Path(args.cases)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    index = json.loads((root / "index.json").read_text(encoding="utf-8"))
    results = []
    for c in index["cases"]:
        if args.filter not in c["name"] + " " + c["class"]:
            continue
        dest = out / f"{c['name']}.{args.cadence}.json"
        cmd = [
            str(exe),
            *("--mat", str(root / c["mat"]), "--ops", str(root / c["ops"])),
            *("--name", c["name"], "--class", c["class"]),
            *("--reps", str(args.reps), "--check", str(args.check)),
            *("--cadence", args.cadence, "--json", str(dest)),
            *("--update-limit", args.update_limit),
            *("--tick-scale", args.tick_scale),
            *args.replay_args,
        ]
        if args.core:
            cmd = ["taskset", "-c", args.core, *cmd]
        subprocess.run(cmd, check=True, env=os.environ)
        results.append(json.loads(dest.read_text(encoding="utf-8")))
    if not results:
        sys.exit("no case matches")
    summary = show(results)
    (out / f"summary.{args.cadence}.json").write_text(
        json.dumps({"summary": summary, "cases": results}, indent=1),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
