"""Reproduce the results of the project from one entry point.

Every part of the project (folder) lists its steps in `<folder>/reproduce_steps.py`. This
script finds those files, checks which inputs are present, runs the steps in order and says
whether each output is identical to the version committed in the repository.

Usage (from the repository root):
    python reproduce.py                      list all steps and whether they can run
    python reproduce.py --run                run every step that can run (fast steps only)
    python reproduce.py --run --slow         also the slow steps (model fitting, simulations: hours)
    python reproduce.py --run --network      also the steps that download data from public APIs
    python reproduce.py --run --part kalshi  only one part (sim, lab, kalshi, ...)
    python reproduce.py --run --only kalshi_costs lab_cutoffs_gaps
    python reproduce.py --setup              only unpack the archives committed in the repository

A step is skipped, with the reason, when an input is missing (for example the recorded Kalshi
books, see the README) or when it is slow or needs the network and the flag was not given.
Logs of each step go to logs/<part>__<step>.log.

Adding a part: create `<folder>/reproduce_steps.py` with a list STEPS, one dict per script, in run order:
    STEPS = [dict(name="evaluate",                      # unique within the folder
                  report="Table III",                   # what it produces in the report
                  script="electricity/evaluate.py", args=[],
                  needs=["electricity/data/orders.zip"], # inputs; the step is skipped if one is missing
                  makes=["electricity/results/scores.csv"],  # outputs, compared with the committed files
                  slow=False, network=False)]           # slow: > 10 minutes; network: downloads data
Optional in the same file: PATHS (folders to put on PYTHONPATH) and setup(root). Scripts run with the
repository root as working directory; sim/, lab/, kalshi/ and the paper's code are importable.
"""
import argparse
import importlib.util
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PAPER = ROOT / "inverse_experimental_markets-main"
PART_ORDER = ["sim", "lab", "kalshi", "electricity", "enriched", "polymarket"]   # others follow alphabetically
FINAL_STEPS = [dict(
    name="notebook", report="simulator, laboratory and Kalshi tables",
    script="-m", args=["jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
          "--ExecutePreprocessor.record_timing=False", "report_tables.ipynb"],
    needs=["report_tables.ipynb"], needs_modules=["nbconvert", "matplotlib"], makes=["report_tables.ipynb"],
    env={"MPLBACKEND": "module://matplotlib_inline.backend_inline"},  # keep the figures in the notebook
    note="executed notebook, without run timestamps so a rerun gives the same file")]


def load_parts():
    """Import every <folder>/reproduce_steps.py, in PART_ORDER first."""
    files = sorted(ROOT.glob("*/reproduce_steps.py"),
                   key=lambda f: (PART_ORDER.index(f.parent.name) if f.parent.name in PART_ORDER else 99, f.parent.name))
    parts = []
    for f in files:
        spec = importlib.util.spec_from_file_location(f"steps_{f.parent.name}", f)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        parts.append((f.parent.name, mod))
    return parts


def pythonpath(parts):
    """PYTHONPATH for the steps: the paper's code and every part folder."""
    dirs = [PAPER, PAPER / "scripts"] + [ROOT / name for name, _ in parts]
    for _, mod in parts:
        dirs += [ROOT / p for p in getattr(mod, "PATHS", [])]
    seen = []
    for d in map(str, dirs):
        if d not in seen:
            seen.append(d)
    return os.pathsep.join(seen + [os.environ.get("PYTHONPATH", "")]).rstrip(os.pathsep)


def missing(step):
    """Inputs and modules a step needs that are not available."""
    out = [p for p in step.get("needs", []) if not (ROOT / p).exists()]
    for m in step.get("needs_modules", []):
        if importlib.util.find_spec(m) is None:
            out.append(f"python module '{m}'")
    return out


def git_state(paths):
    """'identical', 'changed' or 'new' compared with the committed files (None without git)."""
    if not paths or not (ROOT / ".git").exists():
        return None
    try:
        changed = subprocess.run(["git", "status", "--porcelain", "--", *paths], cwd=ROOT,
                                 capture_output=True, text=True).stdout.strip()
    except FileNotFoundError:
        return None
    if not changed:
        return "identical to committed"
    return "new (not committed)" if all(l.startswith("??") for l in changed.splitlines()) else "changed vs committed"


def describe(part, step):
    """Step label with its slow and network flags."""
    flags = [f for f, on in (("slow", step.get("slow")), ("network", step.get("network"))) if on]
    return f"{part}/{step['name']}" + (f" [{', '.join(flags)}]" if flags else "")


def main():
    """List the steps, or run them and report whether outputs match the committed files."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="store_true", help="run the steps (default: only list them)")
    ap.add_argument("--slow", action="store_true", help="include slow steps")
    ap.add_argument("--network", action="store_true", help="include steps that download data")
    ap.add_argument("--part", nargs="*", help="only these parts")
    ap.add_argument("--only", nargs="*", help="only these step names")
    ap.add_argument("--setup", action="store_true", help="only unpack committed archives")
    a = ap.parse_args()
    os.chdir(ROOT)

    parts = load_parts()
    for name, mod in parts:
        if hasattr(mod, "setup"):
            mod.setup(ROOT)
    if a.setup:
        print("setup done")
        return 0
    if not (PAPER / "data" / "preprocessed").exists():
        print(f"NOTE: the paper's repository is missing at {PAPER.name}/ (see README, 'Setup'). "
              "Steps that need it will be skipped.\n")

    plan = [(name, s) for name, mod in parts for s in mod.STEPS] + [("all", s) for s in FINAL_STEPS]
    if a.part:
        plan = [(p, s) for p, s in plan if p in a.part]
    if a.only:
        plan = [(p, s) for p, s in plan if s["name"] in a.only]

    env = {**os.environ, "PYTHONPATH": pythonpath(parts), "MPLBACKEND": "Agg"}
    (ROOT / "logs").mkdir(exist_ok=True)
    summary = []
    for part, s in plan:
        label = describe(part, s)
        reason = None
        if s.get("slow") and not a.slow and a.run:
            reason = "slow (add --slow)"
        elif s.get("network") and not a.network and a.run:
            reason = "downloads data (add --network)"
        miss = missing(s)
        if miss and not reason:
            reason = "missing: " + ", ".join(miss)
        if not a.run:
            status = "ready" if not miss else "missing: " + ", ".join(miss)
            print(f"{label:45s} {s.get('report', ''):38s} {status}")
            continue
        if reason:
            print(f"SKIP {label}: {reason}")
            summary.append((label, "skipped", reason))
            continue
        cmd = [sys.executable] + ([s["script"]] if s["script"] != "-m" else ["-m"]) + list(s.get("args", []))
        print(f"RUN  {label}: {' '.join(cmd[1:])}", flush=True)
        t0 = time.time()
        log = ROOT / "logs" / f"{part}__{s['name']}.log"
        with open(log, "w") as fh:
            r = subprocess.run(cmd, cwd=ROOT, env={**env, **s.get("env", {})}, stdout=fh, stderr=subprocess.STDOUT)
        dt = time.time() - t0
        if r.returncode:
            print(f"     FAILED after {dt:.0f} s (exit {r.returncode}); see {log.relative_to(ROOT)}")
            summary.append((label, "FAILED", str(log.relative_to(ROOT))))
            continue
        state = git_state(s.get("makes", []))
        print(f"     done in {dt:.0f} s" + (f"; outputs {state}" if state else ""))
        summary.append((label, "done", state or ""))

    if a.run:
        print("\nSummary")
        for label, status, info in summary:
            print(f"  {status:8s} {label:45s} {info}")
        return 1 if any(st == "FAILED" for _, st, _ in summary) else 0
    print("\nRun them with: python reproduce.py --run   (add --slow and --network for everything)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
