"""One-command demonstration of the whole project.

    python run_demo.py              # tests, then Milestones 1-5, pausing between steps
    python run_demo.py --no-pause   # same, without waiting for Enter
    python run_demo.py --no-open    # do not open the figures in an image viewer
    python run_demo.py --report     # also regenerate every report number and figure (about 6 min)

Authors: Alex Stanek, Michael Underwood
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable

STEPS = [
    ("Acceptance tests", ["check.py"], None,
     "All 29 of the starter kit's acceptance tests, grouped by milestone."),
    ("Milestone 1 - navigation field", ["scripts/m1_navigation_field.py"], "figures/m1_navigation_field.png",
     "Biot-Savart field of the Helmholtz pair, checked against the closed form; uniformity over +-50 mm."),
    ("Milestone 2 - steering", ["scripts/m2_steering.py"], "figures/m2_steering.png",
     "Force and torque on the tip magnet as a current loop; commanded vs achieved angle."),
    ("Milestone 3 - coil budget", ["scripts/m3_coil_budget.py"], "figures/m3_coil_budget.png",
     "Coil resistance, Joule heating, and the force pulling the two coils together."),
    ("Milestone 4 - electrode in tissue", ["scripts/m4_tissue.py"], "figures/m4_tissue.png",
     "Finite-volume solution of div(sigma grad V) = 0: grid refinement, impedance, power split, lesion."),
    ("Milestone 5 - system integration", ["scripts/m5_system.py"], "figures/m5_system.png",
     "The whole chain: field -> aim -> seating depth -> lesion, swept over commanded angle and field."),
]

REPORT_STEPS = [
    ("Report studies (validation and design)", ["report/studies.py"], None,
     "Segment convergence, gauge trade, grid refinement, quasi-static check, inductance."),
    ("Report studies, part 2", ["report/studies2.py"], None,
     "Harmonic vs arithmetic mean, and the design inversion with its error bar."),
    ("Report figures", ["report/make_figures.py"], "report/figures/fig6_design.png",
     "Redraws Figures 1-6 of the report into report/figures/."),
]


def banner(n, total, title, blurb):
    line = "=" * 74
    print(f"\n{line}\n  STEP {n} of {total}:  {title}\n  {blurb}\n{line}\n", flush=True)


def open_file(path):
    try:
        if sys.platform.startswith("win"):
            os.startfile(path)                                   # noqa: S606
        elif sys.platform == "darwin":
            subprocess.Popen(["open", path])
        else:
            subprocess.Popen(["xdg-open", path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception as exc:                                     # viewer missing: just say where it is
        print(f"  (could not open a viewer: {exc})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-pause", action="store_true", help="do not wait for Enter between steps")
    ap.add_argument("--no-open", action="store_true", help="do not open figures in an image viewer")
    ap.add_argument("--report", action="store_true", help="also regenerate the report's numbers and figures")
    args = ap.parse_args()

    steps = STEPS + (REPORT_STEPS if args.report else [])
    t_start = time.time()
    for i, (title, cmd, fig, blurb) in enumerate(steps, 1):
        banner(i, len(steps), title, blurb)
        t0 = time.time()
        result = subprocess.run([PY, *cmd], cwd=ROOT)
        if result.returncode != 0:
            print(f"\n  !! {cmd[0]} exited with code {result.returncode}")
            sys.exit(result.returncode)
        print(f"\n  done in {time.time() - t0:.1f} s")
        if fig:
            path = ROOT / fig
            print(f"  figure: {path}")
            if not args.no_open and path.exists():
                open_file(str(path))
        if not args.no_pause and i < len(steps):
            input("\n  Press Enter for the next step... ")
    print(f"\nAll steps finished in {time.time() - t_start:.0f} s.")


if __name__ == "__main__":
    main()
