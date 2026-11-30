# Magnetically Steered Cardiac Ablation

**Alex Stanek and Michael Underwood** · ECE Electromagnetic Fields and Waves, Fall 2026 · Instructor: Soumitra R. Joy, Ph.D.

Simulation of a remote magnetic navigation catheter system, end to end: coil current → magnetic field → torque on the tip magnet → seating depth against the heart wall → RF current in tissue → lesion.

- **Report:** `EM_Project_Report.pdf` (submitted separately)
- **Video demonstration:** _YouTube link — added when uploaded_

## Run it (about 1 minute)

Requires Python 3.10 or newer.

```bash
git clone https://github.com/SugaredHat15159/EM_Project_CardiacAblation.git
cd EM_Project_CardiacAblation
pip install -r requirements.txt
python run_demo.py
```

`run_demo.py` runs the 29 acceptance tests, then Milestones 1–5 in order. It pauses between steps and opens each milestone's figure as it is produced. Options:

| Command | What it does |
| --- | --- |
| `python run_demo.py --no-pause` | Runs every step without waiting for Enter |
| `python run_demo.py --no-open` | Does not open the figures (they are still saved to `figures/`) |
| `python run_demo.py --report` | Also regenerates every number and figure in the report (about 6 more minutes) |

Each step can also be run on its own:

```bash
python check.py                        # 29 acceptance tests, grouped by milestone
python scripts/m1_navigation_field.py  # each script prints its numbers and saves figures/m*.png
python scripts/m2_steering.py
python scripts/m3_coil_budget.py
python scripts/m4_tissue.py
python scripts/m5_system.py
```

On Windows, use `py` in place of `python` if `python` is not on your PATH.

## Expected results

| Milestone | Key output | Value |
| --- | --- | --- |
| Tests | `check.py` | 29 of 29 pass |
| M1 | Centre field of the Helmholtz pair | 79.6 mT (closed form 79.6 mT) |
| M1 | Uniformity over ±50 mm | 0.047 % on axis, 0.25 % in the cube |
| M2 | Achieved angle for a 60° command at 79.6 mT | 29.8° |
| M3 | Dissipation per coil, force between coils | 1.45 kW, 690 N |
| M4 | Error at 12 cells per tip radius | 7.7 %, first-order convergence |
| M4 | Impedance on contact (12 cells) | 64 → 76 Ω |
| M5 | Lesion at 40 mT, 15° → 75° command | 369 → 257 mm³ |

## What is where

| Path | Contents |
| --- | --- |
| `emlab/magnetostatics.py` | M1: Biot–Savart field of the coils (our code) |
| `emlab/steering.py` | M2: force and torque on the tip magnet, torque balance (our code) |
| `emlab/thermal.py` | M3: coil resistance, Joule loss, inter-coil force (our code) |
| `emlab/conduction.py` | M4: finite-volume conduction solver, impedance, power split, lesion (our code) |
| `emlab/constants.py`, `geometry.py`, `plotting.py`, `warmup.py` | Provided by the starter kit |
| `scripts/m1…m5` | Milestone drivers: print the numbers and save `figures/m*.png` |
| `report/studies.py`, `report/studies2.py` | Validation and design studies behind the report; results in `report/results/` |
| `report/make_figures.py` | Draws Figures 1–6 of the report into `report/figures/` |
| `tests/` | The 29 acceptance tests from the starter kit |
| `run_demo.py` | Runs everything above in order |
