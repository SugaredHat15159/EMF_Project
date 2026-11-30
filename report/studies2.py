"""Follow-up studies:  python report/studies2.py  -> report/results/studies2.json

1. Harmonic vs arithmetic face mean where current actually crosses the interface
   (off-centre depths).  At hemisphere contact the field is radial, nothing crosses
   z = 0, and the choice cannot matter -- that is itself a result.
2. Design inversion with the error bar carried through.  The lesion depends on the
   chain only through the seating depth, so
       lesion ratio 0.9  ->  depth d*  ->  angle error  ->  required |B|
   is inverted in closed form, once per grid resolution.  The spread across grids is
   the error bar on the recommended field.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from emlab import constants as C                       # noqa: E402
from emlab import conduction as cd                     # noqa: E402
from emlab import thermal as th                        # noqa: E402
from emlab.geometry import AblationSettings, CoilPair, TipMagnet  # noqa: E402

OUT = {}
T0 = time.time()


def log(m):
    print(f"[{time.time()-T0:6.1f}s] {m}", flush=True)


# ------------------------------------------------------------------ 1. means
rows = []
for sm, label in ((C.SIGMA_MYOCARDIUM, "0.54/0.70"), (0.007, "0.007/0.70")):
    for depth in (0.5e-3, 1.0e-3, 3.0e-3):
        for n in (12, 24):
            r = {"contrast": label, "depth_mm": depth * 1e3, "n": n}
            for name, fn in (("harmonic", cd.harmonic_mean), ("arithmetic", cd.arithmetic_mean)):
                cd.FACE_MEAN = fn
                o = cd.solve(AblationSettings(depth=depth, sigma_myocardium=sm, cells_per_tip_radius=n))
                r[name] = {"Z": o["impedance"], "frac": o["fraction_myocardium"],
                           "lesion": o["lesion_volume"] * 1e9}
            cd.FACE_MEAN = cd.harmonic_mean
            rows.append(r)
            log(f"means {label} d={depth*1e3} n={n}: H Z={r['harmonic']['Z']:.3f} A Z={r['arithmetic']['Z']:.3f}")
OUT["means"] = rows

# ------------------------------------------------------------------ 2. design inversion
a, s = C.ELECTRODE_RADIUS, C.INSERTION_STROKE
m = TipMagnet().moment_magnitude
k = C.SHAFT_STIFFNESS
depths = np.round(np.arange(0.70, 1.70, 0.05), 3)       # mm; 1.66 = perfect aim added
depths = np.append(depths, s * 1e3)
curves = {}
for n in (12, 24, 32):
    L = []
    for d in depths:
        L.append(cd.solve(AblationSettings(depth=d * 1e-3, cells_per_tip_radius=n))["lesion_volume"] * 1e9)
    curves[n] = L
    log(f"lesion curve n={n} done")
OUT["design_depths_mm"] = list(depths)
OUT["design_lesion"] = {str(n): v for n, v in curves.items()}


def depth_to_error(d):
    """Invert seating_depth: d = s cos(e) - a (1 - cos e)  ->  cos e = (d + a)/(s + a)."""
    return float(np.arccos((d + a) / (s + a)))


def error_to_B(err, cmd):
    """Torque balance at the reached angle theta = cmd - err: k theta = m B sin(err)."""
    theta = cmd - err
    return k * theta / (m * np.sin(err))


design = {}
for crit in (0.85, 0.90, 0.95):
    per = {}
    for n, L in curves.items():
        L = np.array(L); ratio = L[:-1] / L[-1]; dd = depths[:-1] * 1e-3
        # smallest depth beyond which every ratio stays >= crit (robust to staircase jitter)
        ok = ratio >= crit
        idx = None
        for i in range(len(ok)):
            if ok[i:].all():
                idx = i
                break
        if idx is None or idx == 0:
            per[str(n)] = None
            continue
        # linear interpolation between the last failing and first passing point
        d0, d1, r0, r1 = dd[idx - 1], dd[idx], ratio[idx - 1], ratio[idx]
        dstar = d0 + (crit - r0) * (d1 - d0) / (r1 - r0) if r1 != r0 else d1
        e = depth_to_error(dstar)
        per[str(n)] = {"d_star_mm": dstar * 1e3, "err_deg": np.degrees(e),
                       "B_75_mT": error_to_B(e, np.radians(75)) * 1e3,
                       "B_60_mT": error_to_B(e, np.radians(60)) * 1e3,
                       "L_perfect": float(L[-1])}
    design[str(crit)] = per
    log(f"crit {crit}: " + ", ".join(f"n={n}: {v['B_75_mT']:.0f} mT" if v else f"n={n}: -" for n, v in per.items()))
OUT["design"] = design


def cost(B_mT):
    c = CoilPair(current=C.COIL_CURRENT * B_mT / 79.64)
    return {"I_A": c.current, "P_kW": th.coil_dissipation(c) / 1e3, "P_pair_kW": 2 * th.coil_dissipation(c) / 1e3,
            "F_N": th.force_between_coils(c, 360), "J_Amm2": th.current_density(c) / 1e6,
            "dT_free_K": th.temperature_rise(c), "water_Lmin_dT10": th.coil_dissipation(c) / (4186 * 10) * 60,
            "h_needed_dT40": th.coil_dissipation(c) / (th.convective_area(c) * 40)}


OUT["costs"] = {str(b): cost(b) for b in (79.64, 100, 120, 140, 160, 180, 200)}
(ROOT / "report" / "results" / "studies2.json").write_text(json.dumps(OUT, indent=1, default=float))
log("done")
