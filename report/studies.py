"""Validation and design studies for the report, beyond what scripts/m1..m5 print.

    python report/studies.py          -> report/results/studies.json

Every number in the report that does not come from scripts/m*.py comes from here.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from emlab import constants as C                      # noqa: E402
from emlab import magnetostatics as ms                # noqa: E402
from emlab import steering as st                      # noqa: E402
from emlab import thermal as th                       # noqa: E402
from emlab import conduction as cd                    # noqa: E402
from emlab.geometry import (AblationSettings, Catheter, CoilPair,  # noqa: E402
                            TipMagnet, seating_depth)

OUT = {}
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


# =========================================================== M1 magnetostatics
log("M1")
coil = CoilPair()
z = np.linspace(-0.30, 0.30, 241)
pts = np.stack([np.zeros_like(z), np.zeros_like(z), z], axis=1)
B = ms.coil_pair_field(pts, coil, n_seg=400)
ref = ms.on_axis_pair_bz(z, coil)
rel = np.abs(B[:, 2] - ref) / np.abs(ref)
OUT["m1_axis_worst_rel_err"] = float(rel.max())
OUT["m1_axis_worst_transverse_T"] = float(np.abs(B[:, :2]).max())
OUT["m1_centre_mT"] = float(B[np.argmin(np.abs(z)), 2] * 1e3)
OUT["m1_centre_closed_mT"] = float((0.8) ** 1.5 * C.MU0 * coil.ampere_turns / coil.radius * 1e3)

# segment convergence at z = 100 mm on one loop, extended to the floating-point floor
conv = []
for n in [12, 24, 48, 96, 192, 384, 768, 1536, 3072, 6144, 12288, 24576, 49152]:
    mid, vec = ms.loop_segments(coil.radius, 0.0, n)
    bz = ms.biot_savart(np.array([[0, 0, 0.1]]), mid, vec, coil.ampere_turns)[0, 2]
    ex = ms.on_axis_loop_bz(0.1, coil.radius, coil.ampere_turns)
    conv.append((n, float(abs(bz - ex) / ex)))
OUT["m1_seg_convergence"] = conv

# uniformity on axis and in the cube, pair vs single coil
zz = np.linspace(-0.05, 0.05, 101)
OUT["m1_unif_axis_pair"] = ms.uniformity(ms.on_axis_pair_bz(zz, coil))
OUT["m1_unif_axis_single"] = ms.uniformity(
    ms.on_axis_loop_bz(zz, coil.radius, coil.current, 2 * coil.turns))
cube = ms.working_volume_points(0.05, 11)
bc = np.linalg.norm(ms.coil_pair_field(cube, coil, 400), axis=1)
OUT["m1_unif_cube"] = ms.uniformity(bc)
OUT["m1_cube_min_mT"], OUT["m1_cube_max_mT"] = float(bc.min() * 1e3), float(bc.max() * 1e3)

# =========================================================== M2 steering
log("M2")
cat = Catheter()
m0, k0 = cat.magnet.moment_magnitude, cat.shaft_stiffness
OUT["m2_m_mAm2"] = m0 * 1e3
OUT["m2_mB_baseline_mNm"] = m0 * OUT["m1_centre_mT"] * 1e-3 * 1e3

# loop-integral checks across tilts
chk = []
for tilt_deg in [0, 15, 30, 45, 60, 75, 90]:
    mid, vec, I = st.equivalent_loop(cat.magnet, np.radians(tilt_deg), 180)
    Bu = np.array([0.0, 0.0, 0.0796])
    F = st.force_on_loop(mid, vec, I, Bu)
    T = st.torque_on_loop(mid, vec, I, Bu)
    mv = st.moment_vector(cat.magnet, (np.sin(np.radians(tilt_deg)), 0, np.cos(np.radians(tilt_deg))))
    TmB = np.cross(mv, Bu)
    denom = max(np.linalg.norm(TmB), 1e-30)
    chk.append({"tilt": tilt_deg, "F": float(np.linalg.norm(F)),
                "T_loop": float(T[1]), "T_mxB": float(TmB[1]),
                "rel": float(np.linalg.norm(T - TmB) / denom) if tilt_deg else 0.0})
OUT["m2_checks"] = chk
# loop integral error against segments
OUT["m2_torque_err_vs_nseg"] = []
for n in [12, 24, 48, 96, 180, 360]:
    mid, vec, I = st.equivalent_loop(cat.magnet, np.radians(45), n)
    T = st.torque_on_loop(mid, vec, I, np.array([0, 0, 0.0796]))
    mv = st.moment_vector(cat.magnet, (np.sin(np.pi / 4), 0, np.cos(np.pi / 4)))
    TmB = np.cross(mv, [0, 0, 0.0796])
    OUT["m2_torque_err_vs_nseg"].append((n, float(np.linalg.norm(T - TmB) / np.linalg.norm(TmB))))

# command vs achieved, fine curves
cmd = np.radians(np.linspace(0, 90, 91))
OUT["m2_curves"] = {f"{b*1e3:.0f}": [np.degrees(st.equilibrium_tilt(c, b, cat)) for c in cmd]
                    for b in (0.040, 0.0796, 0.160, 0.320)}
OUT["m2_cmd_deg"] = list(np.degrees(cmd))


def need_ratio(commanded_deg, err_deg):
    """m|B|/k required so the error at this command is err_deg (rad^-1 units)."""
    th_ = np.radians(commanded_deg - err_deg)
    return th_ / np.sin(np.radians(err_deg))


levers = []
for cmd_deg in (60, 75):
    for err_deg in (10, 5):
        r = need_ratio(cmd_deg, err_deg)                  # required m|B|/k
        r0 = m0 * 0.0796 / k0                             # baseline
        levers.append({"cmd": cmd_deg, "err": err_deg, "factor": r / r0,
                       "B_mT": r * k0 / m0 * 1e3,
                       "P_kW_per_coil": th.coil_dissipation() / 1e3 * (r / r0) ** 2,
                       "magnet_len_mm": TipMagnet().length * 1e3 * r / r0,
                       "k_mNm": k0 / (r / r0) * 1e3})
OUT["m2_levers"] = levers
OUT["m2_baseline_ratio"] = m0 * 0.0796 / k0

# =========================================================== M3 coil budget
log("M3")
OUT["m3_R_mohm"] = th.coil_resistance() * 1e3
OUT["m3_P_kW"] = th.coil_dissipation() / 1e3
OUT["m3_J_Amm2"] = th.current_density() / 1e6
OUT["m3_F_N"] = th.force_between_coils()
OUT["m3_Aconv_m2"] = th.convective_area()
OUT["m3_dT_K"] = th.temperature_rise()
OUT["m3_wrong_NI_P_MW"] = coil.ampere_turns ** 2 * th.coil_resistance() / 1e6
# gauge trade: fixed N, I (fixed field); vary conductor area
gauge = []
for f in [0.25, 0.5, 1.0, 2.0, 4.0]:
    c = CoilPair(wire_area=C.COIL_WIRE_AREA * f)
    side = np.sqrt(c.wire_area)
    gauge.append({"area_mm2": c.wire_area * 1e6, "side_mm": side * 1e3,
                  "R_mohm": th.coil_resistance(c) * 1e3, "P_kW": th.coil_dissipation(c) / 1e3,
                  "J_Amm2": th.current_density(c) / 1e6, "dT_K": th.temperature_rise(c),
                  "Cu_kg": c.wire_length * c.wire_area * 8960.0})
OUT["m3_gauge"] = gauge
# cooling requirement for the baseline
P = th.coil_dissipation(); A = th.convective_area()
OUT["m3_h_needed"] = {str(dt): P / (A * dt) for dt in (40, 60, 80)}
OUT["m3_water_Lmin_dT10"] = P / (4186.0 * 10.0) * 60.0       # kg/s -> L/min
# force vs current
OUT["m3_force_vs_I"] = [(I, th.force_between_coils(CoilPair(current=I), 360)) for I in (50, 100, 200, 300, 400)]
OUT["m3_wire_check_ohm"] = th.wire_resistance(50.0, np.pi * 0.02 ** 2)
OUT["m3_ampere_check"] = th.force_per_length_parallel_wires(1.0, 1.0, 1.0)

# =========================================================== σ vs ωε at 500 kHz
log("quasi-static check")
EPS0 = C.EPS0


def cole4(f, p):
    w = 2 * np.pi * f
    eps = p["ef"] + 0j
    for d, t, a in p["terms"]:
        eps += d / (1 + (1j * w * t) ** (1 - a))
    eps += p["sig"] / (1j * w * EPS0)
    return eps


GAB = {   # Gabriel, Lau & Gabriel 1996 (Phys. Med. Biol. 41:2271), 4-Cole-Cole parameters
    "blood": {"ef": 4.0, "sig": 0.700, "terms": [(56.0, 8.377e-12, 0.10), (5200.0, 132.629e-9, 0.10),
                                                 (0.0, 159.155e-6, 0.20), (0.0, 15.915e-3, 0.0)]},
    "heart": {"ef": 4.0, "sig": 0.050, "terms": [(50.0, 7.958e-12, 0.10), (1200.0, 159.155e-9, 0.05),
                                                 (4.5e5, 72.343e-6, 0.22), (2.5e7, 4.547e-3, 0.0)]},
}
qs = {}
f = 500e3
w = 2 * np.pi * f
for name, p in GAB.items():
    e = cole4(f, p)
    er = e.real
    sig_eff = -e.imag * w * EPS0
    sig_kit = C.SIGMA_BLOOD if name == "blood" else C.SIGMA_MYOCARDIUM
    qs[name] = {"eps_r": float(er), "sigma_gabriel": float(sig_eff), "omega_eps": float(w * EPS0 * er),
                "ratio_gabriel": float(sig_eff / (w * EPS0 * er)),
                "sigma_kit": sig_kit, "ratio_kit": float(sig_kit / (w * EPS0 * er))}
OUT["quasistatic_500kHz"] = qs
# wavelength in tissue vs domain size
for name in qs:
    epsc = cole4(f, GAB[name])
    k = w * np.sqrt(C.MU0 * EPS0 * epsc)
    qs[name]["wavelength_m"] = float(2 * np.pi / np.real(k))
    qs[name]["skin_depth_m"] = float(1 / abs(np.imag(k)))

# =========================================================== M4 conduction
log("M4 refinement")
closed = cd.analytic_resistance(AblationSettings(depth=2e-3), straddling=True)
OUT["m4_closed_ohm"] = closed
ref_rows = []
for n in (6, 8, 12, 16, 24, 32):
    t1 = time.time()
    s = AblationSettings(depth=2e-3, cells_per_tip_radius=n)
    o = cd.solve(s)
    ref_rows.append({"n": n, "h_mm": s.cell_size * 1e3, "Z": o["impedance"],
                     "err": o["impedance"] / closed - 1, "frac": o["fraction_myocardium"],
                     "lesion_mm3": o["lesion_volume"] * 1e9, "secs": time.time() - t1})
    log(f"   n={n} Z={o['impedance']:.3f} lesion={o['lesion_volume']*1e9:.1f}")
OUT["m4_refine"] = ref_rows
# first-order fit err = c*h (+ e0) on the finest three
hs = np.array([r["h_mm"] for r in ref_rows]); es = np.array([r["err"] for r in ref_rows])
sl, ic = np.polyfit(hs[-3:], es[-3:], 1)
OUT["m4_fit_slope_per_mm"], OUT["m4_fit_intercept"] = float(sl), float(ic)
OUT["m4_order"] = float(np.log(ref_rows[-3]["err"] / ref_rows[-1]["err"]) / np.log(ref_rows[-3]["h_mm"] / ref_rows[-1]["h_mm"]))
# Richardson (first order) for Z and lesion from 12 & 24
r12 = next(r for r in ref_rows if r["n"] == 12); r24 = next(r for r in ref_rows if r["n"] == 24)
OUT["m4_Z_extrap"] = 2 * r24["Z"] - r12["Z"]
OUT["m4_lesion_extrap"] = 2 * r24["lesion_mm3"] - r12["lesion_mm3"]
OUT["m4_lesion_err12"] = r12["lesion_mm3"] / OUT["m4_lesion_extrap"] - 1

# single conductivity check
s1 = AblationSettings(depth=0.0, sigma_myocardium=C.SIGMA_BLOOD, cells_per_tip_radius=12)
s1c = AblationSettings(depth=2e-3, sigma_myocardium=C.SIGMA_BLOOD, cells_per_tip_radius=12)
o1 = cd.solve(s1c)
OUT["m4_uniform_Z12"] = o1["impedance"]
OUT["m4_uniform_closed"] = cd.analytic_resistance(s1c, straddling=False)

# harmonic vs arithmetic, at baseline contrast and at 100:1
log("M4 harmonic vs arithmetic")
hv = []
for label, sm in (("baseline 0.54/0.70", C.SIGMA_MYOCARDIUM), ("high contrast 0.007/0.70", 0.007)):
    s = AblationSettings(depth=2e-3, sigma_myocardium=sm, cells_per_tip_radius=12)
    row = {"case": label, "closed": cd.analytic_resistance(s),
           "ratio": sm / (sm + C.SIGMA_BLOOD)}
    for mean_name, fn in (("harmonic", cd.harmonic_mean), ("arithmetic", cd.arithmetic_mean)):
        cd.FACE_MEAN = fn
        o = cd.solve(s)
        row[mean_name] = {"Z": o["impedance"], "frac": o["fraction_myocardium"],
                          "lesion": o["lesion_volume"] * 1e9}
    cd.FACE_MEAN = cd.harmonic_mean
    hv.append(row)
    log(f"   {label}: {row}")
OUT["m4_means"] = hv

# depth sweep (finer) for figure
log("M4 depth sweep")
depths = np.linspace(0, 4e-3, 21)
sw = []
for d in depths:
    o = cd.solve(AblationSettings(depth=float(d), cells_per_tip_radius=12))
    sw.append({"depth_mm": d * 1e3, "Z": o["impedance"], "frac": o["fraction_myocardium"],
               "lesion": o["lesion_volume"] * 1e9})
OUT["m4_sweep"] = sw
OUT["m4_Z_blood_closed"] = cd.analytic_resistance(AblationSettings(), straddling=False)
OUT["m4_Z_myo_closed"] = ((1 / 2e-3 - 1 / 0.04) / (4 * np.pi * C.SIGMA_MYOCARDIUM))

# =========================================================== M5 design
log("M5 field sweep")
cat = Catheter()
cache = {}


def lesion_at_depth(depth):
    key = round(depth * 1e7)
    if key not in cache:
        cache[key] = cd.solve(AblationSettings(depth=depth, cells_per_tip_radius=12))["lesion_volume"] * 1e9
    return cache[key]


def chain(cmd_deg, b):
    c = np.radians(cmd_deg)
    err = c - st.equilibrium_tilt(c, b, cat)
    d = float(seating_depth(err))
    return float(np.degrees(err)), d * 1e3, lesion_at_depth(d)


fields = [0.040, 0.060, 0.0796, 0.100, 0.120, 0.160, 0.200, 0.240, 0.320]
cmds = [15, 30, 45, 60, 75]
grid5 = {f"{b*1e3:.0f}": [chain(c, b) for c in cmds] for b in fields}
OUT["m5_grid"] = grid5
OUT["m5_cmds"] = cmds
ref_lesion = lesion_at_depth(C.INSERTION_STROKE)         # perfectly aimed tip
OUT["m5_lesion_perfect"] = ref_lesion

# fine field sweep at the steepest command
fine_B = np.linspace(0.030, 0.320, 59)
fine = [(float(b * 1e3),) + chain(75, b) for b in fine_B]
OUT["m5_fine75"] = fine


def coil_cost(b):
    c = CoilPair(current=CoilPair().current * b / 0.0796)
    return {"I_A": c.current, "P_kW": th.coil_dissipation(c) / 1e3,
            "F_N": th.force_between_coils(c, 360), "J_Amm2": th.current_density(c) / 1e6,
            "dT_free_K": th.temperature_rise(c),
            "water_Lmin_dT10": th.coil_dissipation(c) / (4186 * 10) * 60}


# design criterion: lesion at 75 deg must stay >= 90 % of the perfectly aimed lesion,
# AFTER widening by the discretisation error bar
crit = 0.90
eb = abs(OUT["m4_lesion_err12"])
need = None
for b, err, d, les in fine:
    if les * (1 - eb) >= crit * ref_lesion * (1 + 0.0):   # conservative: shrink our lesion by the error bar
        need = b
        break
OUT["m5_criterion"] = crit
OUT["m5_errbar"] = eb
OUT["m5_B_needed_mT"] = need
# relative-criterion variant: grid bias cancels when both sides come from the same grid
need_rel = next((b for b, err, d, les in fine if les >= crit * ref_lesion), None)
OUT["m5_B_needed_rel_mT"] = need_rel
OUT["m5_costs"] = {f"{b:.0f}": coil_cost(b / 1e3) for b in sorted({40, 79.6, 120, 160, need or 160, need_rel or 160})}

# =========================================================== Extension: inductance + slew
log("extension: inductance")
c0 = CoilPair()
side = np.sqrt(c0.turns * c0.wire_area)
gmd = 0.2235 * 2 * side            # geometric mean distance of a square section (0.447 * side)
L_self = C.MU0 * c0.turns ** 2 * c0.radius * (np.log(8 * c0.radius / gmd) - 2.0)
# mutual inductance via Neumann numerically: flux of coil A through coil B / I
nseg = 720
ma, va = ms.loop_segments(c0.radius, c0.centres[0], nseg)
mb, vb = ms.loop_segments(c0.radius, c0.centres[1], nseg)
R = mb[:, None, :] - ma[None, :, :]
M1 = C.MU0 / (4 * np.pi) * np.sum((vb @ va.T) / np.linalg.norm(R, axis=2))
M = c0.turns ** 2 * M1
L_series = 2 * L_self + 2 * M
dIdt = c0.current / 0.100
OUT["ext"] = {"bundle_side_mm": side * 1e3, "L_self_mH": L_self * 1e3, "M_mH": M * 1e3,
              "k_coupling": M / L_self, "L_series_mH": L_series * 1e3,
              "V_slew_V": L_series * dIdt, "V_resistive_V": 2 * th.coil_resistance(c0) * c0.current,
              "tau_LR_s": L_series / (2 * th.coil_resistance(c0)),
              "stored_J": 0.5 * L_series * c0.current ** 2}

OUT["runtime_s"] = time.time() - T0
(ROOT / "report" / "results").mkdir(parents=True, exist_ok=True)
(ROOT / "report" / "results" / "studies.json").write_text(json.dumps(OUT, indent=1, default=float))
log("done")
