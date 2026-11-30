"""Report-quality figures.   python report/make_figures.py  ->  report/figures/fig*.png

Reads report/results/studies.json and studies2.json (from report/studies*.py) and
recomputes the two field maps directly from the emlab code.  Style: one sans face,
recessive grid, thin marks, field strength always on the same light-to-dark blue ramp.
"""

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from emlab import constants as C                       # noqa: E402
from emlab import magnetostatics as ms                 # noqa: E402
from emlab import thermal as th                        # noqa: E402
from emlab import conduction as cd                     # noqa: E402
from emlab.geometry import AblationSettings, CoilPair  # noqa: E402

RES = ROOT / "report" / "results"
S = json.loads((RES / "studies.json").read_text())
S2 = json.loads((RES / "studies2.json").read_text())
OUT = ROOT / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------ style
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
BLUE, ORANGE = "#2a78d6", "#eb6834"
RAMP = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5",
        "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]
SEQ = LinearSegmentedColormap.from_list("seqblue", ["#f7fafd"] + RAMP)
FIELD = {40: "#86b6ef", 80: "#3987e5", 160: "#1c5cab", 320: "#0d366b"}   # ordinal ramp
GRIDS = {"12": "#86b6ef", "24": "#2a78d6", "32": "#0d366b"}             # grid resolution ramp

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5,
    "axes.labelsize": 8, "xtick.labelsize": 7.2, "ytick.labelsize": 7.2,
    "legend.fontsize": 7.2, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
    "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
    "axes.titlecolor": INK, "lines.linewidth": 1.5, "savefig.dpi": 300,
    "figure.dpi": 110, "mathtext.default": "regular",
    "figure.constrained_layout.use": True,
    "figure.constrained_layout.w_pad": 0.06, "figure.constrained_layout.h_pad": 0.06,
    "figure.constrained_layout.wspace": 0.06,
})
W = 6.5  # inches, full text width
plain = FuncFormatter(lambda v, _: f"{v:g}")


def style(ax, xl="", yl="", title=""):
    ax.set_xlabel(xl); ax.set_ylabel(yl)
    if title:
        ax.set_title(title, loc="left", pad=5, fontweight="bold")
    ax.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=2.5, width=0.6)
    return ax


def logticks(ax, axis="x", ticks=None):
    a = ax.xaxis if axis == "x" else ax.yaxis
    if ticks is not None:
        a.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
    a.set_major_formatter(plain)
    a.set_minor_formatter(NullFormatter())


def sci(ax, axis="y"):
    a = ax.yaxis if axis == "y" else ax.xaxis
    a.set_major_locator(LogLocator(base=10, numticks=12))
    a.set_major_formatter(FuncFormatter(lambda v, _: f"$10^{{{int(round(np.log10(v)))}}}$"))
    a.set_minor_formatter(NullFormatter())


def label(ax, x, y, text, color=INK2, dx=4, dy=0, ha="left", va="center", size=7):
    ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points",
                ha=ha, va=va, fontsize=size, color=color)


def cbar(fig, im, ax, text):
    cb = fig.colorbar(im, ax=ax, fraction=0.06, pad=0.02, aspect=22)
    cb.set_label(text, color=INK2, fontsize=7.2); cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=6.8, colors=MUTED, length=2)
    return cb


def save(fig, name):
    fig.savefig(OUT / name, facecolor="white")
    plt.close(fig)
    print("  ->", OUT / name)


# ================================================================ Figure 1  M1
coil = CoilPair()
xs = np.linspace(-0.55, 0.55, 221); zs = np.linspace(-0.45, 0.45, 181)
X, Z = np.meshgrid(xs, zs, indexing="xy")
P = np.stack([X.ravel(), np.zeros(X.size), Z.ravel()], axis=1)
Bm = np.concatenate([np.linalg.norm(ms.coil_pair_field(c, coil, 400), axis=1)
                     for c in np.array_split(P, 40)]).reshape(X.shape)

fig, axs = plt.subplots(1, 3, figsize=(W, 2.35), width_ratios=[1.3, 1, 1])
ax = axs[0]
im = ax.pcolormesh(xs * 1e3, zs * 1e3, np.minimum(Bm * 1e3, 160), cmap=SEQ, shading="auto",
                   vmin=0, vmax=160, rasterized=True)
for zc in coil.centres:
    ax.plot([-coil.radius * 1e3, coil.radius * 1e3], [zc * 1e3] * 2, "o", ms=4,
            mfc=ORANGE, mec="white", mew=0.6)
ax.add_patch(plt.Rectangle((-50, -50), 100, 100, fill=False, ec=INK, lw=0.8, ls="--"))
ax.text(0, -78, "±50 mm\nworking volume", ha="center", va="top", fontsize=6.5, color=INK)
ax.set_aspect("equal")
ax.set_xticks([-400, 0, 400]); ax.set_yticks([-400, -200, 0, 200, 400])
cbar(fig, im, ax, "|B|  (mT)")
style(ax, "x  (mm)", "z  (mm)", "(a) |B| in the x–z plane"); ax.grid(False)

ax = axs[1]
z = np.linspace(-0.3, 0.3, 301)
pair = ms.on_axis_pair_bz(z, coil) * 1e3
single = ms.on_axis_loop_bz(z, coil.radius, coil.current, 2 * coil.turns) * 1e3
zn = np.linspace(-0.3, 0.3, 25)
num = ms.coil_pair_field(np.stack([0 * zn, 0 * zn, zn], 1), coil, 400)[:, 2] * 1e3
ax.axvspan(-50, 50, color="#f0efec", lw=0)
ax.plot(z * 1e3, pair, color=BLUE, label="pair, Eq. (5.34)")
ax.plot(zn * 1e3, num, "o", ms=3, mfc="white", mec=BLUE, mew=0.9, label="pair, Biot–Savart")
ax.plot(z * 1e3, single, color=ORANGE, label="one coil, same total NI")
ax.set_ylim(0, 175)
ax.legend(frameon=False, loc="upper center", ncol=1, handlelength=1.3,
          bbox_to_anchor=(0.5, 1.02))
style(ax, "z on axis  (mm)", "$B_z$  (mT)", "(b) on-axis profile")

ax = axs[2]
n, e = np.array(S["m1_seg_convergence"]).T
ax.loglog(n, e, "o-", color=BLUE, ms=3, lw=1.3)
ref = e[2] * (n[2] / n) ** 2
ax.loglog(n, ref * 8, ls=(0, (3, 2)), color=MUTED, lw=0.9)
label(ax, n[3], ref[3] * 8, "slope −2", MUTED, dx=5, dy=5)
ax.axvline(400, color=INK2, lw=0.7, ls=":")
label(ax, 400, 3e-9, "400 used", INK2, dx=3)
logticks(ax, "x", [10, 100, 1000, 10000]); sci(ax, "y")
style(ax, "segments per loop", "relative error", "(c) segment convergence")
save(fig, "fig1_m1_navigation_field.png")

# ================================================================ Figure 2  M2
fig, axs = plt.subplots(1, 3, figsize=(W, 2.3))
ax = axs[0]
cmd = np.array(S["m2_cmd_deg"])
ax.plot([0, 90], [0, 90], ls=(0, (3, 2)), color=MUTED, lw=0.9)
label(ax, 70, 70, "ideal", MUTED, dx=-4, dy=6, ha="right")
for key, b in (("40", 40), ("80", 80), ("160", 160), ("320", 320)):
    ach = np.array(S["m2_curves"][key])
    ax.plot(cmd, ach, color=FIELD[b])
    label(ax, 90, ach[-1], f"{b} mT")
ax.set_xlim(0, 112); ax.set_ylim(0, 90); ax.set_xticks([0, 30, 60, 90])
style(ax, "commanded  (deg)", "achieved  (deg)", "(a) the tip undershoots")

ax = axs[1]
m, k = S["m2_m_mAm2"] * 1e-3, C.SHAFT_STIFFNESS
thg = np.radians(np.linspace(0, 60, 200)); c60 = np.radians(60)
ax.plot(np.degrees(thg), k * thg * 1e3, color=INK, lw=1.2)
label(ax, 60, k * c60 * 1e3, "shaft kθ", INK, dx=-3, dy=7, ha="right")
for b in (40, 80, 160):
    tm = m * b * 1e-3 * np.sin(c60 - thg) * 1e3
    ax.plot(np.degrees(thg), tm, color=FIELD[b])
    eq = np.interp(0, (tm - k * thg * 1e3)[::-1], np.degrees(thg)[::-1])
    ax.plot(eq, k * np.radians(eq) * 1e3, "o", ms=4.5, mfc="white", mec=FIELD[b], mew=1.3)
    label(ax, 0, tm[0], f"{b} mT", dx=2, dy=6)
ax.set_xlim(0, 60); ax.set_ylim(0, 2.0); ax.set_xticks([0, 20, 40, 60])
style(ax, "tip angle θ  (deg)", "torque  (mN·m)", "(b) balance at a 60° command")

ax = axs[2]
n, e = np.array(S["m2_torque_err_vs_nseg"]).T
ax.loglog(n, e, "o-", color=BLUE, ms=3, lw=1.3)
ax.axhline(1e-3, color=ORANGE, lw=0.9, ls=(0, (3, 2)))
label(ax, 12, 1e-3, "1 part in 10³", INK2, dx=0, dy=6)
ax.axvline(180, color=INK2, lw=0.7, ls=":")
label(ax, 180, 2e-2, "180 used", INK2, dx=3)
logticks(ax, "x", [12, 24, 48, 96, 180, 360]); sci(ax, "y")
style(ax, "loop segments", "|T$_{loop}$ − m×B| / |m×B|", "(c) torque check")
save(fig, "fig2_m2_steering.png")

# ================================================================ Figure 3  M3
areas = np.logspace(np.log10(0.25), np.log10(4), 60) * C.COIL_WIRE_AREA
Pk = np.array([th.coil_dissipation(CoilPair(wire_area=a)) for a in areas]) / 1e3
Jv = np.array([th.current_density(CoilPair(wire_area=a)) for a in areas]) / 1e6
A0, P0, J0 = C.COIL_WIRE_AREA * 1e6, th.coil_dissipation() / 1e3, th.current_density() / 1e6
fig, axs = plt.subplots(1, 3, figsize=(W, 2.15))
ax = axs[0]
ax.loglog(areas * 1e6, Pk, color=BLUE)
ax.plot(A0, P0, "o", ms=5, mfc=ORANGE, mec="white", mew=0.8)
label(ax, A0, P0, f"baseline {P0:.2f} kW", INK, dx=6, dy=3, va="bottom")
logticks(ax, "x", [50, 100, 200, 400]); logticks(ax, "y", [0.5, 1, 2, 5])
style(ax, "conductor area  (mm²)", "dissipation per coil  (kW)", "(a) P = I²R ∝ 1/A")
ax = axs[1]
ax.loglog(areas * 1e6, Jv, color=BLUE)
ax.axhline(4.0, color=ORANGE, lw=0.9, ls=(0, (3, 2)))
label(ax, 600, 4.0, "4 A/mm² forced-\ncooling limit", INK2, dx=-2, dy=-12, ha="right")
ax.plot(A0, J0, "o", ms=5, mfc=ORANGE, mec="white", mew=0.8)
label(ax, A0, J0, f"{J0:.2f} A/mm²", INK, dx=6, dy=3, va="bottom")
logticks(ax, "x", [50, 100, 200, 400]); logticks(ax, "y", [0.5, 1, 2, 4])
style(ax, "conductor area  (mm²)", "current density  (A/mm²)", "(b) manufacturability")
ax = axs[2]
I, F = np.array(S["m3_force_vs_I"]).T
If = np.linspace(0, 420, 100)
ax.plot(If, F[2] * (If / 200) ** 2, color=MUTED, lw=0.9, ls=(0, (3, 2)))
ax.plot(I, F, "o", ms=4.5, mfc="white", mec=BLUE, mew=1.3)
label(ax, 300, F[2] * (300 / 200) ** 2, "∝ I²", MUTED, dx=-8, dy=2, ha="right")
label(ax, 200, F[2], f"{F[2]:.0f} N at 200 A", INK, dx=7, dy=-9, ha="left")
style(ax, "current per turn  (A)", "attractive force  (N)", "(c) coil-to-coil force")
save(fig, "fig3_m3_coil_budget.png")

# ================================================================ Figure 4  M4
cache = RES / "m4_sweep24.json"
if cache.exists():
    sw24 = json.loads(cache.read_text())
else:
    sw24 = []
    for d in np.linspace(0, 4e-3, 21):
        o = cd.solve(AblationSettings(depth=float(d), cells_per_tip_radius=24))
        sw24.append({"depth_mm": d * 1e3, "Z": o["impedance"], "frac": o["fraction_myocardium"],
                     "lesion": o["lesion_volume"] * 1e9})
    cache.write_text(json.dumps(sw24, indent=1))

s = AblationSettings(depth=2e-3, cells_per_tip_radius=24)
g = cd.build_grid(s); sig = cd.conductivity_map(g, s)
v = cd.solve_potential(g, sig, s); p = cd.power_density(v, sig, g, s)
nr = int(0.007 / g["h"]); nz0 = g["nz"] // 2
rr = g["r"][:nr] * 1e3; zz = g["z"][nz0 - nr:nz0 + nr] * 1e3
blk = p[:nr, nz0 - nr:nz0 + nr]
full = np.concatenate([blk[::-1], blk]).T
xr = np.concatenate([-rr[::-1], rr])
myo = np.where(zz[:, None] < 0, full, 0.0)

fig = plt.figure(figsize=(W, 4.4))
sf = fig.subfigures(2, 1, height_ratios=[1.12, 1], hspace=0.02)
top = sf[0].subplots(1, 2, width_ratios=[1.15, 1])
ax = top[0]
im = ax.pcolormesh(xr, zz, np.log10(np.maximum(full, 1e3)), cmap=SEQ, shading="auto",
                   vmin=3, vmax=8, rasterized=True)
ax.contour(xr, zz, myo, levels=[C.LESION_THRESHOLD], colors=[ORANGE], linewidths=1.2)
ax.axhline(0, color=INK, lw=0.7)
ax.add_patch(plt.Circle((0, 0), 2.0, fc="#c3c2b7", ec=INK, lw=0.7))
ax.text(6.7, 0.35, "blood\n0.70 S/m", fontsize=6.3, color="white", ha="right", va="bottom")
ax.text(6.7, -0.35, "myocardium\n0.54 S/m", fontsize=6.3, color="white", ha="right", va="top")
ax.set_aspect("equal"); ax.set_xlim(-7, 7); ax.set_ylim(-7, 7)
cbar(sf[0], im, ax, "log$_{10}$ p  (W/m³)")
style(ax, "r  (mm)", "z  (mm)", "(a) power density, hemisphere contact"); ax.grid(False)

ax = top[1]
rf = S["m4_refine"]
h = np.array([r["h_mm"] for r in rf]); er = np.array([r["err"] for r in rf]) * 100
ax.loglog(h, er, "o-", color=BLUE, ms=3.5, lw=1.3)
hh = np.array([h.min() * 0.9, h.max() * 1.1])
ax.loglog(hh, er[2] * hh / h[2], ls=(0, (3, 2)), color=MUTED, lw=0.9)
label(ax, 0.1, er[2] * 0.1 / h[2], "slope 1", MUTED, dx=-4, dy=6, ha="right")
for r in rf:
    if r["n"] in (6, 12, 32):
        label(ax, r["h_mm"], r["err"] * 100, f"{r['n']} cells/radius", INK2, dx=6, dy=-1)
logticks(ax, "x", [0.05, 0.1, 0.2, 0.3]); logticks(ax, "y", [2, 5, 10, 20])
ax.set_xlim(0.05, 0.7); ax.set_ylim(1.8, 20)
style(ax, "cell size h  (mm)", "impedance error  (%)", "(b) grid refinement")

bot = sf[1].subplots(1, 3)
d24 = [r["depth_mm"] for r in sw24]; d12 = [r["depth_mm"] for r in S["m4_sweep"]]
for ax, key, yl, ttl, scale in ((bot[0], "Z", "impedance  (Ω)", "(c) Z rises on contact", 1),
                                (bot[1], "frac", "power into myocardium  (%)", "(d) power split", 100),
                                (bot[2], "lesion", "lesion volume  (mm³)", "(e) lesion proxy", 1)):
    ax.plot(d12, [r[key] * scale for r in S["m4_sweep"]], "o", ms=2.4, color=RAMP[3], mec="none",
            label="12 cells/radius")
    ax.plot(d24, [r[key] * scale for r in sw24], color=BLUE, label="24 cells/radius")
    style(ax, "contact depth  (mm)", yl, ttl)
    ax.set_xticks([0, 1, 2, 3, 4])
bot[0].plot(2, S["m4_closed_ohm"], "D", ms=4, mfc=ORANGE, mec="white")
label(bot[0], 2, S["m4_closed_ohm"], "closed form", INK2, dx=5, dy=-2)
bot[0].legend(frameon=False, loc="upper left", handlelength=1.2)
bot[1].plot(2, 100 * 0.54 / 1.24, "D", ms=4, mfc=ORANGE, mec="white")
label(bot[1], 2, 100 * 0.54 / 1.24, "σ$_{myo}$/(σ$_{myo}$+σ$_{blood}$)", INK2, dx=6, dy=-3)
save(fig, "fig4_m4_tissue.png")

# ================================================================ Figure 5  M5
g5 = S["m5_grid"]; cmds = S["m5_cmds"]
Lp = S["m5_lesion_perfect"]; floor = 0.9 * Lp
fig, axs = plt.subplots(1, 2, figsize=(W, 2.45))
for key, b in (("40", 40), ("80", 80), ("160", 160), ("320", 320)):
    rows = g5[key]
    axs[0].plot(cmds, [r[1] for r in rows], "o-", color=FIELD[b], ms=3.2, label=f"{b} mT")
    axs[1].plot(cmds, [r[2] for r in rows], "o-", color=FIELD[b], ms=3.2)
    label(axs[1], cmds[-1], rows[-1][2], f"{b} mT")
axs[0].axhline(C.INSERTION_STROKE * 1e3, color=MUTED, lw=0.9, ls=(0, (3, 2)))
label(axs[0], 15, C.INSERTION_STROKE * 1e3, "full stroke, perfect aim", INK2, dx=0, dy=6)
axs[0].legend(frameon=False, loc="lower left", title="centre field", title_fontsize=7)
axs[0].set_ylim(0, 1.9); axs[0].set_xticks(cmds)
style(axs[0], "commanded angle  (deg)", "seating depth  (mm)", "(a) aiming error costs contact")
axs[1].axhline(floor, color=ORANGE, lw=0.9, ls=(0, (3, 2)))
label(axs[1], 15, floor, f"design floor {floor:.0f} mm³\n(90 % of perfect aim)", INK2, dx=0, dy=-14)
axs[1].set_xlim(12, 88); axs[1].set_xticks(cmds)
style(axs[1], "commanded angle  (deg)", "lesion volume  (mm³)", "(b) and contact makes the lesion")
save(fig, "fig5_m5_system.png")

# ================================================================ Figure 6  design
dd = np.array(S2["design_depths_mm"])
fig, axs = plt.subplots(1, 3, figsize=(W, 2.25))
ax = axs[0]
for n in ("12", "24", "32"):
    L = np.array(S2["design_lesion"][n])
    ax.plot(dd[:-1], L[:-1] / L[-1], "o-", ms=2.6, color=GRIDS[n], label=f"{n} cells/radius")
ax.axhline(0.9, color=ORANGE, lw=0.9, ls=(0, (3, 2)))
label(ax, 0.72, 0.9, "90 % floor", INK2, dx=0, dy=6)
ax.legend(frameon=False, loc="lower right", handlelength=1.2)
style(ax, "seating depth  (mm)", "lesion / perfect-aim lesion", "(a) floor → required depth")

# required field vs steepest command, one curve per grid -> band
a_, s_ = C.ELECTRODE_RADIUS, C.INSERTION_STROKE
mm_, kk = 13.0e-3, C.SHAFT_STIFFNESS
cmd_r = np.radians(np.linspace(30, 85, 56))
ax = axs[1]
Bs = {}
for n in ("12", "24", "32"):
    dstar = S2["design"]["0.9"][n]["d_star_mm"] * 1e-3
    e = np.arccos((dstar + a_) / (s_ + a_))
    Bs[n] = kk * (cmd_r - e) / (mm_ * np.sin(e)) * 1e3
lo = np.min(list(Bs.values()), axis=0); hi = np.max(list(Bs.values()), axis=0)
ax.fill_between(np.degrees(cmd_r), lo, hi, color="#cde2fb", lw=0, label="spread over grids")
ax.plot(np.degrees(cmd_r), Bs["32"], color=BLUE, label="32 cells/radius")
B75 = [S2["design"]["0.9"][n]["B_75_mT"] for n in ("12", "24", "32")]
ax.axvline(75, color=INK2, lw=0.7, ls=":")
label(ax, 75, max(B75), f"{min(B75):.0f}–{max(B75):.0f} mT at 75°", INK, dx=-4, dy=0, ha="right")
ax.legend(frameon=False, loc="upper left", handlelength=1.2)
ax.set_ylim(0, 230)
style(ax, "steepest command  (deg)", "required centre field  (mT)", "(b) depth → field")

ax = axs[2]
Bc = np.linspace(40, 260, 100)
Pc = th.coil_dissipation() / 1e3 * (Bc / S["m1_centre_mT"]) ** 2
ax.plot(Bc, Pc, color=BLUE)
ax.axvspan(min(B75), max(B75), color="#cde2fb", lw=0)
ax.plot(S["m1_centre_mT"], th.coil_dissipation() / 1e3, "o", ms=4.5, mfc=ORANGE, mec="white")
label(ax, S["m1_centre_mT"], th.coil_dissipation() / 1e3, "baseline", INK2, dx=5, dy=-4)
Prec = th.coil_dissipation() / 1e3 * (140 / S["m1_centre_mT"]) ** 2
ax.plot(140, Prec, "o", ms=5, mfc=INK, mec="white")
label(ax, 140, Prec, f"recommended 140 mT\n{Prec:.1f} kW per coil", INK, dx=7, dy=-10, ha="left")
style(ax, "centre field  (mT)", "dissipation per coil  (kW)", "(c) field → power (∝ B²)")
save(fig, "fig6_design.png")
print("done")
