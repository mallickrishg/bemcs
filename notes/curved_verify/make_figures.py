"""Figures and the meshing-rule table from results/*.json (run the study scripts first).

Run: conda run -n bemcs python make_figures.py
"""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results")
FIG = os.path.join(HERE, "figs")
os.makedirs(FIG, exist_ok=True)
COL = {"global": "#2a78d6", "auto": "#eb6834", "local": "#1baf7a"}
MK = {"global": "o", "auto": "s", "local": "^"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e4e3df", "grid.linewidth": 0.6, "lines.linewidth": 2, "lines.markersize": 5,
                     "axes.edgecolor": "#8a8984", "axes.labelcolor": "#52514e", "xtick.color": "#52514e",
                     "ytick.color": "#52514e", "legend.frameon": False})


def load(name):
    p = os.path.join(R, name)
    return json.load(open(p)) if os.path.exists(p) else None


def crossing(alpha_deg, err, tol):
    """Largest alpha (degrees) with err <= tol, log-log interpolation between samples (alpha decreasing)."""
    a, e = np.asarray(alpha_deg), np.asarray(err)
    o = np.argsort(a)
    a, e = a[o], e[o]
    ok = e <= tol
    if not ok.any():
        return None
    i = np.where(ok)[0].max()
    if i == len(a) - 1:
        return float(a[-1])
    la, le = np.log(a[i:i + 2]), np.log(e[i:i + 2])
    return float(np.exp(la[0] + (np.log(tol) - le[0]) * (la[1] - la[0]) / (le[1] - le[0])))


def fig_patch(c):
    rows = c["part1"]
    fig, axs = plt.subplots(1, 3, figsize=(9, 2.8), sharey=True)
    for ax, (fam, label) in zip(axs, (("jitter0", "jittered circle"), ("ellipse4_even", "ellipse 4:1 (even)"),
                                      ("square", "square loop (4 real corners)"))):
        for fr in ("global", "auto", "local"):
            d = [(r[1], max(r[2], 1e-16)) for r in rows[fr] if r[0] == fam]
            N, e = np.array(d).T
            ax.loglog(N, e, marker=MK[fr], color=COL[fr], label=fr)
        ax.set_title(label, fontsize=9)
        ax.set_xlabel("elements N")
    axs[0].set_ylabel("max |traction| / (mu omega R)\n(exact 0)")
    axs[0].legend(loc="center left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "patch_rotation.png"), dpi=150)


def fig_alpha(r):
    a = r["alpha"]
    Ns = (8, 12, 16, 24, 32, 48, 64, 96, 128, 256)
    alpha = np.array([360 / N for N in Ns])
    fig, axs = plt.subplots(1, 4, figsize=(11, 2.9), sharey=True)
    for ax, (q, label) in zip(axs, ((("point", 0), "shear, centre"), (("point", 1), "normal, centre"),
                                    (("mean", 1), "normal, element mean"), (("ring",), "stress 0.2 R off fault"))):
        for fr in ("global", "auto"):
            for slip, ls in (("cos2t", "-"), ("open", ":")):
                if q[0] == "ring":
                    e = [a[f"{slip}|{fr}|{N}"]["ring"] for N in Ns]
                else:
                    e = [a[f"{slip}|{fr}|{N}"][q[0]][q[1]] for N in Ns]
                ax.loglog(alpha, np.maximum(e, 1e-12), ls=ls, marker=MK[fr], color=COL[fr], label=f"{fr}, {slip}")
        for tol in (0.01, 0.05):
            ax.axhline(tol, color="#8a8984", lw=0.8, ls="--")
        ax.set_title(label, fontsize=9)
        ax.set_xlabel("kink angle alpha = h kappa (deg)")
        ax.set_ylim(1e-5, 1)
    axs[0].set_ylabel("max error / max traction")
    axs[0].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "alpha_circle.png"), dpi=150)


def fig_ratio(r):
    d = r["ratio"]
    rs = (1.1, 1.25, 1.5, 2.0, 3.0)
    fig, axs = plt.subplots(1, 2, figsize=(7.5, 2.9))
    for ax, slip, title in ((axs[0], "rot", "rigid rotation: shear, centre"), (axs[1], "cos2t", "varying slip: normal, mean")):
        for fr, v, ls in (("global", "plain", "-"), ("auto", "plain", "-"), ("auto", "chord", "--")):
            for N, alp in ((64, 0.4), (128, 1.0)):
                q = ("point", 0) if slip == "rot" else ("mean", 1)
                e = [d[f"{slip}|{fr}|{v}|{N}|{x}"][q[0]][q[1]] for x in rs]
                ax.semilogy(rs, np.maximum(e, 1e-12), ls=ls, marker=MK[fr], color=COL[fr], alpha=alp,
                            label=f"{fr} {v}, N={N}")
        ax.set_xlabel("neighbour length ratio r (alternating h, r h)")
        ax.set_title(title, fontsize=9)
    axs[0].set_ylabel("max error / max traction")
    axs[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "ratio_circle.png"), dpi=150)


def fig_wavy(x):
    Ns = ("32", "64", "128", "256", "512")
    fig, axs = plt.subplots(1, 3, figsize=(9, 2.9), sharey=True)
    for ax, kind in zip(axs, ("even", "graded", "jitter")):
        for fr in ("global", "auto"):
            for v, ls in (("plain", "-"), ("chord", "--")):
                k = f"wavy_rot|{kind}|{fr}|{v}"
                if k not in x:
                    continue
                ax.loglog([int(n) for n in Ns], [x[k][n]["point"][0] for n in Ns], ls=ls, marker=MK[fr],
                          color=COL[fr], label=f"{fr} {v}: shear")
                if fr == "auto":
                    ax.loglog([int(n) for n in Ns], [x[k][n]["ring"] for n in Ns], ls=ls, marker="x",
                              color="#6250d6", label=f"auto {v}: off-fault")
        ax.set_title(f"wavy loop, uniform slip, {kind}", fontsize=9)
        ax.set_xlabel("elements N")
    axs[0].set_ylabel("max error / max traction")
    axs[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "wavy.png"), dpi=150)


def fig_holes(s):
    Ns = ("32", "64", "128", "256", "512")
    fig, axs = plt.subplots(1, 2, figsize=(7.5, 2.9), sharey=True)
    for ax, hole in zip(axs, ("hole1.0x1.0", "hole1.0x0.5")):
        for kind, c in (("even", "#2a78d6"), ("graded", "#1baf7a"), ("jitter", "#eb6834"), ("alt", "#e87ba4"),
                        ("step", "#6250d6")):
            k = f"{hole}|{kind}|global"
            ax.loglog([int(n) for n in Ns], [s[k][n]["mean"][0] for n in Ns], marker="o", color=c, label=kind)
        ax.set_title(f"traction-free {hole[4:]} hole: hoop stress, element mean", fontsize=9)
        ax.set_xlabel("elements N")
    axs[0].set_ylabel("max error / max hoop")
    axs[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "holes.png"), dpi=150)


def rule_table(r):
    a = r["alpha"]
    Ns = (8, 12, 16, 24, 32, 48, 64, 96, 128, 256)
    alpha = [360 / N for N in Ns]
    rows = []
    for name, sel in (("shear, centre", lambda o: o["point"][0]), ("normal, centre", lambda o: o["point"][1]),
                      ("shear, element mean", lambda o: o["mean"][0]), ("normal, element mean", lambda o: o["mean"][1]),
                      ("stress 0.2 R off the fault", lambda o: o["ring"])):
        row = [name]
        for fr in ("global", "auto"):
            for tol in (0.01, 0.05):
                worst = []
                for slip in ("open", "cos2t", "mixed"):
                    worst.append(crossing(alpha, [sel(a[f"{slip}|{fr}|{N}"]) for N in Ns], tol))
                worst = [w for w in worst]
                row.append(None if any(w is None for w in worst) else min(worst))
        rows.append(row)
    return rows


if __name__ == "__main__":
    c, r, x, s = load("corners.json"), load("ratio.json"), load("extra_ab.json"), load("solved_force.json")
    if c:
        fig_patch(c)
    if r:
        fig_alpha(r)
        fig_ratio(r)
        print("| quantity | global 1 % | global 5 % | auto 1 % | auto 5 % |")
        print("|---|---|---|---|---|")
        for row in rule_table(r):
            print("| " + row[0] + " | " + " | ".join("-" if v is None else f"{v:.1f}" for v in row[1:]) + " |")
    if x:
        fig_wavy(x)
    if s:
        fig_holes(s)
