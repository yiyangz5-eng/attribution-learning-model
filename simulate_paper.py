"""
Reproduce the model simulations reported in the paper.

Runs Model 1 (independent RW) and Model 2 (shared environment) on the task design,
with identical random draws for every setting, and writes to results/:

    fig2_forecasts.png        Figure 2: mean forecasts, Model 1 vs Model 2 (w = 0.5)
    fig3_coupling.png         Figure 3: change in the other option's forecast after one forced outcome
    fig4_aligned_choice.png   Figure 4: free partner choice aligned to the change trial
    figS1_late_choice.png     Supplementary: free partner choice in trials 65-80, all settings
    late_choice.csv           free partner choice, trials 65-80, by setting and condition
    coupling.csv              forecast changes after forced trials (percentage points)
    aligned_choice.csv        partner choice in 4-trial bins around the change
    clipping.csv              share of Model 2 updates shortened by the boundary rule

It also prints the numbers quoted in the Results section.

Usage:  python simulate_paper.py
"""
import csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from models import model1_independent_rw as m1
from models import model2_shared_environment as m2

assert m1.CONDITIONS == m2.CONDITIONS and m1.ONSET_RANGE == m2.ONSET_RANGE, "task designs differ"

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)
ALPHA, BETA, N, SEED, T = m2.ALPHA, m2.BETA, m2.N, m2.SEED, m2.TRIALS
EQUAL_W = [(.1, .1), (.5, .5), (.9, .9)]


# =====================================================================
# Simulation (same random draws as the modules' own simulate())
# =====================================================================
def simulate(kind, ws=None, wf=None):
    """Condition-level simulation that keeps every trial's choice, outcome and the
    forecasts before and after the update. kind = 1 (Model 1) or 2 (Model 2)."""
    rng = np.random.default_rng(SEED)
    out = {}
    for cond, blocks, s_after, p_after in m2.CONDITIONS:
        shape = (N, blocks)
        onset = rng.integers(m2.ONSET_RANGE[0], m2.ONSET_RANGE[1] + 1, shape)
        if kind == 1:
            a, b = np.full(shape, m1.Q0), np.full(shape, m1.Q0)      # Q_self, Q_partner
        else:
            a, b = np.full(shape, m2.E0), np.full(shape, m2.P0)      # E, P
        keys = ("choice", "outcome", "fs0", "fp0", "fs1", "fp1", "clipped")
        rec = {k: np.zeros((T,) + shape) for k in keys}
        free = np.zeros(T, bool)
        for t in range(1, T + 1):
            fr = m2.is_free(t)
            free[t - 1] = fr
            if kind == 1:
                fs, fp = a, b
                prob = m1.choice_prob(a, b, BETA)
            else:
                fs, fp = a, a + b
                prob = m2.choice_prob(b, BETA)
            ch = rng.random(shape) < prob
            if not fr:
                ch.fill(m2.position(t) in m2.FORCED_PARTNER_POS)
            before = np.where(ch, m2.PARTNER_BEFORE, m2.SELF_BEFORE)
            after = np.where(ch, p_after, s_after)
            y = rng.random(shape) < np.where(t >= onset, after, before)
            if kind == 1:
                a, b = m1.update(a, b, ch, y, ALPHA)
                fs1, fp1, clipped = a, b, np.zeros(shape)
            else:
                raw = ALPHA * (y - np.where(ch, fp, fs))
                a, b = m2.update(a, b, ch, y, ws, wf, ALPHA)
                fs1, fp1 = a, a + b
                clipped = np.abs((fp1 - fp) - raw) > 1e-9
            for k, v in zip(keys, (ch, y, fs, fp, fs1, fp1, clipped)):
                rec[k][t - 1] = v
        rec.update(onset=onset, free=free)
        out[cond] = rec
    return out


def label(ws, wf):
    return f"Model 2 (ws={ws}, wf={wf})"


settings = {"Model 1": simulate(1)}
for ws, wf in m2.WEIGHTS:
    settings[label(ws, wf)] = simulate(2, ws, wf)
FOCUS = ["Model 1"] + [label(*w) for w in EQUAL_W]

# Sanity check: identical to the model files' own simulate()
chk1 = {row[0]: row[3] for row in m1.simulate()[0]}
chk2 = {row[2]: row[5] for row in m2.simulate(.5, .5)[0]}


# =====================================================================
# Summaries
# =====================================================================
late = {}
for name, res in settings.items():
    late[name] = {}
    for cond, r in res.items():
        idx = [t - 1 for t in range(m2.LATE_START, T + 1) if r["free"][t - 1]]
        late[name][cond] = r["choice"][idx].mean()
assert all(abs(chk1[c] - late["Model 1"][c]) < 1e-12 for c in chk1)
assert all(abs(chk2[c] - late[label(.5, .5)][c]) < 1e-12 for c in chk2)

coupling = {}
for name in FOCUS:
    own_s, own_f, par_s, par_f = [], [], [], []
    for r in settings[name].values():
        for t in range(1, T + 1):
            pos = m2.position(t)
            y = r["outcome"][t - 1].astype(bool)
            if pos in m2.FORCED_SELF_POS:          # own outcome -> partner forecast
                d = r["fp1"][t - 1] - r["fp0"][t - 1]
                own_s.append(d[y]); own_f.append(d[~y])
            elif pos in m2.FORCED_PARTNER_POS:     # partner outcome -> own forecast
                d = r["fs1"][t - 1] - r["fs0"][t - 1]
                par_s.append(d[y]); par_f.append(d[~y])
    coupling[name] = {k: (100 * np.concatenate(v).mean(), np.concatenate(v).size)
                      for k, v in {"own_success": own_s, "own_failure": own_f,
                                   "partner_success": par_s, "partner_failure": par_f}.items()}

EDGES = np.arange(-16, 33, 4)
CENTERS = EDGES[:-1] + 2
aligned = {}
for name in FOCUS:
    aligned[name] = {}
    for cond in ("road", "partner"):
        r = settings[name][cond]
        sums, cnts = np.zeros(len(CENTERS)), np.zeros(len(CENTERS))
        for t in range(1, T + 1):
            if not r["free"][t - 1]:
                continue
            k = np.digitize(t - r["onset"], EDGES) - 1
            ok = (k >= 0) & (k < len(CENTERS))
            np.add.at(sums, k[ok], r["choice"][t - 1][ok])
            np.add.at(cnts, k[ok], 1)
        aligned[name][cond] = sums / cnts

clipping = {}
for name, res in settings.items():
    if name.startswith("Model 2"):
        tot = sum(r["clipped"].size for r in res.values())
        clipping[name] = sum(r["clipped"].sum() for r in res.values()) / tot


def save(name, header, rows):
    with (OUT / name).open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


conds = [c[0] for c in m2.CONDITIONS]
save("late_choice.csv", ["setting", *conds], [[n, *[round(late[n][c], 4) for c in conds]] for n in late])
save("coupling.csv", ["setting", "own_success", "own_failure", "partner_success", "partner_failure"],
     [[n, *[round(coupling[n][k][0], 3) for k in ("own_success", "own_failure", "partner_success", "partner_failure")]]
      for n in coupling])
save("aligned_choice.csv", ["setting", "condition", *[f"bin_{c:+d}" for c in CENTERS]],
     [[n, c, *np.round(aligned[n][c], 4)] for n in aligned for c in aligned[n]])
save("clipping.csv", ["setting", "share_clipped"], [[n, round(v, 5)] for n, v in clipping.items()])


# =====================================================================
# Figures (matplotlib only)
# =====================================================================
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 400,
                     "savefig.bbox": "tight", "axes.titlelocation": "left"})
COND_NAMES = {"none": "No change", "partner": "Partner worse", "road": "Road worse", "both": "Both worse"}
BETTER = {"none": "partner better", "partner": "alone better", "road": "partner better", "both": "alone better"}
SELF_C, PART_C = "#177e89", "#963f65"
MCOL = {"Model 1": "#8c8c8c", label(.1, .1): "#9ecae1", label(.5, .5): "#4292c6", label(.9, .9): "#08306b",
        label(.8, .2): "#d95f02", label(.2, .8): "#7570b3"}
MLAB = {"Model 1": "Model 1", label(.1, .1): "Model 2, w = 0.1", label(.5, .5): "Model 2, w = 0.5",
        label(.9, .9): "Model 2, w = 0.9", label(.8, .2): "Model 2, ws = 0.8, wf = 0.2",
        label(.2, .8): "Model 2, ws = 0.2, wf = 0.8"}


def letter(ax, s, dx=-0.18, dy=1.04):
    ax.text(dx, dy, s, transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom")


# Figure 2: forecasts
fig, axes = plt.subplots(2, 4, figsize=(7.2, 4.0), sharex=True, sharey=True)
for row, name in enumerate(["Model 1", label(.5, .5)]):
    for col, (cond, _, s_after, p_after) in enumerate(m2.CONDITIONS):
        ax, r = axes[row, col], settings[name][cond]
        x = np.arange(1, T + 1)
        ax.axvspan(*m2.ONSET_RANGE, color=".93", lw=0)
        ax.plot(x, r["fs1"].reshape(T, -1).mean(1), color=SELF_C, lw=1.4, label="Alone")
        ax.plot(x, r["fp1"].reshape(T, -1).mean(1), color=PART_C, lw=1.4, label="With partner")
        for rb, ra, c in [(m2.SELF_BEFORE, s_after, SELF_C), (m2.PARTNER_BEFORE, p_after, PART_C)]:
            ax.hlines(rb, 1, m2.ONSET_RANGE[0] - 1, color=c, ls=":", lw=1)   # true rate before
            ax.hlines(ra, m2.ONSET_RANGE[1] + 1, T, color=c, ls=":", lw=1)   # true rate after
        ax.set(ylim=(0, 1), xlim=(0, 81), xticks=[1, 24, 48, 80])
        if row == 0:
            ax.set_title(COND_NAMES[cond])
        if col == 0:
            ax.set_ylabel(("Model 1" if row == 0 else "Model 2 (w = 0.5)") + "\nPredicted success")
        if row == 1:
            ax.set_xlabel("Trial")
axes[0, 0].legend(loc="lower left", handlelength=1.2)
letter(axes[0, 0], "a", dx=-0.62, dy=1.0)
letter(axes[1, 0], "b", dx=-0.62, dy=1.0)
fig.tight_layout()
fig.savefig(OUT / "fig2_forecasts.png")
plt.close(fig)

# Figure 3: coupling
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=True)
for ax, (ks, kf, title) in zip(axes, [
        ("own_success", "own_failure", "Own outcomes move the partner forecast\nonly in Model 2"),
        ("partner_success", "partner_failure", "Partner outcomes move the own forecast\nin proportion to w")]):
    for i, name in enumerate(FOCUS):
        xs = np.array([0, 1]) + (i - 1.5) * 0.18
        vals = [coupling[name][ks][0], coupling[name][kf][0]]
        ax.vlines(xs, 0, vals, color=MCOL[name], lw=2.2)
        ax.plot(xs, vals, "o", color=MCOL[name], ms=4, label=MLAB[name])
    ax.axhline(0, color=".3", lw=0.6)
    ax.set(xticks=[0, 1], xticklabels=["Success", "Failure"], title=title)
axes[0].set(ylabel="Change in forecast (pp)", xlabel="Own outcome (forced alone)")
axes[1].set_xlabel("Partner outcome (forced partner)")
axes[1].legend(loc="lower left", handlelength=1.0)
letter(axes[0], "a")
letter(axes[1], "b")
fig.tight_layout()
fig.savefig(OUT / "fig3_coupling.png")
plt.close(fig)

# Figure 4: choice aligned to the change
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
for ax, cond, title in [(axes[0], "road", "Road worse: partner still the better choice"),
                        (axes[1], "partner", "Partner worse: working alone is better")]:
    ax.axvline(0, color=".6", lw=0.8, ls="--")
    for name in FOCUS:
        ax.plot(CENTERS, aligned[name][cond], "-o", color=MCOL[name], ms=3, lw=1.4, label=MLAB[name])
    ax.set(title=title, xlabel="Trials relative to change", ylim=(0.25, 0.85))
axes[0].set_ylabel("Free partner choice")
axes[1].legend(loc="upper right", handlelength=1.2)
letter(axes[0], "a")
letter(axes[1], "b")
fig.tight_layout()
fig.savefig(OUT / "fig4_aligned_choice.png")
plt.close(fig)

# Supplementary: late choice, all settings
fig, ax = plt.subplots(figsize=(7.2, 3.0))
names = list(MCOL)
width = 0.13
for i, name in enumerate(names):
    xs = np.arange(4) + (i - (len(names) - 1) / 2) * width
    ax.bar(xs, [late[name][c] for c in conds], width=width * 0.92, color=MCOL[name], label=MLAB[name])
ax.axhline(0.5, color=".6", lw=0.6, ls="--", zorder=0)
ax.set(xticks=np.arange(4), xticklabels=[f"{COND_NAMES[c]}\n({BETTER[c]})" for c in conds],
       ylim=(0, 1.05), ylabel="Free partner choice,\ntrials 65–80")
ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), handlelength=1.0, columnspacing=1.0)
fig.tight_layout()
fig.savefig(OUT / "figS1_late_choice.png")
plt.close(fig)


# =====================================================================
# Numbers quoted in the Results section
# =====================================================================
if __name__ == "__main__":
    print("Free partner choice, trials 65-80")
    for n in late:
        print(f"  {n:28}", "  ".join(f"{c}={late[n][c]:.3f}" for c in conds))
    print("\nForecast change after one forced outcome (pp)")
    for n in coupling:
        print(f"  {n:28}", "  ".join(f"{k}={v[0]:+.2f}" for k, v in coupling[n].items()))
    print("\nFree partner choice aligned to the change (bin centres:", list(CENTERS), ")")
    for n in aligned:
        for c in aligned[n]:
            print(f"  {n:28} {c:8}", np.round(aligned[n][c], 2))
    print("\nShare of Model 2 updates shortened by the boundary rule")
    for n, v in clipping.items():
        print(f"  {n:28} {v:.2%}")
    print("\nFigures and tables written to", OUT)
