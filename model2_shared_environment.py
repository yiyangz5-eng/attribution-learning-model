"""
Model 2: shared-environment attribution model (delivery task).

Tracks two quantities:
    env       E : success rate on the road (= success rate when delivering alone)
    advantage P : how much better or worse working with the partner is
Forecasts: self = E, partner = E + P.
Choice depends only on P (E cancels):  P(partner) = sigmoid(beta * P)

Update after outcome y (1 = success, 0 = failure):
    step = alpha * (y - forecast of the courier used)
    self trial:     E gets the whole step
    partner trial:  E gets share w of the step, P gets 1 - w
                    w = ws after a success, wf after a failure
The step is shortened at a boundary so that E and E + P stay in [0, 1]
while keeping the chosen credit split.

Task design (identical to model1_independent_rw.py, i.e. Model 1):
    - 8 blocks x 80 trials: none 1, partner 3, road 3, both 1.
    - Every block starts in the no-change state (self .70, partner .90).
    - One change per block (none of it in "none"), at a trial drawn uniformly from 24-48.
    - Every 8 trials: position 1 forced partner, positions 5 and 7 forced self, the rest free.

Block boundary: every block starts fresh (new partner, road back to normal),
so E resets to 0.5 and P to 0. Forced trials update beliefs but are not scored
in the likelihood.

Run with Python 3, numpy, scipy and matplotlib: python3 -m models.model2_shared_environment
"""
import csv
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent.parent / "results"
OUT.mkdir(exist_ok=True)
N = 500
SEED = 1204
ALPHA, BETA = .15, 6.
E0, P0 = .5, 0.
WEIGHTS = [(.1, .1), (.5, .5), (.9, .9), (.8, .2), (.2, .8)]   # (ws, wf) settings to simulate

# ---- Task design (keep identical to model1_independent_rw.py) ----
TRIALS = 80
ONSET_RANGE = (24, 48)          # inclusive
LATE_START = 65                 # summary window: trials 65-80
SELF_BEFORE, PARTNER_BEFORE = .70, .90
# Name, blocks per person, post-change self rate, post-change partner rate
CONDITIONS = [("none", 1, .70, .90), ("partner", 3, .70, .50),
              ("road", 3, .30, .50), ("both", 1, .30, .10)]
FORCED_PARTNER_POS, FORCED_SELF_POS = (1,), (5, 7)


def position(trial):
    return (trial - 1) % 8 + 1


def is_free(trial):
    return position(trial) not in FORCED_PARTNER_POS + FORCED_SELF_POS


def choice_prob(advantage, beta=BETA):
    """Probability of choosing the partner."""
    return 1 / (1 + np.exp(-beta * advantage))


def update(env, advantage, partner, outcome, ws, wf, alpha=ALPHA):
    forecast = env + partner * advantage
    step = alpha * (outcome - forecast)
    env_share = np.where(partner, np.where(outcome, ws, wf), 1.)
    joint = env + advantage
    # Both forecasts move in the same direction. Shorten the entire step
    # at a boundary to retain the chosen credit split.
    safe_share = np.maximum(env_share, 1e-15)
    low = np.maximum(-joint, -env / safe_share)
    high = np.minimum(1 - joint, (1 - env) / safe_share)
    step = np.clip(step, low, high)
    env = env + env_share * step
    advantage = advantage + (1 - env_share) * step
    assert np.all((env >= -1e-12) & (env <= 1 + 1e-12))
    assert np.all((env + advantage >= -1e-12) & (env + advantage <= 1 + 1e-12))
    return env, advantage


# =====================================================================
# 1. Condition-level simulation (mean forecasts and late choices)
# =====================================================================
def simulate(ws, wf, alpha=ALPHA, beta=BETA, n=N, seed=SEED):
    rng = np.random.default_rng(seed)  # paired draws across settings and with Model 1
    summaries, trajectories = [], []
    for condition, blocks, self_after, partner_after in CONDITIONS:
        # Rows: simulated participants; columns: blocks of this condition.
        shape = (n, blocks)
        onset = rng.integers(ONSET_RANGE[0], ONSET_RANGE[1] + 1, shape)
        env, advantage = np.full(shape, E0), np.full(shape, P0)
        totals = np.zeros(3)
        free_count = 0
        for trial in range(1, TRIALS + 1):
            free = is_free(trial)
            choice = rng.random(shape) < choice_prob(advantage, beta)
            if not free:
                choice.fill(position(trial) in FORCED_PARTNER_POS)
            before = np.where(choice, PARTNER_BEFORE, SELF_BEFORE)
            after = np.where(choice, partner_after, self_after)
            outcome = rng.random(shape) < np.where(trial >= onset, after, before)
            env, advantage = update(env, advantage, choice, outcome, ws, wf, alpha)
            trajectories.append([ws, wf, condition, trial, env.mean(), (env + advantage).mean()])
            if trial >= LATE_START:
                totals[:2] += [env.mean(), (env + advantage).mean()]
                if free:
                    totals[2] += choice.mean()
                    free_count += 1
        n_late = TRIALS - LATE_START + 1
        summaries.append([ws, wf, condition, *(totals / [n_late, n_late, free_count])])
    return summaries, trajectories


# =====================================================================
# 2. Participant-level simulation and fitting
# =====================================================================
def make_schedule(rng):
    """Trial schedule for one participant: all 8 blocks in random order."""
    order = rng.permutation([k for k, c in enumerate(CONDITIONS) for _ in range(c[1])])
    rows = {"block": [], "trial": [], "condition": [], "free": [],
            "forced_partner": [], "true_self": [], "true_partner": []}
    for b, k in enumerate(order):
        condition, _, self_after, partner_after = CONDITIONS[k]
        onset = rng.integers(ONSET_RANGE[0], ONSET_RANGE[1] + 1)
        for trial in range(1, TRIALS + 1):
            changed = trial >= onset
            rows["block"].append(b)
            rows["trial"].append(trial)
            rows["condition"].append(condition)
            rows["free"].append(is_free(trial))
            rows["forced_partner"].append(position(trial) in FORCED_PARTNER_POS)
            rows["true_self"].append(self_after if changed else SELF_BEFORE)
            rows["true_partner"].append(partner_after if changed else PARTNER_BEFORE)
    return {k: np.array(v) for k, v in rows.items()}


def simulate_participant(alpha, beta, ws, wf, schedule, rng):
    """One simulated participant in the same format as real data:
    choice 1 = partner, 0 = self; outcome 1 = success, 0 = failure."""
    n = len(schedule["trial"])
    choice, outcome = np.zeros(n, dtype=int), np.zeros(n, dtype=int)
    for t in range(n):
        if schedule["trial"][t] == 1:
            env, advantage = E0, P0
        if schedule["free"][t]:
            c = bool(rng.random() < choice_prob(advantage, beta))
        else:
            c = bool(schedule["forced_partner"][t])
        rate = schedule["true_partner"][t] if c else schedule["true_self"][t]
        y = int(rng.random() < rate)
        env, advantage = update(env, advantage, c, y, ws, wf, alpha)
        choice[t], outcome[t] = int(c), y
    data = dict(schedule)
    data.update(choice=choice, outcome=outcome)
    return data


def neg_log_lik(params, data):
    """Negative log-likelihood of free choices. Needs data['trial'], ['free'],
    ['choice'], ['outcome']; beliefs reset whenever trial == 1."""
    alpha, beta, ws, wf = params
    nll = 0.
    for t in range(len(data["trial"])):
        if data["trial"][t] == 1:
            env, advantage = E0, P0
        c = data["choice"][t] == 1
        if data["free"][t]:
            p = float(np.clip(choice_prob(advantage, beta), 1e-10, 1 - 1e-10))
            nll -= np.log(p) if c else np.log(1 - p)
        env, advantage = update(env, advantage, c, data["outcome"][t], ws, wf, alpha)
    return nll


BOUNDS = [(1e-3, 1.), (1e-3, 50.), (0., 1.), (0., 1.)]   # alpha, beta, ws, wf


def fit(data, n_starts=20, seed=0):
    """Maximum-likelihood fit with random restarts."""
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_starts):
        x0 = [rng.uniform(.05, .6), rng.uniform(1., 15.), rng.uniform(.1, .9), rng.uniform(.1, .9)]
        res = minimize(neg_log_lik, x0, args=(data,), method="L-BFGS-B", bounds=BOUNDS)
        if best is None or res.fun < best.fun:
            best = res
    n_free = int(np.sum(data["free"]))
    return {"alpha": best.x[0], "beta": best.x[1], "ws": best.x[2], "wf": best.x[3],
            "nll": best.fun, "bic": 2 * best.fun + len(BOUNDS) * np.log(n_free)}


# =====================================================================
# Output
# =====================================================================
def save(name, header, rows):
    with (OUT / name).open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header.split())
        writer.writerows(rows)


if __name__ == "__main__":
    summaries, trajectories = [], []
    for ws, wf in WEIGHTS:
        rows, curves = simulate(ws, wf)
        summaries.extend(rows)
        trajectories.extend(curves)
    save("model2_summary.csv", "ws wf condition self_forecast partner_forecast free_partner_choice", summaries)
    save("model2_trajectories.csv", "ws wf condition trial self_forecast partner_forecast", trajectories)

    print("Trials 65-80: ws / wf / condition / self forecast / partner forecast / free partner choice")
    for ws, wf, condition, qs, qp, choice in summaries:
        print(f"{ws:.1f}  {wf:.1f}  {condition:8}  {qs:8.2%}  {qp:8.2%}  {choice:8.2%}")

    fig, axes = plt.subplots(2, 2, figsize=(9, 6), sharex=True, sharey=True)
    for ax, (condition, _, s, p) in zip(axes.flat, CONDITIONS):
        curve = np.array([r[3:] for r in trajectories if r[:3] == [.5, .5, condition]])
        ax.axvspan(*ONSET_RANGE, color=".92")
        for col, rate, color, label in [(1, s, "#177e89", "Self"), (2, p, "#963f65", "Partner")]:
            ax.plot(curve[:, 0], curve[:, col], color=color, label=label)
            ax.hlines(rate, ONSET_RANGE[1] + 1, TRIALS, color=color, linestyles="dotted")
        ax.set(title=condition.capitalize(), ylim=(0, 1), xlabel="Trial", ylabel="Predicted success")
    axes.flat[0].legend()
    fig.suptitle("Model 2 mean forecasts | equal credit (ws = wf = .5)\n"
                 "Shading: change window   Dotted: true final rates")
    fig.tight_layout()
    fig.savefig(OUT / "model2_forecasts.png", dpi=160)

    # Example: simulate one participant and recover the parameters.
    rng = np.random.default_rng(SEED)
    true = dict(alpha=ALPHA, beta=BETA, ws=.5, wf=.3)
    data = simulate_participant(true["alpha"], true["beta"], true["ws"], true["wf"], make_schedule(rng), rng)
    est = fit(data)
    print("Recovery: true " + ", ".join(f"{k}={v}" for k, v in true.items()) + " -> "
          + ", ".join(f"{k}={est[k]:.3f}" for k in ("alpha", "beta", "ws", "wf")))
