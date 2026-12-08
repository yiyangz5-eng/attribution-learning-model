"""
Model 1: independent Rescorla-Wagner learning (delivery task).

Each courier keeps its own predicted success rate, learned only from its own outcomes:
    Q(chosen) <- Q(chosen) + alpha * (y - Q(chosen))
    P(partner) = sigmoid(beta * [Q(partner) - Q(self)])
y = 1 for success, 0 for failure; alpha = learning rate; beta = choice sensitivity.

Task design (identical to model2_shared_environment.py, i.e. Model 2):
    - 8 blocks x 80 trials: none 1, partner 3, road 3, both 1.
    - Every block starts in the no-change state (self .70, partner .90).
    - One change per block (none of it in "none"), at a trial drawn uniformly from 24-48.
    - Every 8 trials: position 1 forced partner, positions 5 and 7 forced self, the rest free.

Block boundary: every block starts fresh (new partner, road back to normal),
so both Q values reset to 0.5. Forced trials update beliefs but are not scored
in the likelihood.

Run with Python 3, numpy, scipy and matplotlib: python3 -m models.model1_independent_rw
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
Q0 = .5

# ---- Task design (keep identical to model2_shared_environment.py) ----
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


def choice_prob(q_self, q_partner, beta=BETA):
    """Probability of choosing the partner."""
    return 1 / (1 + np.exp(-beta * (q_partner - q_self)))


def update(q_self, q_partner, chose_partner, outcome, alpha=ALPHA):
    """Update only the courier that delivered this trial."""
    q_self = np.where(chose_partner, q_self, q_self + alpha * (outcome - q_self))
    q_partner = np.where(chose_partner, q_partner + alpha * (outcome - q_partner), q_partner)
    return q_self, q_partner


# =====================================================================
# 1. Condition-level simulation (mean forecasts and late choices)
# =====================================================================
def simulate(alpha=ALPHA, beta=BETA, n=N, seed=SEED):
    rng = np.random.default_rng(seed)  # same draw order as model2_shared_environment.py -> paired draws
    summaries, trajectories = [], []
    for condition, blocks, self_after, partner_after in CONDITIONS:
        # Rows: simulated participants; columns: blocks of this condition.
        shape = (n, blocks)
        onset = rng.integers(ONSET_RANGE[0], ONSET_RANGE[1] + 1, shape)
        q_self, q_partner = np.full(shape, Q0), np.full(shape, Q0)
        totals = np.zeros(3)
        free_count = 0
        for trial in range(1, TRIALS + 1):
            free = is_free(trial)
            chose_partner = rng.random(shape) < choice_prob(q_self, q_partner, beta)
            if not free:
                chose_partner.fill(position(trial) in FORCED_PARTNER_POS)
            before = np.where(chose_partner, PARTNER_BEFORE, SELF_BEFORE)
            after = np.where(chose_partner, partner_after, self_after)
            outcome = rng.random(shape) < np.where(trial >= onset, after, before)
            q_self, q_partner = update(q_self, q_partner, chose_partner, outcome, alpha)
            trajectories.append([condition, trial, q_self.mean(), q_partner.mean()])
            if trial >= LATE_START:
                totals[:2] += [q_self.mean(), q_partner.mean()]
                if free:
                    totals[2] += chose_partner.mean()
                    free_count += 1
        n_late = TRIALS - LATE_START + 1
        summaries.append([condition, *(totals / [n_late, n_late, free_count])])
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


def simulate_participant(alpha, beta, schedule, rng):
    """One simulated participant in the same format as real data:
    choice 1 = partner, 0 = self; outcome 1 = success, 0 = failure."""
    n = len(schedule["trial"])
    choice, outcome = np.zeros(n, dtype=int), np.zeros(n, dtype=int)
    for t in range(n):
        if schedule["trial"][t] == 1:
            q_self, q_partner = Q0, Q0
        if schedule["free"][t]:
            c = bool(rng.random() < choice_prob(q_self, q_partner, beta))
        else:
            c = bool(schedule["forced_partner"][t])
        rate = schedule["true_partner"][t] if c else schedule["true_self"][t]
        y = int(rng.random() < rate)
        q_self, q_partner = update(q_self, q_partner, c, y, alpha)
        choice[t], outcome[t] = int(c), y
    data = dict(schedule)
    data.update(choice=choice, outcome=outcome)
    return data


def neg_log_lik(params, data):
    """Negative log-likelihood of free choices. Needs data['trial'], ['free'],
    ['choice'], ['outcome']; beliefs reset whenever trial == 1."""
    alpha, beta = params
    nll = 0.
    for t in range(len(data["trial"])):
        if data["trial"][t] == 1:
            q_self, q_partner = Q0, Q0
        c = data["choice"][t] == 1
        if data["free"][t]:
            p = float(np.clip(choice_prob(q_self, q_partner, beta), 1e-10, 1 - 1e-10))
            nll -= np.log(p) if c else np.log(1 - p)
        q_self, q_partner = update(q_self, q_partner, c, data["outcome"][t], alpha)
    return nll


BOUNDS = [(1e-3, 1.), (1e-3, 50.)]   # alpha, beta


def fit(data, n_starts=10, seed=0):
    """Maximum-likelihood fit with random restarts."""
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_starts):
        x0 = [rng.uniform(.05, .6), rng.uniform(1., 15.)]
        res = minimize(neg_log_lik, x0, args=(data,), method="L-BFGS-B", bounds=BOUNDS)
        if best is None or res.fun < best.fun:
            best = res
    n_free = int(np.sum(data["free"]))
    return {"alpha": best.x[0], "beta": best.x[1], "nll": best.fun,
            "bic": 2 * best.fun + len(BOUNDS) * np.log(n_free)}


# =====================================================================
# Output
# =====================================================================
def save(name, header, rows):
    with (OUT / name).open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header.split())
        writer.writerows(rows)


if __name__ == "__main__":
    summaries, trajectories = simulate()
    save("model1_summary.csv", "condition self_forecast partner_forecast free_partner_choice", summaries)
    save("model1_trajectories.csv", "condition trial self_forecast partner_forecast", trajectories)

    print("Trials 65-80: condition / self forecast / partner forecast / free partner choice")
    for condition, qs, qp, choice in summaries:
        print(f"{condition:8}  {qs:8.2%}  {qp:8.2%}  {choice:8.2%}")

    fig, axes = plt.subplots(2, 2, figsize=(9, 6), sharex=True, sharey=True)
    for ax, (condition, _, s, p) in zip(axes.flat, CONDITIONS):
        curve = np.array([r[1:] for r in trajectories if r[0] == condition])
        ax.axvspan(*ONSET_RANGE, color=".92")
        for col, rate, color, label in [(1, s, "#177e89", "Self"), (2, p, "#963f65", "Partner")]:
            ax.plot(curve[:, 0], curve[:, col], color=color, label=label)
            ax.hlines(rate, ONSET_RANGE[1] + 1, TRIALS, color=color, linestyles="dotted")
        ax.set(title=condition.capitalize(), ylim=(0, 1), xlabel="Trial", ylabel="Predicted success")
    axes.flat[0].legend()
    fig.suptitle("Model 1 mean forecasts\nShading: change window   Dotted: true final rates")
    fig.tight_layout()
    fig.savefig(OUT / "model1_forecasts.png", dpi=160)

    # Example: simulate one participant and recover the parameters.
    rng = np.random.default_rng(SEED)
    data = simulate_participant(ALPHA, BETA, make_schedule(rng), rng)
    est = fit(data)
    print(f"Recovery: true alpha={ALPHA}, beta={BETA} -> "
          f"alpha={est['alpha']:.3f}, beta={est['beta']:.2f}, NLL={est['nll']:.1f}")
