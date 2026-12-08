# Modeling Causal Attribution in Social Learning

Code for the models and simulations in the final project *Modeling Causal Attribution in Social Learning*.

Participants play a delivery game: on each trial they deliver a package alone or together with a partner. Success depends on the road, which both share, and on the partner. The project compares two learning models that differ in how outcomes are attributed:

- **Model 1, independent Rescorla-Wagner.** Learns the success rate of each option separately; an outcome updates only the option that produced it.
- **Model 2, shared-environment attribution.** Learns the road's success rate *E* and the partner's advantage *P*. Each outcome with the partner is split between the road (share *w*) and the partner (share 1 − *w*), with separate weights for successes (*w*<sub>s</sub>) and failures (*w*<sub>f</sub>). A low *w*<sub>f</sub> means blaming the partner rather than the situation.

## Repository layout

```
models/
  model1_independent_rw.py        Model 1: update rule, simulation, likelihood, fitting
  model2_shared_environment.py    Model 2: update rule, simulation, likelihood, fitting
simulate_paper.py                 reproduces every simulation figure and number in the paper
results/                          output folder (created on first run)
requirements.txt
```

## Task design (identical in both model files)

| Setting | Value |
|---|---|
| Blocks | 8 blocks of 80 trials: partner change 3, road change 3, both change 1, no change 1 |
| Baseline success | 70% alone, 90% with the partner |
| After a partner change | 70% alone, 50% with the partner |
| After a road change | 30% alone, 50% with the partner |
| After both change | 30% alone, 10% with the partner |
| Change trial | uniform between trials 24 and 48; one change per block |
| Forced trials | every 8 trials: position 1 with the partner, positions 5 and 7 alone; the other 5 are free |
| Block boundary | road returns to baseline and a new partner appears, so beliefs reset (Model 1: both *Q* = 0.5; Model 2: *E* = 0.5, *P* = 0) |

## Running

```bash
pip install -r requirements.txt
python simulate_paper.py
```

`simulate_paper.py` simulates 500 agents per condition with α = 0.15 and β = 6, for Model 1 and for Model 2 with (*w*<sub>s</sub>, *w*<sub>f</sub>) = (0.1, 0.1), (0.5, 0.5), (0.9, 0.9), (0.8, 0.2) and (0.2, 0.8). All settings use the same random draws (seed 1204). It writes to `results/`:

| File | Paper |
|---|---|
| `fig2_forecasts.png` | Figure 2: mean forecasts, Model 1 and Model 2 (*w* = 0.5) |
| `fig3_coupling.png` | Figure 3: change in the other option's forecast after one forced outcome |
| `fig4_aligned_choice.png` | Figure 4: free partner choice aligned to the change trial |
| `figS1_late_choice.png` | free partner choice over trials 65–80, all settings |
| `late_choice.csv`, `coupling.csv`, `aligned_choice.csv`, `clipping.csv` | the numbers quoted in the Results section |

Each model file can also be run on its own, for example `python -m models.model2_shared_environment`. This runs the condition-level simulation for that model and an example parameter recovery: one simulated participant is fitted by maximum likelihood.

## Fitting participants

Both model files include `neg_log_lik` and `fit`. Data for one participant are a dict of arrays with one entry per trial:

| Key | Meaning |
|---|---|
| `trial` | trial number within the block (1–80); beliefs reset when it is 1 |
| `free` | `True` on free-choice trials (only these are scored) |
| `choice` | 1 = with the partner, 0 = alone |
| `outcome` | 1 = success, 0 = failure |

```python
from models import model2_shared_environment as m2
est = m2.fit(data)          # returns alpha, beta, ws, wf, nll, bic
```

`make_schedule` and `simulate_participant` in each file generate data in this format, for parameter and model recovery.

## Notes

- Model 2 keeps *E* and *E* + *P* inside [0, 1] by shortening the update step when needed, keeping the credit split set by *w* (Eqs. 12–13 in the paper). Because this makes the likelihood non-smooth at the boundary, `fit` uses several random starting points.
- The simulations in the paper set the attribution weights by hand; they are not estimated from data.
