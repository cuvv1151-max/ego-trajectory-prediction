# Learning when to retain the motion residual

The base MLP is frozen. This extension uses nuPlan Mini labels to train a separate logistic gate. Its scores are target-domain adaptation results. The previous zero-shot transfer table describes the ungated MLP only.

## Reproduce

Run the base training, nuPlan extraction, split lock and both low-speed gate commands from the README first. With the original 64 Mini databases, run from the repository root:

~~~bash
python -m experiments.extract_lead /path/to/data/cache/mini artifacts dev
python -m experiments.extract_lead /path/to/data/cache/mini artifacts test
python -m experiments.learned_gate artifacts dev
python -m experiments.learned_gate artifacts test
python -m unittest discover -s tests
~~~

The dev command writes fitted parameters and chosen thresholds under artifacts. The test command loads these parameters unchanged. The historical test logs motivated the feature design. Treat their results as retrospective replay. A future blind evaluation needs new driving logs.

## Design

Five folds group the 28 development drives (18,443 windows). Fit both scaling and logistic coefficients inside each training fold on low-speed cases only. The binary target is maximum displacement above 0.5 m during the next three seconds. The model sees only the four observed ego speeds, their summaries and optionally the candidate's history. Track validity, stable selection, recent forward motion, velocity changes and gap growth proxy are derived from five positions in the current frame. Missing track velocities are zero-filled with separate masks.

Search cut and threshold on pooled out-of-fold predictions, then refit on all 7,141 low-speed development windows. Selection minimizes overall ADE subject to ADE/FDE increases at most 0.05/0.10 m in each of the start and creep groups. The creep constraint was added after observing the development results of the start-only search. Out-of-fold scores are selection statistics. The selected interaction rule falls back to constant velocity only when both recent speeds are below 0.05 m/s and predicted movement probability is below 0.05. Otherwise retain the MLP. This score has not been independently calibrated.

## Replay on 13 previously analyzed drives

| Group | Windows | Motion ADE / FDE | Quiet ADE / FDE | Learned interaction ADE / FDE |
|---|---:|---:|---:|---:|
| All | 10,786 | 0.5725 / 1.3232 | 0.5547 / 1.2815 | 0.5365 / 1.2357 |
| Hold | 3,890 | 0.2805 / 0.6664 | 0.2282 / 0.5401 | 0.1794 / 0.4180 |
| Creep | 216 | 0.2703 / 0.5882 | 0.2760 / 0.6448 | 0.2878 / 0.6683 |
| Start | 271 | 1.4258 / 3.4452 | 1.4655 / 3.5510 | 1.4317 / 3.4622 |

Hold benefits dominate. Creep FDE increased by 0.080 m versus Motion, with a drive-bootstrap interval of 0.056 to 0.112 m. The upper end exceeds the 0.10 m tolerance. Keep Motion as the default pending a fresh test. The 6,409 moving and 744 deceleration windows are unchanged by construction.

Compared with a separately tuned ego-only gate, interaction changes overall ADE by −0.00047 m (95% drive-bootstrap interval −0.01254 to +0.01279 m), and start FDE by −0.0715 m. Both inputs and selected parameters differ. The fixed rows isolate inputs with a shared 20% cut and 0.10 threshold. The start-only rows document the rejected search. Paired intervals use 10,000 resamples of whole drive groups, retaining window weighting.

[Dev selection](../results/learned_dev.csv) · [Replay](../results/learned_test.csv) · [Paired comparisons](../results/learned_test_paired.csv)
