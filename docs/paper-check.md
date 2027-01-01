# How much of the earlier paper holds up?

**Use it as an exploratory record.** The [draft](archive/academic_paper.tex) describes real simulator and prediction code. Its abstract explicitly reports a failed holdout for equation discovery. I found matching local reports for several headline numbers. The comparisons below do not establish a general improvement in predicting three gravitating bodies.

This spot check covers [claims C1, C2 and C5](archive/academic_paper.tex#L696-L700) at commit `ffa29a0`. The trajectories and reports are [excluded from version control](../.gitignore). I read the local copies and recomputed the ranges and forecast controls below. I did not rerun training, verify the complete provenance of those files or audit every citation. A fresh checkout alone cannot reproduce the historical numbers.

## C1 · What changed from two passing channels to four?

The [reported improvement](archive/academic_paper.tex#L495-L518) matches `results/efficacy_delta_compare.md`. All eight `results/takens_delta_*.json` files point to `results/sensor_traj.csv`. Its sidecar gives masses $(1,1,0)$ and the [circular two-body preset](../archive/threebody-cli/src/main.rs#L2047-L2065). A massless tracer sits at the center. The two new passes are both constant in the exact solution.

| Quantity | Exact value | Observed maximum minus minimum over 801 rows |
|---|---:|---:|
| Minimum pair distance | 0.5 | $3.66\times10^{-9}$ |
| Maximum acceleration | 1 | $1.46\times10^{-8}$ |

Predicting numerical variation around a constant can score well against persistence. The baseline also tried 324 configurations with 120 selected holdout targets, compared with 144 and 121 for the augmented runs. A stronger test would use three positive masses, a varying target, the same target times and a matched search budget.

## C2 · Does required context scale with body count?

The [context table](archive/academic_paper.tex#L523-L544) changes the target from position to acceleration and uses five channels instead of three. Channel count directly multiplies the reported score $W=\tau m |S|$. The recorded thresholds of 3 and 20 describe different prediction tasks. Repeat the experiment with a shared observable, sensor set and elapsed forecast time before attributing the difference to body count.

## C5 · What does the neural comparison beat?

The [reported neural scores](archive/academic_paper.tex#L599-L607) match local files under `results/novelty_20260210_headtohead/`. The code [builds lagged samples before splitting](../archive/threebody-cli/src/predictability/takens.rs#L412-L420), so the chosen MLP and TCN runs scored different numbers of targets (31 and 29). For the single-sensor TCN, I also checked a two-sample linear forecast on its same final 29 targets in `traj.csv`.

| Prediction of the next `a1_x` sample | Mean squared error |
|---|---:|
| Repeat the current sample | 0.002314874 |
| Reported TCN | 0.000021176 |
| Twice the current sample minus the previous one | 0.000017899 |

The recalculated persistence error matches the stored baseline. The simple forecast does better here. This is a post hoc control on one trajectory, with sample-index horizons. A defensible follow-up would fix the target timestamps before model selection and include persistence and extrapolation from the outset.
