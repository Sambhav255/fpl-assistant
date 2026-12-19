# Forecast evaluation

All reported errors are in FPL points per player-gameweek. Lower MAE (mean absolute error) and RMSE (root mean squared error) are better. RMSE puts more weight on larger misses.

## Latest evidence

[GW14 final scores](gw14-results.md) cover the original release and two later snapshots. [GW16 forecasts](gw16-forecasts.csv) and their [freeze receipt](gw16-receipt.json) cover 683 players. The [early GW17 study](gw17-early/README.md) tests a longer lead using only earlier results. Keep its scores separate from later deadline models.

## Four-week benchmark

Pooling all 2,685 player-gameweeks across GW9–12 gives expanded ridge RMSE 2.0648 and MAE 1.0762. Official FPL scored 2.2015 and 1.1121. Pool MAE by weighting fold MAE by row count. For pooled RMSE, weight squared fold RMSE by row count, average and take the square root. [Released model fold scores](deadline-folds.csv)

We also tested whether emphasizing recent form in the **training rows** would improve the expanded ridge. Each earlier row received weight 0.85 raised to its age in gameweeks relative to the latest training week. Weights were normalized to mean one to preserve the penalty scale. The challenger scored 2.0653 RMSE and 1.0765 MAE on the same rows. The default stays unchanged. Reproduce the experiment by adding `--ridge-challenger` to the refit command below with a fresh output directory. [Challenger and comparator fold scores](recency-ridge-folds.csv)

## Single-gameweek detail

| GW12 forecast | All 674 players RMSE | 155 regulars MAE | 155 regulars RMSE |
| --- | ---: | ---: | ---: |
| Official FPL `ep_next` | 2.320 | 2.598 | 3.472 |
| Two-input ridge | 2.174 | **2.338** | 3.193 |
| Expanded ridge | 2.153 | 2.398 | **3.134** |
| Extra Trees | **2.137** | 2.427 | 3.137 |
| Recency-weighted CatBoost | 2.142 | 2.406 | 3.142 |
| Equal mean | 2.145 | 2.383 | 3.140 |

Regulars had averaged at least 60 minutes **before** the target gameweek. GW12's ten highest-ranked regulars by expanded ridge averaged 5.4 actual points versus 4.5 for official FPL. In GW9 the comparable figures were 5.3 and 5.7. Four weeks offer little evidence about captaincy. The complete table includes every method, week and cohort. [Fold scores](deadline-folds.csv)

## How to read the comparison

- **Retrospective, not prospective.** The GW9–12 test weeks were known when the study was designed. The scores show whether fixed procedures generalise across those earlier events; they are not a pre-registered future win. The [GW14 scorecard](gw14-results.md) provides a prospective check.
- **Chronological splits.** GW9 was fit on GW6 and 7; each later test event added the previous measured event. GW8 had no matching deadline capture. The six measured training events are GW6, 7, 9, 10, 11 and 12.
- **Training-only preprocessing.** The ridge standardisation was fit on training rows and then applied to the test rows. Tree models also fit only on those earlier rows.
- **Deadline timing.** Features come from the official pre-deadline snapshot. Outcomes were retrieved later and are never inputs to the same prediction.
- **Fixed weights.** The distributed assets refit once on all six measured events and stay fixed. A new official snapshot changes the inputs and scores; it does not silently retrain the release.
- **Captain votes are agreement.** The CLI groups the seven fitted models by captain. Different functional forms and feature sensitivities can choose different players. A vote count is not a calibrated probability and does not establish a captaincy edge.
- **Double gameweeks.** The planner uses one player-event estimate split across the scheduled fixtures. That split is an accounting approximation, not an extra forecast or a second availability adjustment.
- **Different study, different claim.** The portable deadline fits reported above are not the earlier frozen weekly study, whose scores appear below. Their models, inputs and training windows are not interchangeable.

## What was trained

The two ridge specifications use standardized inputs and penalty 100. The expanded fits add minutes, starts, position, attacking contribution, defensive contribution, set-piece roles, saves and form to official expected points and season points per elapsed week. CatBoost, recency-weighted CatBoost, Extra Trees, histogram boosting and LightGBM are additional deadline-feature fits for this distribution. Their training configurations reuse the project's weekly model constructors. The ensemble weights all seven equally. Outputs are unconditional mean points. They do not supply prediction intervals.

The chronological test panels are explicit. GW9 was fit on GW6 and 7; GW10 added GW9; GW11 added GW10; GW12 added GW11. GW8 had no matching deadline capture and was omitted. Finalized outcomes were retrieved later. All four test weeks were known during research design, so this is retrospective evaluation. Final distributed weights refit on all six measured events. [Frozen original GW13 ridge predictions](frozen-gw13-ridges.csv) provide the first prospective check for those two configurations. GW13 was still pending official finalization at release preparation. The retrospective scores for the other five deadline fits cannot be relabelled as pre-deadline GW13 results.

The research fold evaluator zeros explicitly ruled-out players. The runtime also zeros blanks using current fixtures. For double gameweeks the planner consumes one player-event estimate split over the scheduled fixtures; the split is an accounting approximation. No second availability multiplier is applied. The portable tree representation was compared with native estimator predictions during export. [Training parameters and source hashes](../../backend/src/fpl_app/agent/assets/training.json) · [Refit script](../../scripts/research/fit_agent_models.py) · [Snapshot manifest](inputs.json)

To refit with a store containing those original public captures, run from the project root:

```sh
uv run --locked --extra research --project backend python scripts/research/fit_agent_models.py --database data/app.sqlite --manifest docs/evaluation/inputs.json --output data/new-deadline-fit
```

## Separate weekly study and strategy

An earlier full-universe fixture-feature tournament froze competing forecasts before GW12. Among 674 players, its ridge scored 2.103 RMSE, recency CatBoost 2.109, and approximate football baseline 2.262. These are different fitted models and inputs from the portable deadline models. [Selected frozen stream scores](frozen-gw12.csv)

The planner checks lineup legality, transfer costs, available budget and hits. Its gain over Keep is the selected model's **expected** gain. The replay tooling can score strategies from identical starting squads, finances and deadlines once outcomes finalize. The available same-state strategy comparison used synthetic outcomes.

A realized strategy comparison would need the same initial squad, finances, deadlines, hit accounting and decision rules. A claim about beating another tool would additionally need legitimately obtained predictions recorded before the same deadline with matched coverage and finalized outcomes. Neither comparison exists in this release. There is no measured victory over other public or paid planners and no rank guarantee. [Replay comparison command](../../scripts/research/compare_paper_policies.py)

## Archived GW14 forecast and scoring

The public GW14 freeze contains ten point estimates for every one of 677 players. The receipt records the creation time, target deadline, source hashes, fitted-weight hashes and CSV digest. No manager or simulated squad is included. [GW14 predictions](gw14-forecasts.csv) · [Freeze receipt](gw14-receipt.json)

**Finality verified 19 December 2026.** All ten GW14 fixtures were complete when checked. The [scorecard](gw14-results.json) preserves player IDs, actual points, timestamps and stream errors.

To capture a future forecast, add `--freeze` to a live CLI run. It stores the full player universe locally and returns a benchmark ID. On the same machine and data directory, check the result once the event finishes:

```sh
uv run --locked --project backend python scripts/research/score_forecasts.py --benchmark-id YOUR_BENCHMARK_ID --work-once
```

The scorer checks the official finalization flags and fixture coverage before reporting results. The CSV is also suitable for independent scoring by player ID.

## Optional position-aware ridge

Use `--model position_ridge` to compare a challenger that varies the effects of official xP, scoring rate, minutes and form by position. It trained through GW12. Penalty selection used earlier chronological folds. Its GW9–12 MAE was 1.0751 and RMSE was 2.0656, compared with 1.0762 and 2.0648 for expanded ridge. The default stays expanded ridge. The challenger has a separate GW14 publication, captured later than the seven-model release. Captain votes and the equal mean still use the original seven fits. [Fit and folds](position-ridge/fit.json) · [677 player forecasts](position-ridge/forecast.csv) · [Publication receipt](position-ridge/receipt.json)

## Expanded ridge refit through GW13

`--model expanded_refit` uses the original expanded features and penalty with an extra 675 finalized GW13 labels, for 4,694 training rows. The finality capture marked GW13 finished and checked, and all ten event fixtures finished. The chronology held GW13 apart until after scoring it. On that holdout, the earlier expanded fit scored 1.9151 RMSE and 1.0263 MAE across all 675 matched players. Official FPL xP scored 2.1862 RMSE and 1.1428 MAE. Those scores describe the pre-GW13 procedure. The refit first gets a prospective test at GW14.

The paired GW14 forecast froze at 05:19 UTC on 5 December, ahead of the 11:00 UTC deadline. It uses exactly the same official inputs for the original and refreshed weights across 677 players. The existing GW14 release has an earlier cutoff and remains separately available. The original expanded ridge stays the default. [Chronological folds](expanded-refit-folds.csv) · [GW14 paired forecast](gw14-expanded-refit.csv) · [Freeze receipt](gw14-expanded-refit-receipt.json)

Reproduce the fit from the original captures. The script outputs the portable weights, chronological scores, paired forecast and checksum receipt. The archived receipt also records the original freeze time.

```sh
uv run --locked --extra research --project backend python scripts/research/fit_agent_models.py --database data/app.sqlite --manifest docs/evaluation/expanded-refit-inputs.json --output data/new-expanded-refit --expanded-refit
```
