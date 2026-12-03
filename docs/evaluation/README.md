# Forecast evaluation

All reported errors are in FPL points per player-gameweek. Lower MAE (mean absolute error) and RMSE (root mean squared error) are better. RMSE puts more weight on larger misses.

| GW12 forecast | All 674 players RMSE | 155 regulars MAE | 155 regulars RMSE |
| --- | ---: | ---: | ---: |
| Official FPL `ep_next` | 2.320 | 2.598 | 3.472 |
| Two-input ridge | 2.174 | **2.338** | 3.193 |
| Expanded ridge | 2.153 | 2.398 | **3.134** |
| Extra Trees | **2.137** | 2.427 | 3.137 |
| Recency-weighted CatBoost | 2.142 | 2.406 | 3.142 |
| Equal mean | 2.145 | 2.383 | 3.140 |

Regulars had averaged at least 60 minutes **before** the target gameweek. GW12's ten highest-ranked regulars by expanded ridge averaged 5.4 actual points versus 4.5 for official FPL. In GW9 the comparable figures were 5.3 and 5.7. Four weeks offer little evidence about captaincy. The complete table includes every method, week and cohort. [Fold scores](deadline-folds.csv)

## What was trained

The two ridge specifications use standardized inputs and penalty 100. The expanded fits add minutes, starts, position, attacking contribution, defensive contribution, set-piece roles, saves and form to official expected points and season points per elapsed week. CatBoost, recency-weighted CatBoost, Extra Trees, histogram boosting and LightGBM are additional deadline-feature fits for this distribution. Their training configurations reuse the project's weekly model constructors. The ensemble weights all seven equally. Outputs are unconditional mean points. They do not supply prediction intervals.

For each of GW9–12, fit only on earlier measured events in GW6, 7, 9, 10, 11 and 12. GW8 had no matching deadline capture. Finalized outcomes were retrieved later. All four test weeks were known during research design, so this is retrospective evaluation. Final distributed weights refit on all six events. [Frozen original GW13 ridge predictions](frozen-gw13-ridges.csv) provide the first prospective check for those two configurations. GW13 was still pending official finalization at release preparation. The retrospective scores for the other five deadline fits cannot be relabelled as pre-deadline GW13 results.

The research fold evaluator zeros explicitly ruled-out players. The runtime also zeros blanks using current fixtures. For double gameweeks the planner consumes one player-event estimate split over the scheduled fixtures; the split is an accounting approximation. No second availability multiplier is applied. The portable tree representation was compared with native estimator predictions during export. [Training parameters and source hashes](../../backend/src/fpl_app/agent/assets/training.json) · [Refit script](../../scripts/research/fit_agent_models.py) · [Snapshot manifest](inputs.json)

To refit with a store containing those original public captures, run from the project root:

```sh
uv run --locked --extra research --project backend python scripts/research/fit_agent_models.py --database data/app.sqlite --manifest docs/evaluation/inputs.json --output data/new-deadline-fit
```

## Separate weekly study and strategy

An earlier full-universe fixture-feature tournament froze competing forecasts before GW12. Among 674 players, its ridge scored 2.103 RMSE, recency CatBoost 2.109, and approximate football baseline 2.262. These are different fitted models and inputs from the portable deadline models. [Selected frozen stream scores](frozen-gw12.csv)

The planner checks lineup legality, transfer costs, available budget and hits. Its gain over Keep is the selected model's **expected** gain. The replay tooling can score strategies from identical starting squads, finances and deadlines once outcomes finalize. The available same-state strategy comparison used synthetic outcomes. There is no measured victory over other public or paid planners. [Replay comparison command](../../scripts/research/compare_paper_policies.py)

## Next prospective comparison

The public GW14 freeze contains ten point estimates for every one of 677 players. The receipt records the creation time, target deadline, source hashes, fitted-weight hashes and CSV digest. No manager or simulated squad is included. Compare all-player errors after official results are final. Report each method, including those that lose to official FPL. [GW14 predictions](gw14-forecasts.csv) · [Freeze receipt](gw14-receipt.json)

To capture a future forecast, add `--freeze` to a live CLI run. It stores the full player universe locally and returns a benchmark ID. On the same machine and data directory, check the result once the event finishes:

```sh
uv run --locked --project backend python scripts/research/score_forecasts.py --benchmark-id YOUR_BENCHMARK_ID --work-once
```

The scorer checks the official finalization flags and fixture coverage before reporting results. The CSV is also suitable for independent scoring by player ID.
