# GW17 early estimates · history through GW15

[Sorted forecasts for 683 players](forecast.csv) · [Five validation weeks](validation.csv) · [Input and benchmark receipt](receipt.json) · [Training script](../../../scripts/research/early_points.py)

Frozen at 07:44:17 UTC on 19 December 2026, before the GW16 deadline. GW17 has a deadline of 11:00 UTC on 26 December. **Use this as a check on recent player performance.** The history-only model has no opponent, venue, injury report, position or future lineup input. Rerun the live deadline forecasts after GW16 for decisions.

| Player | Club | Early CatBoost xP | Season points per elapsed week |
|---|---|---:|---:|
| Haaland | MCI | 4.86 | 6.73 |
| Gibbs-White | NFO | 4.69 | 4.47 |
| Barnes | NEW | 4.48 | 5.33 |
| Tzolakis | HUL | 4.30 | 5.60 |
| Wirtz | LIV | 4.15 | 5.47 |

The target is signed total FPL points in a single gameweek, including zero-minute outcomes. For target week t, the last observed event is t−2. Player eligibility requires an actual row at that cutoff. Missing earlier rows are excluded from window averages. Coverage is an input. The comparator divides observed points by elapsed gameweeks. The position and club labels in the CSV describe the forecast snapshot only.

The model uses each player's last gameweek, four-week and season averages of minutes, points, starts, expected goals, expected assists, defensive contributions, saves, bonus and appearance indicators. CatBoost used 120 iterations, depth 4, learning rate 0.065 and seed 43. Training covered targets GW5–15 and 7,352 player-weeks. No GW16 outcomes or official next-round expected points enter the fit. Native checkpoint predictions matched training output within 1e−10 after reload.

## Retrospective check

For validation targets GW11–15, each refit used only labels through two weeks before the target. The same 3,368 player-weeks were scored for both methods. Historical data are final revisions retrieved in December. Contemporaneous revisions may differ.

| Model | MAE | RMSE | Actual points per top-ten pick |
|---|---:|---:|---:|
| Season pace | 1.235 | 2.253 | 3.46 |
| Early CatBoost | 1.234 | 2.182 | 3.50 |

CatBoost's squared error fell in four of five weeks. GW15 went the other way. The top-ten difference is small. No production change follows from these results. Compare the early release with later GW17 predictions by ID after official finalization. Keep the original cutoff and all zero-minute outcomes.

The script requires completed and checked prior scores and exactly one fixture per club in every covered week. A blank, double, changed player universe or incomplete history needs separate handling. Raw snapshots and the native fit remain in local storage. The CSV and receipt are sufficient for later scoring.
