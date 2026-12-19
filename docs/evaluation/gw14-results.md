# GW14 forecast results · 2026/27

All 677 players from each freeze had final results, including players who scored zero. The official GW14 feed also contained IDs 678 and 679, outside the forecasts. The [scorecard](gw14-results.json) records the full precision metrics, player points, source hashes and UTC times. Bias is forecast minus actual. Each player counts once.

## Original release · 3 December, 00:11 UTC inputs and 00:13 UTC forecast

CatBoost had the lowest RMSE. Expanded ridge had the lowest MAE and underestimated scores by 0.145 points per player on average.

| Estimate | MAE | RMSE | Bias |
| --- | ---: | ---: | ---: |
| CatBoost | 1.1100 | 2.0909 | −0.0773 |
| Recency CatBoost | 1.1125 | 2.0959 | −0.0776 |
| Equal mean | 1.1086 | 2.1019 | −0.0938 |
| LightGBM | 1.1212 | 2.1026 | −0.0648 |
| Expanded ridge (`enriched`) | 1.0916 | 2.1053 | −0.1446 |
| Extra Trees | 1.1165 | 2.1151 | −0.0721 |
| Two-input ridge (`calibrated`) | 1.1084 | 2.1317 | −0.1707 |
| Histogram gradient boosting | 1.1400 | 2.1510 | −0.0492 |
| Baseline | 1.3706 | 2.1962 | +0.2426 |
| Official FPL | 1.1446 | 2.2416 | −0.0891 |

## Later snapshots

The position ridge frozen at 03:30 UTC on 4 December using 03:25 UTC inputs recorded MAE 1.0978, RMSE 2.1091 and bias −0.1233. It lacks a same-cutoff comparator. Changing the input snapshot can change the scores independently of the model.

The 5 December 05:19 UTC freeze using 04:55 UTC inputs provides a paired comparison. The refit reduced RMSE by 0.0049 and MAE by 0.0021 against expanded ridge. One gameweek gives little evidence for a change of default.

| Estimate | MAE | RMSE | Bias |
| --- | ---: | ---: | ---: |
| Expanded refit | 1.0852 | 2.0927 | −0.1301 |
| Expanded ridge | 1.0873 | 2.0975 | −0.1325 |
| Official FPL | 1.1510 | 2.2443 | −0.0665 |

## Verification

The [scorer](../../scripts/research/score_release.py) checks frozen forecast hashes and timing, the official GW14 deadline, finished and checked status, all ten completed fixtures, player fixture assignments and points breakdowns. Missing outcomes are listed and excluded. The December 19 capture uses the [official bootstrap](https://fantasy.premierleague.com/api/bootstrap-static/), [fixtures](https://fantasy.premierleague.com/api/fixtures/) and [GW14 points](https://fantasy.premierleague.com/api/event/14/live/).

Recompute the published metrics offline from the archived forecasts and saved points with the first command. The second command fetches a fresh revision into ignored `data/research/gw14-results.sqlite` and prints a scorecard. Omit `--fetch` to replay the latest local snapshots. Later official revisions may change timestamps, hashes or scores.

```sh
uv run --locked --project backend pytest tests/test_score_release.py
uv run --locked --project backend python scripts/research/score_release.py --fetch
```
