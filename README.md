# FPL Assistant

Give your coding agent your Fantasy Premier League squad to compare seven points forecasts, choose a captain and evaluate transfers after hits.

[Download the GitHub source ZIP](https://github.com/Sambhav255/fpl-assistant/archive/refs/heads/main.zip)

## Plan your gameweek

Open the extracted repository folder in a terminal-enabled coding assistant and ask:

> Plan my FPL gameweek.

The assistant asks for your public team ID or Points URL. On the official FPL website open **Points** and copy the address. For example, `https://fantasy.premierleague.com/en/entry/123456/event/13` identifies team 123456. If the app hides the address, use a browser. You can also supply a squad screenshot or list.

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) for the terminal commands below. First use downloads Python and pinned dependencies. Live imports require network access to official FPL.

## Use your real team

The released fits support standard FPL in 2026/27 from GW13 onward. Live runs fetch the current official catalogue.

> My FPL Points page is [paste URL or team ID]. Import my squad, save an editable copy locally and show me my lineup. Ask what has changed since the deadline before comparing transfers.

The number after `/entry/` in your official Points URL is your public team ID. That ID brings in all 15 deadline picks without a password. The first report gives you a starting XI, captain, vice and ordered bench. If you made transfers after the deadline or played Free Hit, tell the agent which players you own now.

To do the same from a terminal, replace the example ID with yours.

```sh
uv run --no-dev --locked --project backend fpl-assistant --team 123456 --save-squad data/my-team.json
```

For a transfer comparison, confirm your current bank, opening free transfers, moves made, hits committed, active chip and personal selling prices in the saved draft. Add `--estimate-prices` to the import for optional public-history suggestions. Only your confirmed figures enable the comparison. Reuse the file within the same gameweek. Start a fresh import next gameweek. An agent can also match a screenshot or list against the current catalogue. [Squad guide](docs/squad.md)

## Offline demo

Ask the assistant to run the synthetic demo, or run:

```sh
uv run --no-dev --locked --project backend fpl-assistant --demo
```

### Actual synthetic result

Checked on 3 December 2026. The selected expanded-ridge plan makes one transfer and captains **Synthetic Player 30**; the current-squad captain votes split like this:

```text
Captain choices for the current squad (seven fitted models):
  Synthetic Player 15 — enriched, catboost, catboost_recency
  Synthetic Player 2 — lightgbm
  Synthetic Player 5 — calibrated
  Synthetic Player 8 — hist_gradient
  Synthetic Player 18 — extra_trees
Keep 40.38 | Suggested 41.20 projected net points
Transfer: Synthetic Player 26 → Synthetic Player 30
```

The three votes for Synthetic Player 15 are model agreement, not calibrated probabilities. The transfer changes the selected lineup, so its captain can differ from the current-squad vote.

## What runs

The prediction target is a player's unconditional next-gameweek FPL points. Each run scores the current player pool with seven shipped fits: two ridge regressions (two-input and expanded), standard and recency-weighted CatBoost, Extra Trees, histogram gradient boosting and LightGBM. It adds their equal-weight mean, official FPL `ep_next` and an approximate football baseline. Those ten forecast/reference streams each produce a legal lineup. **Expanded ridge is the default planning forecast.** Use `--model position_ridge` for the separately evaluated position-aware challenger.

When finances are confirmed, the selected forecast drives a bounded one-gameweek transfer search. The report compares the best plan with **Keep** and includes projected net points, hits, captain, vice and bench order. Transfers remain manual.

## How accurate is it?

Across four chronological tests (GW9–12, 2026/27), the default expanded ridge recorded **6.2% lower RMSE** than the official FPL expected-points forecast on the same 2,685 player-gameweek observations. Each fit used earlier gameweeks only. These weeks were known when the evaluation was designed.

| Forecast | RMSE ↓ | Mean absolute error ↓ |
| --- | ---: | ---: |
| Official FPL expected points | 2.2015 | 1.1121 |
| Expanded ridge (default) | 2.0648 | **1.0762** |
| Extra Trees | **2.0590** | 1.0815 |
| Recency-weighted expanded ridge (research) | 2.0653 | 1.0765 |

Extra Trees made fewer large errors on this sample. The default ridge had a smaller average absolute miss. For an individual decision the report lets you inspect where their forecasts lead to different captains or transfers. The weights are fixed between releases. [All folds, cohorts and model settings](docs/evaluation/README.md)

**How does it compare with paid planners?** You can run all seven fits locally without a planner subscription, inspect their inputs and weights, and reproduce the comparison to the official forecast. We have no matched pre-deadline predictions from a paid planner to score. Captain votes measure agreement and a transfer's projected gain is a forecast. Realized strategy performance needs a separate test starting from identical squads and budgets. [Strategy evidence and comparison criteria](docs/evaluation/README.md#separate-weekly-study-and-strategy)

GW13 and GW14 were both pending official finalization when checked on 3 December 2026. The public GW14 freeze contains ten estimates for 677 players; its CSV and fitted-weight hashes match [the freeze receipt](docs/evaluation/gw14-receipt.json). Scoring will be added only after official results are finalized and matched.

[Contributing](CONTRIBUTING.md) · [Changelog](CHANGELOG.md) · [MIT license](LICENSE). Independent project for standard FPL. The license covers project software and documentation. Upstream data, dependencies and trademarks retain their respective terms.
