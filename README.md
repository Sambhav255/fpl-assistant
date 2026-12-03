# Touchline · FPL forecasts for coding agents

Give your agent your Fantasy Premier League team and ask **“Should I roll my transfer, and who should I captain?”** Touchline runs seven fitted points models on your computer, compares their predictions with official FPL expected points, and checks a one-gameweek plan against squad and transfer rules.

## Try it

Download this repository using **Code → Download ZIP** and extract it, or clone it. Open the folder in Codex, Claude Code, Cursor or another agent with local terminal access. Paste this:

> Use this project's fpl-planner skill. Set up the locked Python environment and run the offline demo. Show my starting XI, who the models disagree on for captain, and whether a transfer improves projected points after hits.

Then give the agent your **team ID, official Points URL, or squad screenshot**. It can look up player IDs and ask for the missing details. Public imports show the last deadline squad. Personal selling prices, bank, moves already made and active chips affect transfer feasibility. No FPL password is required.

To run it directly, install [uv](https://docs.astral.sh/uv/getting-started/installation/) and run one command from the project folder. uv selects Python 3.12 and installs the pinned environment on first use.

```sh
uv run --locked --project backend python -m fpl_app.agent.cli --demo
```

Replace `--demo` with `--team YOUR_TEAM_ID` or `--squad data/squad.json`. Add `--json` for a structured report, or `--model catboost` to see how that model changes the plan. The demo works offline after installation. Live inputs need access to official FPL. [Squad file format](docs/squad.md) · [Agent skill](.agents/skills/fpl-planner/SKILL.md)

## What runs

| Output | How it is produced |
| --- | --- |
| Seven learned points estimates | Two ridge regressions, standard and recency-weighted CatBoost, Extra Trees, histogram gradient boosting and LightGBM. We ship fitted weights. Each run scores the current player pool. |
| Three comparisons | An equal-weight mean of the seven fits, official next-event expected points and the approximate football baseline. |
| Decisions | Each forecast gets its own legal lineup. The selected forecast (expanded ridge by default) drives a bounded transfer search when finances are known. The report includes Keep, net points, hits, captain, vice and bench. |

The release fits use 4,019 player-gameweek rows from six 2026/27 gameweeks through GW12. The features include official expected points, elapsed-gameweek scoring and minutes, expected goal involvement, role and position. New snapshots update predictions with fixed weights. Bayesian scoring, TFT and policy research need separate qualified artifacts and are outside the default run.

## How accurate is it?

In a retrospective GW12 comparison covering **674 players**, expanded ridge scored **2.153 RMSE** versus **2.320** for official FPL expected points. Lower is better. It also had lower RMSE in the preceding three evaluation weeks. On GW12's regular starters, the simpler ridge had better mean absolute error. Points accuracy, captain ranking and realized transfer gains are different outcomes. These comparisons establish neither a rank advantage nor superiority over commercial planners. [Fold scores, methodology and strategy evidence](docs/evaluation/README.md)

[Contributing](CONTRIBUTING.md) · [Changelog](CHANGELOG.md) · [MIT license](LICENSE). Independent project for standard FPL. The license covers project software and documentation. Upstream data, dependencies and trademarks retain their respective terms.
