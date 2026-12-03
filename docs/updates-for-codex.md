# Updates for Codex

This file summarizes the public `fpl-assistant` checkout as prepared in this session. It is a handoff for future Codex/agent work, not a product guarantee.

## Current shape

The public copy is now **agent-first**. The web UI was removed from this public package; the main user path is a local CLI plus agent skills.

- **CLI**: `uv run --locked --project backend python -m fpl_app.agent.cli`
- **Skills**: `.agents/skills/fpl-planner/SKILL.md` and `.claude/skills/fpl-planner/SKILL.md`
- **Public docs**: `README.md`, `docs/squad.md`, `docs/evaluation/README.md`, `CONTRIBUTING.md`

The repo still contains backend research/storage/provider code used by the CLI and research scripts, but the public README no longer presents the Next.js app as the primary interface.

## What was added/changed

### Agent CLI

`backend/src/fpl_app/agent/cli.py` scores a squad with released deadline models and validates a one-week plan.

Key flags:

```sh
uv run --locked --project backend python -m fpl_app.agent.cli --help
uv run --locked --project backend python -m fpl_app.agent.cli --demo
uv run --locked --project backend python -m fpl_app.agent.cli --demo --json
uv run --locked --project backend python -m fpl_app.agent.cli --team YOUR_TEAM_ID --json
uv run --locked --project backend python -m fpl_app.agent.cli --squad data/squad.json --json
uv run --locked --project backend python -m fpl_app.agent.cli --catalogue
uv run --locked --project backend python -m fpl_app.agent.cli --team YOUR_TEAM_ID --freeze --json
```

Behavior:

- `--demo` uses synthetic offline inputs after dependencies are installed.
- `--team` imports a public FPL team/Points URL through official FPL data; public imports reflect the previous deadline and may miss private finance/chip details.
- `--squad` accepts a local JSON file (see `docs/squad.md`). Unknown finances/chips/selling prices should remain unknown; transfer analysis is blocked until required facts are known.
- `--catalogue` prints current official player IDs/clubs/prices for agent matching.
- `--model` selects the planning forecast; default is `enriched`.
- `--freeze` saves a full live player forecast locally for later finalized scoring.

### Released model assets

Portable inference assets live in `backend/src/fpl_app/agent/assets/`:

- `fits.json` - ridge/forest weights and feature schema.
- `catboost.json`, `catboost_recency.json` - CatBoost model files.
- `training.json` - training metadata/source hashes/parameters.

Inference code: `backend/src/fpl_app/agent/models.py`.

Current released learned forecasts:

- `calibrated` - two-input ridge
- `enriched` - expanded ridge (default planning model)
- `catboost`
- `catboost_recency`
- `extra_trees`
- `hist_gradient`
- `lightgbm`

Comparisons also reported by CLI:

- `equal_mean` - equal-weight mean of the seven learned fits
- `official` - official FPL next-event expected points (`ep_next`)
- `baseline` - approximate football baseline

The CLI produces per-model lineups and a one-week plan. When finances/chips are incomplete, it should report missing inputs and avoid pretending transfer feasibility.

### Evaluation artifacts

`docs/evaluation/` contains published evaluation artifacts:

- `README.md` - methodology, caveats, reproduction command.
- `deadline-folds.csv` - retrospective GW9-GW12 fold scores for all methods/cohorts.
- `frozen-gw12.csv` - selected frozen weekly-tournament stream scores.
- `frozen-gw13-ridges.csv` - frozen original GW13 ridge predictions (prospective check for those two configs; GW13 finalization pending at prep time).
- `gw14-forecasts.csv` + `gw14-receipt.json` - public GW14 full-universe forecast freeze/receipt.
- `inputs.json` - snapshot manifest for refit/reproduction context.

Important claim boundaries from the evaluation docs:

- Reported errors are points/player-gameweek; lower MAE/RMSE is better.
- GW12 all-players RMSE: expanded ridge 2.153 vs official 2.320 in that retrospective comparison.
- Regulars/cohorts and captain/top-10 slices can differ from all-player RMSE.
- Four retrospective weeks are limited evidence; all four were known during research design.
- No claim of rank advantage or superiority over commercial planners.
- Strategy gain over Keep is model-expected gain, not realized guarantee.
- Double-gameweek fixture split in planning is an accounting approximation.

### Research/repro scripts

- `scripts/research/fit_agent_models.py` - refits/releases deadline model assets from a store containing required snapshots.
- `scripts/research/score_forecasts.py` - queues/scores frozen forecast benchmarks once events finalize.
- `scripts/research/compare_paper_policies.py` - same-state strategy comparison tooling (needs appropriate data; available same-state comparison cited as synthetic outcomes).

## Verification observed in this session

The following were observed while preparing this public agent edition:

- `uv run --locked --project backend python -m fpl_app.agent.cli --demo --json` ran and produced valid JSON with 10 lineup/model outputs and a one-week plan.
- `backend/.venv/bin/pytest -q backend/tests/test_agent_planner.py` passed: 3 tests.
- Earlier session checks included backend/frontend/test runs before/while reshaping the public copy; see terminal history if needed. Do not assume all old web checks are relevant after web removal.

Suggested checks before pushing further changes:

```sh
python3 scripts/check_docs.py
bash scripts/check.sh
(cd backend && uv run pytest -q)
(cd backend && uv run ruff check . && uv run ruff format --check . && uv run mypy src)
uv run --locked --project backend python -m fpl_app.agent.cli --demo
```

Note: `scripts/check.sh` was updated for the agent-first layout; confirm it matches the intended public CI behavior before relying on it.

## Data/privacy/ops notes

- Do not commit `data/`, local DBs, raw snapshots with private info, manager journals, or personal IDs.
- Public team imports use official FPL public endpoints; no FPL password is required.
- `--freeze` stores local forecast artifacts for later scoring; keep them local unless intentionally publishing anonymized evaluation artifacts.
- The optional worker/API runtime docs still exist for backend/research operations, but they are not the primary public UX.

## Good next steps for Codex

1. **Polish the agent UX**: improve CLI text/JSON schema docs, add a small `--explain` or clearer disagreement summary, and make missing-finance prompts explicit.
2. **Harden evaluation claims**: when GW14 finalizes, score `gw14-forecasts.csv` with the documented process and publish results carefully, including methods that lose to official.
3. **Add lightweight install smoke in CI**: keep CI fast; offline demo + agent tests + lint/type checks are good baseline.
4. **Skill packaging**: consider a `skill.md`/install script that copies `.agents/skills/fpl-planner` into common agent skill locations, without requiring users to understand repo internals.
5. **Model card discipline**: for any new model, record training window, features, split protocol, cohort metrics, and inference artifact hash before adding to default CLI.

## Files to read first

- `README.md`
- `.agents/skills/fpl-planner/SKILL.md`
- `docs/squad.md`
- `docs/evaluation/README.md`
- `backend/src/fpl_app/agent/cli.py`
- `backend/src/fpl_app/agent/models.py`
- `backend/tests/test_agent_planner.py`
