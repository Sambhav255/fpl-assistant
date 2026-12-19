# Contributing

Run the [offline demo](README.md#offline-demo) first. For installation or prediction issues include the command, OS, gameweek, model name, expected result and observed result. Use a synthetic squad in public reports. Issues are reviewed as time permits.

## Developer setup

Install [`uv`](https://docs.astral.sh/uv/getting-started/installation/) and run from the repository root:

```sh
uv sync --locked --project backend
uv run --no-dev --locked --project backend fpl-assistant --demo
```

The CLI is in `backend/src/fpl_app/agent/`. `uv` selects Python 3.12 and installs the locked dependencies. Live team imports and catalogue refreshes need access to official FPL; the synthetic demo and test suite do not.

## Checks

From the root, run `bash scripts/check.sh`. It checks links, Python tests, style, types and an end-to-end offline demo. The default suite works without heavyweight optional research extras.

For a model change, document the target, features available at inference time, chronological split, cohort and comparator. Fit preprocessing on training rows. Keep forecast accuracy separate from realized strategy gains. Test the public inference artifact against the training estimator. Store local manager files and raw captures in ignored `data/`.

For a rules change, include a dated official source and a regression test. Preserve unknown finances and validate recommendations independently after solving. Include the checks you ran in your pull request. [Code of conduct](CODE_OF_CONDUCT.md)

## Refreshing the chat forecast sheets

For a new release, use the unmodified bootstrap and fixture bytes identified by its forecast receipt. The renderer verifies both source hashes, the forecast CSV hash, target deadline and player coverage. It also writes the catalogue and its checksum receipt for offline lineup runs. Write to a gameweek-specific directory under `docs/forecasts/`, keep its original forecast CSV and receipt under `docs/evaluation/`, update the dated README links and example, and retain earlier releases.

```sh
python3 scripts/render_chat_forecasts.py --forecast docs/evaluation/gw14-forecasts.csv --receipt docs/evaluation/gw14-receipt.json --bootstrap /path/to/original-bootstrap.json --fixtures /path/to/original-fixtures.json --output docs/forecasts/gw14
```

### Build a complete release from official inputs

From the project root, use the actual upcoming gameweek after all preceding results are final. The following examples show the December release commands. Existing public files are protected from repeat runs of the release builder.

```sh
uv run --locked --project backend python scripts/release_forecasts.py --event 16
uv run --locked --project backend python scripts/research/early_points.py --event 17 --output docs/evaluation/gw17-early
```

The first command fetches bootstrap and fixtures, calculates all ten streams through the same inference function as the CLI, freezes a local benchmark and checks the CSV, catalogue, sheets and interactive rankings. The second runs an independent history-only study for the week after the next deadline. Its receipt identifies the official inputs, training targets and native checkpoint. The study currently requires single-fixture weeks. Keep early estimates separate from deadline forecasts.

Run the test suite and add dated entries to [the release index](docs/forecasts/README.md) and the main README. No manager records are needed. Keep the local store and native checkpoints under ignored data paths. Neither command publishes to a remote.
