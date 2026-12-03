# Contributing

Start with the [demo](README.md#try-the-demo). To report a bug, include the gameweek, operating system, dependency versions, reproduction steps and the expected and observed behavior. Reproduce with the synthetic squad whenever possible. Remove manager identifiers, private paths and credentials from screenshots and logs.

## Make a change

Create a branch in your fork. Keep money in integer tenths of a million, distinguish selling and market prices, and preserve unknown balances. A rule change needs a dated official source and a test covering the affected recommendation. Forecast features must be available by the relevant deadline. Independently validate plans after solving.

## Check the change

```sh
(cd backend && uv run pytest && uv run pytest ../tests)
(cd backend && uv run ruff check . && uv run ruff format --check . && uv run mypy src)
(cd apps/web && npm run format:check && npm run lint && npm run typecheck && npm test && npm run build)
python3 scripts/check_docs.py
```

For browser and persistence tests, use a fresh local store. Stop other instances on the test ports. From the repository root, start the app in one terminal:

```sh
DATA_DIR="$(mktemp -d)" bash scripts/dev.sh
```

In a second terminal, install the Chromium browser once and run:

```sh
(cd apps/web && npx playwright install chromium && npm run test:e2e)
python3 scripts/smoke.py
```

Use the default database configuration for this check. An exported DATABASE_URL or FPL_DATABASE_URL overrides DATA_DIR. The smoke test modifies synthetic state. Live and research-artifact tests require explicit inputs. GitHub Actions runs the default checks on pushes and pull requests.

If API contracts change, run `npm run generate:api` from `apps/web` and include both generated files. In your pull request, describe the user-visible change and list the checks you ran.

## Picking a first contribution

Check open issues before starting. For a new idea, describe one decision a manager is trying to make and how we could tell the change worked. The project's focus is local planning for standard FPL, with the manager executing any moves. Discuss larger changes before investing in a pull request.

A useful first contribution is a clean-install report from Linux or WSL, a reproducible keyboard-navigation issue in the planner, or a worked example of correcting a selling price in the demo. Include the exact steps and what you saw.

Maintainers review issues as time permits. There is no fixed response window. If a gameweek deadline matters, include it in the report. Keep follow-up evidence in the original thread. The [code of conduct](CODE_OF_CONDUCT.md) applies to issues and pull requests.
