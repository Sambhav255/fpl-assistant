# Maintaining the agent edition

Start with the [user walkthrough](../README.md), [squad file format](squad.md) and [developer checks](../CONTRIBUTING.md). The public release runs locally through the `fpl-assistant` command. Codex and Claude each have a repository-scoped `fpl-planner` skill.

| Change | Source and verification |
| --- | --- |
| Team import, draft files, captain votes or report output | [CLI](../backend/src/fpl_app/agent/cli.py) and [planner tests](../backend/tests/test_agent_planner.py) |
| Forecast inputs and inference | [Model loader](../backend/src/fpl_app/agent/models.py), [released assets](../backend/src/fpl_app/agent/assets/) and [refit script](../scripts/research/fit_agent_models.py) |
| Score or compare forecasts | [Evaluation report and fold scores](evaluation/README.md), [GW14 freeze receipt](evaluation/gw14-receipt.json) and [scoring command](../scripts/research/score_forecasts.py) |
| Rank players independently | [Ranking logic](../backend/src/fpl_app/agent/rankings.py) · [Offline page renderer](../scripts/render_rankings.py) · [CLI checks](../backend/tests/test_agent_rankings.py) |
| Refresh forecasts | [Release builder](../scripts/release_forecasts.py) · [Early forecast](../scripts/research/early_points.py) · [Forecast index](forecasts/README.md) |
| Verify a source release | [Local checks](../scripts/check.sh), [source exporter](../scripts/export_source.py) and [clean-install CI](../.github/workflows/checks.yml) |

## Release decisions

Expanded ridge remains the default after the recency-weighted challenger increased pooled error over the four retrospective folds. Keep each frozen CSV together with its receipt and named assets. GW14 is [scored](evaluation/gw14-results.md). Score the GW16 and early GW17 benchmarks when their respective results finalize. Report all matched methods, including losses. A comparison with a paid planner requires legitimately available forecasts from both tools recorded before the same deadlines.

The CLI compares one gameweek within a solver time limit. Captain votes measure agreement among the seven fits. For a team-ID import, confirm the current squad, finances, chip and sale prices before evaluating transfers. A changed market price requires fresh confirmation. Use a fresh draft each gameweek and keep personal data under ignored `data/`.

Run `bash scripts/check.sh` before preparing a release. Export with `python3 scripts/export_source.py`, extract the ZIP outside the repository and exercise the runtime-only demo and saved-squad reload there. The ZIP audit identifies its contents and SHA-256. Check the workflow on the published commit separately.
