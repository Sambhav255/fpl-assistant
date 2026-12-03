# Contributing

Run the [offline demo](README.md#try-it) first. For installation or prediction issues include the command, OS, gameweek, model name, expected result and observed result. Use a synthetic squad in public reports. Issues are reviewed as time permits.

## Checks

From the root, run `bash scripts/check.sh`. It checks links, Python tests, style, types and an end-to-end offline demo. The CLI is in `backend/src/fpl_app/agent/`. The default suite works without heavyweight optional research extras.

For a model change, document the target, features available at inference time, chronological split, cohort and comparator. Fit preprocessing on training rows. Keep forecast accuracy separate from realized strategy gains. Test the public inference artifact against the training estimator. Store local manager files and raw captures in ignored `data/`.

For a rules change, include a dated official source and a regression test. Preserve unknown finances and validate recommendations independently after solving. Include the checks you ran in your pull request. [Code of conduct](CODE_OF_CONDUCT.md)
