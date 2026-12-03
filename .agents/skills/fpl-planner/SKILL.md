---
name: fpl-planner
description: Run Touchline to compare next-gameweek Fantasy Premier League player forecasts, lineups, captaincy and transfer plans for a public team ID or uploaded squad.
---

From the Touchline repository root, use `uv run --locked --project backend python -m fpl_app.agent.cli`. The first run installs the pinned dependencies. Run `--demo --json` for a synthetic walk-through. A desktop agent needs terminal access to the repository.

For a manager's team ID or official Points URL, pass it as a single argument to `--team` and add `--json`. A public import reflects the previous deadline. For an uploaded list or screenshot, run `--catalogue` and match all 15 players by name and club. Ask about ambiguous or unreadable entries. Assemble the confirmed fields in an ignored local `data/squad.json` following `docs/squad.md` and run `--squad data/squad.json --json`. Keep existing user files intact. Leave unprovided finances, chips and selling prices unknown.

Use the returned plan and named forecast columns. Give the starting XI, captain, vice and bench in order. Show how much two models disagree on the closest decision. If transfers are enabled, compare the best evaluated plan to Keep using net points and hits. When transfers are blocked, report the missing inputs and still show the lineup. An explicit `--model` rerun can show whether another forecast changes the move. Distinguish model forecasts, planning assumptions and observed outcomes. Ground performance claims in `docs/evaluation/README.md`. Users execute any moves themselves.
