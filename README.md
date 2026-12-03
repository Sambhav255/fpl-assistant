# Touchline · FPL Assistant

Should you use a free transfer this week or roll it? Run FPL Assistant on your computer to compare your current squad with transfer options, see projected points after hits, and save a starting XI, captain and bench. The planner checks each recommendation against the squad and season rules. You make the final moves on the official FPL site.

![FPL Assistant planner showing the suggested synthetic starting XI, projected points and captaincy on the pitch](docs/images/demo-planner.png)

[Try the demo](#try-the-demo) · [Import your squad](#plan-for-your-own-squad) · [Contribute](CONTRIBUTING.md)

## Try the demo

Download and extract this repository using **Code → Download ZIP**, or clone it. Open a terminal in the folder containing this README. On macOS or Linux, use Bash, Node.js 22 with npm, Python 3.12 and uv. On Windows, use a Linux shell in WSL. [Node.js downloads](https://nodejs.org/en/download) · [uv installation](https://docs.astral.sh/uv/getting-started/installation/)

```sh
(cd backend && uv sync --locked)
(cd apps/web && npm ci)
bash scripts/dev.sh
```

Open [FPL Assistant](http://127.0.0.1:3000), select **Explore synthetic demo**, then open **Planner**. Pick a horizon and a transfer limit, select **Run analysis**, and compare the best move the solver found with keeping the current squad. Use **Save this-week plan** to revisit the result. After installing the dependencies you can try the demo offline. Ctrl-C stops the web app, API and worker together.

**Example result.** In a two-gameweek run of the synthetic demo, keeping the squad scored 75.92 projected points. One alternative scored 77.60 after hits, a gain of 1.68 expected points. Both plans took zero hit points. These are baseline estimates from the bundled smoke test scenario.

## Plan for your own squad

1. Open your team's **Points** page on the official FPL site. In FPL Assistant, paste that URL or its numeric team ID and select **Import team**. Live import requires internet access. No FPL login, API key or subscription is needed.
2. Review the gameweek shown. A public import describes your last deadline squad. In **Settings**, reconcile later transfers, bank balance, individual selling prices, free transfers, hits already taken and chip status. A Free Hit squad can differ from the squad you carry forward.
3. In **Planner**, choose the horizon and transfer cap. Compare net points, captaincy and bench order. When financial details are missing, use **Run lineup only** if available. Update the inputs and rerun before acting on a saved plan.

The default forecast is an approximate points baseline. Its projected gains are estimates. Research code for additional models is included. Training data, fitted weights and manager histories are acquired or generated locally. This is an independent project for standard Fantasy Premier League.

## Local data and troubleshooting

- SQLite state and source captures live under the ignored `data/` directory by default. Keep a private backup with the app stopped if you want to move your saved plans. The API and worker must use the same data directory.
- **Port already in use?** Run `FPL_WEB_PORT=3100 FPL_API_PORT=8100 bash scripts/dev.sh` and open the web address printed by the launcher.
- **Analysis stays queued?** Keep the launcher terminal open. Check the API health endpoint at `/api/v1/health` on the API port, and check the terminal for worker errors.
- **Provider unavailable?** Try the synthetic demo to check the local installation. Retry live import when the provider is available.
- Configuration examples are in [.env.example](.env.example). Export backend settings in the launcher shell. Put optional browser settings in ignored `apps/web/.env.local`.

## Development

The interface uses Next.js and TypeScript. FastAPI serves the API and a local Python worker runs the solver and research jobs. Open the [API explorer](http://127.0.0.1:8000/docs) while the app is running.

[Changelog](CHANGELOG.md) · [Contribution guide](CONTRIBUTING.md) · [Backend and model extras](backend/README.md) · [Research commands](scripts/README.md) · [MIT license](LICENSE)

The license covers the project software and documentation. Upstream dependencies, FPL data and trademarks retain their respective terms.
