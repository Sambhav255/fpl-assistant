# Changelog

## Unreleased

- Added live, frozen and synthetic player rankings with position, price and row limits. The browser table works offline with no account.
- Prepared a 683-player GW16 release, verified the three GW14 scorecards and saved an independent GW17 history-only forecast.
- Added a release builder that reads the stored benchmark back before exporting the public files. The default planning model is unchanged.

- Added same-snapshot transfer comparisons across all forecasts, explicit transfer and hit caps, and a no-hit single-move comparison. The default allows zero additional hit points.
- Reports track financial evidence per field, retain screenshot observations separately from executed moves, and can be saved as private JSON.
- Added an expanded ridge challenger trained through finalized GW13 and froze its GW14 predictions alongside the deployed ridge on identical inputs.

- Lineup-only reports show projected lineup points. The Keep and Suggested comparison appears when transfer analysis is available.

- Added the `fpl-assistant` command, editable team-ID imports and optional public-history sale estimates. Saved squads require fresh confirmation when a player’s market price changes.
- Published pooled GW9–12 scores and a time-weighted ridge experiment. The existing default retains lower error than the challenger.

- Unified the public name as **FPL Assistant** across the README, both agent skills, the squad guide and CI.
- Rewrote onboarding around one copy-paste prompt, the actual synthetic result, the real-team path and the limits of missing finances.
- Documented the prediction target, all nine forecast scores, the default expanded-ridge plan model and the claim boundaries for captain votes, strategy gains and the separate weekly study.
- See which of the seven fitted models choose each captain for the current squad.
- The CLI uses the default 15-second solver budget, so a cold first demo does not time out before evaluating the documented transfer comparison.
- Runtime setup omits development tools. CI exercises the downloadable source in a fresh environment.
- Health checks read compact job and scoring metadata. Existing stores gain an index for the latest official snapshot when the app next opens them.

## First agent edition

- Run locally from a coding agent or terminal using a team ID or squad file. The public edition now ships without the web interface.
- Added seven fitted deadline models, model-by-model lineups, an ensemble and retrospective scorecards.
- The planner supports one-gameweek transfer comparisons with confirmed finances.

## Initial public edition

- Try a synthetic squad offline or import your public FPL deadline squad. Correct transfers, bank, selling prices and chips locally.
- Compare keeping the squad with legal transfer plans across a configurable horizon. Review expected points after hits, captaincy and bench order. Save a plan and see when its inputs have changed.
- Run the interface, API and recoverable worker with one launcher. Advanced modelling tools are available separately from the default baseline.
