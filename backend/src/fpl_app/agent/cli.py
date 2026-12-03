"""Score a squad with the released deadline models and validate a one-week plan."""

import argparse
import hashlib
import json
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import httpx
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from fpl_app.agent.models import ASSETS, features, predict
from fpl_app.contracts import Fixture, ManagerState, Pick, Player, Settings
from fpl_app.domain import readiness, select_lineup
from fpl_app.features.pipeline import utc
from fpl_app.learning.forecast_benchmark import make_benchmark
from fpl_app.models.baseline import baseline_run
from fpl_app.optimisation import recommend
from fpl_app.providers import Provider, demo
from fpl_app.providers.prices import public_price_estimates
from fpl_app.storage import Store, fingerprint, utcnow


class SaleConfirmation(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    market_price_units: int = Field(ge=0)
    selling_price_units: int | None = Field(default=None, ge=0)


Chip = Literal["none", "bench_boost", "triple_captain", "free_hit", "wildcard"]


class Squad(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    player_ids: list[int] = Field(min_length=15, max_length=15)
    season: str
    gameweek: int = Field(ge=1, le=38)
    bank_units: int | None = Field(default=None, ge=0)
    free_transfers_at_event_start: int | None = Field(default=None, ge=1, le=5)
    transfers_made_this_event: int | None = Field(default=None, ge=0)
    confirmed_hit_points: int | None = Field(default=None, ge=0)
    current_chip: Chip | None = None
    data_mode: Literal["demo", "live"] | None = None
    selling_prices: dict[str, SaleConfirmation | int] = Field(default_factory=dict)


def uploaded(squad, data):
    if squad.data_mode is not None and squad.data_mode != data["data_mode"]:
        raise ValueError("The squad file belongs to a different data mode")
    if squad.season != "2026/27" or squad.gameweek != data["next_event"]:
        raise ValueError("Review the uploaded squad for the current season and gameweek")
    if set(squad.selling_prices) - set(map(str, squad.player_ids)):
        raise ValueError("Selling prices must refer to players in the uploaded squad")
    market = {p["player_id"]: p["market_price_units"] for p in data["players"]}
    picks = []
    for pos, player in enumerate(squad.player_ids, 1):
        if player not in market:
            raise ValueError("Uploaded squad contains an unknown player ID")
        confirmation = squad.selling_prices.get(str(player))
        # Old files recorded no market observation. Keep the lineup available,
        # but require a new confirmation before using those prices for transfers.
        price = None
        anchor = None
        if isinstance(confirmation, SaleConfirmation):
            price = confirmation.selling_price_units
            anchor = confirmation.market_price_units
            if price is not None and price > anchor:
                raise ValueError("Selling price outside the confirmed market range")
        picks.append(
            Pick(
                player_id=player,
                position=pos,
                selling_price_units=price,
                selling_price_market_units=anchor,
                selling_price_provenance="user_confirmed" if price is not None else "unknown",
            )
        )
    return ManagerState(
        team_id=0,
        picks=picks,
        snapshot_id=data["snapshot_id"],
        next_event=squad.gameweek,
        data_mode=data["data_mode"],
        current_chip_confirmed=squad.current_chip is not None,
        current_chip=None if squad.current_chip == "none" else squad.current_chip,
        **squad.model_dump(
            include={
                "bank_units",
                "free_transfers_at_event_start",
                "transfers_made_this_event",
                "confirmed_hit_points",
            }
        ),
    )


def save_squad(path: Path, state: ManagerState, data: dict) -> None:
    market = {p["player_id"]: p["market_price_units"] for p in data["players"]}
    draft = Squad.model_validate(
        {
            "player_ids": [p.player_id for p in state.picks],
            "season": state.season,
            "gameweek": state.next_event,
            "data_mode": state.data_mode,
            "bank_units": state.bank_units,
            "free_transfers_at_event_start": state.free_transfers_at_event_start,
            "transfers_made_this_event": state.transfers_made_this_event,
            "confirmed_hit_points": state.confirmed_hit_points,
            "current_chip": (state.current_chip or "none")
            if state.current_chip_confirmed
            else None,
            "selling_prices": {
                str(p.player_id): SaleConfirmation(
                    market_price_units=market[p.player_id],
                    selling_price_units=p.selling_price_units,
                )
                for p in state.picks
            },
        }
    )
    content = draft.model_dump_json(indent=2) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as out:
        out.write(content)


def synthetic_elements(players, event):
    # Demo-only deadline inputs derived from the authored synthetic catalogue.
    weeks = event - 1
    return [
        {
            "id": p["player_id"],
            "element_type": p["position"],
            "ep_next": p["points_per_game"],
            "total_points": round(p["points_per_game"] * weeks),
            "minutes": p["minutes"],
            "starts": min(weeks, p["minutes"] // 90),
            "expected_goals": p["goals"],
            "expected_assists": p["assists"],
            "defensive_contribution": 0,
            "saves": 0,
            "form": p["points_per_game"],
            "penalties_order": None,
            "corners_and_indirect_freekicks_order": None,
            "chance_of_playing_next_round": 0 if p["availability"] == 0 else None,
        }
        for p in players
    ]


def freeze(store, data, totals, players):
    published = utcnow()
    models = {
        name: {
            "published_at": published,
            "predictions": [
                {
                    "player_id": p.player_id,
                    "position": p.position,
                    "expected_points": points[p.player_id],
                }
                for p in players
            ],
        }
        for name, points in totals.items()
    }
    weights = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in ASSETS.glob("*.json")}
    benchmark = make_benchmark(
        store,
        data["bootstrap_snapshot_id"],
        data["fixture_snapshot_id"],
        data["next_event"],
        models,
        produced_at=published,
        protocol={
            "study_id": "portable-deadline-v1",
            "weights_sha256": weights,
            "target": "event_points",
        },
    )
    store.put("forecast_benchmark", benchmark["benchmark_id"], benchmark, expected=0)
    return benchmark["benchmark_id"]


def captain_votes(lineups, names):
    """Show agreement among fitted forecasts, excluding derived and reference streams."""
    voters: dict[int, list[str]] = {}
    for model, lineup in lineups.items():
        if model in {"baseline", "official", "equal_mean"}:
            continue
        voters.setdefault(lineup["captain"], []).append(model)
    return [
        {"player_id": player, "name": names[player], "models": methods}
        for player, methods in sorted(voters.items(), key=lambda item: (-len(item[1]), item[0]))
    ]


def analyse(state, data, elements, method, freeze_store=None):
    event = state.next_event
    players = [Player.model_validate(p) for p in data["players"]]
    fixtures = [Fixture.model_validate(f) for f in data["fixtures"]]
    ready = readiness(state, players)
    if not ready["lineup_ready"]:
        raise ValueError(", ".join(ready["errors"]))
    baseline = baseline_run(
        players, fixtures, state.snapshot_id, data["source_cutoff"], state.data_mode, event, 1
    )
    if not baseline.fixtures:
        raise ValueError("No current gameweek fixtures available")
    matrix = features(elements, event)
    estimates = predict(matrix)
    zero = np.array([p["chance_of_playing_next_round"] == 0 for p in elements])
    estimates = {k: np.where(zero, 0, v) for k, v in estimates.items()}
    estimates["official"] = matrix[:, 0]
    ids = [p["id"] for p in elements]
    if (
        len(set(ids)) != len(players)
        or len(ids) != len(players)
        or set(ids) != {p.player_id for p in players}
    ):
        raise ValueError("Deadline features do not cover the current player catalogue")
    counts = Counter(p.player_id for p in baseline.projections)
    totals = {
        k: {i: float(v) if counts[i] else 0.0 for i, v in zip(ids, values, strict=True)}
        for k, values in estimates.items()
    }
    totals["baseline"] = dict.fromkeys(ids, 0.0)
    for p in baseline.projections:
        totals["baseline"][p.player_id] += p.expected_points
    if method not in totals:
        raise ValueError("Unknown planning model. Choose one of " + ", ".join(totals))
    names = {p.player_id: p.name for p in players}
    lineups = {}
    for name, points in totals.items():
        projections = (
            [
                p.model_copy(update={"expected_points": points[p.player_id] / counts[p.player_id]})
                for p in baseline.projections
            ]
            if name != "baseline"
            else baseline.projections
        )
        lineups[name] = select_lineup(state, players, projections, event, state.current_chip)
        if name == method:
            run = baseline.model_copy(
                update={
                    "projections": projections,
                    "resolved_provider": name,
                    "requested_provider": name,
                    "model_family": name,
                    "projection_run_id": fingerprint([baseline.projection_run_id, name, points]),
                    "model_status": "approximate" if name == "baseline" else "research",
                    "warnings": [
                        "One-week plan. Fixture shares of learned gameweek means are approximate."
                    ],
                }
            )
    transfer_ready = ready["transfers_ready"] and state.current_chip not in {"free_hit", "wildcard"}
    rec = recommend(
        state,
        players,
        run,
        Settings(horizon_events=1, solver_time_limit_seconds=15),
        lineup_only=not transfer_ready,
    )
    best = max([rec.baseline_plan, *rec.alternatives], key=lambda p: p.net_points)
    missing = list(ready["missing_fields"])
    if state.current_chip in {"wildcard", "free_hit"}:
        missing.append("Active squad-replacement chip requires a separate squad scenario")
    return {
        "season": state.season,
        "gameweek": event,
        "source": state.data_mode,
        "source_cutoff": data["source_cutoff"],
        "squad_source_event": state.public_source_event,
        "warnings": state.warnings + rec.warnings,
        "model": method,
        "transfer_analysis": transfer_ready,
        "missing": missing,
        "players": [
            {
                "id": p.player_id,
                "name": names[p.player_id],
                "points": {k: round(v[p.player_id], 3) for k, v in totals.items()},
            }
            for p in state.picks
        ],
        "lineups": lineups,
        "fitted_model_captains": captain_votes(lineups, names),
        "player_names": {
            i: names[i]
            for i in set(best.lineup["starters"] + best.lineup["bench"])
            | {p.player_id for p in state.picks}
        },
        "benchmark_id": freeze(freeze_store, data, totals, players) if freeze_store else None,
        "keep_net": rec.baseline_plan.net_points,
        "plan": best.model_dump(mode="json"),
    }


def run(args):
    squad = Squad.model_validate_json(args.squad.read_bytes()) if args.squad else None
    store = Store("sqlite:///:memory:") if args.demo else Store()
    if args.demo:
        state = demo(store)
        state.warnings = ["Synthetic squad and synthetic inputs scored by the released fits."]
        data = store.get("dataset", state.snapshot_id)
        elements = synthetic_elements(data["players"], state.next_event)
    else:
        provider = Provider(store)
        if args.catalogue:
            data = provider.refresh(force=True)
            return {
                "gameweek": data["next_event"],
                "source_cutoff": data["source_cutoff"],
                "players": [
                    {
                        k: row[k]
                        for k in ("player_id", "name", "club", "position", "market_price_units")
                    }
                    for row in data["players"]
                ],
            }
        if args.team:
            state = provider.import_team(args.team, force=True)
            data = store.get("dataset", state.snapshot_id)
        else:
            data = provider.refresh(force=True)
        boot = json.loads(store.snapshot(data["bootstrap_snapshot_id"])["raw"])
        deadline = next(e for e in boot["events"] if e["is_next"])
        first = next(e for e in boot["events"] if e["id"] == 1)
        if utc(first["deadline_time"]).year != 2026 or deadline["id"] <= 12:
            raise ValueError("Released fits support 2026/27 forecasts after GW12")
        if datetime.now(UTC) >= utc(deadline["deadline_time"]):
            raise ValueError("Snapshot deadline passed. Refresh official data before planning")
        elements = boot["elements"]
    if squad:
        state = uploaded(squad, data)
    if not state.current_chip_confirmed:
        state.warnings.append("Lineup assumes no active chip until confirmed.")
    report = analyse(state, data, elements, args.model, store if args.freeze else None)
    if not args.demo and args.team:
        # These are public historical observations, not current financial confirmations.
        snapshot = store.latest(f"entry/{state.team_id}/event/{state.public_source_event}/picks/")
        if snapshot:
            picks = json.loads(snapshot["raw"])
            history = picks.get("entry_history") or {}
            report["last_deadline"] = {
                "event": state.public_source_event,
                "active_chip": picks.get("active_chip"),
                "bank_units": history.get("bank"),
                "transfers": history.get("event_transfers"),
                "hit_points": history.get("event_transfers_cost"),
            }
        if report.get("last_deadline", {}).get("active_chip") == "freehit":
            report["warnings"].append(
                "Last deadline was a temporary Free Hit squad. Supply the current persistent squad before acting."
            )
        if getattr(args, "estimate_prices", False):
            try:
                estimates, missing = public_price_estimates(provider, state, data)
                report["price_estimates"] = {"suggestions": estimates, "missing": missing}
            except (httpx.HTTPError, ValueError, KeyError):
                report["warnings"].append(
                    "Public price estimates are unavailable. Confirm selling prices in FPL."
                )
    if getattr(args, "save_squad", None):
        save_squad(args.save_squad, state, data)
        report["saved_squad"] = str(args.save_squad)
    return report


def render(report):
    names = report["player_names"]
    plan = report["plan"]
    lineup = plan["lineup"]
    lines = [
        f"GW{report['gameweek']} | {report['source']} | planning model: {report['model']}",
        "Starting XI: " + ", ".join(names[i] for i in lineup["starters"]),
        f"Captain: {names[lineup['captain']]} | Vice: {names[lineup['vice_captain']]}",
        "Bench: " + ", ".join(names[i] for i in lineup["bench"]),
    ]
    if report["transfer_analysis"]:
        lines.append(
            f"Keep {report['keep_net']:.2f} | Suggested {plan['net_points']:.2f} projected net points"
        )
    else:
        lines.append(f"Current lineup: {lineup['expected_points']:.2f} projected points")
    lines.append("Captain choices for the current squad (seven fitted models):")
    for vote in report["fitted_model_captains"]:
        lines.append(f"  {vote['name']} — {', '.join(vote['models'])}")
    for action in plan["actions"]:
        if "out" in action and "in" in action:
            lines.append(f"Transfer: {names[action['out']]} → {names[action['in']]}")
    if "last_deadline" in report:
        prior = report["last_deadline"]
        lines.append(f"Public deadline squad: GW{prior['event']}. Confirm any subsequent moves.")
    if "price_estimates" in report:
        lines.append(
            "Estimated selling prices from public history; confirm on the FPL Transfers page:"
        )
        for item in report["price_estimates"]["suggestions"]:
            lines.append(f"  {names[item['player_id']]}: £{item['selling_price_units'] / 10:.1f}m")
    if "saved_squad" in report:
        lines.append("Local squad file: " + report["saved_squad"])
    if report["missing"]:
        lines.append("Lineup only. To compare transfers: " + ", ".join(report["missing"]))
    lines.extend(
        [
            "",
            "Squad predictions (expected points)",
            "Player | " + " | ".join(report["players"][0]["points"]),
        ]
    )
    for player in report["players"]:
        lines.append(
            player["name"] + " | " + " | ".join(f"{v:.2f}" for v in player["points"].values())
        )
    if report["benchmark_id"]:
        lines.append("Frozen forecast: " + report["benchmark_id"])
    lines.extend(report["warnings"])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--demo", action="store_true", help="Offline synthetic squad and player inputs"
    )
    parser.add_argument("--team", help="Public team ID or official Points URL")
    parser.add_argument("--squad", type=Path, help="Local squad JSON")
    parser.add_argument(
        "--model", default="enriched", help="Forecast for planning (default: enriched ridge)"
    )
    parser.add_argument(
        "--catalogue",
        action="store_true",
        help="List current official player IDs, clubs and prices as JSON",
    )
    parser.add_argument("--json", action="store_true")
    parser.add_argument(
        "--freeze",
        action="store_true",
        help="Save the full live player forecast locally for finalized scoring",
    )
    parser.add_argument(
        "--save-squad",
        type=Path,
        metavar="NEW_FILE",
        help="Save an editable squad from --team or --demo without overwriting an existing file",
    )
    parser.add_argument(
        "--estimate-prices",
        action="store_true",
        help="With --team, fetch approximate selling prices from public histories for review",
    )
    args = parser.parse_args(None if sys.argv[1:] else ["--demo"])
    if args.estimate_prices and not args.team:
        parser.error("--estimate-prices requires --team")
    if args.save_squad and (args.squad or args.catalogue or not (args.team or args.demo)):
        parser.error("--save-squad requires --team or --demo")
    if args.freeze and (args.demo or args.catalogue):
        parser.error("--freeze requires a live squad or team")
    if (
        not (args.demo or args.team or args.squad or args.catalogue)
        or (args.team and (args.squad or args.demo))
        or (args.catalogue and (args.team or args.squad or args.demo))
    ):
        parser.error(
            "Choose --demo, --team, or --squad. Use --demo --squad to test a synthetic upload."
        )
    try:
        report = run(args)
    except ValidationError as exc:
        parser.exit(
            2,
            "Invalid squad or provider fields: "
            + ", ".join(".".join(map(str, e["loc"])) for e in exc.errors())
            + "\n",
        )
    except httpx.HTTPError:
        parser.exit(2, "Official FPL data unavailable. Check the team ID or try --demo offline.\n")
    except (KeyError, ValueError, OSError) as exc:
        parser.exit(2, f"Analysis unavailable: {exc}\n")
    print(json.dumps(report, allow_nan=False) if args.json or args.catalogue else render(report))


if __name__ == "__main__":
    main()
