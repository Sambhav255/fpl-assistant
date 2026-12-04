"""Score a squad with the released deadline models and validate a one-week plan."""

import argparse
import hashlib
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import httpx
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from fpl_app.agent.frozen import load_frozen
from fpl_app.agent.models import ASSETS, features, position_ridge, predict
from fpl_app.contracts import Fixture, ManagerState, Pick, Player, Settings
from fpl_app.domain import readiness, select_lineup
from fpl_app.domain.rules import select_lineup_from_totals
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
    public_source_event: int | None = Field(default=None, ge=1, le=38)
    previous_free_hit_event: int | None = Field(default=None, ge=1, le=38)
    ownership_confirmed: bool | None = None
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
        public_source_event=squad.public_source_event,
        previous_free_hit_event=squad.previous_free_hit_event,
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
            "public_source_event": state.public_source_event,
            "previous_free_hit_event": state.previous_free_hit_event,
            "ownership_confirmed": False if state.public_source_event else None,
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
        if model in {"baseline", "official", "equal_mean", "position_ridge"}:
            continue
        voters.setdefault(lineup["captain"], []).append(model)
    return [
        {"player_id": player, "name": names[player], "models": methods}
        for player, methods in sorted(voters.items(), key=lambda item: (-len(item[1]), item[0]))
    ]


def lineup_roles(lineup, players, names):
    positions = {p.player_id: p.position for p in players}
    return {
        "starters": {
            role: [names[i] for i in lineup["starters"] if positions[i] == pos]
            for pos, role in enumerate(("GK", "DEF", "MID", "FWD"), 1)
        },
        "captain": names[lineup["captain"]],
        "vice": names[lineup["vice_captain"]],
        "reserve_goalkeeper": names[lineup["bench"][0]],
        "outfield_bench": [names[i] for i in lineup["bench"][1:]],
    }


def analyse(state, data, elements, method, freeze_store=None, ownership_confirmed=True):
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
    if method == "position_ridge":
        estimates[method] = position_ridge(matrix)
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
    transfer_ready = (
        ready["transfers_ready"]
        and ownership_confirmed
        and state.current_chip not in {"free_hit", "wildcard"}
    )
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
    if not ownership_confirmed:
        missing.append(
            "Confirm current permanent squad after Free Hit"
            if state.previous_free_hit_event
            else "Confirm ownership since the public deadline"
        )
    plan = best.model_dump(mode="json")
    if not transfer_ready:
        for key in (
            "total_hits",
            "net_points",
            "delta_to_baseline",
            "this_week_net",
            "this_week_delta",
        ):
            plan[key] = None
        plan["weeks"] = []
    release = json.loads((ASSETS / "training.json").read_text())
    manifest = ASSETS / ("position_ridge.json" if method == "position_ridge" else "training.json")
    return {
        "report_version": 2,
        "model_release": {
            "season": release["season"],
            "trained_through": release["trained_through"],
            "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        },
        "target_deadline": next(
            (e.get("deadline_time") for e in data.get("events", []) if e["id"] == event), None
        ),
        "readiness": {
            "lineup_ready": True,
            "transfers_ready": transfer_ready,
            "missing": missing,
            "missing_selling_prices": [
                {"id": p.player_id, "name": names[p.player_id]}
                for p in state.picks
                if f"Unknown or stale selling price: {p.player_id}" in missing
            ],
        },
        "financial_provenance": {
            k: (
                "unknown"
                if getattr(state, k) is None
                else "synthetic"
                if state.data_mode == "demo"
                else "user_confirmed"
            )
            for k in (
                "bank_units",
                "free_transfers_at_event_start",
                "transfers_made_this_event",
                "confirmed_hit_points",
            )
        },
        "lineup_roles": lineup_roles(best.lineup, players, names),
        "season": state.season,
        "gameweek": event,
        "source": state.data_mode,
        "source_cutoff": data["source_cutoff"],
        "squad_source_event": state.public_source_event,
        "ownership_confirmed": ownership_confirmed,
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
        "keep_net": rec.baseline_plan.net_points if transfer_ready else None,
        "plan": plan,
    }


def analyse_frozen(squad, data, totals, release, method):
    if method not in totals:
        raise ValueError(
            "Model absent from this frozen forecast. Choose one of " + ", ".join(totals)
        )
    state = uploaded(squad, data)
    players = [Player.model_validate(p) for p in data["players"]]
    names = {p.player_id: p.name for p in players}
    lineups = {
        name: select_lineup_from_totals(state, players, values, state.current_chip)
        for name, values in totals.items()
    }
    lineup = lineups[method]
    ownership_confirmed = (
        not state.public_source_event and not state.previous_free_hit_event
    ) or squad.ownership_confirmed is True
    warnings = ["Forecast, opponents and availability are as of the published snapshot."]
    if release["deadline_passed"]:
        warnings.append("The deadline has passed. This lineup is for retrospective review only.")
    if not state.current_chip_confirmed:
        warnings.append("Lineup assumes no active chip until confirmed.")
    if not ownership_confirmed:
        warnings.append(
            "Review current permanent ownership before acting on a public deadline squad."
        )
    missing = ["Live official market prices and catalogue required for transfer comparison"]
    return {
        "report_version": 2,
        "season": state.season,
        "gameweek": state.next_event,
        "source": "frozen",
        "source_cutoff": data["source_cutoff"],
        "forecast_published_at": release["published_at"],
        "target_deadline": data["deadline"],
        "deadline_passed": release["deadline_passed"],
        "squad_source": "uploaded",
        "squad_source_event": state.public_source_event,
        "ownership_confirmed": ownership_confirmed,
        "model": method,
        "lineups": lineups,
        "lineup_roles": lineup_roles(lineup, players, names),
        "fitted_model_captains": captain_votes(lineups, names),
        "transfer_analysis": False,
        "readiness": {
            "lineup_ready": True,
            "transfers_ready": False,
            "missing": missing,
            "missing_selling_prices": [],
        },
        "missing": missing,
        "warnings": warnings,
        "keep_net": None,
        "plan": {"lineup": lineup, "actions": [], "net_points": None},
        "players": [
            {
                "id": pick.player_id,
                "name": names[pick.player_id],
                "points": {name: values[pick.player_id] for name, values in totals.items()},
            }
            for pick in state.picks
        ],
        "player_names": {pick.player_id: names[pick.player_id] for pick in state.picks},
        "benchmark_id": release["benchmark_id"],
    }


def run(args):
    squad = Squad.model_validate_json(args.squad.read_bytes()) if args.squad else None
    if frozen := getattr(args, "frozen", None):
        data, totals, release = load_frozen(frozen)
        if args.catalogue:
            return {
                "source": "frozen",
                "season": data["season"],
                "gameweek": data["next_event"],
                "target_deadline": data["deadline"],
                "source_cutoff": data["source_cutoff"],
                "forecast_published_at": release["published_at"],
                "deadline_passed": release["deadline_passed"],
                "players": data["players"],
            }
        return analyse_frozen(squad, data, totals, release, args.model)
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
            bootstrap = json.loads(store.snapshot(data["bootstrap_snapshot_id"])["raw"])
            clubs = {team["id"]: team["short_name"] for team in bootstrap["teams"]}
            return {
                "gameweek": data["next_event"],
                "source_cutoff": data["source_cutoff"],
                "players": [
                    {
                        **{
                            k: row[k]
                            for k in ("player_id", "name", "club", "position", "market_price_units")
                        },
                        "club_code": clubs[row["club"]],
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
        deadline = next((e for e in boot["events"] if e.get("is_next")), None)
        first = next((e for e in boot["events"] if e["id"] == 1), None)
        if first is None or deadline is None:
            raise ValueError("Official season or next deadline unavailable. Refresh the catalogue.")
        if utc(first["deadline_time"]).year != 2026 or deadline["id"] <= 12:
            raise ValueError("Released fits support 2026/27 forecasts after GW12")
        if datetime.now(UTC) >= utc(deadline["deadline_time"]):
            raise ValueError("Snapshot deadline passed. Refresh official data before planning")
        elements = boot["elements"]
    if squad:
        state = uploaded(squad, data)
    if not state.current_chip_confirmed:
        state.warnings.append("Lineup assumes no active chip until confirmed.")
    picks: dict[str, Any] = {}
    if not args.demo and args.team:
        source = store.latest(f"entry/{state.team_id}/event/{state.public_source_event}/picks/")
        picks = json.loads(source["raw"]) if source else {}
        if picks.get("active_chip") == "freehit":
            state.previous_free_hit_event = state.public_source_event
    ownership_confirmed = (
        not state.public_source_event and not state.previous_free_hit_event
    ) or bool(squad and squad.ownership_confirmed)
    report = analyse(
        state, data, elements, args.model, store if args.freeze else None, ownership_confirmed
    )
    report["squad_source"] = "uploaded" if squad else "demo" if args.demo else "public_deadline"
    if not args.demo and args.team:
        # These are public historical observations, not current financial confirmations.
        if picks:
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
        *(
            f"{role}: " + ", ".join(group)
            for role, group in report["lineup_roles"]["starters"].items()
        ),
        f"Captain: {names[lineup['captain']]} | Vice: {names[lineup['vice_captain']]}",
        "Reserve goalkeeper: " + names[lineup["bench"][0]],
        "Outfield bench in order: " + ", ".join(names[i] for i in lineup["bench"][1:]),
    ]
    if report.get("forecast_published_at"):
        lines.append("Forecast issued: " + report["forecast_published_at"])
    if report["target_deadline"]:
        lines.append("Deadline: " + report["target_deadline"])
    if report["transfer_analysis"]:
        lines.append(
            f"Keep {report['keep_net']:.2f} | Suggested {plan['net_points']:.2f} projected net points"
        )
        lines.append(
            f"Gain {plan['delta_to_baseline']:+.2f} | additional hit {plan['incremental_hits']} points | bank £{plan['bank_units'] / 10:.1f}m"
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
        missing = [
            s for s in report["missing"] if not s.startswith("Unknown or stale selling price:")
        ]
        prices = report["readiness"]["missing_selling_prices"]
        if prices:
            missing.append("current selling prices for " + ", ".join(p["name"] for p in prices))
        lines.append("Lineup only. To compare transfers: " + "; ".join(missing))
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
    parser.add_argument(
        "--frozen",
        type=Path,
        metavar="DIRECTORY",
        help="Use saved forecasts and catalogue with --catalogue or --squad, without FPL access",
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
    args = parser.parse_args()
    if not any(
        (
            args.demo,
            args.team,
            args.squad,
            args.catalogue,
            args.freeze,
            args.save_squad,
            args.estimate_prices,
            args.frozen,
        )
    ):
        message = (
            "What’s your public FPL team ID? You can also paste the link to your FPL Points page."
        )
        print(
            json.dumps({"status": "missing_input", "message": message})
            if args.json
            else message + "\nRun fpl-assistant --team 123456 to import a squad."
        )
        return
    if args.frozen and (
        not (args.squad or args.catalogue)
        or args.team
        or args.demo
        or args.freeze
        or args.save_squad
        or args.estimate_prices
    ):
        parser.error("--frozen requires --squad or --catalogue for offline lineup analysis")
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
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 404 and "/picks/" in exc.request.url.path:
            parser.exit(
                2, "Public deadline picks unavailable. Check the team ID or supply a squad file.\n"
            )
        parser.exit(2, f"Official FPL returned HTTP {exc.response.status_code}. Retry later.\n")
    except httpx.HTTPError:
        parser.exit(
            2,
            "Official FPL data unavailable at fantasy.premierleague.com. Check your network or proxy, "
            "or use --frozen with a published forecast and --squad for offline lineup analysis.\n",
        )
    except (KeyError, ValueError, OSError) as exc:
        parser.exit(2, f"Analysis unavailable: {exc}\n")
    print(json.dumps(report, allow_nan=False) if args.json or args.catalogue else render(report))


if __name__ == "__main__":
    main()
