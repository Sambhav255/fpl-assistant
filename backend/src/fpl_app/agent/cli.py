"""Score a squad with the released deadline models and validate a one-week plan."""

import argparse
import hashlib
import json
import os
import subprocess
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import httpx
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from fpl_app.agent.frozen import load_frozen
from fpl_app.agent.models import (
    ASSETS,
    STANDARD_FITS,
    expanded_refit,
    features,
    position_ridge,
    predict,
)
from fpl_app.agent.rankings import POSITIONS, price_units, rankings, render_rankings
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

FinancialField = Literal[
    "bank_units",
    "free_transfers_at_event_start",
    "transfers_made_this_event",
    "confirmed_hit_points",
    "current_chip",
]
FinancialSource = Literal["user_confirmed", "observed", "assumed"]
FINANCIAL_FIELDS = (
    "bank_units",
    "free_transfers_at_event_start",
    "transfers_made_this_event",
    "confirmed_hit_points",
    "current_chip",
)


class TransferScreen(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    free_transfers_remaining: int | None = Field(default=None, ge=0, le=5)
    staged_hit_points: int | None = Field(default=None, ge=0)


class SaleConfirmation(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    market_price_units: int = Field(ge=0)
    selling_price_units: int | None = Field(default=None, ge=0)
    source: FinancialSource | None = None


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
    financial_sources: dict[FinancialField, FinancialSource] = Field(default_factory=dict)
    transfer_screen: TransferScreen | None = None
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
        if model not in STANDARD_FITS:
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


def financial_evidence(state, squad, missing):
    def label(value_known, source):
        if not value_known:
            return "unknown"
        if source == "assumed":
            return source
        if state.data_mode == "demo":
            return "synthetic"
        return source or "provided"

    fields = {
        key: label(
            state.current_chip_confirmed
            if key == "current_chip"
            else getattr(state, key) is not None,
            squad.financial_sources.get(key) if squad else None,
        )
        for key in FINANCIAL_FIELDS
    }
    sales = {}
    for pick in state.picks:
        entry = squad.selling_prices.get(str(pick.player_id)) if squad else None
        sales[pick.player_id] = label(
            pick.selling_price_units is not None
            and f"Unknown or stale selling price: {pick.player_id}" not in missing,
            entry.source if isinstance(entry, SaleConfirmation) else None,
        )
    return fields, sales


def transfer_agreement(comparisons, names):
    pairs: dict[tuple[int, int], list[str]] = {}
    sales: dict[int, list[str]] = {}
    voters = []
    for method in STANDARD_FITS:
        comparison = comparisons.get(method)
        if not comparison or comparison["plan"]["solver"]["status"] == "lineup_only":
            continue
        voters.append(method)
        actions = comparison["plan"]["actions"]
        for outgoing in sorted({action["out"] for action in actions if "out" in action}):
            sales.setdefault(outgoing, []).append(method)
        for pair in sorted({(a["out"], a["in"]) for a in actions if "out" in a and "in" in a}):
            pairs.setdefault(pair, []).append(method)
    return {
        "eligible_models": voters,
        "sales": [
            {"out": p, "name": names[p], "count": len(models), "models": models}
            for p, models in sorted(sales.items(), key=lambda item: (-len(item[1]), item[0]))
        ],
        "pairs": [
            {
                "out": out,
                "in": incoming,
                "out_name": names[out],
                "in_name": names[incoming],
                "count": len(models),
                "models": models,
            }
            for (out, incoming), models in sorted(
                pairs.items(), key=lambda item: (-len(item[1]), item[0])
            )
        ],
    }


def compare_plan(state, players, run, settings, names, transfer_ready):
    rec = recommend(state, players, run, settings, lineup_only=not transfer_ready)
    best = max([rec.baseline_plan, *rec.alternatives], key=lambda p: p.net_points)
    plan = best.model_dump(mode="json")
    free_move = None
    if transfer_ready:
        free_best = best
        if settings.max_transfers_this_event != 0 and not (
            settings.max_transfers_this_event == 1 and settings.max_additional_hit_points == 0
        ):
            free_settings = settings.model_copy(
                update={"max_transfers_this_event": 1, "max_additional_hit_points": 0}
            )
            free = recommend(state, players, run, free_settings)
            free_best = max([free.baseline_plan, *free.alternatives], key=lambda p: p.net_points)
        free_move = {
            "plan": free_best.model_dump(mode="json"),
            "lineup_roles": lineup_roles(free_best.lineup, players, names),
        }
    else:
        for key in (
            "total_hits",
            "net_points",
            "delta_to_baseline",
            "this_week_net",
            "this_week_delta",
        ):
            plan[key] = None
        plan["weeks"] = []
    return {
        "keep_net": rec.baseline_plan.net_points if transfer_ready else None,
        "plan": plan,
        "lineup_roles": lineup_roles(best.lineup, players, names),
        "free_move": free_move,
        "warnings": rec.warnings,
    }


def forecast_totals(
    players, fixtures, snapshot_id, cutoff, mode, event, elements, method, all_models
):
    baseline = baseline_run(players, fixtures, snapshot_id, cutoff, mode, event, 1)
    if not baseline.fixtures:
        raise ValueError("No current gameweek fixtures available")
    matrix = features(elements, event)
    estimates = predict(matrix)
    if all_models or method == "position_ridge":
        estimates["position_ridge"] = position_ridge(matrix)
    if mode == "live" and event <= 13 and method == "expanded_refit":
        raise ValueError("Expanded refit is for GW14 onward")
    if (all_models or method == "expanded_refit") and (mode == "demo" or event > 13):
        estimates["expanded_refit"] = expanded_refit(matrix)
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
    return baseline, counts, totals


def analyse(
    state,
    data,
    elements,
    method,
    freeze_store=None,
    ownership_confirmed=True,
    *,
    squad=None,
    all_models=False,
    max_transfers=None,
    max_hit_points=0,
    allow_assumptions=False,
):
    event = state.next_event
    players = [Player.model_validate(p) for p in data["players"]]
    fixtures = [Fixture.model_validate(f) for f in data["fixtures"]]
    ready = readiness(state, players)
    if not ready["lineup_ready"]:
        raise ValueError(", ".join(ready["errors"]))
    baseline, counts, totals = forecast_totals(
        players,
        fixtures,
        state.snapshot_id,
        data["source_cutoff"],
        state.data_mode,
        event,
        elements,
        method,
        all_models,
    )
    names = {p.player_id: p.name for p in players}
    lineups = {}
    runs = {}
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
        if name == method or all_models:
            runs[name] = baseline.model_copy(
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
    missing = list(ready["missing_fields"])
    evidence, sales = financial_evidence(state, squad, missing)
    assumptions = [key for key, value in evidence.items() if value == "assumed"]
    assumptions += [f"selling_prices.{key}" for key, value in sales.items() if value == "assumed"]
    if assumptions and not allow_assumptions:
        missing.append("Confirm assumed inputs or use --allow-assumptions for a scenario")
    if state.current_chip in {"wildcard", "free_hit"}:
        missing.append("Active squad-replacement chip requires a separate squad scenario")
    if not ownership_confirmed:
        missing.append(
            "Confirm current permanent squad after Free Hit"
            if state.previous_free_hit_event
            else "Confirm ownership since the public deadline"
            if state.public_source_event
            else "Confirm the current squad"
        )
    transfer_ready = not missing
    conditional = any(v in {"provided", "assumed"} for v in [*evidence.values(), *sales.values()])
    settings = Settings(
        horizon_events=1,
        solver_time_limit_seconds=15,
        max_transfers_this_event=max_transfers,
        max_additional_hit_points=max_hit_points,
    )
    comparisons = {
        name: compare_plan(state, players, run, settings, names, transfer_ready)
        for name, run in runs.items()
    }
    selected = comparisons[method]
    release = json.loads((ASSETS / "training.json").read_text())
    manifests = {
        "position_ridge": ASSETS / "position_ridge.json",
        "expanded_refit": ASSETS / "expanded_refit.json",
    }
    trained_through: dict[str, int | None] = dict.fromkeys(totals)
    for name in (*STANDARD_FITS, "equal_mean"):
        trained_through[name] = release["trained_through"]
    if "position_ridge" in totals:
        trained_through["position_ridge"] = max(
            json.loads(manifests["position_ridge"].read_text())["training_events"]
        )
    if "expanded_refit" in totals:
        trained_through["expanded_refit"] = json.loads(manifests["expanded_refit"].read_text())[
            "trained_through"
        ]
    manifest = manifests.get(method, ASSETS / "training.json")
    warnings = state.warnings + selected["warnings"]
    if evidence["current_chip"] == "assumed":
        warnings.append("Lineup uses the assumed chip in the squad file.")
    if transfer_ready and conditional:
        warnings.append(
            "Conditional transfer scenario. Verify supplied and assumed inputs before acting."
        )
    used_players = {p.player_id for p in state.picks}
    for comparison in comparisons.values():
        plans = [comparison["plan"]]
        if comparison["free_move"]:
            plans.append(comparison["free_move"]["plan"])
        for plan in plans:
            used_players.update(plan["lineup"]["starters"] + plan["lineup"]["bench"])
    return {
        "report_version": 3,
        "model_release": {
            "season": release["season"],
            "trained_through": trained_through[method],
            "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
            "asset_sha256": {
                p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(ASSETS.glob("*.json"))
            },
        },
        "forecast_training_through": trained_through,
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
        "financial_provenance": evidence,
        "assumed_inputs": assumptions,
        "selling_price_provenance": sales,
        "transfer_screen": squad.transfer_screen.model_dump()
        if squad and squad.transfer_screen
        else None,
        "financial_inputs": {
            key: (state.current_chip or "none")
            if key == "current_chip" and state.current_chip_confirmed
            else getattr(state, key)
            for key in FINANCIAL_FIELDS
        },
        "selling_price_inputs": {
            p.player_id: {
                "selling_price_units": p.selling_price_units,
                "market_price_units": p.selling_price_market_units,
            }
            for p in state.picks
        },
        "transfer_status": ("conditional" if conditional else "ready")
        if transfer_ready
        else "blocked",
        "planning_limits": {
            "horizon": 1,
            "max_transfers": max_transfers,
            "max_hit_points": max_hit_points,
        },
        "snapshot": {
            key: data.get(key)
            for key in ("snapshot_id", "bootstrap_snapshot_id", "fixture_snapshot_id")
        },
        "lineup_roles": selected["lineup_roles"],
        "season": state.season,
        "gameweek": event,
        "source": state.data_mode,
        "source_cutoff": data["source_cutoff"],
        "squad_source_event": state.public_source_event,
        "ownership_confirmed": ownership_confirmed,
        "warnings": warnings,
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
        "player_names": {i: names[i] for i in sorted(used_players)},
        "benchmark_id": freeze(freeze_store, data, totals, players) if freeze_store else None,
        "keep_net": selected["keep_net"],
        "plan": selected["plan"],
        "free_move": selected["free_move"],
        **(
            {
                "comparisons": comparisons,
                "transfer_agreement": transfer_agreement(comparisons, names),
            }
            if all_models
            else {}
        ),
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
    ownership_confirmed = ownership_is_confirmed(state, squad)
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


def ownership_is_confirmed(state, squad):
    if squad is not None and squad.ownership_confirmed is not None:
        return squad.ownership_confirmed
    return not state.public_source_event and not state.previous_free_hit_event


def run(args):
    ranking = getattr(args, "rankings", False)
    squad = Squad.model_validate_json(args.squad.read_bytes()) if args.squad else None
    if frozen := getattr(args, "frozen", None):
        data, totals, release = load_frozen(frozen)
        if ranking:
            return rankings(args, data, totals, "frozen", release=release)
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
    live_deadline = None
    store = Store("sqlite:///:memory:") if args.demo or ranking else Store()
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
        live_deadline = utc(deadline["deadline_time"])
        if datetime.now(UTC) >= live_deadline:
            raise ValueError("Snapshot deadline passed. Refresh official data before planning")
        elements = boot["elements"]
    if ranking:
        _, _, totals = forecast_totals(
            [Player.model_validate(p) for p in data["players"]],
            [Fixture.model_validate(f) for f in data["fixtures"]],
            data["snapshot_id"],
            data["source_cutoff"],
            data["data_mode"],
            data["next_event"],
            elements,
            args.model,
            False,
        )
        clubs = {} if args.demo else {t["id"]: t["short_name"] for t in boot["teams"]}
        result = rankings(args, data, totals, "demo" if args.demo else "live", clubs=clubs)
        if live_deadline is not None:
            if datetime.now(UTC) >= live_deadline:
                raise ValueError("Deadline passed during rankings. Refresh official data")
            result["target_deadline"] = live_deadline.isoformat()
        return result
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
    ownership_confirmed = ownership_is_confirmed(state, squad)
    report = analyse(
        state,
        data,
        elements,
        args.model,
        store if args.freeze else None,
        ownership_confirmed,
        squad=squad,
        all_models=getattr(args, "all_models", False),
        max_transfers=getattr(args, "max_transfers", None),
        max_hit_points=getattr(args, "max_hit_points", None) or 0,
        allow_assumptions=getattr(args, "allow_assumptions", False),
    )
    if live_deadline is not None and datetime.now(UTC) >= live_deadline:
        raise ValueError("Deadline passed during analysis. Refresh official data before planning")
    report["squad_source"] = "uploaded" if squad else "demo" if args.demo else "public_deadline"
    if live_deadline is not None:
        report["target_deadline"] = live_deadline.isoformat()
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
    if report.get("free_move"):
        free = report["free_move"]["plan"]
        label = (
            ", ".join(f"{names[a['out']]} → {names[a['in']]}" for a in free["actions"]) or "Keep"
        )
        lines.append(f"No-hit single-move comparison: {label} ({free['delta_to_baseline']:+.2f})")
    if report.get("comparisons"):
        lines.append("Same-snapshot model comparison:")
        for model, comparison in report["comparisons"].items():
            candidate = comparison["plan"]
            label = ", ".join(
                f"{names[a['out']]} → {names[a['in']]}" for a in candidate["actions"]
            ) or ("Keep" if report["transfer_analysis"] else "Lineup only")
            gain = candidate["delta_to_baseline"]
            suffix = (
                f" ({gain:+.2f}, {candidate['incremental_hits']} added hit points)"
                if gain is not None
                else ""
            )
            lines.append(
                f"  {model}: {label}{suffix} | captain {comparison['lineup_roles']['captain']}"
            )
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


def report_revision():
    root = Path(__file__).resolve().parents[4]
    if not (root / ".git").exists():
        return None
    try:
        head = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"],
                stderr=subprocess.DEVNULL,
            )
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return {"commit": head, "tracked_changes": dirty}


def export_report(path, report):
    # Open exclusively and set private permissions before writing any squad data.
    content = json.dumps(report, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as out:
        out.write(content)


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
        help="Use saved forecasts and catalogue with --catalogue, --rankings or --squad, without FPL access",
    )
    parser.add_argument("--json", action="store_true")
    parser.add_argument(
        "--all-models", action="store_true", help="Compare planning forecasts on one snapshot"
    )
    parser.add_argument("--max-transfers", type=int, choices=range(21), metavar="0..20")
    parser.add_argument(
        "--max-hit-points",
        type=int,
        choices=range(0, 81, 4),
        metavar="0..80",
        help="Cap additional hit points (default: 0)",
    )
    parser.add_argument(
        "--allow-assumptions",
        action="store_true",
        help="Solve an explicitly assumed financial scenario",
    )
    parser.add_argument(
        "--output", type=Path, metavar="NEW_FILE", help="Save private JSON without overwriting"
    )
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
    parser.add_argument("--rankings", action="store_true", help="Rank players without a squad")
    parser.add_argument("--position", type=str.upper, choices=POSITIONS)
    parser.add_argument(
        "--max-price", type=price_units, metavar="MILLIONS", help="Inclusive price cap, e.g. 6.5"
    )
    parser.add_argument("--limit", type=int, help="Maximum ranking rows (default 20)")
    args = parser.parse_args()
    if not args.rankings and any(
        x is not None for x in (args.position, args.max_price, args.limit)
    ):
        parser.error("--position, --max-price and --limit require --rankings")
    if args.rankings:
        if args.limit is not None and args.limit < 1:
            parser.error("--limit must be positive")
        if (
            args.team is not None
            or args.squad
            or args.catalogue
            or args.freeze
            or args.save_squad
            or args.estimate_prices
            or args.all_models
            or args.max_transfers is not None
            or args.max_hit_points is not None
            or args.allow_assumptions
            or (args.demo and args.frozen)
        ):
            parser.error("--rankings accepts one source and no squad or planning flags")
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
            args.rankings,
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
        not (args.squad or args.catalogue or args.rankings)
        or args.team
        or args.demo
        or args.freeze
        or args.save_squad
        or args.estimate_prices
    ):
        parser.error("--frozen requires --squad, --rankings or --catalogue for offline analysis")
    if (args.frozen or args.catalogue) and (
        args.all_models
        or args.max_transfers is not None
        or args.max_hit_points is not None
        or args.allow_assumptions
    ):
        parser.error("Transfer comparison options require a live or demo squad")
    if args.estimate_prices and not args.team:
        parser.error("--estimate-prices requires --team")
    if args.save_squad and (args.squad or args.catalogue or not (args.team or args.demo)):
        parser.error("--save-squad requires --team or --demo")
    if args.freeze and (args.demo or args.catalogue):
        parser.error("--freeze requires a live squad or team")
    if (
        not (args.demo or args.team or args.squad or args.catalogue or args.rankings)
        or (args.team and (args.squad or args.demo))
        or (args.catalogue and (args.team or args.squad or args.demo))
    ):
        parser.error(
            "Choose --demo, --team, or --squad. Use --demo --squad to test a synthetic upload."
        )
    try:
        if args.output and args.output.exists():
            raise FileExistsError(f"Report already exists: {args.output}")
        report = run(args)
        if args.output:
            report["revision"] = report_revision()
            export_report(args.output, report)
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
    print(
        json.dumps(report, allow_nan=False)
        if args.json or args.catalogue
        else render_rankings(report)
        if args.rankings
        else render(report)
    )


if __name__ == "__main__":
    main()
