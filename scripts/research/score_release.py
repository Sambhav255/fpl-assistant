"""Score the archived GW14 release and its two separately frozen studies."""

import argparse
import csv
import hashlib
import json
import math
from datetime import datetime
from pathlib import Path

from fpl_app.agent.frozen import load_frozen
from fpl_app.providers import Provider, parse
from fpl_app.storage import Store

ROOT = Path(__file__).resolve().parents[2]
EVAL = ROOT / "docs/evaluation"
RESOURCES = ("bootstrap-static/", "fixtures/", "event/14/live/")
DEADLINE = "2026-12-05T11:00:00Z"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def forecasts():
    catalogue, release, meta = load_frozen(ROOT / "docs/forecasts/gw14")
    position = json.loads((EVAL / "position-ridge/receipt.json").read_bytes())
    refit = json.loads((EVAL / "gw14-expanded-refit-receipt.json").read_bytes())
    if (catalogue["season"], catalogue["next_event"], catalogue["deadline"]) != (
        "2026/27",
        14,
        DEADLINE,
    ) or (refit["season"], refit["gameweek"]) != ("2026/27", 14):
        raise ValueError("Unexpected GW14 release")
    deadline = datetime.fromisoformat(DEADLINE)
    for receipt in (position, refit):
        if datetime.fromisoformat(receipt["deadline"]) != deadline:
            raise ValueError("Mismatched deadline")
    groups = {}
    for name, source, frozen, filename, sha, columns in (
        (
            "release",
            catalogue["source_cutoff"],
            meta["published_at"],
            "gw14-forecasts.csv",
            digest(EVAL / "gw14-forecasts.csv"),
            (),
        ),
        (
            "position",
            max(r["available_at"] for r in position["sources"]),
            position["published_at"],
            "position-ridge/forecast.csv",
            position["protocol"]["forecast_sha256"],
            ("expected_points",),
        ),
        (
            "refit",
            refit["source_cutoff"],
            refit["frozen_at"],
            "gw14-expanded-refit.csv",
            refit["forecast_sha256"],
            ("enriched", "expanded_refit", "official"),
        ),
    ):
        path = EVAL / filename
        if (
            not datetime.fromisoformat(source)
            <= datetime.fromisoformat(frozen)
            < deadline
            or digest(path) != sha
        ):
            raise ValueError(f"Invalid cutoff or checksum for {filename}")
        models = release
        if columns:
            models = {c: {} for c in columns}
            with path.open() as stream:
                for row in csv.DictReader(stream):
                    pid = int(row["player_id"])
                    if name == "position" and row["event"] != "14":
                        raise ValueError("Invalid position target")
                    for col in columns:
                        value = float(row[col])
                        if pid in models[col] or not math.isfinite(value):
                            raise ValueError("Duplicate or invalid estimate")
                        models[col][pid] = value
            if models[columns[0]].keys() != release["official"].keys():
                raise ValueError("Different frozen player cohort")
        groups[name] = {
            "source_cutoff": source,
            "frozen_at": frozen,
            "file": filename,
            "sha256": sha,
            "models": models,
        }
    return catalogue, groups


def outcomes(catalogue, boot, fixtures, live):
    events = [r for r in boot["events"] if r["id"] == 14]
    if (
        len(events) != 1
        or events[0]["deadline_time"] != DEADLINE
        or any(events[0].get(k) is not True for k in ("finished", "data_checked"))
    ):
        raise ValueError("GW14 not final or wrong season")
    games = {r["id"]: r for r in fixtures if r["event"] == 14}
    expected = {}
    for player in catalogue["players"]:
        (opponent,) = player["opponents"]
        game = games[opponent["fixture_id"]]
        side = "team_h" if opponent["venue"] == "H" else "team_a"
        if game["finished"] is not True or game[side] != player["club"]:
            raise ValueError("Fixture unfinished or changed")
        expected[player["player_id"]] = game["id"]
    if set(expected.values()) != games.keys():
        raise ValueError("GW14 fixture coverage changed")
    actual = {}
    for row in live["elements"]:
        pid = row["id"]
        points = row["stats"]["total_points"]
        (match,) = row["explain"]
        if (
            pid in actual
            or match["fixture"] not in games
            or match["fixture"] != expected.get(pid, match["fixture"])
            or row["stats"]["minutes"] < 0
            or sum(r["points"] for r in match["stats"]) != points
        ):
            raise ValueError("Invalid GW14 outcome")
        actual[pid] = points
    return actual


def score(groups, actual):
    cohort = groups["release"]["models"]["official"].keys()
    ids = sorted(cohort & actual.keys())
    if not ids:
        raise ValueError("No matched outcomes")
    report = {
        "forecast_n": len(cohort),
        "live_n": len(actual),
        "scored_n": len(ids),
        "missing_outcome_ids": sorted(cohort - actual.keys()),
        "outside_forecast_ids": sorted(actual.keys() - cohort),
        "groups": {},
    }
    for group, record in groups.items():
        metrics = {}
        for name, pred in record["models"].items():
            errors = [pred[i] - actual[i] for i in ids]
            metrics[name] = {
                "mae": math.fsum(map(abs, errors)) / len(ids),
                "rmse": math.sqrt(math.fsum(e * e for e in errors) / len(ids)),
                "bias_forecast_minus_actual": math.fsum(errors) / len(ids),
            }
        report["groups"][group] = {**record, "models": metrics}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fetch",
        action="store_true",
        help="Fetch a new revision instead of replaying local snapshots",
    )
    args = parser.parse_args()
    catalogue, groups = forecasts()
    store = Store(f"sqlite:///{ROOT / 'data/research/gw14-results.sqlite'}")
    provider = Provider(store)
    sources = {}
    payloads = []
    for resource in RESOURCES:
        snap = (
            provider.fetch(resource, force=True)
            if args.fetch
            else store.latest(resource)
        )
        if not snap:
            parser.error("Missing local snapshots. Use --fetch first.")
        if hashlib.sha256(snap["raw"]).hexdigest() != snap["payload_sha256"]:
            raise ValueError("Outcome snapshot checksum mismatch")
        sources[resource] = {k: snap[k] for k in ("payload_sha256", "captured_at")}
        payloads.append(parse(resource, json.loads(snap["raw"])))
    actual = outcomes(catalogue, *payloads)
    result = {
        "season": "2026/27",
        "event": 14,
        "deadline": DEADLINE,
        "sources": sources,
        **score(groups, actual),
        "points_by_id": dict(sorted(actual.items())),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
