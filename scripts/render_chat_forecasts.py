"""Render named forecast sheets from a release CSV and its exact official catalogue."""

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path

ROLES = ("goalkeepers", "defenders", "midfielders", "forwards")
COLUMNS = {
    "enriched": "Expanded ridge",
    "calibrated": "Small ridge",
    "catboost": "CatBoost",
    "catboost_recency": "Recent CatBoost",
    "extra_trees": "Extra Trees",
    "hist_gradient": "Hist. gradient",
    "lightgbm": "LightGBM",
    "equal_mean": "Seven-fit mean",
    "official": "FPL xP",
    "baseline": "Baseline",
}


def checked_bytes(path, digest):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"Release checksum mismatch for {path.name}")
    return raw


def cell(value):
    return " ".join(value.split()).replace("|", r"\|")


def render(forecast, receipt, bootstrap):
    release = json.loads(receipt.read_bytes())
    source = next(s for s in release["sources"] if s["resource"] == "bootstrap-static/")
    data = json.loads(checked_bytes(bootstrap, source["payload_sha256"]))
    decoded = checked_bytes(forecast, release["csv_sha256"]).decode()
    target = next(e for e in data["events"] if e.get("is_next"))
    if (target["id"], target["deadline_time"]) != (
        release["event"],
        release["deadline"],
    ):
        raise ValueError("Catalogue and forecast target differ")
    players = {p["id"]: p for p in data["elements"]}
    clubs = {t["id"]: t["short_name"] for t in data["teams"]}
    rows = {name: [] for name in ROLES}
    seen = set()
    for row in csv.DictReader(io.StringIO(decoded)):
        identifier = int(row["player_id"])
        player = players[identifier]
        if identifier in seen or player["element_type"] not in (1, 2, 3, 4):
            raise ValueError("Invalid forecast identity or position")
        seen.add(identifier)
        values = [float(row[key]) for key in COLUMNS]
        if not all(map(math.isfinite, values)):
            raise ValueError("Nonfinite forecast")
        fields = [
            cell(player["web_name"]),
            cell(clubs[player["team"]]),
            str(identifier),
        ]
        rows[ROLES[player["element_type"] - 1]].append(
            (-values[0], identifier, fields + [f"{v:.2f}" for v in values])
        )
    if seen != players.keys() or len(players) != len(data["elements"]):
        raise ValueError("Forecast must cover the frozen catalogue exactly once")
    sheets = {}
    for role, group in rows.items():
        headers = ["Player", "Club", "ID", *COLUMNS.values()]
        table = [
            headers,
            ["---"] * len(headers),
            *(fields for _, _, fields in sorted(group)),
        ]
        sheets[role] = (
            f"# GW{target['id']} {role} · {release['season']}\n\n"
            f"Forecast issued {release['published_at']}. Deadline {release['deadline']}.\n\n"
            "Values are projected gameweek points including the chance of missing minutes. "
            "Rows are ordered by expanded ridge, the default. Seven-fit mean gives each fitted "
            "model equal weight. FPL xP is the official comparator. Confirm the gameweek and "
            "check subsequent team news before using the sheet.\n\n"
            + "\n".join("| " + " | ".join(r) + " |" for r in table)
            + "\n"
        )
    return sheets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("forecast", "receipt", "bootstrap", "output"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    args = parser.parse_args()
    sheets = render(args.forecast, args.receipt, args.bootstrap)
    args.output.mkdir(parents=True, exist_ok=True)
    for role, sheet in sheets.items():
        (args.output / f"{role}.md").write_text(sheet, encoding="utf-8")


if __name__ == "__main__":
    main()
