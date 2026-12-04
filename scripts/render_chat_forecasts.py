"""Render forecast sheets and a catalogue from the exact official release inputs."""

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


def render(forecast, receipt, bootstrap, fixtures):
    receipt_bytes = receipt.read_bytes()
    release = json.loads(receipt_bytes)
    sources = {source["resource"]: source for source in release["sources"]}
    data = json.loads(
        checked_bytes(bootstrap, sources["bootstrap-static/"]["payload_sha256"])
    )
    schedule = json.loads(
        checked_bytes(fixtures, sources["fixtures/"]["payload_sha256"])
    )
    decoded = checked_bytes(forecast, release["csv_sha256"]).decode()
    target = next(e for e in data["events"] if e.get("is_next"))
    if (target["id"], target["deadline_time"]) != (
        release["event"],
        release["deadline"],
    ):
        raise ValueError("Catalogue and forecast target differ")
    players = {p["id"]: p for p in data["elements"]}
    clubs = {t["id"]: t["short_name"] for t in data["teams"]}
    opponents = {identifier: [] for identifier in clubs}
    for fixture in schedule:
        if fixture["event"] != target["id"]:
            continue
        home, away = fixture["team_h"], fixture["team_a"]
        for club, opponent, venue in ((home, away, "H"), (away, home, "A")):
            opponents[club].append(
                {
                    "fixture_id": fixture["id"],
                    "club": clubs[opponent],
                    "venue": venue,
                    "kickoff": fixture["kickoff_time"],
                }
            )
    if not any(opponents.values()):
        raise ValueError("No target gameweek fixtures in the release")
    for matches in opponents.values():
        matches.sort(key=lambda row: (row["kickoff"] or "", row["fixture_id"]))
    catalogue = {
        "season": release["season"],
        "next_event": target["id"],
        "deadline": release["deadline"],
        "source_cutoff": max(source["available_at"] for source in sources.values()),
        "players": [
            {
                "player_id": p["id"],
                "name": p["web_name"],
                "full_name": p["first_name"] + " " + p["second_name"],
                "club": p["team"],
                "club_code": clubs[p["team"]],
                "position": p["element_type"],
                "market_price_units": p["now_cost"],
                "status": p["status"],
                "chance_of_playing_next_round": p["chance_of_playing_next_round"],
                "opponents": opponents[p["team"]],
            }
            for p in sorted(players.values(), key=lambda row: row["id"])
        ],
    }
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
        chance = player["chance_of_playing_next_round"]
        context = [
            f"£{player['now_cost'] / 10:.1f}m",
            ", ".join(f"{m['club']} ({m['venue']})" for m in opponents[player["team"]])
            or "Blank",
            player["status"],
            "—" if chance is None else f"{chance}%",
        ]
        rows[ROLES[player["element_type"] - 1]].append(
            (-values[0], identifier, fields + [f"{v:.2f}" for v in values] + context)
        )
    if seen != players.keys() or len(players) != len(data["elements"]):
        raise ValueError("Forecast must cover the frozen catalogue exactly once")
    sheets = {}
    for role, group in rows.items():
        headers = [
            "Player",
            "Club",
            "ID",
            *COLUMNS.values(),
            "Market price",
            "Opponent",
            "Status",
            "Chance",
        ]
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
            "model equal weight. FPL xP is the official comparator.\n\n"
            f"Prices, opponents and availability reflect official captures by {catalogue['source_cutoff']}. "
            "Market prices differ from personal selling prices. Status is the recorded FPL code. "
            "Chance is the official next-round field when supplied. Check the gameweek and later team news.\n\n"
            + "\n".join("| " + " | ".join(r) + " |" for r in table)
            + "\n"
        )
    catalogue_bytes = (
        json.dumps(catalogue, ensure_ascii=False, separators=(",", ":")) + "\n"
    ).encode()
    index = {
        "catalogue_sha256": hashlib.sha256(catalogue_bytes).hexdigest(),
        "forecast_receipt_sha256": hashlib.sha256(receipt_bytes).hexdigest(),
    }
    return sheets, catalogue_bytes, index


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("forecast", "receipt", "bootstrap", "fixtures", "output"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    args = parser.parse_args()
    sheets, catalogue, index = render(
        args.forecast, args.receipt, args.bootstrap, args.fixtures
    )
    args.output.mkdir(parents=True, exist_ok=True)
    for role, sheet in sheets.items():
        (args.output / f"{role}.md").write_text(sheet, encoding="utf-8")
    (args.output / "catalogue.json").write_bytes(catalogue)
    (args.output / "catalogue-receipt.json").write_text(
        json.dumps(index, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
