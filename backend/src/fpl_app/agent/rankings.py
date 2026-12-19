"""Manager-free one-week player comparisons."""

import argparse
import math
import re

from fpl_app.agent.models import STANDARD_FITS
from fpl_app.contracts import Player

POSITIONS = ("GK", "DEF", "MID", "FWD")


def price_units(text: str) -> int:
    if not re.fullmatch(r"[0-9]+(?:\.[0-9])?", text):
        raise argparse.ArgumentTypeError("Use millions in exact tenths, e.g. 6.5")
    whole, _, fraction = text.partition(".")
    return int(whole) * 10 + int(fraction or 0)


def rankings(args, data, totals, source, *, clubs=None, release=None):
    if args.model not in totals:
        raise ValueError("Unknown ranking model. Choose one of " + ", ".join(totals))
    event = data["next_event"]
    rows = []
    for raw in data["players"]:
        player = Player.model_validate(raw)
        i = player.player_id
        position = POSITIONS[player.position - 1]
        if args.position and args.position != position:
            continue
        price = player.market_price_units
        if args.max_price is not None and price > args.max_price:
            continue
        values = [totals[k][i] for k in STANDARD_FITS]
        points = totals[args.model][i]
        mean = totals["equal_mean"][i]
        if not all(math.isfinite(x) for x in [*values, points, mean]):
            raise ValueError("Nonfinite forecast points")
        if release:
            fixtures = [f["fixture_id"] for f in raw["opponents"]]
            opponents = [f"{f['club']} ({f['venue']})" for f in raw["opponents"]]
        else:
            fixtures, opponents = [], []
            for fixture in data["fixtures"]:
                home, away = fixture["home_club"], fixture["away_club"]
                if fixture["event"] != event or player.club not in (home, away):
                    continue
                fixtures.append(fixture["fixture_id"])
                other, venue = (away, "H") if player.club == home else (home, "A")
                opponents.append(f"{(clubs or {}).get(other, other)} ({venue})")
        rows.append(
            {
                "player_id": i,
                "name": player.name,
                "position": position,
                "club": player.club,
                "club_code": raw.get("club_code") or (clubs or {}).get(player.club),
                "market_price_units": price,
                "status": raw.get("status") or "unknown",
                "fixture_ids": fixtures,
                "opponents": opponents,
                "expected_points": points,
                "equal_mean": mean,
                "model_spread": max(values) - min(values),
            }
        )
    rows.sort(key=lambda r: (-r["expected_points"], r["player_id"]))
    limit = args.limit or 20
    report = {
        "source": source,
        "gameweek": event,
        "source_cutoff": data["source_cutoff"],
        "model": args.model,
        "spread_models": list(STANDARD_FITS),
        "position": args.position,
        "max_price_units": args.max_price,
        "limit": limit,
        "matched": len(rows),
        "rankings": rows[:limit],
    }
    if release:
        report.update(
            target_deadline=data["deadline"],
            deadline_passed=release["deadline_passed"],
            forecast_published_at=release["published_at"],
        )
    return report


def render_rankings(report):
    lines = [
        (
            f"GW{report['gameweek']} | {report['source']} | {report['model']} | "
            f"{len(report['rankings'])} of {report['matched']} | as of {report['source_cutoff']}"
        )
    ]
    if report.get("target_deadline"):
        lines.append(f"Deadline {report['target_deadline']}")
    if report.get("deadline_passed"):
        lines.append("Deadline passed. Retrospective review only.")
    lines.append("ID  Player  Club  Pos  Price  Status  Opponent  xP  Equal mean  Spread")
    for row in report["rankings"]:
        price = row["market_price_units"]
        fixtures = ", ".join(row["opponents"]) or "blank"
        lines.append(
            f"{row['player_id']}  {row['name']}  {row['club_code'] or row['club']}  "
            f"{row['position']}  £{price // 10}.{price % 10}m  {row['status']}  {fixtures}  "
            f"{row['expected_points']:.2f}  {row['equal_mean']:.2f}  {row['model_spread']:.2f}"
        )
    lines.append("Spread is the range across the seven equal-mean models.")
    return "\n".join(lines)
