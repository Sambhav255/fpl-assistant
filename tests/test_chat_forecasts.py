"""Keep the browser-readable release consistent with the immutable forecasts."""

import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "docs"
COLUMNS = (
    "enriched",
    "calibrated",
    "catboost",
    "catboost_recency",
    "extra_trees",
    "hist_gradient",
    "lightgbm",
    "equal_mean",
    "official",
    "baseline",
)


def test_gw14_chat_sheets_match_every_frozen_forecast():
    forecast = ROOT / "evaluation/gw14-forecasts.csv"
    receipt = json.loads((ROOT / "evaluation/gw14-receipt.json").read_text())
    assert hashlib.sha256(forecast.read_bytes()).hexdigest() == receipt["csv_sha256"]
    with forecast.open() as stream:
        expected = {row["player_id"]: row for row in csv.DictReader(stream)}
    seen = set()
    for role in ("goalkeepers", "defenders", "midfielders", "forwards"):
        sheet = (ROOT / f"forecasts/gw14/{role}.md").read_text()
        assert receipt["deadline"] in sheet and receipt["published_at"] in sheet
        table = [line for line in sheet.splitlines() if line.startswith("| ")]
        for line in table[2:]:
            name, club, pid, *values = [
                item.strip() for item in line.strip("|").split("|")
            ]
            assert name and club and pid not in seen
            seen.add(pid)
            assert values == [
                format(float(expected[pid][key]), ".2f") for key in COLUMNS
            ]
    assert seen == expected.keys()
