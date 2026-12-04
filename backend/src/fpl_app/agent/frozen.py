"""Read a published forecast and its companion player catalogue without a provider."""

import csv
import hashlib
import io
import json
import math
from datetime import UTC, datetime
from pathlib import Path

from fpl_app.features.pipeline import utc

MODELS = (
    "calibrated",
    "enriched",
    "extra_trees",
    "hist_gradient",
    "lightgbm",
    "catboost",
    "catboost_recency",
    "equal_mean",
    "official",
    "baseline",
)


def load_frozen(directory: Path):
    """Load the published docs layout and verify the release and catalogue digests."""
    catalogue_bytes = (directory / "catalogue.json").read_bytes()
    index = json.loads((directory / "catalogue-receipt.json").read_bytes())
    if hashlib.sha256(catalogue_bytes).hexdigest() != index["catalogue_sha256"]:
        raise ValueError("Frozen catalogue checksum mismatch")
    catalogue = json.loads(catalogue_bytes)
    event = catalogue["next_event"]
    if type(event) is not int or not 1 <= event <= 38:
        raise ValueError("Invalid frozen forecast gameweek")
    evaluation = directory.parent.parent / "evaluation"
    receipt_bytes = (evaluation / f"gw{event}-receipt.json").read_bytes()
    if hashlib.sha256(receipt_bytes).hexdigest() != index["forecast_receipt_sha256"]:
        raise ValueError("Frozen forecast receipt checksum mismatch")
    receipt = json.loads(receipt_bytes)
    cutoff = max(source["available_at"] for source in receipt["sources"])
    if (
        catalogue["season"] != receipt["season"]
        or event != receipt["event"]
        or catalogue["deadline"] != receipt["deadline"]
        or catalogue["source_cutoff"] != cutoff
    ):
        raise ValueError("Frozen catalogue and forecast target differ")
    forecast = (evaluation / f"gw{event}-forecasts.csv").read_bytes()
    if hashlib.sha256(forecast).hexdigest() != receipt["csv_sha256"]:
        raise ValueError("Frozen forecast checksum mismatch")
    reader = csv.DictReader(io.StringIO(forecast.decode("utf-8")))
    if reader.fieldnames != ["player_id", *MODELS]:
        raise ValueError("Unsupported frozen forecast columns")
    totals: dict[str, dict[int, float]] = {name: {} for name in MODELS}
    for row in reader:
        identifier = int(row["player_id"])
        if identifier in totals["enriched"]:
            raise ValueError("Duplicate frozen forecast player ID")
        for name, values in totals.items():
            value = float(row[name])
            if not math.isfinite(value):
                raise ValueError("Nonfinite frozen forecast points")
            values[identifier] = value
    player_ids = {p["player_id"] for p in catalogue["players"]}
    if len(player_ids) != len(catalogue["players"]) or player_ids != totals["enriched"].keys():
        raise ValueError("Frozen forecast must cover the catalogue exactly once")
    return (
        {
            **catalogue,
            "snapshot_id": receipt["benchmark_id"],
            "data_mode": "live",
        },
        totals,
        {
            "published_at": receipt["published_at"],
            "benchmark_id": receipt["benchmark_id"],
            "deadline_passed": datetime.now(UTC) >= utc(receipt["deadline"]),
        },
    )
