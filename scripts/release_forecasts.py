"""Prepare the next public player release locally, with no team or account input."""

import argparse
import csv
import hashlib
import io
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "backend/src"), str(ROOT / "scripts")]
from fpl_app.agent.cli import forecast_totals, freeze
from fpl_app.agent.frozen import MODELS, load_frozen
from fpl_app.contracts import Fixture, Player
from fpl_app.features.pipeline import utc
from fpl_app.learning.forecast_benchmark import checked_benchmark
from fpl_app.providers import Provider
from fpl_app.storage import Store, utcnow
from render_chat_forecasts import render
from render_rankings import render_rankings


def validate_origin(bootstrap, event):
    next_events = [e["id"] for e in bootstrap["events"] if e.get("is_next")]
    events = {e["id"]: e for e in bootstrap["events"]}
    if next_events != [event] or not 13 <= event <= 38:
        raise ValueError("Request the current next gameweek from GW13 onward")
    if utc(events[1]["deadline_time"]).year != 2026:
        raise ValueError("Released fits require 2026/27 FPL")
    if utc(utcnow()) >= utc(events[event]["deadline_time"]):
        raise ValueError("Deadline passed")
    if not all(
        events[t]["finished"] and events[t]["data_checked"] for t in range(1, event)
    ):
        raise ValueError("Wait for final results before preparing the next release")


def locations(docs, event):
    prefix = f"gw{event}"
    return (
        docs / "evaluation" / f"{prefix}-forecasts.csv",
        docs / "evaluation" / f"{prefix}-receipt.json",
        docs / "forecasts" / prefix,
    )


def write_verified(docs, benchmark, bootstrap, fixtures):
    forecast, receipt, folder = locations(docs, benchmark["event"])
    forecast.parent.mkdir(parents=True, exist_ok=True)
    folder.mkdir(parents=True, exist_ok=False)
    vectors = {
        k: {r["player_id"]: r["expected_points"] for r in v["predictions"]}
        for k, v in benchmark["models"].items()
    }
    ids = {p["id"] for p in json.loads(bootstrap)["elements"]}
    if set(vectors) != set(MODELS) or any(set(v) != ids for v in vectors.values()):
        raise ValueError("All public models must cover the same catalogue")
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["player_id", *MODELS])
    for i in sorted(ids):
        writer.writerow([i, *(vectors[k][i] for k in MODELS)])
    raw = stream.getvalue().encode()
    forecast.write_bytes(raw)
    meta = {
        k: benchmark[k]
        for k in (
            "season",
            "event",
            "published_at",
            "deadline",
            "benchmark_id",
            "sources",
            "protocol",
        )
    }
    meta["csv_sha256"] = hashlib.sha256(raw).hexdigest()
    receipt.write_text(json.dumps(meta, indent=2) + "\n")
    with TemporaryDirectory() as private:
        a, b = Path(private) / "bootstrap.json", Path(private) / "fixtures.json"
        a.write_bytes(bootstrap)
        b.write_bytes(fixtures)
        sheets, catalogue, index = render(forecast, receipt, a, b)
    for role, body in sheets.items():
        (folder / f"{role}.md").write_text(body, encoding="utf-8")
    (folder / "catalogue.json").write_bytes(catalogue)
    (folder / "catalogue-receipt.json").write_text(json.dumps(index, indent=2) + "\n")
    if load_frozen(folder)[1] != vectors:
        raise ValueError("Round-trip verification failed")
    (folder / "rankings.html").write_text(render_rankings(folder), encoding="utf-8")


def release(event, docs):
    targets = locations(docs, event)
    if any(p.exists() or p.is_symlink() for p in targets):
        raise FileExistsError(f"GW{event} already exists. Preserve prior releases.")
    store = Store()
    data = Provider(store).refresh(force=True)
    boot = store.snapshot(data["bootstrap_snapshot_id"])["raw"]
    fx = store.snapshot(data["fixture_snapshot_id"])["raw"]
    b = json.loads(boot)
    validate_origin(b, event)
    players = [Player.model_validate(p) for p in data["players"]]
    fixtures = [Fixture.model_validate(f) for f in data["fixtures"]]
    _, _, totals = forecast_totals(
        players,
        fixtures,
        data["snapshot_id"],
        data["source_cutoff"],
        "live",
        event,
        b["elements"],
        "enriched",
        False,
    )
    identifier = freeze(store, data, totals, players)
    benchmark = checked_benchmark(store, identifier)
    with TemporaryDirectory(dir=docs) as tmp:
        work = Path(tmp)
        write_verified(work, benchmark, boot, fx)
        validate_origin(b, event)
        for src, dst in zip(locations(work, event), targets, strict=True):
            dst.parent.mkdir(parents=True, exist_ok=True)
            if src.is_dir():
                src.rename(dst)
            else:
                with dst.open("xb") as output:
                    output.write(src.read_bytes())
    print(
        f"GW{event} · {len(players)} players · {len(totals)} forecasts · {identifier}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--event", type=int, required=True)
    args = parser.parse_args()
    release(args.event, ROOT / "docs")
