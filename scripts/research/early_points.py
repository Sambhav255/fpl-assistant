"""Estimate the gameweek after the upcoming one from finalized public player histories."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend/src"))
from fpl_app.features.pipeline import utc
from fpl_app.learning.forecast_benchmark import checked_benchmark, make_benchmark
from fpl_app.providers import Provider
from fpl_app.storage import Store, utcnow

STATS = [
    "minutes",
    "total_points",
    "starts",
    "expected_goals",
    "expected_assists",
    "defensive_contribution",
    "saves",
    "bonus",
]
PARAMS = {
    "iterations": 120,
    "learning_rate": 0.065,
    "depth": 4,
    "random_seed": 43,
    "thread_count": 1,
    "allow_writing_files": False,
    "verbose": False,
}


def panel(history, target):
    """At the GW t-1 deadline we know results only through GW t-2."""
    cutoff = target - 2
    past = history.loc[history.event <= cutoff]
    if (
        set(past.event) != set(range(1, cutoff + 1))
        or past.duplicated(["id", "event"]).any()
    ):
        raise ValueError("Incomplete event sequence or duplicate players")
    if not np.isfinite(past[STATS].to_numpy(float)).all():
        raise ValueError("Missing historical feature")
    current = past.loc[past.event == cutoff].set_index("id").sort_index()
    features = []
    for n in (1, 4, cutoff):
        window = past.loc[past.event > cutoff - n]
        stats = window.groupby("id")[STATS].mean()
        stats["sixty"] = window.minutes.ge(60).groupby(window.id).mean()
        stats["played"] = window.minutes.gt(0).groupby(window.id).mean()
        stats["coverage"] = window.groupby("id").size() / n
        features.append(stats.reindex(current.index))
    frame = pd.concat(
        [
            m.add_prefix(tag)
            for m, tag in zip(features, ("last_", "four_", "season_"), strict=True)
        ],
        axis=1,
    )
    frame["pace"] = past.groupby("id").total_points.sum() / cutoff
    return frame


def fit(history, target):
    pieces = []
    for event in range(5, target - 1):
        features = panel(history, event)
        actual = history.loc[history.event == event].set_index(
            "id", verify_integrity=True
        )
        features["y"] = actual.total_points.reindex(features.index)
        if features.y.isna().any():
            raise ValueError("Unmatched training outcomes")
        pieces.append(features)
    train = pd.concat(pieces)
    y = train.pop("y")
    test = panel(history, target)
    model = CatBoostRegressor(**PARAMS).fit(train, y)
    return (
        pd.DataFrame({"season_pace": test.pace, "early_cat": model.predict(test)}),
        model,
        len(train),
    )


def validate_calendar(boot, fx, target):
    events = {e["id"]: e for e in boot["events"]}
    if not 13 <= target <= 38 or not events[target - 1].get("is_next"):
        raise ValueError("Request the gameweek after the next deadline")
    if utc(events[1]["deadline_time"]).year != 2026 or utc(utcnow()) >= utc(
        events[target - 1]["deadline_time"]
    ):
        raise ValueError("Requires a pre-deadline 2026/27 origin")
    clubs = sorted(t["id"] for t in boot["teams"])
    for t in range(1, target + 1):
        games = [f for f in fx if f.get("event") == t]
        if (
            len(clubs) != 20
            or sorted(c for f in games for c in (f["team_h"], f["team_a"])) != clubs
        ):
            raise ValueError("This experiment requires one match per club per week")
        if t <= target - 2:
            if not (
                events[t]["finished"]
                and events[t]["data_checked"]
                and all(f["finished"] for f in games)
            ):
                raise ValueError("Historical scores still pending")
        elif any(f["started"] or f["finished"] for f in games):
            raise ValueError("Future fixtures have already started")


def run(target, out):
    if out.exists():
        raise FileExistsError(out)
    store = Store()
    provider = Provider(store)
    refs = []

    def fetch(key):
        src = provider.fetch(key, force=True)
        refs.append(
            {k: src[k] for k in ["resource", "id", "payload_sha256", "available_at"]}
        )
        return json.loads(src["raw"])

    b = fetch("bootstrap-static/")
    fx = fetch("fixtures/")
    validate_calendar(b, fx, target)
    records = []
    for t in range(1, target - 1):
        for p in fetch(f"event/{t}/live/")["elements"]:
            records.append(
                {
                    "id": p["id"],
                    "event": t,
                    **{key: float(p["stats"][key]) for key in STATS},
                }
            )
    history = pd.DataFrame(records)
    current = pd.DataFrame(b["elements"]).set_index("id", verify_integrity=True)
    totals = history.groupby("id")[["total_points", "minutes"]].sum()
    if (
        not totals.reindex(current.index, fill_value=0)
        .eq(current[["total_points", "minutes"]])
        .all()
        .all()
    ):
        raise ValueError("Final stats differ from the current snapshot")
    validation = []
    for t in range(target - 6, target - 1):
        forecast, _, _ = fit(history, t)
        truth = (
            history.loc[history.event == t]
            .set_index("id", verify_integrity=True)
            .total_points.reindex(forecast.index)
        )
        if not truth.notna().all():
            raise ValueError("Validation coverage changed")
        for k in forecast:
            error = forecast[k] - truth
            validation.append(
                {
                    "target": t,
                    "model": k,
                    "n": len(error),
                    "mae": error.abs().mean(),
                    "rmse": np.sqrt((error**2).mean()),
                    "bias": error.mean(),
                    "top10": truth.loc[forecast[k].nlargest(10).index].mean(),
                }
            )
    predictions, model, n = fit(history, target)
    if set(predictions.index) != set(current.index):
        raise ValueError(
            "Early forecasts require the exact latest finalized player universe"
        )
    clubs = {x["id"]: x["short_name"] for x in b["teams"]}
    predictions["player"] = current.web_name
    predictions["club"] = current.team.map(clubs)
    predictions["position"] = current.element_type
    forecasts = (
        predictions.rename_axis("player_id")
        .reset_index()
        .sort_values(["early_cat", "player_id"], ascending=[False, True])
    )
    raw = forecasts.to_csv(index=False).encode()
    stamp = utcnow()
    validate_calendar(b, fx, target)
    methods = {
        k: {
            "published_at": stamp,
            "predictions": [
                {"player_id": int(i), "expected_points": float(v)}
                for i, v in predictions[k].items()
            ],
        }
        for k in ("early_cat", "season_pace")
    }
    protocol = {
        "study_id": f"history-only-early-gw{target}-v1",
        "last_final": target - 2,
        "training_rows": n,
        "training_targets": list(range(5, target - 1)),
        "parameters": PARAMS,
        "features": model.feature_names_,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "csv_sha256": hashlib.sha256(raw).hexdigest(),
        "history": refs[2:],
    }
    bench = make_benchmark(
        store,
        refs[0]["id"],
        refs[1]["id"],
        target,
        methods,
        produced_at=stamp,
        protocol=protocol,
    )
    key = bench["benchmark_id"]
    store.put("forecast_benchmark", key, bench, expected=0)
    if checked_benchmark(store, key)["models"] != methods:
        raise ValueError("Stored means differ")
    local = ROOT / "data" / "early" / key
    local.mkdir(parents=True, exist_ok=False)
    model.save_model(str(local / "model.cbm"))
    check = CatBoostRegressor()
    check.load_model(str(local / "model.cbm"))
    np.testing.assert_allclose(
        check.predict(panel(history, target)), predictions.early_cat, rtol=0, atol=1e-10
    )
    out.mkdir(parents=True, exist_ok=False)
    (out / "forecast.csv").write_bytes(raw)
    pd.DataFrame(validation).to_csv(out / "validation.csv", index=False)
    receipt = {
        k: bench[k]
        for k in (
            "event",
            "published_at",
            "deadline",
            "benchmark_id",
            "sources",
            "protocol",
        )
    }
    receipt["origin_deadline"] = next(
        e["deadline_time"] for e in b["events"] if e["is_next"]
    )
    receipt["checkpoint_sha256"] = hashlib.sha256(
        (local / "model.cbm").read_bytes()
    ).hexdigest()
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(target, len(predictions), n, key)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--event", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.event, args.output)
