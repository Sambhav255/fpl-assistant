"""Fit a position-aware challenger on a pinned deadline panel and score chronological folds."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from fpl_app.features.pipeline import utc
from fpl_app.storage import Store
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


def matrix(elements, event):
    position = np.array([p["element_type"] for p in elements])
    base = np.array(
        [
            [
                float(p["ep_next"]),
                p["total_points"] / (event - 1),
                p["minutes"] / (90 * (event - 1)),
                float(p["form"]),
            ]
            for p in elements
        ]
    )
    roles = np.column_stack([position == pos for pos in (1, 2, 3)])
    return np.column_stack([base, roles, *(base * role[:, None] for role in roles.T)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--target-bootstrap", required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    store = Store()

    def snapshot(identifier, resource):
        row = store.snapshot(identifier)
        if (
            row["resource"] != resource
            or row["validation_status"] != "valid"
            or hashlib.sha256(row["raw"]).hexdigest() != row["payload_sha256"]
        ):
            raise ValueError("Invalid source snapshot")
        return row, json.loads(row["raw"])

    target, boot = snapshot(args.target_bootstrap, "bootstrap-static/")
    target_event = next(e["id"] for e in boot["events"] if e["is_next"])
    chronology = sorted(int(e) for e in manifest["outcomes"])
    finalized = {
        e["id"] for e in boot["events"] if e.get("finished") and e.get("data_checked")
    }
    if not set(chronology) <= finalized or len(chronology) < 3:
        raise ValueError("At least three finalized training events required")
    if target_event <= max(chronology):
        raise ValueError("Target must follow training")
    train_x, train_y, scores = [], [], []
    penalties = (10, 100, 1000)
    validation = {alpha: [] for alpha in penalties}
    for event in [*chronology, target_event]:
        forecast = event == target_event
        if not forecast:
            source, boot = snapshot(
                manifest["bootstrap"][str(event)], "bootstrap-static/"
            )
        else:
            source, boot = snapshot(args.target_bootstrap, "bootstrap-static/")
        upcoming = next(e for e in boot["events"] if e["is_next"])
        if upcoming["id"] != event or utc(source["available_at"]) >= utc(
            upcoming["deadline_time"]
        ):
            raise ValueError("Features must precede target deadline")
        players = boot["elements"]
        x = matrix(players, event)
        if not forecast:
            _, live = snapshot(manifest["outcomes"][str(event)], f"event/{event}/live/")
            by_id = {p["id"]: p["stats"]["total_points"] for p in live["elements"]}
            y = np.array([by_id[p["id"]] for p in players])
        if len(train_x) >= 2:
            alpha = (
                min(penalties, key=lambda a: sum(validation[a]))
                if validation[10]
                else 100
            )
            xs = np.concatenate(train_x)
            scaler = StandardScaler().fit(xs)
            normalized = scaler.transform(xs)
            for penalty in penalties:
                model = Ridge(alpha=penalty).fit(normalized, np.concatenate(train_y))
                prediction = model.predict(scaler.transform(x))
                prediction[
                    [p["chance_of_playing_next_round"] == 0 for p in players]
                ] = 0
                if not forecast:
                    errors = prediction - y
                    validation[penalty].append(float(errors @ errors))
                    if penalty == alpha:
                        scores.append(
                            {
                                "event": event,
                                "alpha": alpha,
                                "n": len(y),
                                "mae": np.abs(errors).mean(),
                                "rmse": np.mean(errors**2) ** 0.5,
                            }
                        )
                elif penalty == alpha:
                    args.output.mkdir(parents=True, exist_ok=False)
                    with (args.output / "forecast.csv").open("x") as stream:
                        writer = csv.writer(stream)
                        writer.writerow(["event", "player_id", "expected_points"])
                        writer.writerows(
                            (event, p["id"], v)
                            for p, v in zip(players, prediction, strict=True)
                        )
                    receipt = {
                        "training_events": chronology,
                        "alpha": alpha,
                        "folds": scores,
                        "sources": manifest["outcomes"],
                        "training_bootstrap": {
                            str(e): manifest["bootstrap"][str(e)] for e in chronology
                        },
                        "target_snapshot": target["id"],
                        "deadline": upcoming["deadline_time"],
                        "coefficients": model.coef_.tolist(),
                        "intercept": model.intercept_,
                        "mean": scaler.mean_.tolist(),
                        "scale": scaler.scale_.tolist(),
                        "forecast_sha256": hashlib.sha256(
                            (args.output / "forecast.csv").read_bytes()
                        ).hexdigest(),
                    }
                    (args.output / "fit.json").write_text(
                        json.dumps(receipt, indent=2) + "\n"
                    )
        if not forecast:
            train_x.append(x)
            train_y.append(y)


if __name__ == "__main__":
    main()
