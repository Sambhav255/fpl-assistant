"""Refit portable estimators from a manifest of verified pre-deadline FPL snapshots."""

import argparse
import csv
import hashlib
import json
import sqlite3
from pathlib import Path

import numpy as np
from fpl_app.agent.models import ASSETS, FEATURES, features, forest_predict
from fpl_app.features.pipeline import utc
from fpl_app.models.weekly_tournament import _point_model
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

PARAMS = {"trees": 48, "iterations": 80, "seed": 43}


def export_forest(name, fitted):
    if name == "extra_trees":

        def branch(t, i):
            if t.children_left[i] == -1:
                return float(t.value[i].item()) / len(fitted.estimators_)
            return [
                int(t.feature[i]),
                float(t.threshold[i]),
                branch(t, t.children_left[i]),
                branch(t, t.children_right[i]),
            ]

        return {"bias": 0, "trees": [branch(t.tree_, 0) for t in fitted.estimators_]}
    if name == "hist_gradient":

        def hist(nodes, i):
            n = nodes[i]
            if n["is_leaf"]:
                return float(n["value"])
            return [
                int(n["feature_idx"]),
                float(n["num_threshold"]),
                hist(nodes, n["left"]),
                hist(nodes, n["right"]),
            ]

        return {
            "bias": fitted._baseline_prediction.item(),
            "trees": [hist(t[0].nodes, 0) for t in fitted._predictors],
        }

    def lgb(node):
        if "leaf_value" in node:
            return node["leaf_value"]
        assert node["decision_type"] == "<="
        return [
            node["split_feature"],
            node["threshold"],
            lgb(node["left_child"]),
            lgb(node["right_child"]),
        ]

    return {
        "bias": 0,
        "trees": [lgb(t["tree_structure"]) for t in fitted.booster_.dump_model()["tree_info"]],
    }


def fit(train, target, events, test, output, ridge_challenger=False, expanded_only=False):
    weights = {"features": FEATURES, "ridge": {}, "forests": {}}
    predictions = {}
    specifications = [("calibrated", 2), ("enriched", len(FEATURES))]
    if expanded_only:
        specifications = [("enriched", len(FEATURES))]
    if ridge_challenger:
        specifications.append(("enriched_recency", len(FEATURES)))
    for name, count in specifications:
        x = train[:, :count]
        scale = StandardScaler().fit(x)
        sample_weight = 0.85 ** (events.max() - events) if name == "enriched_recency" else None
        if sample_weight is not None:
            # Preserve total weight so the penalty stays comparable across fits.
            sample_weight = sample_weight / sample_weight.mean()
        model = Ridge(alpha=100).fit(scale.transform(x), target, sample_weight=sample_weight)
        coef = model.coef_ / scale.scale_
        bias = model.intercept_ - scale.mean_ @ coef
        weights["ridge"][name] = {"coef": coef.tolist(), "intercept": bias}
        predictions[name] = test[:, :count] @ coef + bias
    if ridge_challenger:
        if output:
            (output / "challenger.json").write_text(
                json.dumps(weights["ridge"]["enriched_recency"]) + "\n"
            )
        return predictions
    if expanded_only:
        return predictions, weights["ridge"]["enriched"]
    for name in (
        "catboost",
        "catboost_recency",
        "extra_trees",
        "hist_gradient",
        "lightgbm",
    ):
        model = _point_model(name, PARAMS)
        kwargs = (
            {"sample_weight": 0.85 ** (events.max() - events)} if name == "catboost_recency" else {}
        )
        model.fit(train, target, **kwargs)
        expected = model.predict(test)
        if name.startswith("catboost"):
            if output:
                path = output / (name + ".json")
                model.save_model(str(path), format="json")
                compact = json.loads(path.read_text())
                compact.pop("model_info", None)
                path.write_text(json.dumps(compact, separators=(",", ":")) + "\n")
        else:
            exported = export_forest(name, model)
            weights["forests"][name] = exported
            np.testing.assert_allclose(
                forest_predict(
                    exported, test.astype(np.float32) if name == "extra_trees" else test
                ),
                expected,
                atol=1e-8,
            )
        predictions[name] = expected
    predictions["equal_mean"] = np.mean(list(predictions.values()), axis=0)
    if output:
        (output / "fits.json").write_text(json.dumps(weights, separators=(",", ":")) + "\n")
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--expanded-refit",
        action="store_true",
        help="Export an expanded ridge challenger with finality evidence",
    )
    modes.add_argument(
        "--ridge-challenger",
        action="store_true",
        help="Evaluate a recency-weighted ridge alongside the original ridges; writes research outputs only",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    sources = json.loads(args.manifest.read_text())
    db = sqlite3.connect(args.database.resolve().as_uri() + "?mode=ro", uri=True)
    hashes = {}

    def load(snapshot, resource):
        row = db.execute(
            "SELECT raw,payload_sha256,available_at FROM source_snapshots "
            "WHERE id=? AND resource=? AND validation_status='valid'",
            (snapshot, resource),
        ).fetchone()
        if row is None or hashlib.sha256(row[0]).hexdigest() != row[1]:
            raise ValueError("Missing or changed official source")
        hashes[snapshot] = row[1]
        return json.loads(row[0]), utc(row[2])

    if args.expanded_refit:
        final_event = max(map(int, sources["outcomes"]))
        final_boot, final_stamp = load(sources["finality"]["bootstrap"], "bootstrap-static/")
        final_fixtures, fixtures_stamp = load(sources["finality"]["fixtures"], "fixtures/")
        event_status = next(e for e in final_boot["events"] if e["id"] == final_event)
        matches = [f for f in final_fixtures if f["event"] == final_event]
        if not (
            event_status["finished"]
            and event_status["data_checked"]
            and matches
            and all(f["finished"] for f in matches)
        ):
            raise ValueError("Latest training event is not officially final")

    latest_label_stamp = None
    panels = []
    scores = []
    for event in sorted(map(int, sources["bootstrap"])):
        boot, stamp = load(sources["bootstrap"][str(event)], "bootstrap-static/")
        upcoming = next(e for e in boot["events"] if e["is_next"])
        assert upcoming["id"] == event and stamp < utc(upcoming["deadline_time"])
        elements = boot["elements"]
        x = features(elements, event)
        final = str(event) not in sources["outcomes"]
        if len(panels) >= 2:
            train, labels, events = (np.concatenate(a) for a in zip(*panels))
            preds = fit(
                train,
                labels,
                events,
                x,
                args.output if final else None,
                args.ridge_challenger,
                args.expanded_refit,
            )
            if args.expanded_refit:
                preds, expanded = preds
        if final:
            assert event == max(map(int, sources["bootstrap"]))
            if args.expanded_refit and (latest_label_stamp is None or latest_label_stamp >= stamp):
                raise ValueError("Refit target snapshot must follow final training outcomes")
            break
        outcome, label_stamp = load(sources["outcomes"][str(event)], f"event/{event}/live/")
        if args.expanded_refit and event == final_event:
            if (
                not utc(upcoming["deadline_time"])
                < min(final_stamp, fixtures_stamp)
                <= max(final_stamp, fixtures_stamp)
                <= label_stamp
            ):
                raise ValueError("Latest outcome must follow official finality evidence")
            latest_label_stamp = label_stamp
        actual = {p["id"]: p["stats"]["total_points"] for p in outcome["elements"]}
        y = np.array([actual[p["id"]] for p in elements])
        if len(panels) >= 2:
            zero = [p["chance_of_playing_next_round"] == 0 for p in elements]
            preds = {k: np.where(zero, 0, v) for k, v in preds.items()}
            preds["official"] = x[:, 0]
            for cohort, mask in [
                ("all", np.ones(len(y), bool)),
                ("regulars", x[:, 2] >= 60),
            ]:
                for method, values in preds.items():
                    err = values[mask] - y[mask]
                    scores.append(
                        {
                            "event": event,
                            "cohort": cohort,
                            "method": method,
                            "n": len(err),
                            "rmse": np.sqrt(np.mean(err**2)),
                            "mae": np.abs(err).mean(),
                            "top10_actual_mean": y[mask][
                                np.argsort(-values[mask], kind="stable")[:10]
                            ].mean(),
                        }
                    )
        panels.append((x, y, np.full(len(y), event)))
    with (args.output / "scores.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(scores[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(scores)
    if args.expanded_refit:
        target_fixtures, target_fixtures_stamp = load(sources["fixtures"], "fixtures/")
        deadline = utc(upcoming["deadline_time"])
        if target_fixtures_stamp >= deadline:
            raise ValueError("Refit target fixtures must be captured before deadline")
        target_clubs = {
            f[key] for f in target_fixtures if f["event"] == event for key in ("team_h", "team_a")
        }
        if not target_clubs:
            raise ValueError("Refit target requires a fixture schedule")
        artifact = {
            "season": "2026/27",
            "trained_through": final_event,
            "training_events": sorted(map(int, sources["outcomes"])),
            "training_rows": sum(len(panel[0]) for panel in panels),
            "features": FEATURES,
            "ridge_alpha": 100,
            "source_sha256": hashes,
            **expanded,
        }
        artifact_path = args.output / "expanded_refit.json"
        artifact_path.write_text(json.dumps(artifact, indent=2) + "\n")

        # Compare with the deployed weights on exactly the same target inputs.
        released_path = ASSETS / "fits.json"
        released = json.loads(released_path.read_text())["ridge"]["enriched"]
        original = x @ released["coef"] + released["intercept"]
        refreshed = preds["enriched"]
        forecast_path = args.output / "target.csv"
        with forecast_path.open("w") as output:
            writer = csv.writer(output, lineterminator="\n")
            writer.writerow(("player_id", "enriched", "expanded_refit", "official"))
            for i, player in enumerate(elements):
                has_fixture = player["team"] in target_clubs
                playable = has_fixture and player["chance_of_playing_next_round"] != 0
                writer.writerow(
                    (
                        player["id"],
                        f"{original[i] if playable else 0:.12f}",
                        f"{refreshed[i] if playable else 0:.12f}",
                        f"{x[i, 0] if has_fixture else 0:.12f}",
                    )
                )
        receipt = {
            "season": artifact["season"],
            "gameweek": event,
            "deadline": deadline.isoformat(),
            "source_cutoff": max(stamp, target_fixtures_stamp).isoformat(),
            "bootstrap_sha256": hashes[sources["bootstrap"][str(event)]],
            "fixtures_sha256": hashes[sources["fixtures"]],
            "forecast_sha256": hashlib.sha256(forecast_path.read_bytes()).hexdigest(),
            "weights_sha256": {
                path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                for path in (artifact_path, released_path)
            },
            "player_count": len(elements),
        }
        (args.output / "target-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
        return
    (args.output / "training.json").write_text(
        json.dumps(
            {
                "season": "2026/27",
                "trained_through": 12,
                "events": sorted(map(int, sources["outcomes"])),
                "source_sha256": hashes,
                "parameters": {"ridge_alpha": 100, "recency_decay": 0.85}
                if args.ridge_challenger
                else PARAMS,
                "rows": sum(len(p[0]) for p in panels),
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
