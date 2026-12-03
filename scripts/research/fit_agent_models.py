"""Refit portable estimators from a manifest of verified pre-deadline FPL snapshots."""

import argparse
import csv
import hashlib
import json
import sqlite3
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from fpl_app.agent.models import FEATURES, features, forest_predict
from fpl_app.features.pipeline import utc
from fpl_app.models.weekly_tournament import _point_model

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


def fit(train, target, events, test, output, ridge_challenger=False):
    weights = {"features": FEATURES, "ridge": {}, "forests": {}}
    predictions = {}
    specifications = [("calibrated", 2), ("enriched", len(FEATURES))]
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
    parser.add_argument(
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
                train, labels, events, x, args.output if final else None, args.ridge_challenger
            )
        if final:
            assert event == max(map(int, sources["bootstrap"]))
            break
        outcome, _ = load(sources["outcomes"][str(event)], f"event/{event}/live/")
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
                        dict(
                            event=event,
                            cohort=cohort,
                            method=method,
                            n=len(err),
                            rmse=np.sqrt(np.mean(err**2)),
                            mae=np.abs(err).mean(),
                            top10_actual_mean=y[mask][
                                np.argsort(-values[mask], kind="stable")[:10]
                            ].mean(),
                        )
                    )
        panels.append((x, y, np.full(len(y), event)))
    with (args.output / "scores.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(scores[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(scores)
    (args.output / "training.json").write_text(
        json.dumps(
            dict(
                season="2026/27",
                trained_through=12,
                events=sorted(map(int, sources["outcomes"])),
                source_sha256=hashes,
                parameters={"ridge_alpha": 100, "recency_decay": 0.85}
                if args.ridge_challenger
                else PARAMS,
                rows=sum(len(p[0]) for p in panels),
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
