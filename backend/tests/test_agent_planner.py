import json
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest

from fpl_app.agent.cli import SaleConfirmation, Squad, render, run, save_squad, uploaded
from fpl_app.agent.models import features, predict
from fpl_app.providers import demo
from fpl_app.storage import Store


def test_uploaded_squad_runs_real_fits_and_preserves_unknown_finances(tmp_path):
    store = Store("sqlite:///:memory:")
    state = demo(store)
    ids = [p.player_id for p in state.picks]
    path = tmp_path / "team.json"
    path.write_text(json.dumps({"player_ids": ids, "season": state.season, "gameweek": 8}))
    report = run(Namespace(demo=True, squad=path, team=None, model="extra_trees", freeze=False))
    assert report["transfer_analysis"] is False
    assert "Current lineup:" in render(report)
    assert "Suggested" not in render(report)
    assert report["keep_net"] is None and report["plan"]["net_points"] is None
    roles = report["lineup_roles"]
    assert len(roles["outfield_bench"]) == 3
    assert roles["reserve_goalkeeper"] not in roles["outfield_bench"]
    assert len(report["readiness"]["missing_selling_prices"]) == 15
    assert report["plan"]["actions"] == []
    assert "bank_units" in report["missing"]
    assert len(report["lineups"]) == 10
    votes = report["fitted_model_captains"]
    learned = set(report["lineups"]) - {"baseline", "official", "equal_mean"}
    assert sorted(m for vote in votes for m in vote["models"]) == sorted(learned)
    for vote in votes:
        assert all(report["lineups"][m]["captain"] == vote["player_id"] for m in vote["models"])
    assert set(report["plan"]["lineup"]["starters"]) == set(
        report["lineups"]["extra_trees"]["starters"]
    )
    for player in report["players"]:
        points = player["points"]
        learned = [v for k, v in points.items() if k not in {"equal_mean", "official", "baseline"}]
        assert len(learned) == 7
        assert np.mean(learned) == pytest.approx(points["equal_mean"], abs=0.001)


def test_confirmed_upload_compares_a_transfer(tmp_path):
    store = Store("sqlite:///:memory:")
    state = demo(store)
    prices = {
        str(p.player_id): {
            "market_price_units": p.selling_price_units,
            "selling_price_units": p.selling_price_units,
        }
        for p in state.picks
        if p.selling_price_units is not None
    }
    path = tmp_path / "team.json"
    path.write_text(
        json.dumps(
            {
                "player_ids": [p.player_id for p in state.picks],
                "season": state.season,
                "gameweek": 8,
                "bank_units": 100,
                "free_transfers_at_event_start": 2,
                "transfers_made_this_event": 0,
                "confirmed_hit_points": 0,
                "current_chip": "none",
                "selling_prices": prices,
            }
        )
    )
    report = run(Namespace(demo=True, squad=path, team=None, model="enriched", freeze=False))
    assert report["transfer_analysis"] is True
    assert "projected net points" in render(report)
    assert report["missing"] == []
    assert report["plan"]["actions"]
    assert report["plan"]["net_points"] > report["keep_net"]


def test_stale_gameweek_and_invalid_selling_price_rejected():
    store = Store("sqlite:///:memory:")
    state = demo(store)
    data = store.get("dataset", state.snapshot_id)
    squad = Squad(season=state.season, gameweek=7, player_ids=[p.player_id for p in state.picks])
    with pytest.raises(ValueError, match="current season and gameweek"):
        uploaded(squad, data)
    squad.gameweek = 8
    squad.selling_prices[str(squad.player_ids[0])] = SaleConfirmation(
        market_price_units=50, selling_price_units=999
    )
    with pytest.raises(ValueError, match="confirmed market range"):
        uploaded(squad, data)


def test_released_ridges_reproduce_frozen_real_player():
    # Public GW13 pre-deadline feature vector. Independent reference is the historical CSV.
    from fpl_app.agent.models import FEATURES

    fixture = json.loads((Path(__file__).with_name("agent_golden.json")).read_text())
    assert len(FEATURES) == 13
    result = predict(features([fixture["element"]], 13))
    for name in ("calibrated", "enriched"):
        assert result[name][0] == pytest.approx(fixture[name], abs=1e-9)


def test_missing_official_expected_points_produces_an_actionable_error():
    fixture = json.loads((Path(__file__).with_name("agent_golden.json")).read_text())
    player = {**fixture["element"], "id": 19, "ep_next": None}
    with pytest.raises(ValueError, match="deadline features for player 19"):
        features([player], 14)


@pytest.mark.parametrize("market_change", [-2, 2])
def test_saved_prices_require_reconfirmation_after_market_change(tmp_path, market_change):
    from fpl_app.contracts import Player
    from fpl_app.domain import readiness

    store = Store("sqlite:///:memory:")
    state = demo(store)
    data = store.get("dataset", state.snapshot_id)
    path = tmp_path / "private" / "squad.json"
    save_squad(path, state, data)
    squad = Squad.model_validate_json(path.read_bytes())

    def ready():
        return readiness(uploaded(squad, data), [Player.model_validate(p) for p in data["players"]])

    assert ready()["transfers_ready"]
    first = squad.player_ids[0]
    player = next(p for p in data["players"] if p["player_id"] == first)
    player["market_price_units"] += market_change
    assert ready()["lineup_ready"] and not ready()["transfers_ready"]
    squad.selling_prices[str(first)] = player["market_price_units"]
    assert not ready()["transfers_ready"]  # legacy file without observed market
    with pytest.raises(FileExistsError):
        save_squad(path, state, data)


def test_no_input_is_nonblocking_and_does_not_forecast(monkeypatch, capsys):
    from fpl_app.agent.cli import main

    monkeypatch.setattr("sys.argv", ["fpl-assistant", "--json"])
    monkeypatch.setattr("fpl_app.agent.cli.run", lambda *_: pytest.fail("unexpected forecast"))
    main()
    assert json.loads(capsys.readouterr().out)["status"] == "missing_input"


def test_public_free_hit_draft_requires_permanent_ownership(tmp_path):
    store = Store("sqlite:///:memory:")
    state = demo(store)
    state.public_source_event = 7
    state.previous_free_hit_event = 7
    path = tmp_path / "draft.json"
    save_squad(path, state, store.get("dataset", state.snapshot_id))
    args = Namespace(demo=True, squad=path, team=None, model="enriched", freeze=False)
    blocked = run(args)
    assert blocked["missing"] == ["Confirm current permanent squad after Free Hit"]
    assert blocked["keep_net"] is None
    draft = json.loads(path.read_text())
    draft["ownership_confirmed"] = True
    path.write_text(json.dumps(draft))
    assert run(args)["transfer_analysis"]


def test_consumed_free_transfer_selects_keep(tmp_path):
    store = Store("sqlite:///:memory:")
    state = demo(store)
    state.transfers_made_this_event = state.free_transfers_at_event_start
    path = tmp_path / "hold.json"
    save_squad(path, state, store.get("dataset", state.snapshot_id))
    report = run(Namespace(demo=True, squad=path, team=None, model="enriched", freeze=False))
    assert report["transfer_analysis"]
    assert report["plan"]["actions"] == []
    assert report["plan"]["delta_to_baseline"] == 0
    assert report["plan"]["net_points"] == report["keep_net"]


def test_all_model_report_runs_once_and_honors_limits(tmp_path, monkeypatch, capsys):
    from fpl_app.agent import cli

    original = cli.predict
    calls = []

    def counted(matrix):
        calls.append(len(matrix))
        return original(matrix)

    monkeypatch.setattr(cli, "predict", counted)
    output = tmp_path / "ignored" / "comparison.json"
    argv = [
        "fpl-assistant",
        "--demo",
        "--all-models",
        "--max-transfers",
        "1",
        "--max-hit-points",
        "0",
        "--output",
        str(output),
        "--json",
    ]
    monkeypatch.setattr("sys.argv", argv)
    cli.main()
    report = json.loads(capsys.readouterr().out)
    assert report == json.loads(output.read_text())
    assert output.stat().st_mode & 0o777 == 0o600
    assert len(calls) == 1
    assert report["transfer_status"] == "ready"
    assert len(report["comparisons"]) == len(report["lineups"]) == 12
    assert report["forecast_training_through"]["enriched"] == 12
    assert report["forecast_training_through"]["expanded_refit"] == 13
    assert report["forecast_training_through"]["official"] is None
    assert set(report["transfer_agreement"]["eligible_models"]) == set(cli.STANDARD_FITS)
    assert report["comparisons"]["enriched"]["plan"] == report["plan"]
    for comparison in report["comparisons"].values():
        plan = comparison["plan"]
        assert len(plan["actions"]) <= 1
        assert plan["incremental_hits"] == 0
        assert plan["net_points"] - comparison["keep_net"] == pytest.approx(
            plan["delta_to_baseline"]
        )
        assert plan == comparison["free_move"]["plan"]
        assert len(comparison["lineup_roles"]["outfield_bench"]) == 3
    for sale in report["transfer_agreement"]["sales"]:
        assert sale["count"] == sum(
            any(a["out"] == sale["out"] for a in report["comparisons"][m]["plan"]["actions"])
            for m in cli.STANDARD_FITS
        )
    original_bytes = output.read_bytes()
    with pytest.raises(SystemExit, match="2"):
        cli.main()
    assert output.read_bytes() == original_bytes
    assert len(calls) == 1


def test_screenshot_observations_do_not_fill_ledger(tmp_path):
    store = Store("sqlite:///:memory:")
    state = demo(store)
    path = tmp_path / "team.json"
    save_squad(path, state, store.get("dataset", state.snapshot_id))
    draft = json.loads(path.read_bytes())
    draft["transfer_screen"] = {"free_transfers_remaining": 1, "staged_hit_points": 0}
    ledger = ("free_transfers_at_event_start", "transfers_made_this_event", "confirmed_hit_points")
    opening, made, committed = (draft.pop(key) for key in ledger)
    path.write_text(json.dumps(draft))
    args = Namespace(demo=True, squad=path, team=None, model="enriched", freeze=False)
    report = run(args)
    assert report["transfer_screen"] == draft["transfer_screen"]
    assert all(key in report["missing"] for key in ledger)
    assert {report["financial_provenance"][key] for key in ledger} == {"unknown"}
    assert report["transfer_status"] == "blocked"

    draft.update(
        free_transfers_at_event_start=opening,
        transfers_made_this_event=made,
        confirmed_hit_points=committed,
        financial_sources={"transfers_made_this_event": "assumed"},
    )
    path.write_text(json.dumps(draft))
    assert run(args)["transfer_status"] == "blocked"
    args.allow_assumptions = True
    report = run(args)
    assert report["transfer_status"] == "conditional"
    assert report["financial_provenance"]["transfers_made_this_event"] == "assumed"
    assert report["plan"]["incremental_hits"] == 0
    draft["ownership_confirmed"] = False
    path.write_text(json.dumps(draft))
    assert run(args)["transfer_status"] == "blocked"


def test_agreement_excludes_challengers_and_derived_forecasts():
    from fpl_app.agent.cli import transfer_agreement
    from fpl_app.agent.models import STANDARD_FITS

    sellers = {"calibrated", "enriched", "catboost", "catboost_recency"}
    methods = (*STANDARD_FITS, "expanded_refit", "position_ridge", "official", "equal_mean")
    comparisons = {
        method: {
            "plan": {
                "actions": [{"out": 1, "in": 2}]
                if method not in STANDARD_FITS or method in sellers
                else [],
                "solver": {"status": "feasible_heuristic"},
            }
        }
        for method in methods
    }
    agreement = transfer_agreement(comparisons, {1: "Owned", 2: "Target"})
    assert set(agreement["eligible_models"]) == set(STANDARD_FITS)
    assert agreement["sales"][0]["count"] == agreement["pairs"][0]["count"] == 4
    assert set(agreement["sales"][0]["models"]) == sellers


def test_live_provenance_and_committed_hits_are_preserved(tmp_path):
    from fpl_app.agent.cli import analyse, synthetic_elements

    store = Store("sqlite:///:memory:")
    state = demo(store)
    data = {**store.get("dataset", state.snapshot_id), "data_mode": "live"}
    state.data_mode = "live"
    path = tmp_path / "scenario.json"
    save_squad(path, state, data)
    draft = json.loads(path.read_bytes())
    draft.update(
        transfers_made_this_event=2,
        free_transfers_at_event_start=1,
        confirmed_hit_points=4,
        transfer_screen={"free_transfers_remaining": 0, "staged_hit_points": 0},
        financial_sources={
            "bank_units": "observed",
            "free_transfers_at_event_start": "user_confirmed",
            "transfers_made_this_event": "user_confirmed",
            "confirmed_hit_points": "user_confirmed",
            "current_chip": "user_confirmed",
        },
    )
    for entry in draft["selling_prices"].values():
        entry["source"] = "observed"
    squad = Squad.model_validate(draft)
    report = analyse(
        uploaded(squad, data),
        data,
        synthetic_elements(data["players"], state.next_event),
        "enriched",
        squad=squad,
    )
    assert report["transfer_status"] == "ready"
    assert report["financial_provenance"]["bank_units"] == "observed"
    assert set(report["selling_price_provenance"].values()) == {"observed"}
    assert report["plan"]["total_hits"] == 4
    assert report["plan"]["incremental_hits"] == 0
    assert report["plan"]["actions"] == []
    assert report["free_move"]["plan"]["total_hits"] == 4
    assert report["keep_net"] == report["plan"]["gross_points"] - 4
