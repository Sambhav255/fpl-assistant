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
