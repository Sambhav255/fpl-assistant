import json
import sys
from pathlib import Path

import pytest

from fpl_app.agent import cli


def invoke(monkeypatch, capsys, *args):
    monkeypatch.setattr(sys, "argv", ["fpl-assistant", *args])
    cli.main()
    return capsys.readouterr().out


def test_rankings_demo(monkeypatch, capsys):
    args = ["--rankings", "--demo", "--json", "--model", "equal_mean"]
    result = json.loads(
        invoke(
            monkeypatch, capsys, *args, "--position", "fwd", "--max-price", "6.0", "--limit", "1"
        )
    )
    (top,) = result["rankings"]
    assert top["position"] == "FWD" and top["market_price_units"] == 60
    assert top["expected_points"] == top["equal_mean"]
    assert top["model_spread"] > 0 and top["fixture_ids"] == [89]
    assert result["max_price_units"] == 60
    assert json.loads(invoke(monkeypatch, capsys, *args, "--max-price", "0"))["rankings"] == []


@pytest.mark.parametrize(
    "flags",
    [
        "--rankings --limit 0",
        "--rankings --team 123",
        "--rankings --max-price 5.01",
        "--rankings --max-price nan",
        "--rankings --demo --frozen foo",
        "--rankings --freeze",
        "--rankings --max-hit-points 0",
        "--position MID",
        "--rankings --catalogue",
        "--rankings --all-models",
        "--rankings --demo --model unknown",
    ],
)
def test_bad_options(monkeypatch, capsys, flags):
    with pytest.raises(SystemExit) as exc:
        invoke(monkeypatch, capsys, *flags.split())
    assert exc.value.code == 2


def test_frozen(monkeypatch, capsys):
    directory = Path(__file__).resolve().parents[2] / "docs/forecasts/gw14"
    text = invoke(monkeypatch, capsys, "--rankings", "--frozen", str(directory), "--limit", "1")
    assert "GW14 | frozen" in text and "Opponent" in text and "Wirtz" in text


def test_live_synthetic(monkeypatch, capsys):
    def refresh(provider, force):
        assert force
        store = provider.store
        state = cli.demo(store)
        data = store.get("dataset", state.snapshot_id)
        data.update(next_event=15, data_mode="live")
        for row in data["fixtures"]:
            if row["event"] == 8:
                row["event"] = 15
            elif row["event"] == 15:
                row["event"] = None
        boot = {
            "events": [
                {"id": 1, "deadline_time": "2026-08-01T10:00:00Z"},
                {"id": 15, "deadline_time": "2099-12-01T10:00:00Z", "is_next": True},
            ],
            "elements": cli.synthetic_elements(data["players"], 15),
            "teams": [{"id": i, "short_name": f"T{i}"} for i in range(1, 11)],
        }
        data["bootstrap_snapshot_id"] = store.archive(
            json.dumps(boot).encode(), "bootstrap-static/"
        )
        return data

    monkeypatch.setattr(cli.Provider, "refresh", refresh)
    result = json.loads(invoke(monkeypatch, capsys, "--rankings", "--json"))
    assert result["source"] == "live" and result["gameweek"] == 15
    assert len(result["rankings"]) == 20 and result["matched"] == 30
    points = [r["expected_points"] for r in result["rankings"]]
    assert points == sorted(points, reverse=True)
    assert all(r["club_code"] for r in result["rankings"])
    assert all(len(r["opponents"]) == len(r["fixture_ids"]) for r in result["rankings"])
