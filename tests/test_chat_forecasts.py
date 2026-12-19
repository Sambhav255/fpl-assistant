"""Keep the browser-readable release consistent with the immutable forecasts."""

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import pytest
from fpl_app.agent.cli import main
from fpl_app.agent.frozen import load_frozen

ROOT = Path(__file__).resolve().parents[1] / "docs"
FROZEN = ROOT / "forecasts/gw14"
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


@pytest.mark.parametrize("event", [14, 16])
def test_chat_sheets_match_every_frozen_forecast(event):
    folder = ROOT / f"forecasts/gw{event}"
    forecast = ROOT / f"evaluation/gw{event}-forecasts.csv"
    receipt = json.loads((ROOT / f"evaluation/gw{event}-receipt.json").read_text())
    assert hashlib.sha256(forecast.read_bytes()).hexdigest() == receipt["csv_sha256"]
    with forecast.open() as stream:
        expected = {row["player_id"]: row for row in csv.DictReader(stream)}
    catalogue, _, _ = load_frozen(folder)
    players = {str(row["player_id"]): row for row in catalogue["players"]}
    seen = set()
    for position, role in enumerate(
        ("goalkeepers", "defenders", "midfielders", "forwards"), 1
    ):
        sheet = (folder / f"{role}.md").read_text()
        assert receipt["deadline"] in sheet and receipt["published_at"] in sheet
        table = [line for line in sheet.splitlines() if line.startswith("| ")]
        for line in table[2:]:
            name, club, pid, *values, price, opponents, status, chance = [
                item.strip() for item in line.strip("|").split("|")
            ]
            player = players[pid]
            assert (name, club, position) == (
                player["name"],
                player["club_code"],
                player["position"],
            )
            assert pid not in seen
            seen.add(pid)
            assert values == [
                format(float(expected[pid][key]), ".2f") for key in COLUMNS
            ]
            assert price == f"£{player['market_price_units'] / 10:.1f}m"
            assert opponents == (
                ", ".join(f"{m['club']} ({m['venue']})" for m in player["opponents"])
                or "Blank"
            )
            assert status == player["status"]
            raw_chance = player["chance_of_playing_next_round"]
            assert chance == ("—" if raw_chance is None else f"{raw_chance}%")
    assert seen == expected.keys()


def test_frozen_cli_selects_legal_lineup_without_provider_or_solver(
    tmp_path, monkeypatch, capsys
):
    def disallowed(*args, **kwargs):
        pytest.fail(
            "Frozen lineup must use only the published forecast and supplied squad"
        )

    monkeypatch.setattr("fpl_app.agent.cli.Store", disallowed)
    monkeypatch.setattr("fpl_app.agent.cli.predict", disallowed)
    monkeypatch.setattr("fpl_app.agent.cli.recommend", disallowed)
    argv = ["fpl-assistant", "--frozen", str(FROZEN)]
    monkeypatch.setattr("sys.argv", [*argv, "--catalogue"])
    main()
    catalogue = json.loads(capsys.readouterr().out)
    assert catalogue["source"] == "frozen"
    assert len(catalogue["players"]) == 677
    clubs = Counter()
    picks = {}
    for position, count in enumerate((2, 5, 5, 3), 1):
        for player in catalogue["players"]:
            if player["position"] != position or clubs[player["club"]] == 3:
                continue
            clubs[player["club"]] += 1
            picks[player["player_id"]] = player
            count -= 1
            if count == 0:
                break
        assert count == 0
    squad = tmp_path / "squad.json"
    draft = {
        "season": catalogue["season"],
        "gameweek": catalogue["gameweek"],
        "player_ids": list(picks),
        "bank_units": 100,
        "free_transfers_at_event_start": 5,
        "transfers_made_this_event": 0,
        "confirmed_hit_points": 0,
        "current_chip": "none",
        "selling_prices": {
            str(pid): {
                "market_price_units": p["market_price_units"],
                "selling_price_units": p["market_price_units"],
            }
            for pid, p in picks.items()
        },
    }
    squad.write_text(json.dumps(draft))
    monkeypatch.setattr("sys.argv", [*argv, "--squad", str(squad), "--json"])
    main()
    report = json.loads(capsys.readouterr().out)
    assert report["transfer_analysis"] is False
    assert report["plan"]["actions"] == [] and report["plan"]["net_points"] is None
    lineup = report["plan"]["lineup"]
    assert len(lineup["starters"]) == 11 and len(lineup["bench"]) == 4
    assert set(lineup["starters"] + lineup["bench"]) == set(picks)
    assert picks[lineup["bench"][0]]["position"] == 1
    assert lineup["captain"] != lineup["vice_captain"]
    assert {lineup["captain"], lineup["vice_captain"]} <= set(lineup["starters"])
    _, forecasts, _ = load_frozen(FROZEN)
    means = forecasts["enriched"]
    expected = sum(means[i] for i in lineup["starters"]) + means[lineup["captain"]]
    assert lineup["expected_points"] == pytest.approx(expected)
    assert len(report["lineups"]) == 10

    squad.write_text(json.dumps({**draft, "gameweek": 15}))
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
    assert "current season and gameweek" in capsys.readouterr().err


def test_frozen_loader_refuses_changed_catalogue(tmp_path):
    for name in ("catalogue.json", "catalogue-receipt.json"):
        (tmp_path / name).write_bytes((FROZEN / name).read_bytes())
    with (tmp_path / "catalogue.json").open("ab") as stream:
        stream.write(b" ")
    with pytest.raises(ValueError, match="catalogue checksum mismatch"):
        load_frozen(tmp_path)
