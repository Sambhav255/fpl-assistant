"""Exercise the standalone public ranking export."""

import json
from pathlib import Path
from runpy import run_path

import pytest
from fpl_app.agent.frozen import load_frozen

ROOT = Path(__file__).resolve().parents[1]
GW14 = ROOT / "docs/forecasts/gw14"
render = run_path(str(ROOT / "scripts/render_rankings.py"))["render_rankings"]


def payload(page):
    return json.loads(page.split('id="release">')[1].split("</script>")[0])


@pytest.mark.parametrize("event", [14, 16])
def test_rankings(event):
    folder = GW14.parent / f"gw{event}"
    catalogue, models, _ = load_frozen(folder)
    page = render(folder)
    if event == 16:
        assert (folder / "rankings.html").read_text() == page
    data = payload(page)
    assert data["event"] == event
    assert {r["id"] for r in data["rows"]} == set(models["enriched"])
    assert data["cutoff"] == catalogue["source_cutoff"]
    assert data["deadline"] == catalogue["deadline"]
    assert [r["scores"]["enriched"] for r in data["rows"]] == sorted(
        models["enriched"].values(), reverse=True
    )
    for r in data["rows"]:
        fits = [
            r["scores"][key]
            for key in (
                "enriched",
                "calibrated",
                "extra_trees",
                "hist_gradient",
                "lightgbm",
                "catboost",
                "catboost_recency",
            )
        ]
        assert r["spread"] == pytest.approx(max(fits) - min(fits))
    assert "https://" not in page


def test_markup_in_name(monkeypatch):
    release = load_frozen(GW14)
    name = "</script><script>alert(1)</script>"
    release[0]["players"][0]["name"] = name
    monkeypatch.setitem(render.__globals__, "load_frozen", lambda _: release)
    page = render(GW14)
    assert name not in page
    assert any(row["name"] == name for row in payload(page)["rows"])
