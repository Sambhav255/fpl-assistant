"""Print a standalone rankings page for a verified public release."""

import argparse
import json
from pathlib import Path

from fpl_app.agent.frozen import load_frozen

LABELS = {
    "enriched": "Expanded ridge",
    "calibrated": "Small ridge",
    "catboost": "CatBoost",
    "catboost_recency": "Recent CatBoost",
    "extra_trees": "Extra Trees",
    "hist_gradient": "Hist. gradient",
    "lightgbm": "LightGBM",
    "equal_mean": "Seven-fit mean",
    "official": "FPL xP",
    "baseline": "Baseline",
}


def render_rankings(directory: Path) -> str:
    catalogue, totals, _ = load_frozen(directory)
    rows = []
    for p in catalogue["players"]:
        scores = {key: totals[key][p["player_id"]] for key in LABELS}
        fits = [
            v
            for k, v in scores.items()
            if k not in {"equal_mean", "official", "baseline"}
        ]
        rows.append(
            {
                "name": p["name"],
                "full": p["full_name"],
                "id": p["player_id"],
                "chance": p["chance_of_playing_next_round"],
                "team": p["club_code"],
                "position": ("GK", "DEF", "MID", "FWD")[p["position"] - 1],
                "price": p["market_price_units"],
                "status": p["status"],
                "fixture": " · ".join(
                    f"{o['club']} ({o['venue']})" for o in p["opponents"]
                )
                or "Blank",
                "scores": scores,
                "spread": max(fits) - min(fits),
            }
        )
    rows.sort(key=lambda r: -r["scores"]["enriched"])
    data = {
        "season": catalogue["season"],
        "event": catalogue["next_event"],
        "cutoff": catalogue["source_cutoff"],
        "deadline": catalogue["deadline"],
        "rows": rows,
        "labels": LABELS,
    }
    return PAGE.replace(
        "__DATA__", json.dumps(data, allow_nan=False).replace("<", r"\u003c")
    )


PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>FPL player rankings</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#f7f8f4;color:#152f2c;font:15px/1.5 system-ui;font-variant-numeric:tabular-nums}
main{max-width:1120px;margin:auto;padding:36px 4%}
header{border-top:5px solid #155f4d;padding-top:14px}
strong{letter-spacing:.08em;text-transform:uppercase;color:#155f4d;font-size:13px}
h1{font-size:clamp(32px,5vw,54px);letter-spacing:-.05em;margin:8px 0;line-height:1.15}
p,small{color:#50635e;margin:6px 0}
#age{float:right;color:#85450b;font-weight:650}
form{display:grid;grid-template-columns:2fr repeat(4,1fr);gap:12px;margin:28px 0 14px}
label,th{font-weight:600;font-size:13px}
select,input,button{font:normal 15px system-ui;color:inherit;background:white;border:1px solid #b7c7c1;border-radius:6px;padding:9px}
label,input,select{min-width:0;width:100%;display:block}
input,select{margin-top:5px}
button,select{cursor:pointer}
button:hover{background:#dff4e6}
section{display:flex;align-items:center;justify-content:space-between;gap:10px}
section label{width:auto;display:flex;align-items:center;gap:8px}
section select{width:auto;margin:0}
table{width:100%;border-collapse:collapse;margin-top:12px;text-align:right}
th{position:sticky;top:0;background:#173b34;color:white}
td,th{padding:10px 8px}
td{border-bottom:1px solid #d9e2de}
td:nth-child(2),th:nth-child(2){text-align:left}
td:nth-child(5){background:#e3f3e9;color:#075540;font-weight:700}
tr:hover{background:#edf3ed}
small{display:block;margin:0}
.mobile-fixture{display:none}
@media(max-width:760px){
form{grid-template-columns:1fr 1fr}
form label:first-child{grid-column:span 2}
td,th{padding:8px 4px}
body{font-size:14px}
main{padding:18px 3%}
section{flex-wrap:wrap}
td:nth-child(3),th:nth-child(3){display:none}
.mobile-fixture{display:block}
td:nth-child(2){overflow-wrap:anywhere;max-width:34vw}
#age{float:none;display:block}
}
</style>
<main>
<header><span id="age"></span><strong id="week"></strong><h1>Player rankings</h1>
<p id="dates"></p></header>
<form id="filters">
<label>Player<input type="search" id="query" placeholder="Name or player ID"></label>
<label>Position<select id="position"></select></label>
<label>Team<select id="team"></select></label>
<label>Status<select id="status"></select></label>
<label>Max £m<input type="number" id="price" min="0" step="0.1" placeholder="Any"></label>
</form>
<section><label>Rank by<select id="model"></select></label>
<span id="count" aria-live="polite"></span><button id="reset">Reset</button></section>
<p>Expected points (xP) include appearance risk. Spread is the highest minus lowest of seven fitted forecasts.</p>
<table><thead><tr><th>#</th><th>Player</th><th>Fixture</th><th>£m</th><th>xP</th><th>Spread</th></tr></thead>
<tbody id="players"></tbody></table>
<noscript>Enable JavaScript to explore the frozen forecasts offline.</noscript>
</main>
<script type="application/json" id="release">__DATA__</script>
<script>
const el=id=>document.getElementById(id);
const data=JSON.parse(el('release').textContent);
const statuses={a:'Available',d:'Doubtful',i:'Injured',s:'Suspended',u:'Unavailable',n:'Ineligible'};
const date=value=>new Date(value).toISOString().slice(0,16).replace('T',' ');
el('week').textContent='FPL  /  '+data.season+'  /  GW'+data.event;
el('dates').textContent='Frozen '+date(data.cutoff)+' UTC  ·  Deadline '+date(data.deadline)+' UTC';
function clock(){
 el('age').textContent=Date.now()>=Date.parse(data.deadline)?'Deadline passed · Archive':'Frozen forecast';
}
clock();
setInterval(clock,30000);
for(const key of ['position','team','status']){
 el(key).add(new Option('All',''));
 const values=[...new Set(data.rows.map(p=>p[key]))];
 if(key==='team') values.sort();
 for(const v of values) el(key).add(new Option(key==='status'?statuses[v]??v:v,v));
}
for(const [key,label] of Object.entries({...data.labels,spread:'Seven-fit spread'})){
 el('model').add(new Option(label,key));
}
const fold=s=>s.normalize('NFD').replace(/\\p{M}/gu,'').toLowerCase().replaceAll('ø','o').replaceAll('ß','ss');
function render(){
 const q=fold(el('query').value.trim()), m=el('model').value;
 document.querySelector('th:nth-child(5)').textContent=m==='spread'?'Ridge xP':'xP';
 const score=p=>m==='spread'?p.spread:p.scores[m];
 const rows=data.rows.filter(p=>
   ['position','team','status'].every(k=>!el(k).value||p[k]===el(k).value)
   && (!el('price').value||p.price<=10*el('price').valueAsNumber)
   && (fold(p.name+' '+p.full).includes(q)||String(p.id)===q)
 ).sort((a,b)=>score(b)-score(a));
 el('count').textContent=rows.length?rows.length+(rows.length===1?' player':' players'):'No matching players';
 const body=el('players');
 body.replaceChildren();
 rows.forEach((p,i)=>{
   const tr=body.insertRow();
   tr.insertCell().textContent=i+1;
   const player=tr.insertCell();
   const detail=document.createElement('small');
   const chance=p.chance===null||p.chance===100?'':' ('+p.chance+'%)';
   detail.textContent=[p.team,p.position,(statuses[p.status]??p.status)+chance,'ID '+p.id].join(' · ');
   const fixture=document.createElement('small');
   fixture.className='mobile-fixture';
   fixture.textContent=p.fixture;
   player.append(p.name,detail,fixture);
   tr.insertCell().textContent=p.fixture;
   tr.insertCell().textContent=(p.price/10).toFixed(1);
   tr.insertCell().textContent=p.scores[m==='spread'?'enriched':m].toFixed(2);
   tr.insertCell().textContent=p.spread.toFixed(2);
 });
}
el('filters').onsubmit=e=>e.preventDefault();
el('filters').oninput=el('model').onchange=render;
el('reset').onclick=()=>{el('filters').reset();el('model').selectedIndex=0;render()};
render();
</script></html>
"""

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(render_rankings(parser.parse_args().directory))
