"""Dashboard + API. Run: uvicorn app:app --reload"""
import json, time, html
from pathlib import Path
from typing import Literal
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

REP = Path(__file__).parent/"reports"
app = FastAPI(title="Drift monitor")
State = Literal["open","acknowledged","dismissed","retrain_requested","retrain_approved","rollback_approved"]

class Review(BaseModel):
    alert_id: str
    state: State
    reviewer: str = Field(min_length=2)
    note: str = Field(min_length=3)

def load(name, default):
    p = REP/name
    return json.loads(p.read_text()) if p.exists() else default

@app.get("/api/windows")
def windows(): return load("results.json", [])

@app.get("/api/baseline")
def baseline(): return json.loads((REP.parent/"artifacts/baseline_v1.json").read_text())

@app.get("/api/reviews")
def reviews(): return load("reviews.json", [])

@app.post("/api/reviews")
def add_review(r: Review):
    ids = {a["id"] for w in windows() for a in w["matured"]["alerts"]+w["on_arrival"]["alerts"]}
    if r.alert_id not in ids: raise HTTPException(404,"unknown alert")
    log = reviews()+[dict(r.model_dump(), time=time.strftime("%Y-%m-%d %H:%M:%S"))]
    (REP/"reviews.json").write_text(json.dumps(log,indent=1))
    return log[-1]

@app.get("/", response_class=HTMLResponse)
def dashboard(view: Literal["matured","on_arrival"]="matured"):
    b = baseline(); state = {r["alert_id"]:r for r in reviews()}; e = html.escape
    fmt = lambda v: "unavailable" if v is None else f"{v:.3f}"
    rows, alerts = "", ""
    for w in windows():
        r = w[view]; p = r["performance"]
        cells = "".join(f"<td>{fmt(s['psi'])}<br><small>{s['missing']:.1%} missing</small></td>" for s in r["features"].values())
        sp = r["score_percentiles"]
        rows += (f"<tr><th>{r['window']}</th><td>{r['n']}</td>{cells}<td>{sp['p50']:.3f} / {sp['p99']:.3f}</td>"
                 f"<td>{r['label_coverage']:.0%}</td><td>{fmt(p['precision'])}</td><td>{fmt(p['recall'])}</td></tr>")
        for a in r["alerts"]:
            s = state.get(a["id"], {"state":"open"})
            who = f" by {e(s['reviewer'])}, {s['time']}: {e(s['note'])}" if "reviewer" in s else ""
            alerts += (f"<li class={a['severity']}><b>{a['severity']}</b> {a['window']}: {a['reason']} "
                       f"<small>({a['rule']}, model {a['model_version']}, day {a['as_of_day']}) {s['state']}{who}</small></li>")
    heads = "".join(f"<th>{f} PSI</th>" for f in b["features"])
    return f"""<!doctype html><meta name=viewport content="width=device-width"><title>Drift monitor</title>
<style>body{{font:15px/1.5 system-ui;margin:24px;background:#f5f7f8;color:#17252d}}div{{overflow-x:auto}}
table{{border-collapse:collapse;background:#fff}}td,th{{border:1px solid #cdd7dc;padding:6px 10px;text-align:right}}
li{{list-style:none;background:#fff;border-left:6px solid #7a8a93;padding:6px 10px;margin:6px 0}}
.critical{{border-color:#b3261e}}.warning{{border-color:#c77700}}</style>
<h1>Fraud model drift monitor</h1><p>Synthetic data. Model {b['model_version']}, data {b['data_version']}.
Baseline precision {b['performance']['precision']:.3f}, recall {b['performance']['recall']:.3f},
score p50/p99 {b['score_percentiles']['p50']:.3f} / {b['score_percentiles']['p99']:.3f}.</p>
<p><a href="/?view=on_arrival">On arrival</a> | <a href="/?view=matured">After 7 days</a> | <a href="/docs">Review an alert (POST /api/reviews)</a></p>
<div><table><tr><th>Window</th><th>Rows</th>{heads}<th>Score p50/p99</th><th>Labels</th><th>Precision</th><th>Recall</th></tr>{rows}</table></div>
<h2>Alerts</h2><ul style="padding:0">{alerts}</ul>"""
