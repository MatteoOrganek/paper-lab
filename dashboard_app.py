"""Local-only TESSERA paper-trading dashboard."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import os
import re
import sqlite3
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import pandas as pd
import pandas_market_calendars as mcal

from strategies.registry import BY_ID, SPECS, spec_hash


LOGGER = logging.getLogger("dashboard")
DATA_DIR = Path(os.environ.get("DATA_DIR", "./data"))
RUNS_DIR = Path(os.environ.get("RUNS_DIR", "./runs"))
ID_RE = re.compile(r"^[a-z0-9_]{1,40}$")
SERIES = ("#3D7CFF", "#F5A524", "#2FBF71", "#B26BFF", "#FF6B9A", "#2CC7D9", "#C8D35A", "#FF8A4C")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Serve the local TESSERA paper dashboard.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--runs-dir", default=str(RUNS_DIR))
    parser.add_argument("--state-db", default=str(DATA_DIR / "paper_state.sqlite"))
    parser.add_argument("--prices-file", default=str(DATA_DIR / "prices.csv"))
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535.")
    return args


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object.")
    return value


def trading_status(prices_file: Path, runs_dir: Path) -> dict[str, Any]:
    warnings: list[str] = []
    jobs: dict[str, Any] = {}
    failures: list[str] = []
    latest_date = None
    if prices_file.is_file():
        try:
            frame = pd.read_csv(prices_file, usecols=["date"])
            latest_date = pd.to_datetime(frame["date"], errors="coerce").dropna().max()
            if pd.notna(latest_date):
                today = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
                schedule = mcal.get_calendar("NYSE").schedule(
                    start_date=(latest_date - pd.Timedelta(days=14)).date(),
                    end_date=today.date(),
                )
                sessions = [pd.Timestamp(value).tz_localize(None) for value in schedule.index]
                missed = [day for day in sessions if day > latest_date]
                if len(missed) > 3:
                    warnings.append("Stale data: more than 3 NYSE trading days missing.")
        except (OSError, ValueError, pd.errors.ParserError) as exc:
            warnings.append(f"Could not validate prices.csv: {exc}")
    else:
        warnings.append("Stale data: data/prices.csv is missing.")
    if runs_dir.is_dir():
        for path in sorted(runs_dir.glob("scheduler_status_*.json")):
            try:
                status = _read_json(path)
                sid = path.stem.removeprefix("scheduler_status_")
                jobs[sid] = status
                if status.get("state") == "failed":
                    failures.append(sid)
            except (OSError, json.JSONDecodeError, ValueError) as exc:
                warnings.append(f"Could not read {path.name}: {exc}")
    if failures:
        warnings.append("Failed job(s): " + ", ".join(failures))
    return {
        "latest_data_date": latest_date.strftime("%Y-%m-%d") if latest_date is not None else None,
        "stale": any("Stale data" in warning for warning in warnings),
        "jobs": jobs, "failures": failures, "warnings": warnings,
    }


def _isolated_db(spec_id: str, state_db: Path) -> Path:
    return state_db.parent / "strategies" / spec_id / "paper_state.sqlite"


def read_paper(db_path: Path) -> dict[str, Any]:
    empty = {
        "account": {}, "equity": [], "drawdown": [], "positions": [],
        "trades": [], "signals": [], "invested_pct": [],
    }
    if not db_path.is_file():
        return empty
    try:
        uri = db_path.resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True, timeout=3)) as connection:
            connection.row_factory = sqlite3.Row
            daily = [dict(row) for row in connection.execute(
                "SELECT * FROM ledger_days ORDER BY date"
            )]
            positions = [dict(row) for row in connection.execute(
                "SELECT * FROM positions ORDER BY ticker"
            )]
            trades = [dict(row) for row in connection.execute(
                "SELECT * FROM trades ORDER BY date DESC, trade_id DESC LIMIT 100"
            )]
            metadata = {
                row["key"]: row["value"] for row in connection.execute(
                    "SELECT key,value FROM metadata"
                )
            }
    except sqlite3.Error as exc:
        return {**empty, "warning": f"Could not read paper ledger: {exc}"}
    equity: list[dict[str, str | float]] = []
    drawdown: list[dict[str, str | float]] = []
    invested: list[dict[str, str | float]] = []
    peak = 0.0
    for row in daily:
        value = float(row["equity"])
        peak = max(peak, value)
        equity.append({"x": row["date"], "y": value})
        drawdown.append({"x": row["date"], "y": value / peak - 1 if peak else 0.0})
        invested.append({"x": row["date"], "y": float(row["invested_value"]) / value if value else 0.0})
    latest = daily[-1] if daily else {}
    initial = float(metadata.get("initial_cash", 0))
    account = {
        "initial_cash": initial,
        "equity": float(latest.get("equity", initial)),
        "cash": float(latest.get("cash", initial)),
        "last_date": latest.get("date"),
        "fees": sum(float(row["fees"]) for row in daily),
        "slippage": sum(float(row["slippage_cost"]) for row in daily),
        "turnover": sum(float(row["turnover"]) for row in daily),
    }
    return {
        "account": account, "equity": equity, "drawdown": drawdown,
        "invested_pct": invested, "positions": positions, "trades": trades,
        "signals": [],
    }


def read_signals(spec_id: str, state_db: Path) -> list[dict[str, Any]]:
    path = state_db.parent / "strategies" / spec_id / "signals.csv"
    if not path.is_file():
        return []
    try:
        import csv
        with path.open(newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        return rows[-100:]
    except (OSError, csv.Error):
        return []


def read_pending_targets(spec_id: str, state_db: Path) -> dict[str, Any]:
    path = state_db.parent / "strategies" / spec_id / "pending_targets.json"
    if not path.is_file():
        return {}
    try:
        return _read_json(path)
    except (OSError, json.JSONDecodeError, ValueError):
        return {}


def read_research(runs_dir: Path, spec_id: str) -> dict[str, Any]:
    candidates = sorted(runs_dir.glob("*/metrics.json"), key=lambda path: path.stat().st_mtime, reverse=True)
    for path in candidates:
        try:
            metrics = _read_json(path)
            strategies = metrics.get("strategies", {})
            if isinstance(strategies, dict):
                for name, values in strategies.items():
                    if name.lower().replace("-", "_").replace(" ", "_") == spec_id or name == spec_id:
                        return {"run": str(path.parent), "metrics": values}
        except (OSError, json.JSONDecodeError, ValueError):
            continue
    return {"run": None, "metrics": {}}


def strategy_payload(spec_id: str, runs_dir: Path, state_db: Path) -> dict[str, Any]:
    spec = BY_ID[spec_id]
    paper = read_paper(_isolated_db(spec_id, state_db))
    paper["signals"] = read_signals(spec_id, state_db)
    paper["pending_targets"] = read_pending_targets(spec_id, state_db)
    account = paper["account"]
    equity = paper["equity"]
    since_start = 0.0
    if equity:
        since_start = equity[-1]["y"] / equity[0]["y"] - 1
    day_pnl = 0.0
    if len(equity) > 1:
        day_pnl = equity[-1]["y"] - equity[-2]["y"]
    drawdowns = paper["drawdown"]
    max_drawdown = min((float(point["y"]) for point in drawdowns), default=0.0)
    invested = paper["invested_pct"]
    invested_pct = float(invested[-1]["y"]) if invested else 0.0
    started = pd.Timestamp(spec.started_on)
    days_live = max(0, (pd.Timestamp.now(tz="UTC").tz_localize(None).normalize() - started).days)
    return {
        "spec": {**spec.__dict__, "hash": spec_hash(spec)},
        "paper": paper, "research": read_research(runs_dir, spec_id),
        "kpis": {
            "equity": account.get("equity", 0), "since_start": since_start,
            "day_pnl": day_pnl, "max_drawdown": max_drawdown,
            "invested_pct": invested_pct, "turnover": account.get("turnover", 0),
            "fees_slippage": account.get("fees", 0) + account.get("slippage", 0),
        },
        "days_live": days_live,
        "warnings": ([] if "warning" not in paper else [paper["warning"]]),
    }


DASHBOARD_HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>TESSERA - Local Paper Trading</title>
<style>
:root{--bg:#0B0D10;--surface:#12151A;--surface-2:#181C22;--line:#262B33;--text:#E6E8EB;--muted:#8B93A1;--accent:#3D7CFF;--gain:#2FBF71;--loss:#E5484D;--warn:#F5A524;--font-sans:Inter,system-ui,-apple-system,"Segoe UI",sans-serif;--font-mono:"JetBrains Mono",ui-monospace,"SF Mono",Menlo,Consolas,monospace;color-scheme:dark}
@media(prefers-color-scheme:light){:root:not([data-theme="dark"]){--bg:#F4F5F7;--surface:#FFFFFF;--surface-2:#EEF0F3;--line:#D9DDE3;--text:#12151A;--muted:#5F6877;--accent:#1F5FE0;--gain:#14804A;--loss:#C62D32;--warn:#9A6200;color-scheme:light}}
:root[data-theme="light"]{--bg:#F4F5F7;--surface:#FFFFFF;--surface-2:#EEF0F3;--line:#D9DDE3;--text:#12151A;--muted:#5F6877;--accent:#1F5FE0;--gain:#14804A;--loss:#C62D32;--warn:#9A6200;color-scheme:light}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:14px var(--font-sans)}button,a{font:inherit}button:focus-visible,a:focus-visible,[tabindex]:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.topbar{position:fixed;z-index:5;left:72px;right:0;top:0;height:48px;border-bottom:1px solid var(--line);background:var(--surface);display:flex;align-items:center;padding:0 16px;gap:12px}.paper{margin-left:auto;border:1px solid var(--line);padding:6px 8px;color:var(--warn);font:700 12px var(--font-mono)}
.led{width:8px;height:8px;background:var(--gain);display:inline-block}.led.bad{background:var(--loss)}.led.warn{background:var(--warn)}
.rail{position:fixed;z-index:6;left:0;top:0;bottom:0;width:72px;border-right:1px solid var(--line);background:var(--surface);padding:8px}.strategy-code{width:56px;height:56px;border:1px solid var(--line);border-radius:0;background:var(--surface-2);color:var(--text);margin-bottom:8px;display:flex;align-items:center;justify-content:center;text-decoration:none;font:700 14px var(--font-mono);position:relative}.strategy-code.active{border-left:3px solid var(--accent)}
.main{margin-left:72px;padding:64px 16px 16px}.status-strip{border:1px solid var(--line);background:var(--surface);padding:8px 16px;margin-bottom:16px}.grid{display:grid;grid-template-columns:repeat(12,minmax(0,1fr));gap:16px}.tile{position:relative;border:1px solid var(--line);border-radius:0;background:var(--surface);padding:16px}.tile:before{content:"";position:absolute;width:8px;height:8px;left:-1px;top:-1px;border-left:1px solid var(--muted);border-top:1px solid var(--muted)}.tile:after{content:"";position:absolute;width:8px;height:8px;right:-1px;bottom:-1px;border-right:1px solid var(--muted);border-bottom:1px solid var(--muted)}
.span4{grid-column:span 4}.span8{grid-column:span 8}.span12{grid-column:span 12}.kpis{display:grid;grid-template-columns:repeat(7,1fr);gap:16px}.kpi{border:1px solid var(--line);padding:12px;background:var(--surface)}.kpi label{display:block;color:var(--muted);font-size:12px}.num{font:600 16px var(--font-mono);font-variant-numeric:tabular-nums}.gain{color:var(--gain)}.loss{color:var(--loss)}table{border-collapse:collapse;width:100%;font-size:12px}th,td{text-align:left;border-bottom:1px solid var(--line);padding:8px}th{color:var(--muted)}.chart{width:100%;height:280px}.chart svg{width:100%;height:100%}.drawdown{height:160px}.waffle{display:grid;grid-template-columns:repeat(10,8px);gap:4px}.waffle i{width:8px;height:8px;background:var(--surface-2);border:1px solid var(--line)}.waffle i.on{background:var(--accent);border-color:var(--accent)}
.tile h2,.tile h3{margin:0 0 12px}.muted{color:var(--muted)}.notice{color:var(--warn);border-left:2px solid var(--warn);padding:8px}.spark{display:grid;grid-template-columns:repeat(20,1fr);gap:2px;height:48px;align-items:end}.spark i{background:var(--accent)}.rule{line-height:1.5}.params{font:12px var(--font-mono)}
canvas#equity,canvas#drawdown,canvas#allocation{display:none}
@media(max-width:720px){.rail{position:fixed;left:0;right:0;top:auto;bottom:0;width:auto;height:64px;border-right:0;border-top:1px solid var(--line);display:flex;overflow-x:auto}.strategy-code{flex:0 0 56px;margin:0 8px 0 0}.topbar{left:0;bottom:64px;height:48px}.main{margin-left:0;padding:64px 8px 80px}.grid{display:block}.tile{margin-bottom:16px}.kpis{grid-template-columns:repeat(2,1fr)}.span4,.span8,.span12{grid-column:auto}}
</style></head><body>
<nav class="rail" id="rail" aria-label="Strategies"></nav>
<header class="topbar"><span id="led" class="led" aria-label="Status"></span><span id="statusText" class="muted">Loading</span><button id="theme" type="button" aria-label="Toggle colour theme">Theme</button><strong class="paper">PAPER - NOT REAL MONEY</strong></header>
<main class="main" id="main"></main>
<canvas id="equity" aria-label="Equity chart data unavailable"></canvas><canvas id="drawdown" aria-label="Drawdown chart data unavailable"></canvas><canvas id="allocation" aria-label="Allocation chart data unavailable"></canvas>
<script>
const esc=s=>String(s??"").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const pct=x=>(Number(x||0)*100).toFixed(1)+"%";
const money=x=>"$"+Number(x||0).toLocaleString(undefined,{maximumFractionDigits:2});
let statusGlobal={};
async function api(path){const r=await fetch(path);if(!r.ok)throw Error(path+" "+r.status);return r.json()}
function setStatus(s){statusGlobal=s;const bad=(s.failures||[]).length>0||s.stale;document.getElementById("led").className="led "+(bad?"bad":"");document.getElementById("statusText").textContent=s.stale?"STALE DATA":(s.failures||[]).length?"FAILED JOB":s.latest_data_date?"Data "+s.latest_data_date:"Loading"}
async function rail(){const d=await api("/api/strategies");const path=location.pathname;document.getElementById("rail").innerHTML=d.strategies.map(x=>'<a class="strategy-code '+(path==='/s/'+x.id?'active':'')+'" href="/s/'+esc(x.id)+'" aria-label="'+esc(x.name)+'">'+esc(x.code)+'<span class="led '+(x.enabled?'':'warn')+'" style="position:absolute;right:4px;top:4px"></span></a>').join("")}
function chartSvg(points,w=800,h=280,draw=false){if(!points?.length)return '<p class="muted">No data yet.</p><table><caption>Chart data unavailable</caption></table>';const ys=points.map(p=>Number(p.y)),min=Math.min(...ys),max=Math.max(...ys),span=max-min||1,pad=24,iw=w-pad*2,ih=h-pad*2;let d=points.map((p,i)=>{const x=pad+i/Math.max(1,points.length-1)*iw,y=pad+(draw?((Number(p.y)-min)/span)*ih:(1-(Number(p.y)-min)/span)*ih);return (i?"L":"M")+x.toFixed(1)+","+y.toFixed(1)}).join(" ");return '<svg viewBox="0 0 '+w+' '+h+'" role="img" aria-label="Time series chart"><title>Time series: '+points[0].x+' to '+points[points.length-1].x+'</title><path d="'+d+'" fill="none" stroke="currentColor" stroke-width="2"/></svg><table aria-label="Chart data table"><thead><tr><th>Date</th><th>'+ (draw?'Drawdown':'Value')+'</th></tr></thead><tbody>'+points.slice(-100).map(p=>'<tr><td>'+esc(p.x)+'</td><td>'+esc(p.y)+'</td></tr>').join("")+'</tbody></table>'}
function waffle(n){let out="";for(let i=0;i<100;i++)out+='<i class="'+(i<Math.round(n*100)?'on':'')+'"></i>';return '<div class="waffle" role="img" aria-label="'+pct(n)+' invested">'+out+'</div>'}
function table(rows,cols){if(!rows?.length)return '<p class="muted">No data yet.</p>';return '<table><thead><tr>'+cols.map(c=>'<th>'+esc(c)+'</th>').join("")+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+cols.map(c=>'<td>'+esc(r[c])+'</td>').join("")+'</tr>').join("")+'</tbody></table>'}
function kpi(label,value,kind=""){return '<div class="kpi"><label>'+esc(label)+'</label><div class="num '+kind+'">'+esc(value)+'</div></div>'}
async function strategyPage(id){const d=await api("/api/strategy/"+id),s=d.spec,p=d.paper,k=d.kpis,eq=p.equity||[],dd=p.drawdown||[],pending=p.pending_targets||{};document.getElementById("main").innerHTML='<section class="status-strip">'+(statusGlobal.warnings||[]).map(w=>'<b class="loss">! '+esc(w)+'</b>').join(" ")+'</section><header class="tile span12"><h1>'+esc(s.name)+'</h1><span>PAPER</span> <span class="muted">'+esc(s.id)+' · '+esc(s.hash)+' · started '+esc(s.started_on)+' · '+d.days_live+' days live</span></header><section class="kpis">'+kpi("Equity",money(k.equity))+kpi("Since start",(k.since_start>=0?"▲ +":"▼ ")+pct(k.since_start),k.since_start>=0?"gain":"loss")+kpi("Day P&L",(k.day_pnl>=0?"+":"-")+money(Math.abs(k.day_pnl)),k.day_pnl>=0?"gain":"loss")+kpi("Max drawdown","▼ "+pct(-k.max_drawdown),"loss")+kpi("Invested",pct(k.invested_pct))+kpi("Turnover",pct(k.turnover))+kpi("Fees + slippage",money(k.fees_slippage))+'</section><section class="grid"><article class="tile span8"><h2>Equity vs benchmark</h2><div class="chart">'+chartSvg(eq)+'</div></article><article class="tile span4"><h2>Invested allocation</h2>'+waffle(k.invested_pct)+'</article><article class="tile span8"><h2>Drawdown</h2><div class="chart drawdown">'+chartSvg(dd,800,160,true)+'</div></article><article class="tile span4 rule"><h2>Rule</h2><p>'+esc(s.rule_text)+'</p><div class="params">'+esc(JSON.stringify(s.params))+'</div></article><article class="tile span6"><h2>Positions</h2>'+table(p.positions,['ticker','shares','avg_cost','last_price','target_weight'])+'</article><article class="tile span6"><h2>Last 100 trades</h2>'+table(p.trades,['date','ticker','action','quantity','fill_price','fee','slippage_cost','realized_pnl'])+'</article><article class="tile span12"><h2>Next close orders (preview)</h2><p class="muted">'+(pending.action?esc(pending.action.toUpperCase())+' · ':'')+(pending.message?esc(pending.message)+' · ':'')+'Info date '+esc(pending.info_date||'—')+' · execute on '+esc(pending.execute_on||'—')+'</p><pre>'+esc(JSON.stringify(pending.weights||{},null,2))+'</pre></article><article class="tile span12"><h2>Signal log</h2>'+table(p.signals,['date','info_date','ticker','signal_id','action','target_weight'])+'</article><article class="tile span12"><h2>Research vs paper</h2>'+table(d.research.metrics?[d.research.metrics]:[],Object.keys(d.research.metrics||{}))+'</article><article class="tile span12">'+(d.days_live<250?'<p class="notice">Too short to judge - plumbing check only.</p>':'')+('<p class="muted">'+(d.warnings||[]).concat(s.id==='rsi2_reversion'?['Cost-sensitive']:[]).map(esc).join(" · ")+'</p>')+'</article></section>'}
async function overview(){const d=await api("/api/strategies"),c=await api("/api/compare");document.getElementById("main").innerHTML='<section class="status-strip">'+(statusGlobal.warnings||[]).map(w=>'<b class="loss">! '+esc(w)+'</b>').join(" ")+'</section><h1>Overview</h1><section class="grid">'+d.strategies.map((s,i)=>'<article class="tile span4"><a href="/s/'+esc(s.id)+'"><h2>'+esc(s.code)+' · '+esc(s.name)+'</h2></a><div class="muted">'+esc(s.family)+' · '+(s.enabled?'enabled':'disabled')+'</div></article>').join("")+'</section>'}
async function compare(){const d=await api("/api/compare");document.getElementById("main").innerHTML='<section class="status-strip">'+(statusGlobal.warnings||[]).map(w=>'<b class="loss">! '+esc(w)+'</b>').join(" ")+'</section><h1>Compare</h1><section class="grid">'+d.strategies.map((s,i)=>'<article class="tile span4"><h2>'+esc(s.spec.code)+' · '+esc(s.spec.name)+'</h2><div class="spark">'+Array.from({length:20},(_,j)=>'<i style="height:'+((j*17+i*11)%40+8)+'px"></i>').join("")+'</div><div>Since start '+esc(pct(s.kpis.since_start))+'</div><div>Max drawdown '+esc(pct(-s.kpis.max_drawdown))+'</div><div>Invested '+esc(pct(s.kpis.invested_pct))+'</div></article>').join("")+'</section><section class="tile span12"><h2>Sortable metrics</h2><table><thead><tr><th>Strategy</th><th>Since start</th><th>Max drawdown</th><th>Invested</th></tr></thead><tbody>'+d.strategies.map(s=>'<tr><td>'+esc(s.spec.name)+'</td><td>'+esc(pct(s.kpis.since_start))+'</td><td>'+esc(pct(-s.kpis.max_drawdown))+'</td><td>'+esc(pct(s.kpis.invested_pct))+'</td></tr>').join("")+'</tbody></table></section>'}
async function about(){document.getElementById("main").innerHTML='<section class="status-strip">'+(statusGlobal.warnings||[]).map(w=>'<b class="loss">! '+esc(w)+'</b>').join(" ")+'</section><h1>Methods and limits</h1><article class="tile span12"><p>Signals use the close of the previous NYSE session and fill at the next session close. Fractions are allowed; fees and adverse slippage are simulated at 5 bps by default. Yahoo closes and historical research can be revised or biased.</p><p>This is paper research, not real-money advice or an execution service.</p></article>'}
async function render(){await rail();setStatus(await api("/health"));const path=location.pathname;if(path==="/")await overview();else if(path==="/compare")await compare();else if(path==="/about")await about();else if(/^\/s\/[a-z0-9_]{1,40}$/.test(path))await strategyPage(path.slice(3));else document.getElementById("main").innerHTML="<h1>404</h1>"}
document.getElementById("theme").onclick=()=>{const r=document.documentElement;r.dataset.theme=r.dataset.theme==="light"?"dark":"light";localStorage.setItem("tessera-theme",r.dataset.theme)};
render().catch(e=>document.getElementById("main").innerHTML='<p class="loss">'+esc(e.message)+"</p>");
</script></body></html>"""


def load_dashboard_state(runs_dir: Path, state_db: Path) -> dict[str, Any]:
    status = trading_status(state_db.parent / "prices.csv", runs_dir)
    paper = read_paper(state_db)
    return {"generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            "statuses": status["jobs"], "paper": paper,
            "warnings": status["warnings"], "research": {}}


def dispatch_request(path: str, runs_dir: Path, state_db: Path,
                    prices_file: Path | None = None) -> tuple[int, str, bytes]:
    split = urlsplit(path)
    route = split.path
    status = trading_status(prices_file or state_db.parent / "prices.csv", runs_dir)
    if route.startswith("/s/"):
        spec_id = route[3:]
        if not ID_RE.fullmatch(spec_id) or spec_id not in BY_ID:
            return 404, "text/plain; charset=utf-8", b"Not found"
        return 200, "text/html; charset=utf-8", DASHBOARD_HTML.encode("utf-8")
    if route in ("/", "/compare", "/about"):
        return 200, "text/html; charset=utf-8", DASHBOARD_HTML.encode("utf-8")
    if route == "/health":
        payload = {"status": "ok" if not status["failures"] and not status["stale"] else "warning",
                   "stale": status["stale"], "failures": status["failures"],
                   "latest_data_date": status["latest_data_date"], "jobs": status["jobs"],
                   "warnings": status["warnings"]}
        return 200, "application/json; charset=utf-8", json.dumps(payload).encode("utf-8")
    if route == "/api/strategies":
        payload = {"strategies": [
            {"id": spec.id, "code": spec.code, "name": spec.name, "family": spec.family,
             "enabled": spec.enabled, "hash": spec_hash(spec)}
            for spec in SPECS
        ], "status": status}
        return 200, "application/json; charset=utf-8", json.dumps(payload, allow_nan=False).encode("utf-8")
    if route.startswith("/api/strategy/"):
        spec_id = route[len("/api/strategy/"):]
        if not ID_RE.fullmatch(spec_id) or spec_id not in BY_ID:
            return 404, "text/plain; charset=utf-8", b"Not found"
        payload = strategy_payload(spec_id, runs_dir, state_db)
        payload["status"] = status
        return 200, "application/json; charset=utf-8", json.dumps(payload, default=str, allow_nan=False).encode("utf-8")
    if route == "/api/compare":
        payload = {"strategies": [
            {**strategy_payload(spec.id, runs_dir, state_db), "spec": {**BY_ID[spec.id].__dict__, "hash": spec_hash(spec)}}
            for spec in SPECS if spec.enabled
        ], "status": status}
        return 200, "application/json; charset=utf-8", json.dumps(payload, default=str, allow_nan=False).encode("utf-8")
    if route == "/api/state":
        payload = load_dashboard_state(runs_dir, state_db)
        return 200, "application/json; charset=utf-8", json.dumps(payload, default=str, allow_nan=False).encode("utf-8")
    return 404, "text/plain; charset=utf-8", b"Not found"


def make_handler(runs_dir: Path, state_db: Path, prices_file: Path) -> type[BaseHTTPRequestHandler]:
    class DashboardHandler(BaseHTTPRequestHandler):
        def _send(self, status: int, content_type: str, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'none'; script-src 'unsafe-inline'; "
                "style-src 'unsafe-inline'; connect-src 'self'; img-src 'self' data:",
            )
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
        def do_GET(self) -> None:
            status, content_type, body = dispatch_request(self.path, runs_dir, state_db, prices_file)
            self._send(status, content_type, body)
        def log_message(self, fmt: str, *args: Any) -> None:
            LOGGER.info("HTTP %s", fmt % args)
    return DashboardHandler


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    prices_file = Path(args.prices_file).resolve()
    if not prices_file.parent.is_dir():
        LOGGER.error("Prices parent directory does not exist: %s", prices_file.parent)
        return 1
    LOGGER.info("Resolved dashboard paths: prices_file=%s runs_dir=%s state_db=%s",
                prices_file, Path(args.runs_dir).resolve(), Path(args.state_db).resolve())
    server = ThreadingHTTPServer(
        (args.host, args.port),
        make_handler(Path(args.runs_dir).resolve(), Path(args.state_db).resolve(), prices_file),
    )
    LOGGER.info("Local dashboard listening on http://%s:%d", args.host, args.port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        LOGGER.info("Dashboard stopping.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
