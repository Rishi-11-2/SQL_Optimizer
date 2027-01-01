"""Portable SQL timing report. Open the output directly, no network required."""
import json

from .gate_report import ROOT,read

PAGE = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SQLite · When is a rewrite worth it?</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f5f5ef;color:#192b29;font:16px/1.5 system-ui,sans-serif}
main{max-width:1010px;padding:36px 22px;margin:auto}header{border-top:4px solid #164538;padding:18px 0}
small{letter-spacing:.12em;text-transform:uppercase;font-weight:650;color:#396356}
h1{font:normal clamp(34px,6vw,62px)/1.02 Georgia,serif;letter-spacing:-.04em;margin:16px 0}
p{max-width:80ch;margin:9px 0}select{font:inherit;border:1px solid #9daea3;background:white;color:inherit;padding:9px;width:100%;border-radius:5px}
nav{display:grid;gap:12px;grid-template-columns:1fr 1fr 1fr;margin:10px 0 20px}
label{font-size:14px;font-weight:600}label select{margin-top:5px;font-weight:400}
article{background:#fff;border:1px solid #d6dcd7;border-radius:9px;padding:24px}
h2{font:normal 27px Georgia,serif;margin:0 0 8px}
.bar{display:grid;grid-template-columns:170px 1fr 95px;gap:10px;align-items:center;padding:9px 0}
.track{background:#eff1ef;border-radius:2px}.track div{background:#7d988f;height:20px;border-radius:2px}
.ours{font-weight:bold;color:#04594c}.ours .track div{background:#067162}
b,td{font-variant-numeric:tabular-nums}b{text-align:right}
table{width:100%;border-collapse:collapse;font-size:14px}td,th{border-bottom:1px solid #e0e4e0;padding:10px;text-align:right;white-space:nowrap}
td:first-child,th:first-child{text-align:left}section{overflow-x:auto;margin:20px 0}
aside{font-size:15px;margin:24px 0;color:#37534a}#context{border-left:3px solid #cf8c45;padding-left:14px;margin:18px 0}
@media(max-width:670px){nav{grid-template-columns:1fr}article{padding:14px}.bar{grid-template-columns:105px 1fr 82px;font-size:13px}}
</style>
<main><header><small>SQLite 3.45.1 &nbsp; / &nbsp; Kaggle CPU &nbsp; / &nbsp; Paired timings</small>
<h1>When is a rewrite worth it?</h1>
<p>Follow each query from the optimizer’s decision through the last fetched row. Lower total time wins.</p></header>
<nav><label>Experiment<select id="study"><option value="demo">Original two-stage model</option>
<option value="syn">Published SynSQL sample</option><option value="next">Follow-up router</option></select></label>
<label>Query set<select id="scope"></select></label>
<label>Timing<select id="metric"><option value="ns">Measured end to end</option>
<option value="first">First decision estimate</option><option value="equalized">Shared SQL estimate</option></select></label></nav>
<article aria-live="polite"><h2 id="headline"></h2><p id="subtitle"></p><div id="bars"></div>
<div id="context"></div>
<section><table><thead><tr><th>Method</th><th>Decisions, s</th><th>Median, µs</th><th>P95, µs</th><th>Rewrites</th><th>Rejected</th></tr></thead><tbody></tbody></table></section>
<p id="note"></p></article>
<aside>Measured totals sum warm-cache medians including optimizer inference. Model loading and offline checks are separate.
The first-decision estimate replaces warm decision costs with the first call on each statement. The shared SQL estimate gives matching statements the same execution cost. The decision table always reports measured planning costs.
<a href="README.md">Methods and caveats</a></aside></main>
<script>
const data=DATASET;
const $=id=>document.getElementById(id),fmt=x=>x.toLocaleString('en-US');
const keys=['sqlite','rule','fast_rule','matched_rule','model'];
const names={sample:'All scored',capped:'Original time cap',retry:'Timeout retries',routed:'Sent to second stage',rewrites:'Model rewrites',path_skip:'Router skipped',path_rule:'Router chose rules',path_model:'Router chose ranker',path_rescue:'Nested scan repair'};
function refresh(){
 const s=data[$('study').value].scopes;
 $('scope').replaceChildren(...['sample',...Object.keys(s).filter(k=>k!=='sample')].map(k=>new Option(names[k]||k,k)));
 draw()
}
function draw(){
 const kind=$('study').value,src=data[kind],v=src.scopes[$('scope').value],key=$('metric').value,follow=kind==='next';
 const labels=['Plain SQLite','Tuned rules','Gated rules',follow?'Gated + repair':'Same gate + rules',follow?'Router':'Two-stage model'];
 const label=(a)=>{let x=100*(1-v.model[key]/v[a][key]);return Math.abs(x).toFixed(2)+'% '+(x>=0?'less':'more')};
 $('headline').textContent=labels[4]+' took '+label('rule')+' time than tuned rules';
 $('subtitle').textContent=fmt(v.n)+' queries · '+fmt(v.databases)+' databases · '+fmt(v.model.changed)+' verified changes';
 const max=Math.max(...keys.map(k=>v[k][key]));
 $('bars').innerHTML=keys.map((k,i)=>'<div class="bar '+(i===4?'ours':'')+'"><span>'+labels[i]+'</span><div class="track"><div style="width:'+100*v[k][key]/max+'%"></div></div><b>'+(v[k][key]/1e9).toFixed(3)+' s</b></div>').join('');
 $('context').textContent='Compared with '+labels[3].toLowerCase()+', the optimizer took '+label('matched_rule')+' time. It chose different SQL on '+fmt(v.matched_rule.different)+' of these queries.';
 document.querySelector('tbody').innerHTML=keys.map((k,i)=>'<tr>'+[labels[i],(v[k].decision/1e9).toFixed(3),v[k].median_us.toFixed(1),v[k].p95_us.toFixed(1),fmt(v[k].changed),fmt(v[k].rejected)].map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('');
 $('note').textContent=kind==='syn'?'Published synthetic SQL. All methods kept the original on every query.':follow?'New statements on the same four databases. '+fmt(100000-src.scopes.capped.n)+' exceeded the initial cap. Both the router and gated + repair can change the join plan. The router sent '+fmt(src.scopes.path_model?.n||0)+' queries to ExtraTrees.':'Generated joins on four public databases. Three exceeded the original time cap. The extended sample includes separate two-repetition retries.';
}
$('study').onchange=refresh;$('scope').onchange=$('metric').onchange=draw;refresh();
</script></html>"""


def build():
    data = {name:read(ROOT/(name+".json")) for name in ("demo","syn","next")}
    for result in data.values():
        result.pop("failures")
    (ROOT/"demo.html").write_text(PAGE.replace("DATASET",json.dumps(data,separators=(",",":"))))


if __name__=="__main__":
    build()
