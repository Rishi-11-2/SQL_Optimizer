"""Build the standalone report from the audited timing summary."""
import json
from .cost_report import ROOT,read

PAGE = """<!doctype html><html lang="en"><meta charset="utf-8">
<title>Which table should go first? · SQLite optimizer</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f5ef;color:#142c30;font:16px/1.5 system-ui,sans-serif}
main{max-width:1050px;margin:auto;padding:38px 22px}header{border-top:4px solid #14574b;padding-top:17px}
small{letter-spacing:.1em;text-transform:uppercase;font-weight:650;color:#396356}
h1{font:normal clamp(32px,6vw,59px)/1 Georgia,serif;letter-spacing:-.04em;margin:16px 0}
h2{font:normal 26px Georgia,serif;margin:14px 0}p{max-width:81ch;margin:12px 0}
select{font:inherit;padding:8px;background:white;color:inherit;border-radius:6px;border:1px solid #b2bcac}
nav{display:flex;justify-content:space-between;flex-wrap:wrap;gap:14px;margin:22px 0}
article{padding:21px;background:white;border:1px solid #d3d8d2;border-radius:10px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(155px,1fr));gap:12px}
.grid div{padding:15px;background:#e5eeea;border-radius:5px}strong{display:block;font-size:25px}
section{overflow-x:auto}table{border-collapse:collapse;width:100%;white-space:nowrap;font-size:14px}
td,th{text-align:right;font-variant-numeric:tabular-nums;border-bottom:1px solid #dde2df;padding:8px 11px}
td:first-child,th:first-child{text-align:left}tbody tr:hover{background:#eff3ec}
.chart{display:grid;grid-template-columns:1fr 1fr;min-width:130px}.chart span{display:block;height:11px}
.chart span:first-child{border-right:1px solid #83968d}.gain{color:#08624b}.loss{color:#9f422c}
footer{color:#435a52;font-size:14px;margin-top:17px}
</style><main><header><small>Kaggle CPU &nbsp; / &nbsp; SQLite &nbsp; / &nbsp; Join order</small>
<h1>Which table should go first?</h1>
<p>100,000 generated joins on 30 held-out databases. A learned tree and a cost formula pick from the same paths using the same sample. Both pay for every decision.</p></header>
<nav><label>Timing run <select id="run"><option value="a">A · 703</option><option value="b">B · 992</option></select></label>
<label>Comparison <select id="view"><option value="s">End to end</option><option value="_equal">Shared cost for matching plans</option><option value="_different">Disagreements only</option></select></label></nav>
<article aria-live="polite"><div class="grid" id="summary"></div>
<p id="desc"></p>
<section><table><thead><tr><th>Policy</th><th>Time (s)</th><th>Setup (s)</th><th>Decisions (s)</th><th>Median (µs)</th><th>P95 (µs)</th></tr></thead><tbody id="policies"></tbody></table></section>
<h2>Where did the tree help?</h2>
<p>Positive percentages indicate less time than tuned rules. All rows use the selected timing view.</p>
<section><table><thead><tr><th>Dataset</th><th>Choices differ</th><th>Rules (s)</th><th>Tree (s)</th><th>Time saved</th><th>Slower ← 0 → Faster</th></tr></thead><tbody id="sources"></tbody></table></section>
</article><footer>Aggregate timing sums per-query medians. End-to-end and shared-cost views include setup. Disagreements exclude setup. Setup and decision columns describe all 100,000 inputs. SQLite runs the original SQL. The two runs use the same statements and different timing orders. Each database contains two tables derived from one public dataset. Offline correctness checks are separate.</footer></main>
<script>
const data=PAYLOAD;
const el=k=>document.getElementById(k);
const fmt=x=>x.toLocaleString('en-US');
function render(){
const r=data.results[el('run').value],s=r.summary,k=el('view').value;
const diff=v=>100*(1-v.model[k]/v.rule[k]);
const rows=Object.entries(r.databases).sort((a,b)=>diff(b[1])-diff(a[1]));
const max=Math.max(...rows.map(([name,v])=>Math.abs(diff(v))),.01);
const stats=[['Time saved',diff(s).toFixed(2)+'%'],['Databases faster',rows.filter(([name,v])=>diff(v)>0).length+' / 30'],['Different plans',fmt(s.different)],['Statements',fmt(k==='_different'?s.different:s.n)]];
el('summary').innerHTML=stats.map(([title,v])=>'<div>'+title+'<strong>'+v+'</strong></div>').join('');
el('desc').textContent='Full-run 95% interval for time saved, resampling databases: '+r.bootstrap95.map(x=>x.toFixed(2)+'%').join(' to ')+'. Removing the largest gain leaves '+r.without_best.toFixed(2)+'% saved.';
function tr(fields){return '<tr>'+fields.map(x=>'<td>'+x+'</td>').join('')+'</tr>'}
el('policies').innerHTML=[['rule','Tuned rules'],['model','Learned tree'],['sqlite','SQLite']].map(([id,label])=>{
let v=s[id];return tr([label,v[k].toFixed(3),v._setup.toFixed(3),v._decision.toFixed(3),id==='sqlite'?'—':v.median_us.toFixed(2),id==='sqlite'?'—':v.p95_us.toFixed(2)])}).join('');
el('sources').innerHTML=rows.map(([name,v])=>{
const pct=diff(v),gain=pct>=0;
const bar='<span style="background:linear-gradient(to '+(gain?'right,#138063':'left,#d07344')+' '+(100*Math.abs(pct)/max)+'%,transparent 0)"></span>';
return tr([name,fmt(v.different),v.rule[k].toFixed(4),v.model[k].toFixed(4),'<span class="'+(gain?'gain':'loss')+'">'+pct.toFixed(2)+'%</span>','<div class="chart">'+(gain?'<span></span>'+bar:bar+'<span></span>')+'</div>'])}).join('');
}
el('run').onchange=el('view').onchange=render;render();
</script></html>"""


def build():
    data = read(ROOT/"summary.json")
    encoded = json.dumps(data,separators=(",",":")).replace("<","\\u003c")
    (ROOT/"demo.html").write_text(PAGE.replace("PAYLOAD",encoded))


if __name__=="__main__":
    build()
