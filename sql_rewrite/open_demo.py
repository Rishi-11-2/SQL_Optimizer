"""Generate the standalone result explorer and UCI attribution list."""
from html import escape
import json
from .cost_demo import PAGE as PREVIOUS
from .open_report import ROOT,read,split,TRAIN,TEST

PAGE = """<!doctype html><html lang="en"><meta charset="utf-8">
<title>SQLite · Measured plan selection</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>STYLE
main{max-width:1150px}select{max-width:100%}label{display:grid;gap:4px}td:first-child{white-space:normal;min-width:180px}
nav{justify-content:flex-start}strong{font-variant-numeric:tabular-nums}
</style><main>
<header><small>Kaggle CPU &nbsp; / &nbsp; SQLite 3.45.1 &nbsp; / &nbsp; 15 held-out UCI sources</small>
<h1>When does a learned plan save time?</h1>
<p>100,000 generated queries. Two timing runs. Every result matched SQLite.
The same sample of rows, indexes and plans was available to both policies.
Select a query family to see how the model spent its time.</p></header>
<nav>
<label>Query family<select id="family"><option value="all">Both families</option><option value="aggregate">Aggregate</option><option value="topk">ORDER BY … LIMIT</option></select></label>
<label>Timing run<select id="run"><option value="a">A · 1717</option><option value="b">B · 2718</option></select></label>
<label>Measurement<select id="mode"><option value="s">Total with planning</option><option value="_equal">Share execution time on identical plans</option><option value="_different">Different plans only</option></select></label>
</nav>
<article aria-live="polite">
<div class="grid" id="summary"></div><p id="note"></p>
<section><table><thead><tr><th>Policy</th><th>Selected time (s)</th><th>Setup (s)</th><th>Planning (s)</th><th>Plan p50 (µs)</th><th>Plan p95 (µs)</th></tr></thead><tbody id="times"></tbody></table></section>
<h2>Time saved against tuned rules</h2>
<p id="uncertainty"></p>
<section><table><thead><tr><th>Source</th><th>Changed</th><th>Rules (s)</th><th>Model (s)</th><th>Saved</th><th>Slower ← 0 → Faster</th></tr></thead><tbody id="sources"></tbody></table></section>
</article>
<footer>Each timing run uses the same SQL and a different execution order.
Times sum per-query medians. Setup and planning columns always cover the selected family.
The different-plans view excludes setup. Changes refer to disagreements with tuned rules.
Each database is a two-table projection of one open dataset.
Offline validation, model loading and training are excluded.
The mixed SQL experiment uses a separate model and appears in the accompanying report.</footer></main>
<script>
const data=PAYLOAD;
const el=id=>document.getElementById(id);
const fmt=v=>v.toLocaleString('en-US');
const percent=x=>x.toFixed(2)+'%';
const row=values=>'<tr>'+values.map(v=>'<td>'+v+'</td>').join('')+'</tr>';
function render(){
 const family=el('family').value,k=el('mode').value,r=data[el('run').value][family],s=r.summary;
 const gain=v=>100*(1-v.model[k]/v.rule[k]);
 const db=Object.entries(r.databases).sort((a,b)=>gain(b[1])-gain(a[1]));
 const scale=Math.max(...db.map(pair=>Math.abs(gain(pair[1]))),.01);
 const stats=[['Time saved',percent(gain(s))],['Databases faster',db.filter(p=>gain(p[1])>0).length+' / '+db.length],
 ['Different plans',fmt(s.different)],['Queries shown',fmt(k==='_different'?s.different:s.n)]];
 el('summary').innerHTML=stats.map(([key,v])=>'<div>'+key+'<strong>'+v+'</strong></div>').join('');
 el('note').textContent=family==='topk'?'The model and rules agreed on 49,386 of 50,000 ordered plans. Most savings came from faster planning.':
 family==='aggregate'?'The aggregate selector changed 14,420 plans. Faster execution covered its extra planning time.':
 'Aggregates account for most of the savings. Each family contributes 50,000 queries.';
 el('times').innerHTML=[['rule','Tuned rules'],['model','Learned policy'],['sqlite','Original SQLite']].map(([key,title])=>{
 const v=s[key],native=key==='sqlite';
 return row([title,v[k].toFixed(4),v._setup.toFixed(4),v._decision.toFixed(4),native?'—':v.median_us.toFixed(2),native?'—':v.p95_us.toFixed(2)]);
 }).join('');
 el('uncertainty').textContent=k==='s'?'The 95% interval from resampling databases is '+r.bootstrap95.map(percent).join(' to ')+'. Excluding the largest gain leaves '+percent(r.without_best)+' saved.':'These figures show a sensitivity check. Select total time for the primary comparison.';
 el('sources').innerHTML=db.map(([id,v])=>{
 const p=gain(v),up=p>=0;
 const bar='<span style="background:linear-gradient(to '+(up?'right,#138063':'left,#d07344')+' '+(100*Math.abs(p)/scale)+'%,transparent 0)"></span>';
 return row([data.names[id],fmt(v.different),v.rule[k].toFixed(4),v.model[k].toFixed(4),
 '<span class="'+(up?'gain':'loss')+'">'+percent(p)+'</span>','<div class="chart">'+(up?'<span></span>'+bar:bar+'<span></span>')+'</div>']);
 }).join('');
}
for(const key of ['family','run','mode'])el(key).onchange=render;
render();
</script></html>"""


def build():
    c = read(ROOT/"catalog/catalog.json")
    d = read(ROOT/"summary.json")
    d["names"] = {n:escape(c[n]["name"].strip()) for n in split(c,TEST)}
    css = PREVIOUS.split("<style>")[1].split("</style>")[0]
    raw = json.dumps(d,separators=(",",":")).replace("<","\\u003c")
    (ROOT/"demo.html").write_text(PAGE.replace("STYLE",css).replace("PAYLOAD",raw))
    lines = ["# UCI Machine Learning Repository data","",
             "All selected datasets carry [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). "
             "The benchmark keeps up to 3,500 rows, projects numeric fields into two SQLite tables, "
             "creates indexes and generates queries. [The catalog](catalog/catalog.json) records URLs, "
             "source digests, fields and creators. Some datasets contain simulated data."]
    for label,subset in (("Development",TRAIN),("Evaluation",TEST)):
        lines.extend(["","## "+label,""])
        for n in split(c,subset):
            info = c[n]
            authors = ", ".join(info["authors"] or []) or "Creators unspecified in UCI metadata"
            url = f"https://archive.ics.uci.edu/dataset/{n}"
            doi = f" · [DOI](https://doi.org/{info['doi']})" if info.get("doi") else ""
            lines.append(f"- [{n} · {info['name'].strip()}]({url}) · {authors}{doi}")
    (ROOT/"SOURCES.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    build()
