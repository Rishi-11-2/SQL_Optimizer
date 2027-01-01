"""Small offline explorer for the second 100k sample."""
from html import escape
import json
from .open_report import ROOT,read
from .cost_demo import PAGE as PREVIOUS

PAGE = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>SQLite · What produced the speedup?</title><style>STYLE
label{display:grid;gap:4px}select{max-width:100%;min-width:140px}
nav{display:grid;grid-template-columns:1fr 1fr 2fr}h2{margin-top:23px}
.track{height:20px;display:flex;background:#f1f3f1;margin:6px 0 14px}
.track span{display:block}strong{font-size:24px}
.line{display:flex;gap:12px;justify-content:space-between;align-items:baseline}
.key span:before{content:'■ ';color:var(--color)}.key span{margin-right:13px}
@media(max-width:640px){nav{grid-template-columns:1fr}strong{font-size:20px}}
</style><main>
<header><small>Kaggle CPU &nbsp; / &nbsp; SQLite &nbsp; / &nbsp; 100,000 new generated joins</small>
<h1>What produced the speedup?</h1>
<p>Both policies get a temporary indexed copy of the join. Compare them with the original tuned rules to see how much time the layout saved. The second comparison isolates plan selection.</p></header>
<nav><label>Timing<select id="run"><option value="c">C · 3141</option><option value="d">D · 9265</option></select></label>
<label>Query family<select id="family"><option value="all">Both</option><option value="aggregate">Aggregate</option><option value="topk">Ordered limit</option></select></label>
<label>UCI source<select id="source"><option value="total">All 15 databases</option>OPTIONS</select></label></nav>
<article aria-live="polite"><div class="grid" id="stats"></div>
<h2>Where the time went</h2>
<div class="key"><span style="--color:#e1aa4a">Setup</span><span style="--color:#73b6a1">Planning</span><span style="--color:#1b5658">SQL and fetch</span></div>
<div id="bars"></div>
<section><table><thead><tr><th>Policy</th><th>Setup (s)</th><th>Planning (s)</th><th>SQL and fetch (s)</th><th>Total (s)</th></tr></thead><tbody id="times"></tbody></table></section>
<p id="note"></p></article>
<footer>Each run uses the same 100,000 statements on the same 15 UCI sources, in a different timing order. Each projection policy pays the full cost of its copy. Setup is split evenly by family. These measurements cover warm in-memory SQLite on generated one-to-one joins. The open-schema adapter and offline verification are separate. <a href="demo.html">Explore the earlier, unmaterialized test</a>.</footer></main>
<script>
const data=PAYLOAD,el=id=>document.getElementById(id);
function render(){
 const r=data[el('run').value],f=r[el('family').value],s=el('source').value;
 const v=s==='total'?f.total:f.databases[s],mb=(s==='total'?Object.values(r.bytes).reduce((a,b)=>a+b,0):r.bytes[s])/1048576;
 const saved=control=>(100*(1-v.cover_model/v[control])).toFixed(2)+'%';
 const facts=[['vs original rules',saved('original_rules')],['vs same-layout rules',saved('cover_rules')],['Queries',v.n.toLocaleString('en-US')],['Temp storage, sum',mb.toFixed(2)+' MiB']];
 el('stats').innerHTML=facts.map(([k,x])=>'<div>'+k+'<strong>'+x+'</strong></div>').join('');
 const arms=[['original_rules','Original rules'],['cover_rules','Indexed copy + rules'],['cover_model','Indexed copy + model']];
 const max=Math.max(...arms.map(([id])=>v[id]));
 let bars='',rows='';
 for(const [id,label] of arms){
  const setup=v[id+'_setup'],planning=v[id+'_planning'],parts=[setup,planning,v[id]-setup-planning];
  bars+='<div class="line">'+label+'<b>'+v[id].toFixed(4)+' s</b></div><div class="track">'+parts.map((x,i)=>'<span style="width:'+100*x/max+'%;background:'+['#e1aa4a','#73b6a1','#1b5658'][i]+'"></span>').join('')+'</div>';
  rows+='<tr><td>'+label+'</td>'+[...parts,v[id]].map(x=>'<td>'+x.toFixed(4)+'</td>').join('')+'</tr>';
 }
 el('times').innerHTML=rows;el('bars').innerHTML=bars;
 el('note').textContent='Positive numbers mean less time for the model. The two policies using the indexed copy chose different plans on '+v.different.toLocaleString('en-US')+' queries. Each paid '+v.build.toFixed(4)+' s for building the copy, included in setup.';
}
for(const key of ['source','family','run'])el(key).onchange=render;
render();
</script></html>"""


def build():
    weights=read(ROOT/"projection.json")
    c=read(ROOT/"catalog/catalog.json")
    choices="".join(f'<option value="{n}">{n} · {escape(c[n]["name"].strip())}</option>'
                    for n in weights["c"]["bytes"])
    css=PREVIOUS.split("<style>")[1].split("</style>")[0]
    page=PAGE.replace("STYLE",css).replace("OPTIONS",choices).replace("PAYLOAD",json.dumps(weights))
    (ROOT/"projection.html").write_text(page)


if __name__=="__main__":
    build()
