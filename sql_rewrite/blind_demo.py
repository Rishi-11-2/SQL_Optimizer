"""A self-contained browser comparison and UCI attribution list."""
import json
from html import escape
from .blind_package import BLIND,read
from .dispatch_demo import PAGE as SHELL

PAGE="""<!doctype html><html lang="en"><meta charset="utf-8">
<title>SQLite · Source transfer</title><meta name="viewport" content="width=device-width,initial-scale=1">
<style>CSS
.row{grid-template-columns:minmax(130px,2fr) 3fr 75px;font-size:14px}
.loss span:last-child{color:#a4321b}
small{color:#007468}
</style>
<main><header><small>SQLITE &nbsp; / &nbsp; KAGGLE CPU &nbsp; / &nbsp; 30 NEW SOURCES</small>
<h1>Which decisions should SQLite learn?</h1>
<p>For 200,000 generated reads, compare the same tuned rule baseline against three ways of using small decision trees. The batch decision determines whether to consider a temporary join. The query decision chooses which index or scan to use when the planner skips that work.</p></header>
<nav><label>Evaluation set<select id="panel"><option value="all">All 30 sources</option><option value="a">Panel A · 100,000</option><option value="b">Panel B · 100,000</option></select></label>
<label>Learned decisions<select id="policy"><option value="model">Batch and query</option><option value="specialists">Query only</option><option value="gate">Batch only</option></select></label></nav>
<article aria-live="polite"><section class="stats" id="stats"></section>
<section><h2>Online time saved against tuned rules</h2>
<p id="uncertainty"></p><p>Longer green bars mean larger savings. Red bars show slowdowns. All times include setup, planning, execution and cleanup.</p><div id="bars"></div></section>
<section><h2>One-time costs</h2><p id="offline"></p></section></article>
<footer>15 distinct databases per panel. All models and rules were frozen before timing. Four actual executions per strategy and batch. Results are for warm in-memory data, generated queries and a two-table schema. <a href="README.md">Read the report</a> · <a href="SOURCES.md">Source credits</a></footer></main>
<script>
const d=DATA, names=NAMES, el=id=>document.getElementById(id), pct=v=>v.toFixed(2)+'%';
function show(){
 const k=el('policy').value, panel=el('panel').value, all=panel==='all';
 const r=all?d.pooled:d[panel];
 const stats=all?r[k==='model'?'comparison':k]:r.comparisons['rule_to_'+k];
 const dbs=all?{...d.a.databases,...d.b.databases}:r.databases;
 const items=Object.entries(dbs).map(([i,v])=>[names[i],100*(1-v[k]/v.rule)]).sort((a,b)=>b[1]-a[1]);
 const sum=x=>Object.values(dbs).reduce((s,v)=>s+v[x],0);
 const cards=[['Rules',sum('rule').toFixed(3)+' s'],['Selected',sum(k).toFixed(3)+' s'],['Time saved',pct(stats.saved_pct)],['Sources won',stats.wins+' / '+items.length]];
 el('stats').innerHTML=cards.map(([name,v])=>'<div>'+name+'<strong>'+v+'</strong></div>').join('');
 el('uncertainty').textContent='95% paired interval by database is '+stats.ci.map(pct).join(' to ')+'. Removing the largest contributor leaves '+pct(stats.without_best)+' savings.';
 const max=Math.max(...items.map(q=>Math.abs(q[1])),.001);
 el('bars').innerHTML=items.map(([name,v])=>'<div class="row '+(v<0?'loss':'')+'"><span>'+name+'</span><div class="track"><i style="width:'+100*Math.abs(v)/max+'%"></i></div><span>'+pct(v)+'</span></div>').join('');
 el('offline').textContent='For the full model, charging both sides for label collection and fitting leaves '+pct(r.offline.with_labels)+' savings. Against already installed rules, full model break-even is about '+(r.offline.break_even_queries/1e6).toFixed(1)+' million similar queries.';
}
el('panel').onchange=el('policy').onchange=show;show()
</script></html>"""


def main():
    data=read(BLIND/"summary.json")
    c=read(BLIND/"catalog.json")
    names={k:escape(v["name"].strip()) for k,v in c.items()}
    css=SHELL.split("<style>")[1].split("</style>")[0]
    html=PAGE.replace("CSS",css).replace("=DATA,", "="+json.dumps(data)+",").replace("=NAMES,", "="+json.dumps(names)+",")
    (BLIND/"demo.html").write_text(html)
    lines=["# UCI source credits","",
           "The UCI Machine Learning Repository pages identify these datasets as [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The benchmark used at most the first 3,500 rows and up to 12 numeric columns. Columns were renamed and split across two tables joined by a generated integer key. [Catalog with checksums and original URLs](catalog.json)",""]
    for i,(n,m) in enumerate(c.items()):
        if i in (0,15):
            lines+=["","## Panel "+("A" if i==0 else "B"),""]
        credit=", ".join(m["authors"] or []) or "Creators unspecified in metadata"
        lines.append(f"- [{m['name'].strip()}](https://archive.ics.uci.edu/dataset/{n}) · {credit} · {m['n']} rows")
    (BLIND/"SOURCES.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    main()
