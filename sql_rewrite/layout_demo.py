"""Explore actual paired decisions from the physical design benchmark offline."""
import gzip,json
from statistics import median
from html import escape
from .layout_report import ROOT,OPEN,read,ARMS,TEST,split
from .cost_demo import PAGE as PREVIOUS

PAGE="""<!doctype html><html lang="en"><meta charset="utf-8">
<title>Should SQLite build this join?</title><meta name="viewport" content="width=device-width, initial-scale=1">
<style>STYLE
nav{display:flex;justify-content:flex-start;gap:14px;flex-wrap:wrap}
label{display:grid;gap:4px;max-width:100%}select{max-width:100%}
td{white-space:normal}td:nth-child(3),td:nth-child(4){text-align:left;min-width:135px;max-width:265px;overflow-wrap:anywhere}
tr:first-child{position:sticky;top:0;background:white}
#scroll{max-height:430px;overflow:auto}details{margin:16px 0}summary{cursor:pointer}
small{display:block}#costs td:first-child{min-width:170px}
</style><main><header><small>SQLite · Kaggle CPU · 15 UCI sources</small>
<h1>Should SQLite build this join?</h1>
<p>675 independent batches, 100,000 fresh generated statements. Each policy could keep the original tables or build the join and choose its indexes. The target was 10% lower total time than tuned rules. The model missed it in both runs.</p></header>
<nav>
<label>Timing run<select id="run"><option value="a">A · 7381</option><option value="b">B · 9143</option></select></label>
<label>Database<select id="db"><option value="">All sources</option>OPTIONS</select></label>
<label>Decision<select id="kind"><option value="">All batches</option><option value="both skip">Both skipped</option><option value="both build">Both built</option><option value="only rule">Only rules built</option><option value="only model">Only model built</option><option value="different">Different layouts</option></select></label>
</nav>
<article aria-live="polite"><div class="grid" id="cards"></div><p id="summary"></p>
<section id="scroll"><table><thead><tr><th>UCI / batch</th><th>Queries</th><th>Tuned rules</th><th>Extra Trees</th><th>Rules ms</th><th>Model ms</th><th>Saved ms</th></tr></thead><tbody id="batches"></tbody></table></section>
<p>Largest slowdowns first. Expand a decision to see which columns led its covering indexes. Time saved is rules minus model. Negative numbers indicate slower execution.</p>
<h2>Full benchmark costs</h2>
<section><table><thead><tr><th>Stage</th><th>Rules (s)</th><th>Model (s)</th></tr></thead><tbody id="costs"></tbody></table></section>
</article><footer>Each batch uses the median of four paired trials. Filtering by decision excludes the shared setup for each database. The bottom table always covers all 15 sources. The estimate with label collection uses summed parallel job times through the last training batch. Timing runs repeat the same SQL. These are warm, read-only, in-memory snapshots.</footer></main>
<script>
const data=PAYLOAD,el=id=>document.getElementById(id),fmt=x=>x.toLocaleString('en-US');
const tr=arr=>'<tr>'+arr.map(x=>'<td>'+x+'</td>').join('')+'</tr>';
const layout=idx=>idx===null?'Keep':idx.length?'<details><summary>Build · '+idx.length+' indexes</summary>'+idx.join('<br>')+'</details>':'Build · no indexes';
function render(){
 const r=data[el('run').value],db=el('db').value,kind=el('kind').value;
 const rows=r.rows.filter(([id,k,n,a,b])=>{
 if(db&&id!==db)return false;
 if(kind==='different')return JSON.stringify(a)!==JSON.stringify(b);
 return !kind||kind===(a?(b?'both build':'only rule'):(b?'only model':'both skip'));
 }).sort((a,b)=>a[5]-a[6]-b[5]+b[6]);
 const seconds=(j,key)=>rows.reduce((s,row)=>s+row[j],0)/1000+(kind?0:db?r.setup[db][key]:r.totals[key].setup);
 const rule=seconds(5,'rule'),model=seconds(6,'model');
 const cards=[['Queries',fmt(rows.reduce((n,q)=>n+q[2],0))],['Rules',rule.toFixed(3)+' s'],['Model',model.toFixed(3)+' s'],['Time saved',rule?(100*(1-model/rule)).toFixed(2)+'%':'—']];
 el('cards').innerHTML=cards.map(([k,v])=>'<div>'+k+'<strong>'+v+'</strong></div>').join('');
 el('summary').textContent=rows.length+' batches. '+(kind?'Per-batch costs only.':'Includes setup.')+' Full-run database bootstrap interval for savings is '+r.ci.map(x=>x.toFixed(2)+'%').join(' to ')+'.';
 el('batches').innerHTML=rows.map(([id,k,n,a,b,x,y])=>tr([id+' / '+k,n,layout(a),layout(b),x.toFixed(2),y.toFixed(2),'<span class="'+(x>=y?'gain':'loss')+'">'+(x-y).toFixed(2)+'</span>'])).join('');
 const fields=[['setup','Load and profile'],['summary','Analyze SQL and candidates'],['inference','Choose layout'],['build','Build'],['execute','Render, run and fetch'],['cleanup','Teardown'],['unattributed','Other timed work'],['total','Serving total'],['including_fit','With offline fit'],['including_collection','With fit and shared labels']];
 el('costs').innerHTML=fields.map(([k,title])=>tr([title,r.totals.rule[k].toFixed(4),r.totals.model[k].toFixed(4)])).join('');
}
for(const key of ['run','db','kind'])el(key).onchange=render;
render();
</script></html>"""


def build():
    c=read(OPEN/"catalog/catalog.json")
    names=split(c,TEST)
    summary=read(ROOT/"summary.json")
    data={}
    for t in "ab":
        rows=[]
        setup={}
        for i,name in enumerate(names):
            with gzip.open(ROOT/f"{t}{i%3}"/f"db{i:02d}.json.gz") as fp:
                db=json.load(fp)
            setup[name]={a:db["setup"][a]/1e9 for a in ARMS}
            for j,b in enumerate(db["batches"],1):
                decisions=[[escape(col) for col in b["choices"][a][2]] if b["choices"][a][1] else None for a in ARMS]
                times=[median(v[0] for v in b["timings"][a])/1e6 for a in ARMS]
                rows.append([name,j,len(b["hashes"]),*decisions,*times])
        data[t]=dict(rows=rows,setup=setup,totals=summary[t]["totals"],ci=summary[t]["ci"])
    css=PREVIOUS.split("<style>")[1].split("</style>")[0]
    options="".join(f'<option value="{n}">{n} · {escape(c[n]["name"].strip())}</option>' for n in names)
    html=PAGE.replace("STYLE",css).replace("OPTIONS",options).replace("PAYLOAD",json.dumps(data,separators=(",",":")))
    (ROOT/"demo.html").write_text(html)


if __name__=="__main__":
    build()
