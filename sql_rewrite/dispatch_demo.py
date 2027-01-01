"""Render audited, offline comparisons without loading raw SQL or dataset rows."""
import json
from .dispatch_package import RESULT,read

PAGE="""<!doctype html><html lang="en"><meta charset="utf-8">
<title>SQLite · Planning cost</title><meta name="viewport" content="width=device-width,initial-scale=1">
<style>
*{box-sizing:border-box}body{margin:0;background:#f2f4f1;color:#122c30;font:16px/1.55 system-ui}
main{max-width:970px;margin:auto;padding:4vw}header{margin:20px 0 30px}small{letter-spacing:.08em;font-weight:650}
h1{letter-spacing:-.045em;font-size:clamp(31px,5vw,52px);line-height:1.07;margin:14px 0}
h2{font-size:20px}p{max-width:76ch}nav,.stats{display:flex;gap:14px;flex-wrap:wrap}
label{display:grid;gap:4px;font-size:14px}select{padding:10px;font:inherit;border:1px solid #b4c6c6;border-radius:6px;background:white}
section{margin:20px 0;padding:20px;background:white;border:1px solid #d8e1dd;border-radius:12px}
.stats div{flex:1;min-width:150px}.stats strong{display:block;font-size:30px;font-variant-numeric:tabular-nums}
.row{display:grid;grid-template-columns:minmax(85px,1fr) 2fr 88px;gap:12px;align-items:center;margin:10px 0}
.row span:last-child{text-align:right;font-variant-numeric:tabular-nums}
.track{background:#edf1f0}i{display:block;height:14px;background:#007468}.loss i{background:#c14c2c}
footer{font-size:14px;color:#475e5f;margin-bottom:30px}
</style><main><header><small>SQLITE &nbsp; / &nbsp; KAGGLE CPU &nbsp; / &nbsp; 100,000 READS</small>
<h1>When does planning pay off?</h1>
<p>A decision tree decides whether to price a temporary join and its indexes. If it skips that work, two smaller policies pick access paths for aggregates and ordered reads. Compare the combined model with each control.</p></header>
<nav><label>Timing run<select id="run"><option value="a">A · 4721</option><option value="b">B · 6817</option></select></label>
<label>Compare model with<select id="ref"><option value="rule">Tuned rules</option><option value="gate">Learned gate + rules</option><option value="full">Always price layouts</option><option value="skip">Always skip pricing</option></select></label></nav>
<article aria-live="polite"><section class="stats" id="stats"></section>
<section><h2>Time saved per database</h2><p>Shorter runs are green. A minus sign indicates a slowdown. Bar length shows the absolute percentage change.</p><div id="bars"></div></section>
<section><h2>Online costs by policy</h2><div id="times"></div><p id="charges"></p></section></article>
<footer>Both runs use identical generated statements on the same 15 UCI sources held out from fitting. Each total includes profiling and four trials summarized by their median per batch. The benchmark assumes a warm, immutable in-memory database. It covers a limited SQL grammar. <a href="README.md">Method and limitations</a></footer></main>
<script>
const data=DATA, el=id=>document.getElementById(id), sec=x=>x.toFixed(3)+' s', pct=x=>x.toFixed(2)+'%';
function show(){
 const r=data[el('run').value], ref=el('ref').value, t=r.totals;
 const saved=v=>100*(1-v.model/v[ref]);
 const items=Object.entries(r.databases).map(([id,v])=>['UCI '+id,saved(v)]).sort((a,b)=>b[1]-a[1]);
 const cards=[['Control',sec(t[ref].total)],['Model',sec(t.model.total)],['Time saved',pct(100*(1-t.model.total/t[ref].total))],['Faster databases',items.filter(q=>q[1]>0).length+' / 15']];
 el('stats').innerHTML=cards.map(([k,v])=>'<div>'+k+'<strong>'+v+'</strong></div>').join('');
 function plot(id,rows,format){
  const max=Math.max(...rows.map(q=>Math.abs(q[1])),0.001);
  el(id).innerHTML=rows.map(([k,v])=>'<div class="row '+(v<0?'loss':'')+'"><span>'+k+'</span><div class="track"><i style="width:'+100*Math.abs(v)/max+'%"></i></div><span>'+format(v)+'</span></div>').join('');
 }
 plot('bars',items,pct);
 plot('times',[['Tuned rules',t.rule.total],['Model',t.model.total],['Gate + rules',t.gate.total],['Always price',t.full.total],['Always skip',t.skip.total]],sec);
 el('charges').textContent='Including fitting and estimated label collection, the model saved '+pct(r.offline.with_labels)+' against tuned rules. The target was 10%.';
}
el('run').onchange=el('ref').onchange=show;show()
</script></html>"""


if __name__=="__main__":
    data=read(RESULT/"summary.json")
    (RESULT/"demo.html").write_text(PAGE.replace("=DATA,", "="+json.dumps(data)+","))
