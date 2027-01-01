"""Build a portable, offline report from saved Kaggle artifacts, without timing SQL."""
from html import escape
import hashlib
import json
from pathlib import Path
import re
from statistics import median

from .nested import materializations

ROOT = Path(__file__).resolve().parents[1]/"results/sql_selector/nested"


def read(path):
    return json.loads((ROOT/path).read_text())


def query_text():
    logs = read("input/sql-nested-input.log")
    return {s[:3]:s[4:].split(" ('CO-ROUTINE",1)[0] for r in logs
            if (s:=r["data"]).startswith(("518 ","701 "))}


def panel(title,q,plan,t,method):
    plan_html = "\n".join(escape(s) for s in plan)
    sql = re.sub(r" (INNER JOIN|WHERE|GROUP BY|ORDER BY|FROM|SELECT) ",r"\n\1 ",q)
    return f"""<article><div class="line"><b>{title}</b><strong>{t}</strong></div>
    <small>{method}</small><pre>{escape(sql)}</pre>
    <h3>EXPLAIN QUERY PLAN</h3><pre class="plan">{plan_html}</pre></article>"""


def case(idx,r,guard,q):
    assert hashlib.sha256(q.encode()).hexdigest()==r["hash"]==guard["hash"]
    (kind,alt), = materializations(q)
    assert r["equivalent"] and kind==r["action"]==guard["action"]
    a = panel("Original",q,r["plans"][0],f'{r["original_ms"]/1000:.2f} s',"One full execution")
    b = panel("Materialized",alt,r["plans"][1],f'{median(r["rewrite_ms"]):.1f} ms',
              "Median of ten executions including SQL construction")
    return f"""<section><div class="line"><h2>{escape(r['db'])} &nbsp; / &nbsp; #{idx}</h2>
       <b class="match">✓ Matched {guard['rows']:,} row{'s' if guard['rows']!=1 else ''}</b></div>
       <p>The inner result can be recomputed during the outer scan. Materializing it lets SQLite reuse it.</p>
       <div class="pair">{a}{b}</div>
       <p>A separate worker timed selection and fetching together. Rules took
       {median(guard['times_ms']['rule']):.1f} ms and the model path took
       {median(guard['times_ms']['model']):.1f} ms. Both used the same rule.</p></section>"""


def bench(prefix,label):
    data = read(prefix+label+"/"+label+".json")
    s = data["total"]
    saved = s["saved_pct"]
    title = ("Decision tree" if prefix else "ExtraTrees") + " · " + ("BIRD" if label=="published" else "Generated")
    if prefix=="bounds/":
        title = "Decision tree with early exits · Generated"
    def bar(arm,name):
        t = s[arm]["total_ms"]
        width = 100*t/max(s[k]["total_ms"] for k in ("rule","model"))
        return f'<div class="bar"><span>{name}</span><i style="width:{width:.2f}%"></i><b>{t/1000:,.3f} s</b></div>'
    db_rows = "".join(f'<tr><td>{escape(name)}</td><td>{v["valid"]}</td><td>{v["different"]}</td>'
                      f'<td>{v["rule"]["total_ms"]:.2f}</td><td>{v["model"]["total_ms"]:.2f}</td></tr>'
                      for name,v in data["databases"].items())
    return f"""<article><h2>{title}</h2><p>{s["valid"]:,} of {s["queries"]:,} scored · {s["different"]:,} different choices</p>
      {bar('rule','Rules')}{bar('model','Model')}
      <p>Model time was <b>{abs(saved):.3f}% {'lower' if saved>0 else 'higher'}</b>.
      Median decision time was {s['model']['median_us']:.1f} µs.</p>
      <details><summary>Inspect database timings</summary><div class="scroll"><table>
      <tr><th>Database</th><th>Scored</th><th>Differ</th><th>Rules ms</th><th>Model ms</th></tr>
      {db_rows}</table></div></details></article>"""


PAGE = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SQLite • Inside a slow subquery</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f5f6f1;color:#142d36;font:16px/1.55 system-ui}
main,header div{width:min(1140px,92%);margin:auto}header{background:#112e38;color:#fff;padding:44px 0}
label,summary{cursor:pointer}small,p,summary{font-size:14px}small{color:#536974}
h1{font-size:clamp(29px,4.6vw,56px);line-height:1.12;letter-spacing:-.045em;margin:14px 0}
h2{font-size:20px;margin:0}h3,header b{font:700 12px monospace;letter-spacing:1.5px}
header b{color:#7fecd3}header p{color:#c1d9db;max-width:740px;margin-bottom:0}
main{padding:32px 0}section{display:none;padding:24px 0 12px}.pair{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px}
article{background:white;border:1px solid #d2dedb;border-radius:14px;padding:22px}
.line{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:8px}
strong{font-size:22px;letter-spacing:-.03em}pre{font:13px/1.65 ui-monospace,monospace;white-space:pre-wrap;overflow-wrap:anywhere}
.plan{background:#142f39;color:#d5e6ed;padding:15px;border-radius:8px;margin-bottom:0}
.plan::first-line{color:#8cf4d8}input{position:absolute;opacity:0}
label,.match{display:inline-block;font-size:14px;border-radius:8px;padding:8px 14px;font-weight:600}
label{border:1px solid #a8babb;margin:0 4px 6px 0}.match{color:#11624f;background:#d3f5e9}
input:focus-visible+label{outline:3px solid #366ee0}input:checked+label{background:#142f39;color:white}
#one:checked~section:first-of-type,#two:checked~section:nth-of-type(2){display:block}
.bar{display:grid;grid-template-columns:56px 1fr 90px;align-items:center;font-size:14px;gap:10px}
.bar i{height:10px;border-radius:6px;background:#667790}.bar+.bar i{background:#00957a}
.bar b{text-align:right;font-variant-numeric:tabular-nums}.scroll{overflow:auto;max-height:300px}
table{width:100%;font-size:12px;text-align:right}td,th{padding:6px;border-bottom:1px solid #eee}
td:first-child,th:first-child{text-align:left}summary,a{color:#146255}footer{padding:22px 0}
@media(max-width:800px){.pair{grid-template-columns:minmax(0,1fr)}article{padding:15px}}
</style><header><div><b>SQLITE &nbsp; / &nbsp; KAGGLE CPU &nbsp; / &nbsp; RECORDED EXPERIMENT</b>
<h1>Inside a slow subquery</h1><p>Explore two known BIRD queries and their verified rewrites.
Then see what happened when a learned selector faced fresh SQL.</p></div></header><main>
<input type="radio" name="case" id="one" checked><label for="one">01 &nbsp; Named CTE</label>
<input type="radio" name="case" id="two"><label for="two">02 &nbsp; Derived table</label>
@CASES@
<hr><h2>Can a model beat tuned rules?</h2>
<p>Each comparison uses its own held-out queries. Times include choosing the rewrite and fetching the result.
Identical choices share one execution measurement. Different choices use ten paired runs.
Training, initialization and offline validation are excluded.</p>
<div class="pair">@BENCH@</div>
<footer><small>Generated workloads vary data, projections, indexes and predicates within a small set of SQL families.
The published queries come from separate databases in the <a href="https://bird-bench.github.io/">BIRD</a>
training release. Equality was checked on the measured snapshots. The two examples above are excluded from the held-out results.</small></footer>
</main></html>"""


if __name__=="__main__":
    queries = query_text()
    guard = read("v2/guard/guard.json")
    cases = "".join(case(i,r,guard[i],queries[i]) for i,r in read("regression/regression.json").items())
    bench_html = "".join(bench(p,z) for p in ("v2/","") for z in ("stress","published"))
    bench_html += bench("bounds/","stress")
    (ROOT/"demo.html").write_text(PAGE.replace("@CASES@",cases).replace("@BENCH@",bench_html))
