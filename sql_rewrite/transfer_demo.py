"""Render the audited join results into one asset-free offline HTML file."""
from html import escape
from statistics import median

from .transfer_report import ROOT,read,run


def rows(name,extended):
    saved = read(ROOT/name/"bench.json")
    extra = read(ROOT/name/"retry.json")["databases"] if extended else {}
    fixes = {r["hash"]:r for group in extra.values() for r in group}
    return [(db,fixes.get(r["hash"],r)) for db,group in saved["databases"].items() for r in group]


def section(name,extended):
    key = ("extended" if extended else "summary")
    report = read(ROOT/(key+".json"))["results"][int(name=="b")]
    data = rows(name,extended)
    total = report["scopes"]["all"]
    lines,detail = [],[]
    for scope,v in report["scopes"].items():
        loss = v["saved_pct"]<0
        lines.append(f"""<tr><td>{escape(scope)}</td><td>{v['scored']}/{v['total']}</td>
        <td>{v['different']}</td><td>{v['rule']['ms']/1000:.4f}</td><td>{v['model']['ms']/1000:.4f}</td>
        <td class="{'loss' if loss else 'gain'}">{v['saved_pct']:+.2f}%</td></tr>""")
    def delta(pair):
        r = pair[1]
        return median(r["total_ms"]["rule"])-median(r["total_ms"]["model"])
    changes = sorted((p for p in data if p[1].get("different")),key=delta,reverse=True)
    scale = max(abs(delta(p)) for p in changes)
    for db,r in changes:
        saved = delta((db,r))
        counts = sum(a<b for a,b in zip(r["total_ms"]["model"],r["total_ms"]["rule"]))
        detail.append(f"""<tr><td>{escape(db)} · {r['id']}</td><td>{r["actions"]["rule"]}</td>
        <td>{r["actions"]["model"]}</td><td>{counts}/10</td><td>{saved:+.1f}</td>
        <td><i style="width:{100*abs(saved)/scale:.2f}%" class="{'bad' if saved<0 else ''}"></i></td></tr>""")
    excluded = "".join(f"<li>{escape(db)} · {r['id']} — {escape(r['error'])}</li>" for db,r in data if "error" in r)
    return f"""<section>
    <h2>{total['saved_pct']:.2f}% less time <span>on {total['scored']} scored queries</span></h2>
    <p>Seed {report['seed']} · SQLite {report['sqlite']} · Median selection time
    {total['model']['decision_us']:.0f} µs for the model and {total['rule']['decision_us']:.0f} µs for rules</p>
    <div><table><thead><tr><th>Database</th><th>Scored</th><th>Different</th><th>Rules (s)</th>
    <th>Model (s)</th><th>Time saved</th></tr></thead><tbody>{''.join(lines)}</tbody></table></div>
    <p>Totals include selection, execution and fetching. Giving both policies the same execution time on
    identical choices leaves {total['shared_ms_saved_pct']:.2f}% savings. Model rewrites rejected by the verifier
    numbered {total['model']['rejected']}.</p>
    <h3>Where the decisions differed</h3>
    <p>Each row identifies a published SQL statement by its zero-based index in the pinned BIRD training file.
    Filter adds a membership test before an inner join. Keep runs the original.</p>
    <div><table><thead><tr><th>Query</th><th>Rules</th><th>Model</th><th>Pairs faster</th>
    <th>Saved (ms)</th><th>Relative saving</th></tr></thead><tbody>{''.join(detail)}</tbody></table></div>
    <details><summary>Excluded inputs ({len(data)-total['scored']})</summary><ul>{excluded}</ul></details>
    </section>"""


def build():
    run()
    run(extended=True)
    labels = ["A · Primary","B · Primary","A · Extended","B · Extended"]
    controls = "".join(f'<input type="radio" id="t{i}" name="run" {"checked" if i==0 else ""}><label for="t{i}">{s}</label>'
                       for i,s in enumerate(labels))
    panes = "".join(section(n,ext) for ext in (False,True) for n in ("a","b"))
    css = ",".join(f"#t{i}:checked~section:nth-of-type({i+1})" for i in range(4))
    page = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>SQLite · Learning when to keep the original</title>
<style>
*{box-sizing:border-box}body{font:16px/1.55 system-ui;margin:0;background:#f5f6f1;color:#142d36}
header{background:#112e38;color:white;padding:40px 0}main,header div{width:min(94%,1000px);margin:auto}
header b{letter-spacing:.1em;color:#8ef4d3;font:700 13px monospace}h1{font-size:clamp(27px,4vw,45px);line-height:1.15;letter-spacing:-.04em}
main{padding:22px 0 40px}p{font-size:15px;max-width:860px}h2{font-size:30px;letter-spacing:-.03em}
span{font-weight:400;font-size:20px}label,summary{cursor:pointer}input{opacity:0;position:absolute}
label{display:inline-block;margin:6px 6px 0 0;padding:8px 15px;border:1px solid #8eaeac;border-radius:10px}
input:checked+label{background:#153941;color:#fff}input:focus-visible+label{outline:3px solid #357cdb}
section{display:none}SECTION_RULE{display:block}section div{overflow:auto;border-radius:12px;border:1px solid #d3dedb}
table{width:100%;background:#fff;font-variant-numeric:tabular-nums;border-collapse:collapse;font-size:14px;text-align:right}
th,td{white-space:nowrap;padding:11px;border-bottom:1px solid #e8efed}th{background:#dcebe7}
td:first-child,th:first-child{text-align:left}tbody tr:hover{background:#eff9f6}i{display:block;height:9px;background:#129378;border-radius:5px}
i.bad{background:#bf6144}.loss{color:#a6462d}.gain,summary{color:#09614e}details{margin:18px 0}
</style><header><div><b>SQLITE / KAGGLE CPU / MEASURED RESULTS</b>
<h1>Learning when to keep the original SQL</h1>
<p>A 32-tree model competes with tuned rewrite rules on published joins from three held-out databases.
Both policies can choose the same alternatives. The model also estimates how the plan changes and how many rows reach each lookup.</p>
</div></header><main><p>Compare two independently ordered runs on the same queries. Extended results add separate retries
for inputs that exceeded the original limits. Two queries reference a missing column, so the strict all-input target remains unmet.</p>
CONTROLS PANES
<p>Measurements exclude training, model loading and offline correctness checks. Results apply to these database snapshots.
Most savings came from the authors database. These are project holdouts from the BIRD training release.</p></main></html>"""
    (ROOT/"demo.html").write_text(page.replace("SECTION_RULE",css).replace("CONTROLS",controls).replace("PANES",panes))


if __name__=="__main__":
    build()
