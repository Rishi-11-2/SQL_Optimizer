"""Generate a self-contained view of saved comparisons."""
from .scale_report import ROOT,read


def render(s):
    def bars(k,title):
        v = s[k]
        width = v["ms"]/max(s[a]["ms"] for a in ("rule","model"))*100
        return f"""<div class="measure"><b>{title}</b><span><i style="width:{width:.3f}%"></i></span>
        <strong>{v['ms']/1000:,.3f} s</strong></div>"""
    def line(name,key,fmt=","):
        a,b = s["rule"][key],s["model"][key]
        return f"<tr><td>{name}</td><td>{a:{fmt}}</td><td>{b:{fmt}}</td></tr>"
    pct = s["ms_saved_pct"]
    return f"""<section>
    <h2>Model took {abs(pct):.2f}% {'less' if pct>0 else 'more'} time</h2>
    <p>{s['scored']:,} scored queries · {s['join']:,} joins · {s['databases']:,} databases</p>
    {bars("rule","Tuned rules")}{bars("model","ExtraTrees")}
    <p>The policies chose different SQL on <b>{s['different']:,}</b> queries. The model was faster overall on
    <b>{s['ahead']:,} of {s['databases']:,}</b> databases.</p>
    <table><tr><th>Measure</th><th>Rules</th><th>Model</th></tr>
    {line("Median decision (µs)","median_us",",.1f")}
    {line("95th percentile decision (µs)","p95_us",",.1f")}
    {line("All decisions (ms)","planning_ms",",.1f")}
    {line("Verified rewrites","changed")}
    {line("Rejected proposals","rejected")}
    {line("Strong wins on disagreements","wins")}
    </table>
    <details><summary>Sensitivity checks</summary>
    <p>Positive values mean less time for the model. Comparing first decisions gives {s['first_ms_saved_pct']:+.2f}%.
    Sharing execution costs on identical SQL gives {s['tie_adjusted_ms_saved_pct']:+.2f}%.
    Leaving out the two databases that contributed the largest model gains gives {s['without_best_2_pct']:+.2f}%.</p></details>
    </section>"""


def build():
    q = read(ROOT/"sqale.json")["scopes"]
    data = [("SQaLe 100k",q["100k"]),("All SQaLe",q["all"]),("SQaLe joins",q["joins"]),
            ("Eligible SQaLe",q["eligible"]),("Generated 100k",read(ROOT/"stress.json")["scopes"]["all"]),
            ("BIRD",read(ROOT/"bird.json")["scopes"]["all"])]
    tabs = "".join(f'<input name="scope" type="radio" id="s{i}" {"checked" if not i else ""}><label for="s{i}">{name}</label>' for i,(name,_) in enumerate(data))
    choices = ",".join(f"#s{i}:checked~section:nth-of-type({i+1})" for i in range(len(data)))
    html = """<!doctype html><html lang="en"><meta charset="utf-8"><title>SQLite · 100k generalization test</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
body{font:16px/1.55 system-ui;background:#f5f6f1;color:#142d36;margin:0}
header{background:#112e38;color:#fff;padding:34px 0}header div,main{width:min(92%,900px);margin:auto}
header b{color:#7fecd3;letter-spacing:.12em;font-size:13px}h1{line-height:1.1;letter-spacing:-.04em;font-size:clamp(28px,4vw,46px);margin:15px 0}
main{padding:22px 0}p{font-size:15px}label,summary{cursor:pointer}label{display:inline-block;padding:7px 12px;border:1px solid #769494;border-radius:10px;margin:0 5px 6px 0;font-size:14px}
input{position:absolute;opacity:0}input:focus-visible+label{outline:3px solid #317fcf}input:checked+label{background:#142d36;color:white}
section{display:none;border-radius:16px;padding:4px 4% 22px;background:white;margin:10px 0 16px;border:1px solid #d2dedb}
VISIBLE{display:block}h2{margin-bottom:0;letter-spacing:-.03em}
table{border-collapse:collapse;width:100%;text-align:right;font-size:14px}th,td{padding:10px;border-bottom:1px solid #dce8e1}
th{background:#dcebe7}th:first-child,td:first-child{text-align:left}summary{margin-top:16px;color:#126953}
.measure{display:grid;align-items:center;grid-template-columns:95px 1fr 95px;gap:10px;font-size:14px;margin:10px 0}
.measure strong{text-align:right}i{display:block;height:14px;background:#637399;border-radius:5px}.measure+.measure i{background:#08846a}
small{color:#49616b}body{font-variant-numeric:tabular-nums}
</style><header><div><b>SQLITE / KAGGLE CPU / FROZEN MODEL</b><h1>Does the optimizer generalize?</h1>
<p>Compare tuned rules with a 32-tree selector. Each measurement includes choosing the SQL, executing it and fetching the rows.</p>
</div></header><main>TABS PANES
<small>SQaLe uses semi-synthetic SQLite databases. Its four views overlap. The generated workload gives the selector a choice on every query. BIRD uses published SQL from 28 separate databases.
A strong win requires 1.10× median speedup and eight of ten faster pairs. Training, setup and offline verification are excluded. Times sum per-query medians.</small></main></html>"""
    (ROOT/"demo.html").write_text(html.replace("VISIBLE",choices).replace("TABS",tabs).replace("PANES","".join(render(s) for _,s in data)))


if __name__=="__main__":
    build()
