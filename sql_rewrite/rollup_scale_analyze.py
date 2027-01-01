"""Independent arithmetic checker and Markdown table formatter for rollup_scale.json."""
import hashlib
import json
from pathlib import Path
import sys

from .arrival_sources import PILOT, TEST, TRAIN
from .fetch_pilot import REGIMES
from .rollup_scale import (
    ARMS,
    MEMO_ARMS,
    PAIR_COMPARISONS,
    PRIMARY_ARMS,
    PRIMARY_SAVING_THRESHOLD,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_JSON = ROOT / 'results/sql_selector/rollup/scale/rollup_scale.json'
DEFAULT_PROTOCOL = ROOT / 'results/sql_selector/rollup/scale/PROTOCOL.md'


def verify_report(data, protocol_path=DEFAULT_PROTOCOL):
    """Independently verify identities, splits, protocol SHA, and memo/repeat totals."""
    checks = []
    cfg = data['config']
    sites = cfg['test_sites']
    assert sites == list(TEST), f'unexpected test sites: {sites}'
    assert set(sites).isdisjoint(PILOT) and set(sites).isdisjoint(TRAIN)
    assert cfg['pilot_sites_accessed'] is False
    assert cfg['train_sites_accessed'] is False
    assert cfg['no_training'] is True
    assert list(cfg['all_arms']) == list(ARMS)
    checks.append('disjoint_test_sites_only')

    if protocol_path is not None and Path(protocol_path).is_file():
        disk_sha = hashlib.sha256(Path(protocol_path).read_bytes()).hexdigest()
        assert data['protocol_sha'] == disk_sha, (
            f'protocol_sha mismatch: json={data["protocol_sha"]} disk={disk_sha}'
        )
        checks.append('protocol_sha_matches_frozen_file')

    site_map = data['test_sites']
    assert set(site_map.keys()) == set(TEST)

    sum_req = 0
    sum_dist = 0
    sum_rep = 0
    sum_rows = 0
    arm_acc = {a: {'base': 0.0, 'setup': 0.0, 'loop': 0.0, 'query': 0.0, 'pb': 0.0, 'tot': 0.0} for a in ARMS}
    for site in TEST:
        s = site_map[site]
        req = s['requests']
        assert req['n_requests'] == 10_000
        assert req['n_distinct'] + req['n_repeats'] == req['n_requests']
        assert sum(v['n_requests'] for v in req['by_regime'].values()) == req['n_requests']
        assert sum(b['new_distinct'] for b in req['by_block']) == req['n_distinct']
        assert sum(b['repeat_requests'] for b in req['by_block']) == req['n_repeats']
        assert s['meta']['orders'][1] == list(reversed(s['meta']['orders'][0]))
        assert set(s['meta']['orders'][0]) == set(ARMS)

        sum_req += req['n_requests']
        sum_dist += req['n_distinct']
        sum_rep += req['n_repeats']
        sum_rows += s['meta']['rows']

        for arm in ARMS:
            for p in (0, 1):
                r = s['passes'][p]['arms'][arm]
                assert r['loop_wall_ns'] >= r['query_ns']
                assert abs(r['post_base_total_ns'] - (r['setup_build_ns'] + r['loop_wall_ns'])) < 1e-6
                assert abs(r['total_ns'] - (r['base_build_ns'] + r['post_base_total_ns'])) < 1e-6
                if arm in MEMO_ARMS:
                    assert r['memo']['misses'] == req['n_distinct']
                    assert r['memo']['hits'] == req['n_repeats']
                    assert r['memo']['entries'] == req['n_distinct']
                    assert r['memo']['hit_ns'] + r['memo']['miss_ns'] == r['query_ns']
            m = s['arm_means'][arm]
            p0 = s['passes'][0]['arms'][arm]
            p1 = s['passes'][1]['arms'][arm]
            for mk, rk in (
                ('base_build_ns', 'base_build_ns'),
                ('setup_build_ns', 'setup_build_ns'),
                ('loop_wall_ns', 'loop_wall_ns'),
                ('query_ns', 'query_ns'),
                ('post_base_total_ns', 'post_base_total_ns'),
                ('total_ns', 'total_ns'),
            ):
                assert abs(m[mk] - 0.5 * (p0[rk] + p1[rk])) < 1e-3
            arm_acc[arm]['base'] += m['base_build_ns']
            arm_acc[arm]['setup'] += m['setup_build_ns']
            arm_acc[arm]['loop'] += m['loop_wall_ns']
            arm_acc[arm]['query'] += m['query_ns']
            arm_acc[arm]['pb'] += m['post_base_total_ns']
            arm_acc[arm]['tot'] += m['total_ns']

    tot = data['totals']
    assert tot['total_rows'] == sum_rows
    assert tot['n_requests'] == sum_req == 100_000
    assert tot['n_distinct_per_site_sum'] == sum_dist
    assert tot['n_repeats_per_site_sum'] == sum_rep
    checks.append('request_repeat_and_memo_counts_exact')

    for arm in ARMS:
        am = tot['arm_means'][arm]
        assert abs(am['base_build_ns'] - arm_acc[arm]['base']) < 1e-2
        assert abs(am['setup_build_ns'] - arm_acc[arm]['setup']) < 1e-2
        assert abs(am['loop_wall_ns'] - arm_acc[arm]['loop']) < 1e-2
        assert abs(am['query_ns'] - arm_acc[arm]['query']) < 1e-2
        assert abs(am['post_base_total_ns'] - arm_acc[arm]['pb']) < 1e-2
        assert abs(am['total_ns'] - arm_acc[arm]['tot']) < 1e-2
        assert abs(sum(am['by_regime_ns'].values()) - am['query_ns']) < 1e-1
        assert abs(sum(am['by_block_ns']) - am['query_ns']) < 1e-1

    for label, arm, ref in PAIR_COMPARISONS:
        c = tot['comparisons'][label]
        exp_tot = 1.0 - arm_acc[arm]['tot'] / arm_acc[ref]['tot']
        exp_pb = 1.0 - arm_acc[arm]['pb'] / arm_acc[ref]['pb']
        exp_loop = 1.0 - arm_acc[arm]['loop'] / arm_acc[ref]['loop']
        assert abs(c['total_saving_frac'] - exp_tot) < 1e-9
        assert abs(c['post_base_saving_frac'] - exp_pb) < 1e-9
        assert abs(c['loop_wall_saving_frac'] - exp_loop) < 1e-9

    pv = tot['primary_verdict']
    exp_gvc = 1.0 - arm_acc['grouped']['tot'] / arm_acc['covering']['tot']
    assert abs(pv['observed_total_saving_frac'] - exp_gvc) < 1e-9
    assert pv['passes_point_estimate'] == (exp_gvc >= PRIMARY_SAVING_THRESHOLD)
    checks.append('all_timing_and_comparison_identities_exact')
    return checks


def _ms(ns):
    return f'{ns / 1e6:,.1f}'


def _s(ns):
    return f'{ns / 1e9:.3f}'


def _pct(frac):
    return f'{frac * 100:+.2f}%'


def _ratio(ref_ns, arm_ns):
    return f'{ref_ns / arm_ns:.2f}x' if arm_ns else 'n/a'


def _kib(b):
    return f'{b / 1024:,.0f} KiB'


def format_summary(data):
    tot = data['totals']
    lines = []
    lines.append(f'SQLite: {data["sqlite"]}')
    lines.append(f'Protocol SHA-256: {data["protocol_sha"]}')
    lines.append(f'Job elapsed: {data["job_elapsed_ns"] / 1e9:.2f} s')
    lines.append(
        f'Total rows: {tot["total_rows"]:,}; Requests: {tot["n_requests"]:,}; '
        f'Sum per-site distinct: {tot["n_distinct_per_site_sum"]:,}; '
        f'Sum per-site repeats: {tot["n_repeats_per_site_sum"]:,} ({tot["repeat_frac"]*100:.2f}%); '
        f'Non-empty requests: {tot["nonempty_requests"]:,}'
    )
    pv = tot['primary_verdict']
    lines.append(
        f'PRIMARY grouped vs covering: {_pct(pv["observed_total_saving_frac"])} '
        f'95% CI [{pv["observed_ci95_low"]*100:+.2f}%, {pv["observed_ci95_high"]*100:+.2f}%] '
        f'point_pass={pv["passes_point_estimate"]} ci_pass={pv["passes_ci95_low"]} '
        f'sites>=10%={pv["sites_ge_10pct_total"]}/{pv["n_sites"]} '
        f'both_passes_win={pv["sites_beat_covering_total_both_passes"]}/{pv["n_sites"]} '
        f'both_passes>=10%={pv["sites_ge_10pct_both_passes"]}/{pv["n_sites"]}'
    )

    lines.append('\n### Aggregate Arms (10 sites, 100,000 requests, mean of 2 passes)')
    lines.append('| Arm | Base (s) | Setup (s) | Query Sum (s) | Full Loop (s) | Loop OH (ms) | Post-Base (s) | Total (s) | Extra DB | Memo Est |')
    lines.append('| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |')
    for arm in ARMS:
        a = tot['arm_means'][arm]
        eb = tot['extra_bytes'][arm]
        ep = tot['extra_pages'][arm]
        memo_s = _kib(a['memo']['shallow_memo_bytes_est']) if a['memo'] else '—'
        lines.append(
            f'| `{arm}` | {_s(a["base_build_ns"])} | {_s(a["setup_build_ns"])} | '
            f'{_s(a["query_ns"])} | {_s(a["loop_wall_ns"])} | {_ms(a["loop_overhead_ns"])} | '
            f'{_s(a["post_base_total_ns"])} | {_s(a["total_ns"])} | '
            f'+{_kib(eb)} (+{ep:,} p) | {memo_s} |'
        )

    lines.append('\n### Pairwise Comparisons (aggregate)')
    lines.append('| Comparison | Total Saving | Total 95% CI | Post-Base Saving | Full Loop Saving | Speedup (Total) | Site Wins | Break-Even (Δsetup / raw) |')
    lines.append('| --- | ---: | --- | ---: | ---: | ---: | ---: | --- |')
    for label, arm, ref in PAIR_COMPARISONS:
        c = tot['comparisons'][label]
        b = tot['bootstrap'][label]['total_ns']
        a_ns = tot['arm_means'][arm]['total_ns']
        r_ns = tot['arm_means'][ref]['total_ns']
        bed = f'{c["breakeven_requests_delta_setup"]:,.1f}' if c['breakeven_requests_delta_setup'] is not None else 'n/a'
        ber = f'{c["breakeven_requests_raw_setup"]:,.1f}' if c['breakeven_requests_raw_setup'] is not None else 'n/a'
        lines.append(
            f'| `{arm}` vs `{ref}` | {_pct(c["total_saving_frac"])} | '
            f'[{b["ci95_low"]*100:+.2f}%, {b["ci95_high"]*100:+.2f}%] | '
            f'{_pct(c["post_base_saving_frac"])} | {_pct(c["loop_wall_saving_frac"])} | '
            f'{_ratio(r_ns, a_ns)} | {b["site_wins"]}/10 | {bed} / {ber} |'
        )

    lines.append('\n### Per-Site Totals & Key Ratios')
    lines.append('| Site | Rows | Groups | Dist / Rep | cov Tot (s) | grp Tot (s) | pfx Tot (s) | cm Tot (s) | gm Tot (s) | g/c | p/c | g/p | gm/cm | g/cm |')
    lines.append('| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |')
    for site in TEST:
        s = data['test_sites'][site]
        m = s['meta']
        rq = s['requests']
        am = s['arm_means']
        c = s['comparisons']
        lines.append(
            f'| `{site}` | {m["rows"]:,} | {m["n_groups"]:,} | '
            f'{rq["n_distinct"]:,} / {rq["n_repeats"]:,} | '
            f'{_s(am["covering"]["total_ns"])} | {_s(am["grouped"]["total_ns"])} | '
            f'{_s(am["prefix"]["total_ns"])} | {_s(am["covering_memo"]["total_ns"])} | '
            f'{_s(am["grouped_memo"]["total_ns"])} | '
            f'{_pct(c["grouped_vs_covering"]["total_saving_frac"])} | '
            f'{_pct(c["prefix_vs_covering"]["total_saving_frac"])} | '
            f'{_pct(c["grouped_vs_prefix"]["total_saving_frac"])} | '
            f'{_pct(c["grouped_memo_vs_covering_memo"]["total_saving_frac"])} | '
            f'{_pct(c["grouped_vs_covering_memo"]["total_saving_frac"])} |'
        )

    lines.append('\n### Per-Site Footprints & Pass Consistency')
    lines.append('| Site | Base (KiB) | cov +KiB (+p) | grp +KiB (+p) | pfx +KiB (+p) | Memo Est (KiB) | g<c tot (p0/p1) | p<c tot (p0/p1) | g<p tot (p0/p1) | g<p pb (p0/p1) |')
    lines.append('| --- | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: | :---: |')
    for site in TEST:
        s = data['test_sites'][site]
        m = s['meta']
        fp = m['footprint']
        pc = s['pass_consistency']
        fmt_p = lambda arr: f'{"T" if arr[0] else "F"}/{"T" if arr[1] else "F"}'
        lines.append(
            f'| `{site}` | {m["base_bytes"]/1024:,.0f} | '
            f'+{fp["covering"]["extra_bytes"]/1024:,.0f} (+{fp["covering"]["extra_pages"]}) | '
            f'+{fp["grouped"]["extra_bytes"]/1024:,.0f} (+{fp["grouped"]["extra_pages"]}) | '
            f'+{fp["prefix"]["extra_bytes"]/1024:,.0f} (+{fp["prefix"]["extra_pages"]}) | '
            f'{fp["grouped_memo"]["shallow_memo_bytes_est"]/1024:,.1f} | '
            f'{fmt_p(pc["grouped_vs_covering"]["beats_ref_total"])} | '
            f'{fmt_p(pc["prefix_vs_covering"]["beats_ref_total"])} | '
            f'{fmt_p(pc["grouped_vs_prefix"]["beats_ref_total"])} | '
            f'{fmt_p(pc["grouped_vs_prefix"]["beats_ref_post_base"])} |'
        )

    lines.append('\n### Per-Regime Query Sum (10 sites, 25,000 requests/regime, s)')
    lines.append('| Regime | Sum Dist / Rep | covering | grouped | prefix | covering_memo | grouped_memo | g/c | p/c |')
    lines.append('| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |')
    for r in REGIMES:
        rr = tot['by_regime_requests'][r]
        vals = {a: tot['arm_means'][a]['by_regime_ns'][r] for a in ARMS}
        lines.append(
            f'| `{r}` | {rr["n_distinct_per_site_sum"]:,} / {rr["n_repeats_per_site_sum"]:,} | '
            f'{_s(vals["covering"])} | {_s(vals["grouped"])} | {_s(vals["prefix"])} | '
            f'{_s(vals["covering_memo"])} | {_s(vals["grouped_memo"])} | '
            f'{_pct(1.0 - vals["grouped"]/vals["covering"])} | '
            f'{_pct(1.0 - vals["prefix"]/vals["covering"])} |'
        )

    lines.append('\n### Memoization Hit vs Miss Latency (aggregate)')
    lines.append('| Arm | Entries (sum) | Hits | Misses | Hit Frac | Hit Time (s) | Miss Time (s) | Mean Hit (µs) | Mean Miss (µs) | Shallow Est (KiB) |')
    lines.append('| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |')
    for arm in MEMO_ARMS:
        mm = tot['arm_means'][arm]['memo']
        lines.append(
            f'| `{arm}` | {mm["entries"]:,} | {mm["hits"]:,} | {mm["misses"]:,} | '
            f'{mm["hit_frac"]*100:.2f}% | {_s(mm["hit_ns"])} | {_s(mm["miss_ns"])} | '
            f'{mm["mean_hit_ns"]/1e3:.2f} | {mm["mean_miss_ns"]/1e3:.2f} | '
            f'{mm["shallow_memo_bytes_est"]/1024:,.1f} |'
        )

    return '\n'.join(lines)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    path = Path(argv[0]) if argv else DEFAULT_JSON
    data = json.loads(path.read_text())
    checks = verify_report(data)
    print('CHECKS_PASSED:', ', '.join(checks))
    print(format_summary(data))


if __name__ == '__main__':
    main()
