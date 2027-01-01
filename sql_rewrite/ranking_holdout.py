"""Held-out queries for the LFM3 SQL action-ranking experiment.

cases(schema) renders 24 fixed single-table queries for one renamed orders table. The schema
supplies .table, .date, .customer and .value; id and status keep their names, matching
selector_pilot.databases(). Every WHERE contains exactly one substr(<date>,1,7) = 'YYYY-MM'
term and exactly one <customer> + 0 = N term, so KEEP, MONTH, INTEGER and BOTH are all on the
menu for every case (compound_selector.expanded() spellings).

Validity rules that every case follows:
- one SELECT over one table and a WHERE clause; no joins, subqueries, CTEs or window functions;
- only functions in evaluator.FUNCTIONS (count, total, sum, min, max, coalesce, substr);
- every projection that is not a bare column has an alias, so SQL regenerated for a rewrite
  keeps the original column names;
- ordered=True exactly when there is an outer ORDER BY. Every ORDER BY is a total order (it
  ends in id or the GROUP BY key), and LIMIT only follows such an ORDER BY;
- months lie in the 2000-2030 data contract and customer literals are bare positive integers;
- no case is covered by selector_pilot.candidates()' legacy grammar (each has a non-legacy
  projection or clause).

Design axes are varied across cases. No case is mapped to an outcome:
- selectivity of each term: customer 1 and other customers, and months inside and outside
  the generated date range;
- AND versus OR, nesting, NOT, and an unindexed third OR branch;
- competing id and status access paths;
- scalar aggregates, single min/max, GROUP BY, row lists, and ORDER BY ... LIMIT.
The blend was designed with knowledge of workload.fixture and SQLite's planner. It was not
sampled from a query log.

Month and customer constants are new relative to selector_pilot (DEV and held-out),
compound_selector.training_cases() and compound_holdout. The one exception is customer 1,
which is reused on purpose. No expected action, ranking, rewrite, timing or answer is stored
here; outcomes come only from the evaluator's measurements.
"""
from .workload import Case


def cases(schema):
    t, d, c, v = schema.table, schema.date, schema.customer, schema.value
    rows = [
        ("and_count_total_c1",
         f"SELECT count(*) AS n, total({v}) AS spent FROM {t} WHERE {c} + 0 = 1 AND substr({d},1,7) = '2022-08'", False),
        ("and_count_total_c864",
         f"SELECT count(*) AS n, total({v}) AS spent FROM {t} WHERE {c} + 0 = 864 AND substr({d},1,7) = '2021-10'", False),
        ("and_count_coalesced_sum_c1",
         f"SELECT count(*) AS n, coalesce(sum({v}), 0) AS spent FROM {t} WHERE substr({d},1,7) = '2018-03' AND {c} + 0 = 1", False),
        ("and_count_total_latest_c2203",
         f"SELECT count(*) AS n, total({v}) AS spent, max({d}) AS latest FROM {t} WHERE substr({d},1,7) = '2024-07' AND {c} + 0 = 2203", False),
        ("and_priced_last_day_c731",
         f"SELECT max({d}) AS last_day FROM {t} WHERE {c} + 0 = 731 AND substr({d},1,7) = '2026-04' AND {v} IS NOT NULL", False),
        ("and_nonnegative_first_day_c1",
         f"SELECT min({d}) AS first_day FROM {t} WHERE substr({d},1,7) = '2021-01' AND {c} + 0 = 1 AND {v} >= 0", False),
        ("or_count_active_days_c1093",
         f"SELECT count(*) AS n, count(DISTINCT {d}) AS active_days, max({d}) AS latest FROM {t} WHERE {c} + 0 = 1093 OR substr({d},1,7) = '2020-06'", False),
        ("or_count_total_last_id_c1",
         f"SELECT count(*) AS n, total({v}) AS spent, max(id) AS last_id FROM {t} WHERE substr({d},1,7) = '2022-11' OR {c} + 0 = 1", False),
        ("or_rows_by_id_c1402",
         f"SELECT id, {d}, {v}, status FROM {t} WHERE substr({d},1,7) = '2009-06' OR {c} + 0 = 1402 ORDER BY id", True),
        ("three_way_or_count_priced_c38",
         f"SELECT count(*) AS n, count({v}) AS priced FROM {t} WHERE {c} + 0 = 38 OR substr({d},1,7) = '2025-03' OR {v} < 0", False),
        ("or_pair_returned_top_customers_c41",
         f"SELECT {c}, count(*) AS n FROM {t} WHERE ({c} + 0 = 41 OR substr({d},1,7) = '2023-02') AND status = 'returned' GROUP BY {c} ORDER BY n DESC, {c} LIMIT 5", True),
        ("or_status_groups_c1",
         f"SELECT status, count(*) AS n, max({d}) AS latest FROM {t} WHERE {c} + 0 = 1 OR substr({d},1,7) = '2024-10' GROUP BY status ORDER BY status", True),
        ("or_first_ids_limit_c1",
         f"SELECT id, {d} FROM {t} WHERE substr({d},1,7) = '2020-10' OR {c} + 0 = 1 ORDER BY id LIMIT 8", True),
        ("or_customer_groups_having_c517",
         f"SELECT {c}, count(*) AS n, total({v}) AS spent FROM {t} WHERE substr({d},1,7) = '2026-07' OR {c} + 0 = 517 GROUP BY {c} HAVING count(*) >= 2 ORDER BY n DESC, {c} LIMIT 6", True),
        ("month_and_customer_or_negative_c1",
         f"SELECT count(*) AS n, min(id) AS first_id FROM {t} WHERE substr({d},1,7) = '2023-04' AND ({c} + 0 = 1 OR {v} < 0)", False),
        ("customer_and_not_month_rows_c29",
         f"SELECT id, {d}, {v} FROM {t} WHERE {c} + 0 = 29 AND NOT (substr({d},1,7) = '2022-01') ORDER BY {d} DESC, id DESC", True),
        ("both_negated_totals_c14",
         f"SELECT count(*) AS n, total({v}) AS spent FROM {t} WHERE NOT ({c} + 0 = 14) AND NOT (substr({d},1,7) = '2025-08')", False),
        ("or_of_conjunctions_paid_c1638",
         f"SELECT count(*) AS n, sum({v}) AS value_sum FROM {t} WHERE (substr({d},1,7) = '2024-05' AND status = 'paid') OR ({c} + 0 = 1638 AND {v} > 0)", False),
        ("and_latest_rows_limit_c1",
         f"SELECT id, {d}, {v} FROM {t} WHERE {c} + 0 = 1 AND substr({d},1,7) = '2026-09' ORDER BY {d} DESC, id DESC LIMIT 5", True),
        ("and_earliest_rows_limit_c286",
         f"SELECT id, {d}, status FROM {t} WHERE substr({d},1,7) = '2020-04' AND {c} + 0 = 286 ORDER BY {d}, id LIMIT 3", True),
        ("and_value_ranked_limit_c1777",
         f"SELECT id, {d}, {v} FROM {t} WHERE {c} + 0 = 1777 AND substr({d},1,7) = '2021-03' ORDER BY {v} DESC, id LIMIT 10", True),
        ("and_daily_groups_c1",
         f"SELECT {d}, count(*) AS n, total({v}) AS spent FROM {t} WHERE substr({d},1,7) = '2020-02' AND {c} + 0 = 1 GROUP BY {d} ORDER BY {d}", True),
        ("id_window_and_terms_c1",
         f"SELECT count(*) AS n, total({v}) AS spent FROM {t} WHERE id BETWEEN 41000 AND 41600 AND {c} + 0 = 1 AND substr({d},1,7) = '2023-08'", False),
        ("new_status_and_terms_c1",
         f"SELECT count(*) AS n, max(id) AS last_id FROM {t} WHERE status = 'new' AND substr({d},1,7) = '2024-12' AND {c} + 0 = 1", False),
    ]
    out = [Case(name, sql, ordered) for name, sql, ordered in rows]
    # Structural checks only; nothing here looks at data, plans or timings.
    assert len(out) == 24 == len({case.name for case in out}) == len({case.sql for case in out})
    for case in out:
        assert case.sql.count(f"substr({d},1,7) = '") == 1, case.name
        assert case.sql.count(f"{c} + 0 = ") == 1, case.name
        assert case.ordered == (" ORDER BY " in case.sql), case.name
    return out
