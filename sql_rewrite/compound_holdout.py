"""Held-out compound queries for the SQL rewrite selector.

cases(schema) renders fixed single-table queries for a renamed orders table. The schema
supplies .table, .date, .customer and .value; id and status keep their names, matching
selector_pilot.databases(). Only evaluator-whitelisted functions are used. Menu terms keep
the exact spellings substr(<date>,1,7) = 'YYYY-MM' and <customer> + 0 = N. No expected
action, rewrite or answer is stored here; outcomes come from the evaluator's measurements.
"""
from .workload import Case


def cases(schema):
    t, d, c, v = schema.table, schema.date, schema.customer, schema.value
    rows = [
        ("status_groups_month",
         f"SELECT status, count(*) AS n, total({v}) AS spent FROM {t} WHERE substr({d},1,7) = '2024-03' GROUP BY status ORDER BY status", True),
        ("customer_or_large_value",
         f"SELECT count(*) AS n, min({d}) AS earliest FROM {t} WHERE {c} + 0 = 15 OR {v} > 200", False),
        ("year_prefix_status_groups",
         f"SELECT status, count(*) AS n, avg({v}) AS mean_value FROM {t} WHERE substr({d},1,4) = '2025' AND {c} IS NOT NULL GROUP BY status ORDER BY status", True),
        ("customer_rows_positive_value",
         f"SELECT id, {d}, {v} FROM {t} WHERE {c} + 0 = 23 AND {v} > 0 ORDER BY id", True),
        ("id_list_month",
         f"SELECT id, {c}, status FROM {t} WHERE id IN (3, 4, 6, 1207, 23456, 40001) AND substr({d},1,7) = '2024-03' ORDER BY id", True),
        ("month_or_customer_totals",
         f"SELECT count(*) AS n, count(DISTINCT {c}) AS buyers FROM {t} WHERE substr({d},1,7) = '2023-11' OR {c} + 0 = 31", False),
        ("late_month_or_high_customer",
         f"SELECT count(*) AS n, total({v}) AS spent FROM {t} WHERE substr({d},1,7) >= '2026-11' OR {c} + 0 > 1795", False),
        ("new_status_not_month_top_customers",
         f"SELECT {c}, count(*) AS n FROM {t} WHERE status = 'new' AND NOT (substr({d},1,7) = '2025-06') GROUP BY {c} HAVING count(*) >= 3 ORDER BY n DESC, {c} LIMIT 10", True),
        ("paid_customer_id_bounds",
         f"SELECT min(id) AS first_id, max(id) AS last_id, count({v}) AS priced FROM {t} WHERE status = 'paid' AND {c} + 0 = 36", False),
        ("customer_list_month_list",
         f"SELECT id, {c}, {d} FROM {t} WHERE {c} + 0 IN (2, 3, 4) AND substr({d},1,7) IN ('2024-01', '2024-03') ORDER BY id", True),
        ("customer_and_month_or_returned",
         f"SELECT id, {d}, status FROM {t} WHERE {c} + 0 = 4 AND (substr({d},1,7) = '2024-01' OR status = 'returned') ORDER BY {d}, id", True),
        ("id_range_customer",
         f"SELECT id, {v}, status FROM {t} WHERE id BETWEEN 1 AND 40 AND {c} + 0 = 1 ORDER BY id", True),
        ("month_and_value_group",
         f"SELECT count(*) AS n, total({v}) AS spent, avg({v}) AS mean_value FROM {t} WHERE (substr({d},1,7) = '2021-08') AND ({v} >= 9 OR {v} IS NULL)", False),
        ("returned_value_extremes_top_customers",
         f"SELECT {c}, count(*) AS n, max({v}) AS top_value FROM {t} WHERE status = 'returned' AND ({v} = 237 OR {v} < 0) GROUP BY {c} HAVING count(*) >= 2 ORDER BY n DESC, {c} LIMIT 12", True),
        ("month_or_null_status_groups",
         f"SELECT status, count(*) AS n FROM {t} WHERE substr({d},1,7) = '2026-02' OR status IS NULL GROUP BY status ORDER BY status", True),
        ("customer_null_value_status_groups",
         f"SELECT status, count(*) AS n, max({d}) AS latest FROM {t} WHERE {v} IS NULL AND {c} + 0 = 12 GROUP BY status ORDER BY status", True),
        ("december_any_year",
         f"SELECT count(*) AS n, min(id) AS first_id, max({v}) AS top_value FROM {t} WHERE substr({d},1,7) = substr({d},1,4) || '-12' AND {v} IS NOT NULL", False),
        ("plain_customer_month_or_null_value",
         f"SELECT count({v}) AS priced, max(id) AS last_id FROM {t} WHERE {c} = 27 AND (substr({d},1,7) = '2025-09' OR {v} IS NULL)", False),
        ("known_status_month_customer",
         f"SELECT count(*) AS n, count(DISTINCT status) AS statuses, max(id) AS last_id FROM {t} WHERE status IS NOT NULL AND substr({d},1,7) = '2023-06' AND {c} + 0 = 1", False),
        ("scaled_customer_not_new",
         f"SELECT id, {v} FROM {t} WHERE {c} * 1 = 33 AND status IS NOT 'new' ORDER BY id", True),
        ("not_customer_recent_dates",
         f"SELECT {c}, count(*) AS n, min(id) AS first_id FROM {t} WHERE NOT ({c} + 0 = 2) AND {d} >= '2026-06-01' GROUP BY {c} ORDER BY {c}", True),
        ("month_nonzero_top_customers",
         f"SELECT {c}, count(*) AS n, sum({v}) AS value_sum FROM {t} WHERE substr({d},1,7) = '2020-12' AND {v} <> 0 GROUP BY {c} ORDER BY n DESC, {c} LIMIT 15", True),
    ]
    return [Case(name, sql, ordered) for name, sql, ordered in rows]
