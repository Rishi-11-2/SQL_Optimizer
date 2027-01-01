"""Deterministic SQLite workload. The model sees the schema, original SQL, and plan only."""
import random
import sqlite3
from dataclasses import dataclass

SCHEMA = """
CREATE TABLE customers(id INTEGER PRIMARY KEY, region TEXT);
CREATE TABLE orders(id INTEGER PRIMARY KEY, customer_id INTEGER REFERENCES customers(id),
                    ordered_on TEXT, cents INTEGER, status TEXT);
CREATE INDEX by_date ON orders(ordered_on);
CREATE INDEX by_customer ON orders(customer_id);
CREATE INDEX by_status ON orders(status);
"""
# These data constraints are also given to the model. SQLite TEXT itself does not
# guarantee canonical dates; a rewrite relying on this invariant needs it stated.
CONTRACT = "ordered_on is NULL or an ISO calendar date YYYY-MM-DD, years 2000 through 2030."

@dataclass(frozen=True)
class Case:
    name: str
    sql: str
    ordered: bool = False

CASES = [
    Case("date_filter", """SELECT count(*) AS n, sum(cents) AS total FROM orders
WHERE substr(ordered_on, 1, 7) = '2024-02'"""),
    Case("repeated_aggregates", """SELECT c.id,
(SELECT count(o.cents) FROM orders o WHERE o.customer_id=c.id) AS priced,
(SELECT sum(o.cents) FROM orders o WHERE o.customer_id=c.id) AS total
FROM customers c ORDER BY c.id""", True),
    Case("missing_paid_orders", """SELECT c.id FROM customers c WHERE
(SELECT count(*) FROM orders o WHERE o.customer_id=c.id AND o.status='paid') = 0"""),
    Case("duplicate_membership", """SELECT o.cents FROM orders o WHERE o.customer_id IN
(SELECT DISTINCT c.id FROM customers c JOIN orders p ON p.customer_id=c.id
 WHERE c.region='west' AND p.status='returned')"""),
    Case("top_customers", """SELECT c.id, (SELECT count(*) FROM orders o
WHERE o.customer_id=c.id) AS n FROM customers c ORDER BY n DESC, c.id ASC LIMIT 8""", True),
    Case("indexed_lookup", """SELECT id, status FROM orders WHERE id=7"""),
]

def fixture(name, seed=0):
    db = sqlite3.connect(":memory:")
    db.execute("PRAGMA foreign_keys=ON")
    db.executescript(SCHEMA)
    customers, orders = [], []
    if name != "empty":
        customers = [(1,"west"), (2,"east"), (3,None), (4,"west"), (5,"west")]
        orders = [(1,1,"2024-02-01",9,"returned"), (2,1,"2024-02-29",9,"returned"),
                  (3,2,"2024-03-01",None,"paid"), (4,None,None,9,"paid"),
                  (5,4,"2024-01-31",None,None), (6,4,"2024-02-14",None,"returned"),
                  (7,3,"2024-02-07",0,"paid")]
    if name in ("random", "scale"):
        rng = random.Random(seed)
        n, m = (1800, 60000) if name == "scale" else (42, 170)
        customers.extend((i,rng.choice(["west","east","west",None])) for i in range(6,n+1))
        for i in range(8,m+1):
            date = f"{rng.randrange(2020,2027)}-{rng.randrange(1,13):02d}-{rng.randrange(1,29):02d}"
            orders.append((i,rng.choice([1,rng.randint(1,n),rng.randint(1,n),None]),
                           date if i%13 else None, rng.choice([0,9,-4,None,237]),
                           rng.choice(["paid","paid","returned","new",None])))
    db.executemany("INSERT INTO customers VALUES (?,?)", customers)
    db.executemany("INSERT INTO orders VALUES (?,?,?,?,?)", orders)
    db.commit()
    db.execute("ANALYZE")
    db.execute("PRAGMA query_only=ON")
    return db
