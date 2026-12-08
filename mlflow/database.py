import os

import psycopg


def load_reviews() -> tuple[list[str], list[bool]]:
    with psycopg.connect(
        host=os.getenv("POSTGRES_HOST", "postgres"),
        port=os.getenv("POSTGRES_PORT", "5432"),
        dbname="datawarehouse",
        user=os.environ["POSTGRES_USER"],
        password=os.environ["POSTGRES_PASSWORD"],
        connect_timeout=10,
    ) as conn:
        rows = conn.execute(
            "SELECT DISTINCT text, is_positive FROM reviews ORDER BY text, is_positive"
        ).fetchall()
    texts, labels = map(list, zip(*rows))
    return texts, labels
