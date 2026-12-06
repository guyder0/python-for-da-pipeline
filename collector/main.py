import asyncio
import os

import httpx
import psycopg
from fastapi import FastAPI

from .collector import fetch_reviews, fetch_top_appids


app = FastAPI()


@app.get("/collect_json")
@app.post("/collect_json")
async def collect_json(top: int = 3, n: int = 1):
    appids = await fetch_top_appids(top)
    semaphore = asyncio.Semaphore(10)

    async def collect_game(appid):
        async with semaphore:
            return await fetch_reviews(appid, n)

    games = await asyncio.gather(*(collect_game(appid) for appid in appids))
    return [
        {"text": review["text"], "is_positive": review["is_positive"]}
        for reviews in games for review in reviews
    ]


async def connect():
    return await psycopg.AsyncConnection.connect(
        host=os.getenv("POSTGRES_HOST", "database"),
        port=os.getenv("POSTGRES_PORT", "5432"),
        dbname="datawarehouse",
        user=os.environ["POSTGRES_USER"],
        password=os.environ["POSTGRES_PASSWORD"],
        connect_timeout=10,
    )


@app.post("/collect")
async def collect(top: int = 15, n: int = 500):
    appids = await fetch_top_appids(top)
    async with await connect() as conn:
        await conn.execute("""
            CREATE TABLE IF NOT EXISTS reviews (
                appid INTEGER NOT NULL,
                timestamp BIGINT NOT NULL,
                is_positive BOOLEAN NOT NULL,
                text TEXT NOT NULL
            )
        """)
        await conn.execute("""
            CREATE UNIQUE INDEX IF NOT EXISTS reviews_unique
            ON reviews (appid, timestamp)
        """)

    semaphore = asyncio.Semaphore(10)

    async def collect_game(appid):
        async with semaphore:
            try:
                async with await connect() as conn:
                    cursor = await conn.execute(
                        "SELECT COALESCE(MAX(timestamp), 0) FROM reviews WHERE appid = %s",
                        (appid,),
                    )
                    latest = (await cursor.fetchone())[0]
                    await conn.commit()
                    reviews = await fetch_reviews(appid, n, latest)
                    async with conn.cursor() as cursor:
                        await cursor.executemany("""
                            INSERT INTO reviews (appid, timestamp, is_positive, text)
                            VALUES (%(appid)s, %(timestamp)s, %(is_positive)s, %(text)s)
                            ON CONFLICT DO NOTHING
                        """, reviews)
                        inserted = cursor.rowcount
                return {"appid": appid, "inserted": inserted}
            except (httpx.HTTPError, psycopg.Error) as exc:
                return {"appid": appid, "inserted": 0, "error": str(exc)}

    games = await asyncio.gather(*(collect_game(appid) for appid in appids))
    return {"inserted": sum(game["inserted"] for game in games), "games": games}
