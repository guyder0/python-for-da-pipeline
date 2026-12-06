"""Steam review parser, independent of HTTP handlers and database connections."""

import asyncio
import json
import re

import httpx


REVIEWS_URL = "https://api.steampowered.com/IUserReviewsService/GetAppReviews/v1/"
GAMES_URL = "https://steam250.com/reviews"


async def _get(client: httpx.AsyncClient, url: str, params: dict | None = None) -> bytes:
    for attempt in range(3):
        try:
            response = await client.get(url, params=params)
            response.raise_for_status()
            return response.content
        except (httpx.RequestError, httpx.HTTPStatusError):
            if attempt == 2:
                raise
        await asyncio.sleep(5)


async def fetch_top_appids(top: int) -> list[int]:
    """До 250 игр по числу отзывов из рейтинга https://steam250.com/reviews ."""
    async with httpx.AsyncClient(timeout=30, follow_redirects=True) as client:
        html = (await _get(client, GAMES_URL)).decode("utf-8")
    appids = re.findall(
        r'<div class=title><div><a href=https://club\.steam250\.com/app/(\d+)', html,
    )
    return [int(appid) for appid in appids[:min(top, 250)]]


async def fetch_reviews(appid: int, n: int, from_timestamp: int = 0) -> list[dict]:
    """До n положительных и n отрицательных русских отзывов не старше from_timestamp (Unix UTC)."""
    async with httpx.AsyncClient(timeout=30, follow_redirects=True) as client:
        result = []
        for is_positive in (True, False):
            cursor = "*"
            count = 0
            reached_from = False
            while count < n and not reached_from:
                response = json.loads(await _get(client, REVIEWS_URL, {"input_json": json.dumps({
                    "appid": appid,
                    "filter": 1,  # По времени создания, от новых к старым.
                    "review_type": 1 if is_positive else 2,
                    "purchase_type": 1,
                    "languages": ["russian"],
                    "filter_offtopic_activity": False,
                    "num_per_page": min(100, n - count),
                    "cursor": cursor,
                })}))["response"]
                if not response["reviews"]:
                    break
                for row in response["reviews"]:
                    if row["timestamp_created"] < from_timestamp:
                        reached_from = True
                        break
                    result.append({
                        "appid": appid,
                        "timestamp": row["timestamp_created"],
                        "is_positive": row["voted_up"],
                        "text": row["review"],
                    })
                    count += 1
                    if count == n:
                        break
                cursor = response["cursor"]
    return sorted(result, key=lambda review: review["timestamp"], reverse=True)
