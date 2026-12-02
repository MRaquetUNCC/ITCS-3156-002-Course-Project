#!/usr/bin/env python3
import argparse
import csv
import os
import sys
import time
from collections import Counter

import requests

API = "https://ballchasing.com/api/replays"
FIELDS = ["replay_id", "date", "playlist_id", "season", "uploader_id", "uploader_name",
          "blue_goals", "orange_goals", "blue_players", "orange_players",
          "min_rank_id", "max_rank_id", "overtime", "duration"]


def get(session, url, params=None):
    # retry on rate limits and server errors
    for _ in range(8):
        r = session.get(url, params=params, timeout=60)
        if r.status_code == 200:
            return r.json()
        if r.status_code == 401:
            sys.exit("401 Unauthorized: check BALLCHASING_TOKEN.")
        if r.status_code == 403:
            sys.exit(f"403 Forbidden (account restriction; retrying won't help): {r.text[:200]}")
        if r.status_code == 429:
            wait = int(r.headers.get("Retry-After", 30))
            print(f"  rate limited, sleeping {wait}s", flush=True)
            time.sleep(wait)
        else:
            print(f"  HTTP {r.status_code}, retrying", flush=True)
            time.sleep(10)
    sys.exit("Too many failed requests; stopping.")


def pages(session, params, delay, max_replays):
    data = get(session, API, params)
    seen = 0
    while data:
        items = data.get("list", [])
        if not items:
            break
        yield items
        seen += len(items)
        nxt = data.get("next")
        if not nxt or seen >= max_replays:
            break
        time.sleep(delay)
        data = get(session, nxt)


def pid(p):
    i = p.get("id") or {}
    return f'{i.get("platform", "?")}:{i.get("id", "?")}'


def uploader_of(item):
    u = item.get("uploader") or {}
    return str(u.get("steam_id") or u.get("id") or ""), u.get("name", "")


def to_row(item):
    blue, orange = item.get("blue") or {}, item.get("orange") or {}
    up_id, up_name = uploader_of(item)
    return {
        "replay_id": item.get("id"), "date": item.get("date"),
        "playlist_id": item.get("playlist_id"), "season": item.get("season"),
        "uploader_id": up_id, "uploader_name": up_name,
        "blue_goals": blue.get("goals", 0) or 0, "orange_goals": orange.get("goals", 0) or 0,
        "blue_players": ";".join(pid(p) for p in blue.get("players", [])),
        "orange_players": ";".join(pid(p) for p in orange.get("players", [])),
        "min_rank_id": (item.get("min_rank") or {}).get("id"),
        "max_rank_id": (item.get("max_rank") or {}).get("id"),
        "overtime": item.get("overtime"), "duration": item.get("duration"),
    }


def discover(session, n_uploaders, discover_pages, delay):
    counts = Counter()
    for playlist in ("ranked-doubles", "ranked-standard"):
        params = {"playlist": playlist, "count": 200, "sort-by": "replay-date", "sort-dir": "desc"}
        for k, items in enumerate(pages(session, params, delay, discover_pages * 200), 1):
            counts.update(uploader_of(i)[0] for i in items if uploader_of(i)[0])
            print(f"  discover {playlist}: page {k}", flush=True)
    top = [u for u, _ in counts.most_common(n_uploaders)]
    print(f"Chose {len(top)} uploaders", flush=True)
    return top


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="matches.csv")
    ap.add_argument("--uploaders", type=int, default=40, help="how many heavy uploaders to pull")
    ap.add_argument("--per-uploader", type=int, default=2000, help="max replays per uploader")
    ap.add_argument("--discover-pages", type=int, default=15, help="pages of 200 per playlist for discovery")
    ap.add_argument("--delay", type=float, default=0.6, help="seconds between requests")
    args = ap.parse_args()

    token = os.environ.get("BALLCHASING_TOKEN")
    if not token:
        sys.exit("Set BALLCHASING_TOKEN first.")
    session = requests.Session()
    session.headers["Authorization"] = token

    # resume: skip rows already saved
    done = set()
    exists = os.path.exists(args.out)
    if exists:
        with open(args.out, newline="", encoding="utf-8") as f:
            done = {(r["replay_id"], r["uploader_id"]) for r in csv.DictReader(f)}
    print(f"{len(done)} rows already saved", flush=True)

    chosen = discover(session, args.uploaders, args.discover_pages, args.delay)
    with open(args.out, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if not exists:
            w.writeheader()
        for n, up in enumerate(chosen, 1):
            params = {"uploader": up, "count": 200, "sort-by": "replay-date", "sort-dir": "desc"}
            added = 0
            for items in pages(session, params, args.delay, args.per_uploader):
                for it in items:
                    row = to_row(it)
                    row["uploader_id"] = row["uploader_id"] or up
                    key = (row["replay_id"], row["uploader_id"])
                    if key not in done:
                        w.writerow(row)
                        done.add(key)
                        added += 1
                f.flush()
            print(f"[{n}/{len(chosen)}] uploader {up}: +{added} (total {len(done)})", flush=True)
    print("Done.")


if __name__ == "__main__":
    main()