#!/usr/bin/env python3
"""Download ALL files of the public mail.ru cloud MiZg/y4yRymHBs into OUT.

Resilient: fresh dispatcher per run, re-resolve on failure, skip files already
present with the right size, retry per file. Prints one line per file.

Usage: python dl_mizg_all.py [--out DIR] [--base WEBLINK]
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.parse
import urllib.request

BASE = "MiZg/y4yRymHBs"
OUT = "/workspace/photo-pipeline/welna/mizg"
UA = {"User-Agent": "Mozilla/5.0", "Referer": "https://cloud.mail.ru/"}


def get(url: str, timeout: int = 180):
    return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout)


def q(d: dict) -> str:
    return urllib.parse.urlencode(d, quote_via=lambda s, *a: urllib.parse.quote(s, safe=""))


def dispatcher() -> str:
    body = json.load(get("https://cloud.mail.ru/api/v2/dispatcher", 60))["body"]
    return body["weblink_get"][0]["url"]


def ls(weblink: str) -> list:
    url = "https://cloud.mail.ru/api/v4/public/list?" + q({"weblink": weblink, "limit": 500})
    return json.load(get(url, 60))["list"]


def main() -> int:
    global OUT, BASE
    if "--out" in sys.argv:
        OUT = sys.argv[sys.argv.index("--out") + 1]
    if "--base" in sys.argv:
        BASE = sys.argv[sys.argv.index("--base") + 1]

    dl = dispatcher()
    print(f"dispatcher: {dl}", flush=True)

    root = ls(BASE)
    folders = [x for x in root if x["type"] == "folder"]
    todo = []
    for f in folders:
        n = f["count"]["files"]
        if not n:
            continue
        try:
            items = [x for x in ls(f["weblink"]) if x["type"] == "file"]
        except Exception as exc:  # noqa: BLE001
            print(f"LISTFAIL {f['name']}: {exc}", flush=True)
            continue
        print(f"folder {f['name']}: {len(items)} files", flush=True)
        for it in items:
            todo.append((f["name"], it["name"], int(it.get("size") or 0)))

    print(f"total files: {len(todo)}", flush=True)

    ok = skip = fail = 0
    got_bytes = 0
    for folder, name, size in todo:
        dst = os.path.join(OUT, folder, name)
        if os.path.exists(dst) and (not size or os.path.getsize(dst) == size):
            skip += 1
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        rel = f"{folder}/{name}"
        last = None
        for attempt in range(4):
            try:
                url = dl + "/" + urllib.parse.quote(f"{BASE}/{rel}")
                with get(url) as r, open(dst + ".part", "wb") as fh:
                    fh.write(r.read())
                got = os.path.getsize(dst + ".part")
                if size and got != size:
                    raise IOError(f"size {got} != {size}")
                os.replace(dst + ".part", dst)
                ok += 1
                got_bytes += got
                if ok % 20 == 0:
                    print(f"progress ok={ok} skip={skip} fail={fail}", flush=True)
                last = None
                break
            except Exception as exc:  # noqa: BLE001
                last = exc
                if os.path.exists(dst + ".part"):
                    try:
                        os.remove(dst + ".part")
                    except OSError:
                        pass
                time.sleep(1 + attempt * 2)
                if attempt == 1:
                    try:
                        dl = dispatcher()
                    except Exception:  # noqa: BLE001
                        pass
        if last is not None:
            fail += 1
            print(f"FAIL {rel}: {last}", flush=True)

    print(f"DONE ok={ok} skip={skip} fail={fail} bytes={got_bytes}", flush=True)
    summary = {"ok": ok, "skip": skip, "fail": fail, "bytes": got_bytes, "total": len(todo)}
    with open(os.path.join(OUT, "_download_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    return 1 if fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
