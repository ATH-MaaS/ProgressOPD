"""Read-only library of web_search observations, consulted before Serper."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import sqlite3
import threading

logger = logging.getLogger(__name__)

ENV_PATH = "SEARCH_CACHE_DB"
SERPER_SEARCH_ENDPOINT = "https://google.serper.dev/search"

_lock = threading.Lock()
_conn = None
_resolved = False


def cache_key(query: str, num: int) -> str:
    request = {"tool_name": "web_search", "exact_query": query, "backend": "serper",
               "endpoint": SERPER_SEARCH_ENDPOINT, "num": num, "gl": None, "hl": None}
    blob = json.dumps(request, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _connection():
    global _conn, _resolved
    if _resolved:
        return _conn
    with _lock:
        if not _resolved:
            path = os.environ.get(ENV_PATH, "").strip()
            if path and os.path.isfile(path):
                _conn = sqlite3.connect(f"file:{os.path.abspath(path)}?mode=ro", uri=True, check_same_thread=False)
                print(f"[search_cache] using {path}", flush=True)
            elif path:
                print(f"[search_cache] {path} not found; every search goes to Serper", flush=True)
            _resolved = True
    return _conn


def lookup_web_search(query: str, num: int):
    """The stored result list for this exact query, or None to search live."""
    conn = _connection()
    if conn is None:
        return None
    try:
        row = conn.execute("SELECT observation_json FROM active WHERE cache_key = ? AND revoked_at IS NULL",
                           (cache_key(query, num),)).fetchone()
        return None if row is None else json.loads(row[0])
    except (sqlite3.Error, ValueError) as error:
        logger.error("[search_cache] lookup failed, searching live: %s", error)
        return None
