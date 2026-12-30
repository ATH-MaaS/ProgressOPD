"""Benchmark-integrity guard."""
from __future__ import annotations

import os
import socket
from typing import Optional
from urllib.parse import urlparse

BLOCKED_HOST_SUBSTR = ("huggingface", "hf-mirror", "hf.co", "hf-cdn", "cdn-lfs")

BLOCKED_CODE_SUBSTR = (
    "huggingface", "hf-mirror", "hf.co", "hf_hub", "cdn-lfs",
    "load_dataset", "datasets.load", "hf_hub_download", "snapshot_download",
    "ruc-nlpir", "test_metadata", "test-00000-of-00001",
)

BLOCK_MESSAGE = (
    "blocked: access to the benchmark gold dataset / HuggingFace is disabled for "
    "test fairness. Solve the task from the given inputs and the web tools instead."
)


def _host_blocked(host: str) -> bool:
    h = str(host).lower()
    return any(b in h for b in BLOCKED_HOST_SUBSTR)


def is_blocked_url(url: str) -> bool:
    """True if the URL points at HuggingFace / a mirror (the gold dataset host)."""
    if not url:
        return False
    low = str(url).lower()
    try:
        host = urlparse(low).netloc
    except Exception:
        host = ""
    return _host_blocked(host) or _host_blocked(low)


def gold_fetch_attempt(text: str) -> Optional[str]:
    """The first gold-dataset keyword in `text`, else None."""
    low = str(text).lower()
    for s in BLOCKED_CODE_SUBSTR:
        if s in low:
            return s
    return None


_installed = False


def install_hf_network_block() -> None:
    """Block name resolution of HuggingFace hosts."""
    global _installed
    if _installed:
        return
    _installed = True

    _orig_getaddrinfo = socket.getaddrinfo
    _orig_create_connection = socket.create_connection

    def _guarded_getaddrinfo(host, *args, **kwargs):
        if _host_blocked(host):
            raise OSError(BLOCK_MESSAGE)
        return _orig_getaddrinfo(host, *args, **kwargs)

    def _guarded_create_connection(address, *args, **kwargs):
        if address and _host_blocked(address[0]):
            raise OSError(BLOCK_MESSAGE)
        return _orig_create_connection(address, *args, **kwargs)

    socket.getaddrinfo = _guarded_getaddrinfo
    socket.create_connection = _guarded_create_connection
    for k in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE"):
        os.environ[k] = "1"


install_hf_network_block()
