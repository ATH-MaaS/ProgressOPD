"""Web tools: web search (Serper) and page fetching (Firecrawl)."""
import asyncio
import json
import logging
import os
import random
import re
import sys
import time
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import aiohttp
from bs4 import BeautifulSoup

try:
    from .integrity_guard import BLOCK_MESSAGE, gold_fetch_attempt, is_blocked_url
except ImportError:
    from integrity_guard import BLOCK_MESSAGE, gold_fetch_attempt, is_blocked_url

SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if SRC_DIR not in sys.path:
    sys.path.append(SRC_DIR)
import search_cache
from config_loader import get_config

logger = logging.getLogger(__name__)

APP_CONFIG = get_config()
SERPER_API_KEY = APP_CONFIG["web_tools"].get("serper_api_key", "")
SERPER_SEARCH_URL = "https://google.serper.dev/search"
FIRECRAWL_API_KEY = APP_CONFIG["web_tools"].get("firecrawl_api_key", "")
FIRECRAWL_SCRAPE_URL = APP_CONFIG["web_tools"]["firecrawl_scrape_url"]
SCRAPE_TIMEOUT = APP_CONFIG["web_tools"].get("scrape_timeout", 200)

FIRECRAWL_STEALTH_HOSTS = (
    "wikipedia.org", "wikimedia.org", "wikidata.org", "wiktionary.org", "wikiquote.org", "wikisource.org",
    "wikibooks.org", "wikinews.org", "wikivoyage.org", "mediawiki.org",
)
FIRECRAWL_RETRY_STATUSES = {401, 403, 407, 408, 425, 429, 500, 502, 503, 504}
FIRECRAWL_BLOCKED_ATTEMPTS = 2


def _firecrawl_proxy_for(url: str) -> str:
    host = (urlparse(url).hostname or "").lower()
    if any(host == h or host.endswith("." + h) for h in FIRECRAWL_STEALTH_HOSTS):
        return "stealth"
    return "auto"


def _upstream_status(data: dict) -> Optional[int]:
    """Firecrawl's `data.metadata.statusCode`: the status the target site returned."""
    try:
        code = (data.get("metadata") or {}).get("statusCode")
        return int(code) if code is not None else None
    except (TypeError, ValueError):
        return None


class SearchUnavailable(Exception):
    """The search provider rejected the key or is out of credit; retrying cannot help."""


class RateLimiter:
    """Token-bucket rate limiter."""

    def __init__(self, rate_limit: int, time_window: int = 60):
        self.rate_limit = rate_limit
        self.time_window = time_window
        self.tokens = float(rate_limit)
        self.last_update = time.time()
        self.lock = asyncio.Lock()

    async def acquire(self):
        while True:
            async with self.lock:
                now = time.time()
                self.tokens = min(float(self.rate_limit),
                                  self.tokens + (now - self.last_update) * self.rate_limit / self.time_window)
                self.last_update = now
                if self.tokens >= 1:
                    self.tokens -= 1
                    return True
                wait = self.time_window / max(self.rate_limit, 1)
            await asyncio.sleep(wait)


class WebCache:
    """In-process cache of search results and fetched pages."""

    def __init__(self):
        self.cache = {"web_search": {}, "page_browser": {}}
        self._lock = asyncio.Lock()

    async def get_search(self, query: str) -> Optional[List[Dict]]:
        async with self._lock:
            return self.cache["web_search"].get(query)

    async def set_search(self, query: str, results: List[Dict]):
        async with self._lock:
            self.cache["web_search"][query] = results

    async def get_page(self, url: str) -> Optional[str]:
        async with self._lock:
            return self.cache["page_browser"].get(url)

    async def set_page(self, url: str, content: str):
        async with self._lock:
            self.cache["page_browser"][url] = content


_web_cache = WebCache()
_serper_rate_limiter = RateLimiter(rate_limit=90, time_window=1)
_firecrawl_rate_limiter = RateLimiter(rate_limit=90, time_window=1)


def _jittered_backoff(attempt: int, base: float = 3.0, cap: float = 60.0) -> float:
    return min(cap, base * (2 ** attempt)) + random.uniform(0, base)


def _clean_markdown_output(text: str) -> str:
    """Drop markdown images, keep link text only, collapse whitespace."""
    if not isinstance(text, str):
        return ""
    cleaned = re.sub(r'!\[.*?\]\(.*?\)', '', text, flags=re.DOTALL)
    cleaned = re.sub(r'\[(.*?)\]\(.*?\)', r'\1', cleaned, flags=re.DOTALL)
    cleaned = cleaned.replace('\\\\', '')
    cleaned = re.sub(r'(\n\s*){3,}', '\n\n', cleaned)
    return cleaned.strip()


async def _extract_text_from_url_async(url: str, session: aiohttp.ClientSession,
                                       timeout: int = None) -> Tuple[str, str]:
    """Page text via Firecrawl."""
    if not FIRECRAWL_API_KEY:
        return "Error: FIRECRAWL_API_KEY not configured", ""

    timeout = timeout or SCRAPE_TIMEOUT
    await _firecrawl_rate_limiter.acquire()
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {FIRECRAWL_API_KEY}"}
    proxy = _firecrawl_proxy_for(url)
    payload = {
        "url": url,
        "formats": ["markdown"],
        "onlyMainContent": True,
        "waitFor": 10000,
        "timeout": 300000,
        "removeBase64Images": True,
        "blockAds": True,
        "proxy": proxy,
    }

    max_retries = 5
    upstream_failures = 0
    last_upstream = None
    for attempt in range(max_retries):
        upstream_retry = False
        try:
            async with session.post(FIRECRAWL_SCRAPE_URL, headers=headers, json=payload,
                                    timeout=aiohttp.ClientTimeout(total=timeout)) as response:
                if response.status == 200:
                    data = await response.json()
                    if "data" in data:
                        code = _upstream_status(data["data"])
                        if code is not None and code >= 400:
                            last_upstream = code
                            logger.warning(f"[Firecrawl] upstream HTTP {code} for {url[:80]} "
                                           f"(proxy={proxy}, attempt {attempt+1})")
                            if code not in FIRECRAWL_RETRY_STATUSES:
                                return f"Error fetching {url}: HTTP {code}", ""
                            upstream_failures += 1
                            if upstream_failures >= FIRECRAWL_BLOCKED_ATTEMPTS:
                                return f"Error fetching {url}: HTTP {code} (blocked)", ""
                            upstream_retry = True
                        else:
                            content = data["data"].get("markdown", "")
                            if content:
                                cleaned = _clean_markdown_output(content)
                                return cleaned[:10000], cleaned
                            html = data["data"].get("html", "")
                            if html:
                                try:
                                    soup = BeautifulSoup(html, 'lxml')
                                except Exception:
                                    soup = BeautifulSoup(html, 'html.parser')
                                text = soup.get_text(separator=' ', strip=True)
                                return text[:10000], text
                    if not upstream_retry:
                        return "Error: Empty response from Firecrawl", ""
                else:
                    resp_text = await response.text()
                    logger.warning(f"[Firecrawl] HTTP {response.status} (attempt {attempt+1}/{max_retries}): "
                                   f"{resp_text[:200]}")
        except Exception as e:
            logger.warning(f"[Firecrawl] Request failed (attempt {attempt+1}/{max_retries}): {e}")

        if attempt < max_retries - 1:
            await asyncio.sleep(_jittered_backoff(attempt))

    if last_upstream is not None:
        return f"Error fetching {url}: HTTP {last_upstream} (blocked)", ""
    return f"Error fetching {url}: all retries failed", ""


def _strip_search_operators(query: str) -> str:
    """Drop exact-phrase quotes and boolean/site operators, keeping the words."""
    relaxed = query.replace('"', ' ')
    relaxed = re.sub(r'\bOR\b', ' ', relaxed)
    relaxed = re.sub(r'\bsite:\S+', ' ', relaxed)
    return re.sub(r'\s+', ' ', relaxed).strip()


def _keep_result(url: str, snippet: str) -> bool:
    if is_blocked_url(url) or gold_fetch_attempt(f"{url} {snippet}"):
        logger.info(f"[Search] filtered gold-dataset result: {url[:80]}")
        return False
    return True


def _parse_serper_organic(organic: Optional[List[Dict[str, Any]]], top_k: int) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    for result in (organic or [])[:top_k]:
        url = result.get('link', '')
        if not _keep_result(url, result.get('snippet', '')):
            continue
        results.append({
            'id': len(results) + 1,
            'title': result.get('title', ''),
            'url': url,
            'snippet': result.get('snippet', ''),
            'date': result.get('date', ''),
        })
    return results


def _refilter_cached_results(results: Any) -> List[Dict[str, Any]]:
    """Re-apply the gold-dataset filter to a cached observation."""
    kept: List[Dict[str, Any]] = []
    for entry in results or []:
        if isinstance(entry, dict) and _keep_result(entry.get('url', ''), entry.get('snippet', '')):
            kept.append({**entry, 'id': len(kept) + 1})
    return kept


async def _serper_search(query: str, top_k: int) -> List[Dict[str, Any]]:
    """One Serper query."""
    await _serper_rate_limiter.acquire()
    headers = {"X-API-KEY": SERPER_API_KEY, "Content-Type": "application/json"}
    payload = {"q": query, "num": top_k}

    max_retries = 5
    last_error = "unknown error"
    for attempt in range(max_retries):
        try:
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=30)) as session:
                async with session.post(SERPER_SEARCH_URL, headers=headers, json=payload, ssl=False) as response:
                    body = await response.text()
                    if response.status in (401, 402, 403):
                        raise SearchUnavailable(f"Serper HTTP {response.status}: {body[:200]}")
                    if response.status != 200:
                        raise RuntimeError(f"HTTP {response.status}: {body[:200]}")
                    search_results = json.loads(body)
            return _parse_serper_organic(search_results.get("organic"), top_k)
        except SearchUnavailable:
            raise
        except Exception as e:
            last_error = str(e)
            logger.error(f"Web search failed (attempt {attempt+1}/{max_retries}): {e}")
            if attempt < max_retries - 1:
                await asyncio.sleep(_jittered_backoff(attempt))
    raise RuntimeError(last_error)


async def web_search(query: str, top_k: int = 10) -> List[Dict[str, Any]]:
    """Google search via Serper: title, url, snippet and date of the top results."""
    cached_results = await _web_cache.get_search(query)
    if cached_results:
        return cached_results[:top_k]

    library_results = search_cache.lookup_web_search(query, top_k)
    if library_results is not None:
        results = _refilter_cached_results(library_results)
        await _web_cache.set_search(query, results)
        return results[:top_k]

    if not SERPER_API_KEY:
        return [{"error": "SERPER_API_KEY not configured"}]
    try:
        results = await _serper_search(query, top_k)
        if not results:
            relaxed = _strip_search_operators(query)
            if relaxed and relaxed != query:
                results = await _serper_search(relaxed, top_k)
        await _web_cache.set_search(query, results)
        return results
    except SearchUnavailable as e:
        logger.error(f"[Search] Serper rejected the key or is out of credit: {e}")
        return [{"error": f"Search unavailable: {str(e)}"}]
    except Exception as e:
        return [{"error": f"Search failed: {str(e)}"}]


async def page_browser(urls: List[str]) -> Dict[str, str]:
    """Fetch several pages; returns {url: text}."""
    if isinstance(urls, str):
        urls_str = urls.strip()
        if urls_str.startswith('[') and urls_str.endswith(']'):
            try:
                parsed = json.loads(urls_str)
                urls = parsed if isinstance(parsed, list) else [urls]
            except json.JSONDecodeError:
                urls = [urls]
        else:
            urls = [urls]
    if isinstance(urls, list) and len(urls) == 1 and isinstance(urls[0], str):
        first_url = urls[0].strip()
        if first_url.startswith('[') and first_url.endswith(']'):
            try:
                parsed = json.loads(first_url)
                if isinstance(parsed, list):
                    urls = parsed
            except json.JSONDecodeError:
                pass

    results = {}
    urls_to_fetch = []
    for url in urls:
        if is_blocked_url(url):
            results[url] = BLOCK_MESSAGE
            continue
        cached_content = await _web_cache.get_page(url)
        if cached_content:
            results[url] = cached_content
        else:
            urls_to_fetch.append(url)
    if not urls_to_fetch:
        return results

    for attempt in range(3):
        try:
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=SCRAPE_TIMEOUT)) as session:
                contents = await asyncio.gather(*[_extract_text_from_url_async(url, session) for url in urls_to_fetch],
                                                return_exceptions=True)
                for url, content in zip(urls_to_fetch, contents):
                    if isinstance(content, Exception):
                        result_text = f"Error: {str(content)}"
                    else:
                        result_text = content[0] if content[0] else "No content extracted"
                    results[url] = result_text
                    if not result_text.startswith("Error"):
                        await _web_cache.set_page(url, result_text)
            break
        except Exception as e:
            logger.error(f"Page browser failed (attempt {attempt+1}/3): {e}")
            if attempt < 2:
                await asyncio.sleep(2 ** attempt)
                continue
            for url in urls_to_fetch:
                results[url] = f"Error: {str(e)}"
    return results


def get_openai_function_web_search() -> dict:
    return {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "Perform a Google web search and return the top search results (title, URL, snippet, date). "
                "This tool does NOT fetch the full webpage content. "
                "Use this to find relevant URLs and summaries. "
                "If you need detailed content, use the page_browser tool with the URLs found here. "
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": (
                            "The search query string. Be specific and use keywords that are likely to return relevant results. "
                            "Example: 'Nobel Prize Physics 2023 winner' or 'population of Tokyo 2024'"
                        )
                    }
                },
                "required": ["query"]
            }
        }
    }


def get_openai_function_page_browser() -> dict:
    return {
        "type": "function",
        "function": {
            "name": "page_browser",
            "description": (
                "Fetch and extract the full text content from one or more webpages given their URLs. "
                "Use this when you have specific URLs (e.g., from search results) and need to read their detailed content. "
                "Returns a mapping from each URL to its extracted text content."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "urls": {
                        "type": "array",
                        "items": {"type": "string", "format": "uri"},
                        "description": (
                            "A list of webpage URLs to fetch content from. "
                            "Example: ['https://en.wikipedia.org/wiki/Tokyo', 'https://example.com/article']"
                        ),
                        "minItems": 1,
                        "maxItems": 10
                    }
                },
                "required": ["urls"]
            }
        }
    }
