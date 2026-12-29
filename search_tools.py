import asyncio
import ipaddress
import json
import os
import re
import socket
from time import perf_counter
from urllib.parse import unquote

import aiohttp
import httpx
from bs4 import BeautifulSoup
from pydantic import BaseModel, Field
from stirrup import Tool, ToolResult
from yarl import URL

LEAK = re.compile(
    r"browse[\s_-]*comp|deep[\s_-]*search[\s_-]*qa|aa[\s_-]*omniscience|"
    r"simple[-_]evals|benchmark data should never appear|"
    r"openaipublic\.blob\.core\.windows\.net/simple-evals",
    re.IGNORECASE,
)


def contaminated(text, canary):
    return bool(LEAK.search(unquote(text)) or (canary and canary in text))


def screen(body, paths, canary):
    for path in paths:
        entries = body
        for part in path.split(".") if path else []:
            entries = entries.get(part) if isinstance(entries, dict) else None
        if isinstance(entries, list):
            break
    else:
        keys = list(body)[:12] if isinstance(body, dict) else []
        raise ValueError(
            f"Missing search result array. Check providers.toml paths. Keys {keys}"
        )
    keep, urls = [], []
    for item in entries[:10]:
        if not isinstance(item, dict):
            raise TypeError("Expected search result objects")
        if contaminated(json.dumps(item, ensure_ascii=False), canary):
            continue
        keep.append(item)
        url = item.get("url") or item.get("link") or item.get("href")
        if isinstance(url, str) and url.startswith(("http://", "https://")):
            urls.append(url)
    dropped = len(entries) - len(keep)
    entries[:] = keep
    if keep and not urls:
        raise ValueError("No recognized URL field in results")
    return urls, dropped


def public_ip(address):
    ip = ipaddress.ip_address(address)
    return ip.is_global and not ip.is_multicast and not ip.is_reserved


def public_socket(info):
    family, kind, proto, _, addr = info
    if not public_ip(addr[0]):
        raise OSError("Non-public address")
    return socket.socket(family, kind, proto)


async def page_text(url):
    # Check the actual socket destination on every hop, including DNS changes.
    connector = aiohttp.TCPConnector(socket_factory=public_socket)
    async with (
        asyncio.timeout(15),
        aiohttp.ClientSession(
            connector=connector, cookie_jar=aiohttp.DummyCookieJar(), trust_env=False
        ) as session,
    ):
        current = URL(url)
        for _ in range(6):
            if (
                current.scheme not in ("http", "https")
                or current.user is not None
                or current.port not in (80, 443)
            ):
                raise ValueError("Unsupported URL")
            async with session.get(current, allow_redirects=False) as response:
                if response.status in (301, 302, 303, 307, 308):
                    current = current.join(URL(response.headers["Location"]))
                    continue
                response.raise_for_status()
                if response.content_type not in (
                    "text/html",
                    "text/plain",
                    "application/xhtml+xml",
                ):
                    raise ValueError("Unsupported page type")
                raw = bytearray()
                async for chunk in response.content.iter_chunked(65536):
                    raw.extend(chunk)
                    if len(raw) > 4_000_000:
                        raise ValueError("Page too large")
                soup = BeautifulSoup(bytes(raw), "html.parser")
                for node in soup(["script", "style", "noscript", "template"]):
                    node.decompose()
                return str(current), soup.get_text(" ", strip=True)
    raise ValueError("Too many redirects")


class Query(BaseModel):
    query: str = Field(min_length=1)


class Fetch(BaseModel):
    url: str


class Web:
    def __init__(self, cfg, http, canary):
        self.cfg, self.http, self.canary = cfg, http, canary
        self.allowed = set()
        self.trace = []

    async def send(self, query):
        cfg = self.cfg
        headers = {cfg["header"]: cfg.get("prefix", "") + os.environ[cfg["key"]]}
        payload = {**cfg.get("params", {}), cfg["query"]: query, cfg["count"]: 10}
        for attempt in range(5):
            try:
                response = await self.http.post(
                    cfg["url"], headers=headers, json=payload
                )
                response.raise_for_status()
                return response.json(), attempt
            except httpx.HTTPStatusError as exc:
                if (
                    exc.response.status_code not in (408, 429)
                    and exc.response.status_code < 500
                ):
                    raise
                if attempt == 4:
                    raise
            except httpx.TransportError:
                if attempt == 4:
                    raise
            await asyncio.sleep(2**attempt)

    async def search(self, args):
        start = perf_counter()
        body, retries = await self.send(args.query)
        elapsed = perf_counter() - start
        urls, dropped = screen(body, self.cfg["paths"], self.canary)
        self.allowed.update(urls)
        self.trace.append(
            {
                "tool": "web_search",
                "query": args.query,
                "urls": urls,
                "seconds": elapsed,
                "filtered": dropped,
                "retries": retries,
            }
        )
        return ToolResult(content=json.dumps(body, ensure_ascii=False))

    async def fetch(self, args):
        event = {"tool": "web_fetch", "url": args.url, "success": False}
        self.trace.append(event)
        start = perf_counter()
        try:
            if args.url not in self.allowed:
                raise ValueError("URL must be a search result")
            final, text = await page_text(args.url)
            if not text or contaminated(final + " " + text, self.canary):
                raise ValueError("Unavailable page")
            event["success"] = True
            return ToolResult(content=text[:120000])
        except (ValueError, OSError, aiohttp.ClientError, KeyError) as exc:
            event["error"] = type(exc).__name__
            return ToolResult(
                content="Fetch failed. Use another search result.", success=False
            )
        finally:
            event["seconds"] = perf_counter() - start

    def tools(self):
        return [
            Tool(
                name="web_search",
                description="Search the public web with one query.",
                parameters=Query,
                executor=self.search,
            ),
            Tool(
                name="web_fetch",
                description="Read plain text from one returned search URL.",
                parameters=Fetch,
                executor=self.fetch,
            ),
        ]
