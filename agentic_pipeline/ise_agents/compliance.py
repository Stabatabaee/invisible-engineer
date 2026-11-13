"""
Crawling compliance: robots.txt checks and a per-host politeness delay.

The agentic system never fetches a URL that robots.txt disallows for its user
agent. Decisions are cached per host and recorded so the paper can report
exactly which sites/paths were excluded on compliance grounds.
"""
from __future__ import annotations

import os
import time
import urllib.robotparser
from urllib.parse import urlparse

import requests

# Identifies the crawler as an academic study. Once docs/crawler_info.html is
# hosted publicly, set ISE_CRAWLER_INFO_URL to its address and it is advertised
# in the user agent (the standard "+URL" convention).
_INFO_URL = os.environ.get("ISE_CRAWLER_INFO_URL", "").strip()
USER_AGENT = ("Mozilla/5.0 (compatible; ISE-HealthJobs-Research/0.1; "
              + (f"+{_INFO_URL}" if _INFO_URL else "academic study of healthcare ISE job postings") + ")")


class RobotsPolicy:
    def __init__(self, user_agent: str = USER_AGENT, min_delay: float = 2.0):
        self.user_agent = user_agent
        self.min_delay = min_delay
        self._parsers: dict[str, urllib.robotparser.RobotFileParser | None] = {}
        self._last_hit: dict[str, float] = {}
        self.decisions: list[dict] = []

    def _parser(self, host_url: str):
        if host_url not in self._parsers:
            rp = urllib.robotparser.RobotFileParser()
            try:
                r = requests.get(host_url + "/robots.txt", timeout=20,
                                 headers={"User-Agent": self.user_agent})
                if r.status_code >= 400:
                    rp = None  # no robots.txt -> everything allowed
                else:
                    rp.parse(r.text.splitlines())
            except Exception:
                rp = None
            self._parsers[host_url] = rp
        return self._parsers[host_url]

    def allowed(self, url: str) -> bool:
        p = urlparse(url)
        rp = self._parser(f"{p.scheme}://{p.netloc}")
        ok = True
        if rp is not None:
            # Conservative: "Disallow: /x/" is also applied to "/x" itself.
            path = p.path.rstrip("/")
            variants = [url] + ([url.replace(p.path, path + "/", 1)] if path and not p.path.endswith("/") else [])
            ok = all(rp.can_fetch(self.user_agent, v) for v in variants)
        self.decisions.append({"url": url, "allowed": ok})
        return ok

    def crawl_delay(self, url: str) -> float:
        p = urlparse(url)
        rp = self._parser(f"{p.scheme}://{p.netloc}")
        d = rp.crawl_delay(self.user_agent) if rp else None
        return max(self.min_delay, float(d or 0))

    def wait(self, url: str):
        host = urlparse(url).netloc
        delay = self.crawl_delay(url)
        elapsed = time.time() - self._last_hit.get(host, 0)
        if elapsed < delay:
            time.sleep(delay - elapsed)
        self._last_hit[host] = time.time()
