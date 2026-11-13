"""
Deterministic ATS adapters (tier 1 of the Navigator).

Each adapter enumerates ALL postings on a site (no keyword pre-filter) and
returns JobRecord objects in a common schema. Sites without a known adapter
fall through to the agentic Navigator (navigator.py).

Every network fetch goes through RobotsPolicy: disallowed URLs are never
requested, and requests to a host are spaced by its politeness delay.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from html import unescape
from urllib.parse import parse_qs, urlencode, urljoin, urlparse

import requests
from bs4 import BeautifulSoup

from .compliance import RobotsPolicy


@dataclass
class JobRecord:
    hospital: str
    source: str               # adapter / navigator that produced the record
    title: str
    url: str
    req_id: str | None = None
    location: str | None = None
    posted: str | None = None
    category: str | None = None
    description: str | None = None   # plain text, filled now or by fetch_description()
    extra: dict = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)


def html_to_text(html: str | None) -> str:
    if not html:
        return ""
    text = BeautifulSoup(unescape(html), "lxml").get_text("\n")
    return re.sub(r"\n\s*\n+", "\n", text).strip()


class BaseAdapter:
    name = "base"

    def __init__(self, hospital: str, listing_url: str, robots: RobotsPolicy):
        self.hospital = hospital
        self.listing_url = listing_url
        self.robots = robots
        self.session = requests.Session()
        self.session.headers["User-Agent"] = robots.user_agent

    def get(self, url, **kw):
        if not self.robots.allowed(url):
            raise PermissionError(f"robots.txt disallows {url}")
        self.robots.wait(url)
        r = self.session.get(url, timeout=45, **kw)
        r.raise_for_status()
        return r

    def post(self, url, **kw):
        if not self.robots.allowed(url):
            raise PermissionError(f"robots.txt disallows {url}")
        self.robots.wait(url)
        r = self.session.post(url, timeout=45, **kw)
        r.raise_for_status()
        return r

    def enumerate(self) -> list[JobRecord]:
        raise NotImplementedError

    def fetch_description(self, rec: JobRecord) -> str:
        """Default: fetch the public job page and return its main text."""
        html = self.get(rec.url).text
        soup = BeautifulSoup(html, "lxml")
        for tag in soup(["script", "style", "nav", "header", "footer", "noscript"]):
            tag.decompose()
        main = soup.find("main") or soup.body or soup
        return re.sub(r"\n\s*\n+", "\n", main.get_text("\n")).strip()


# ---------------------------------------------------------------- Workday
class WorkdayAdapter(BaseAdapter):
    """Workday CXS JSON API, e.g. https://<tenant>.wd12.myworkdayjobs.com/en-US/<site>"""
    name = "workday"
    page_size = 20  # Workday rejects larger pages

    def _api_base(self):
        p = urlparse(self.listing_url)
        tenant = p.netloc.split(".")[0]
        site = [s for s in p.path.split("/") if s and not re.fullmatch(r"[a-z]{2}-[A-Z]{2}", s)][0]
        return f"{p.scheme}://{p.netloc}/wday/cxs/{tenant}/{site}", f"{p.scheme}://{p.netloc}/en-US/{site}"

    MAX_RESULTS = 2000  # Workday stops paging at 2,000 results per query

    def _page_all(self, api, public, facets: dict) -> tuple[list, int, list]:
        out, offset, total, facet_meta = [], 0, None, []
        while total is None or offset < min(total, self.MAX_RESULTS):
            d = self.post(f"{api}/jobs", json={"appliedFacets": facets, "limit": self.page_size,
                                                "offset": offset, "searchText": ""}).json()
            if total is None:  # Workday reports total and facets only on the first page
                total, facet_meta = d.get("total", 0), d.get("facets", [])
            posts = d.get("jobPostings", [])
            if not posts:
                break
            out += posts
            offset += self.page_size
        return out, total or 0, facet_meta

    def enumerate(self):
        api, public = self._api_base()
        posts, total, facets = self._page_all(api, public, {})
        if total >= self.MAX_RESULTS:
            # Too many for one query: slice by the facet whose largest value fits under the cap.
            usable = [f for f in facets if f.get("values") and
                      max(v.get("count", 0) for v in f["values"]) < self.MAX_RESULTS]
            if usable:
                f = max(usable, key=lambda f: sum(v.get("count", 0) for v in f["values"]))
                for v in f["values"]:
                    more, _, _ = self._page_all(api, public, {f["facetParameter"]: [v["id"]]})
                    posts += more
        seen, out = set(), []
        for j in posts:
            if j["externalPath"] in seen:
                continue
            seen.add(j["externalPath"])
            out.append(JobRecord(
                hospital=self.hospital, source=self.name, title=j.get("title", ""),
                url=public + j["externalPath"],
                req_id=(j.get("bulletFields") or [None])[0],
                location=j.get("locationsText"), posted=j.get("postedOn"),
                extra={"externalPath": j["externalPath"]}))
        return out

    def fetch_description(self, rec):
        api, _ = self._api_base()
        d = self.get(api + rec.extra["externalPath"]).json()
        info = d.get("jobPostingInfo", {})
        rec.posted = info.get("startDate") or rec.posted
        return html_to_text(info.get("jobDescription"))


# ---------------------------------------------------------------- Phenom
class PhenomAdapter(BaseAdapter):
    """Phenom career sites embed the search state as `phApp.ddo = {...}` in each page."""
    name = "phenom"
    page_size = 10

    @staticmethod
    def _ddo(html: str) -> dict:
        i = html.index("phApp.ddo = ") + len("phApp.ddo = ")
        obj, _ = json.JSONDecoder().raw_decode(html[i:])
        return obj

    def enumerate(self):
        out, start, total = [], 0, None
        base = self.listing_url.split("?")[0]
        root = base.split("/search-results")[0]
        while total is None or start < total:
            ddo = self._ddo(self.get(f"{base}?from={start}&s=1").text)
            rs = ddo["eagerLoadRefineSearch"]
            total = rs.get("totalHits", 0)
            jobs = rs.get("data", {}).get("jobs", [])
            if not jobs:
                break
            for j in jobs:
                slug = re.sub(r"[^A-Za-z0-9]+", "-", j.get("title", "")).strip("-")
                out.append(JobRecord(
                    hospital=self.hospital, source=self.name, title=j.get("title", ""),
                    url=f"{root}/job/{j.get('jobId')}/{slug}",
                    req_id=j.get("jobId"), location=j.get("cityStateCountry") or j.get("location"),
                    posted=j.get("postedDate"), category=j.get("category"),
                    extra={"teaser": j.get("descriptionTeaser"), "ml_skills": j.get("ml_skills")}))
            start += len(jobs)
        return out

    def fetch_description(self, rec):
        html = self.get(rec.url).text
        try:
            jd = self._ddo(html).get("jobDetail", {}).get("data", {}).get("job", {})
            if jd.get("description"):
                return html_to_text(jd["description"])
        except (ValueError, KeyError):
            pass
        return super().fetch_description(rec)


# ---------------------------------------------------------------- CWS / m-cloud
class MCloudAdapter(BaseAdapter):
    """WordPress 'CWS' career sites backed by the m-cloud job search API
    (Northwell, NYU Langone, Valley). The site-specific query (company + brand
    filter) is read from the request the public page itself makes."""
    name = "cws_mcloud"
    page_size = 100

    def _discover_query(self) -> dict:
        from playwright.sync_api import sync_playwright
        if not self.robots.allowed(self.listing_url):
            raise PermissionError(f"robots.txt disallows {self.listing_url}")
        found = []
        with sync_playwright() as p:
            b = p.chromium.launch(headless=True)
            pg = b.new_page(user_agent=self.robots.user_agent)
            # Two API generations exist: .../api/job/search (pageSize/offset from 0)
            # and the older .../api/job (Limit/offset from 1).
            pg.on("request", lambda r: found.append(r.url)
                  if re.search(r"m-cloud\.io/api/job(/search)?\?", r.url)
                  and "pageSize=0" not in r.url else None)
            pg.goto(self.listing_url, wait_until="networkidle", timeout=90000)
            b.close()
        if not found:
            raise RuntimeError("m-cloud search request not observed")
        q = parse_qs(urlparse(found[0]).query)
        q = {k: (v if len(v) > 1 else v[0]) for k, v in q.items()}
        q.pop("callback", None)
        self._api = found[0].split("?")[0]
        self._legacy = not self._api.endswith("/search")
        return q

    def _jsonp(self, url):
        t = self.get(url).text
        return json.loads(t[t.index("(") + 1:t.rindex(")")]) if not t.lstrip().startswith("{") else json.loads(t)

    def enumerate(self):
        q = self._discover_query()
        out, offset, total = [], 0, None
        while total is None or offset < total:
            if self._legacy:
                q.update({"Limit": self.page_size, "offset": offset + 1, "callback": "cb"})
            else:
                q.update({"pageSize": self.page_size, "offset": offset})
            d = self._jsonp(self._api + "?" + urlencode(q, doseq=True))
            total = d.get("totalHits", 0)
            res = d.get("queryResult") if self._legacy else d.get("searchResults")
            if not res:
                break
            for r in res:
                j = r if self._legacy else r["job"]
                out.append(JobRecord(
                    hospital=self.hospital, source=self.name, title=j.get("title", ""),
                    url=j.get("url") or "", req_id=j.get("ref"),
                    location=", ".join(x for x in [j.get("primary_city"), j.get("primary_state")] if x),
                    posted=j.get("open_date"), category=j.get("primary_category"),
                    description=html_to_text(j.get("description")),
                    extra={k: j.get(k) for k in ("education", "years_experience", "department",
                                                 "job_type", "level", "salary")}))
            offset += len(res)
        return out


# ---------------------------------------------------------------- Sitemap
class SitemapAdapter(BaseAdapter):
    """Sites that publish every job page in their sitemap (e.g., Englewood/SuccessFactors,
    MSK). Title comes from the job page; this is the fallback when the site's own JSON
    feed is disallowed by robots.txt."""
    name = "sitemap"

    def __init__(self, hospital, listing_url, robots, sitemap_url: str, job_pattern: str):
        super().__init__(hospital, listing_url, robots)
        self.sitemap_url = sitemap_url
        self.job_pattern = re.compile(job_pattern)

    def _locs(self, url):
        return re.findall(r"<loc>\s*([^<\s]+)\s*</loc>", self.get(url).text)

    def enumerate(self):
        urls, todo = [], [self.sitemap_url]
        while todo:
            for loc in self._locs(todo.pop()):
                if loc.endswith(".xml"):
                    todo.append(loc)
                elif self.job_pattern.search(loc):
                    urls.append(loc)
        out = []
        for u in sorted(set(urls)):
            ids = re.findall(r"(\d{4,})", urlparse(u).path)  # last long number = posting id
            m = ids[-1] if ids else None
            slug = urlparse(u).path.rstrip("/").split("/")
            title_guess = next((s for s in reversed(slug) if not s.isdigit()), "")
            out.append(JobRecord(hospital=self.hospital, source=self.name,
                                 title=re.sub(r"[-_]+", " ", title_guess).strip(),
                                 url=u, req_id=m,
                                 extra={"title_from_url": True}))
        return out

    def fetch_description(self, rec):
        html = self.get(rec.url).text
        soup = BeautifulSoup(html, "lxml")
        h1 = soup.find("h1")
        if h1 and h1.get_text(strip=True):
            rec.title = h1.get_text(" ", strip=True)
            rec.extra["title_from_url"] = False
        return super().fetch_description(rec)


ADAPTERS = {"workday": WorkdayAdapter, "phenom": PhenomAdapter,
            "cws_mcloud": MCloudAdapter, "sitemap": SitemapAdapter}


def make_adapter(site: dict, robots: RobotsPolicy) -> BaseAdapter | None:
    kind = site.get("adapter")
    if kind not in ADAPTERS:
        return None
    kwargs = site.get("adapter_args", {})
    return ADAPTERS[kind](site["hospital"], site["listing_url"], robots, **kwargs)
