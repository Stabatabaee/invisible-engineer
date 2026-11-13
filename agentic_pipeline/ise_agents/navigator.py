"""
Agentic Navigator (tier 2): for career sites without a known ATS adapter.

The LLM does not click through the site on every run. It inspects a compact,
structured view of the page once and writes a *recipe*:
    {start_url, job_link_signature, next_control}
The recipe is executed deterministically and cached in
config/learned_adapters/. On later runs the cached recipe is tried first; the
agent is re-invoked only when the recipe fails validation (self-healing).
This makes the agent's cost a one-off per site change and makes "how often did
the site break and get repaired" directly measurable (RQ2).
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

from .adapters import JobRecord
from .compliance import RobotsPolicy
from .llm import LocalLLM
from .verifier import Verifier, clean_title

MAX_AGENT_STEPS = 4
MAX_PAGES = 400
MAX_LEARN_ATTEMPTS = 3  # learn -> verify -> retry with feedback

# Runs inside the page. A "signature" is the tag.firstClass path of an element's
# 4 nearest ancestors: job links on a results page share one signature.
PAGE_VIEW_JS = r"""
() => {
  const sig = el => { const parts = []; let e = el;
    for (let i = 0; i < 4 && e && e.tagName !== 'BODY'; i++) {
      const c = (typeof e.className === 'string' && e.className.trim())
                ? '.' + e.className.trim().split(/\s+/)[0] : '';
      parts.unshift(e.tagName.toLowerCase() + c); e = e.parentElement; }
    return parts.join('>'); };
  const vis = el => !!(el.offsetWidth || el.offsetHeight || el.getClientRects().length);
  const txt = el => (el.innerText || el.value || el.getAttribute('aria-label') || '')
                      .trim().replace(/\s+/g, ' ').slice(0, 120);
  const anchors = [...document.querySelectorAll('a[href]')].filter(vis)
      .map(a => ({text: txt(a), href: a.href, sig: sig(a)}));
  const controls = [...document.querySelectorAll('a, button, [role=button], input[type=button], input[type=submit]')]
      .filter(vis).map(el => ({text: txt(el), sig: sig(el), aria: el.getAttribute('aria-label') || ''}))
      .filter(c => /next|more|›|»|^>$|^\d{1,3}$/i.test(c.text + ' ' + c.aria));
  const iframes = [...document.querySelectorAll('iframe[src]')].map(f => f.src);
  return {title: document.title, url: location.href, anchors, controls, iframes};
}
"""

_SIG_FN = r"""(el => { const parts = []; let e = el;
    for (let i = 0; i < 4 && e && e.tagName !== 'BODY'; i++) {
      const c = (typeof e.className === 'string' && e.className.trim())
                ? '.' + e.className.trim().split(/\s+/)[0] : '';
      parts.unshift(e.tagName.toLowerCase() + c); e = e.parentElement; }
    return parts.join('>'); })"""

FIRST_JOB_JS = r"""(sig) => { const s = """ + _SIG_FN + r""";
  const a = [...document.querySelectorAll('a[href]')].find(a => s(a) === sig);
  return a ? a.href : null; }"""

CLICK_JS = r"""([sig, text, aria]) => { const s = """ + _SIG_FN + r""";
  const t = el => (el.innerText || el.value || el.getAttribute('aria-label') || '').trim().replace(/\s+/g, ' ').slice(0, 120);
  const el = [...document.querySelectorAll('a, button, [role=button], input[type=button], input[type=submit]')]
      .find(el => s(el) === sig && (t(el) === text || (aria && el.getAttribute('aria-label') === aria)));
  if (!el) return false; el.click(); return true; }"""

SCHEMA = {
    "type": "object",
    "properties": {
        "rationale": {"type": "string"},
        "action": {"type": "string", "enum": ["select_job_links", "follow_url", "give_up"]},
        "job_group_id": {"type": ["integer", "null"]},
        "next_control_id": {"type": ["integer", "null"]},
        "follow_url": {"type": ["string", "null"]},
    },
    "required": ["rationale", "action", "job_group_id", "next_control_id", "follow_url"],
}

SYSTEM = """You are a web navigation agent that finds the list of ALL open job postings \
on a hospital's career website. You see a structured summary of the current page:
- LINK GROUPS: links that share the same position in the page layout, with samples.
- NAVIGATION LINKS: individual links that may lead to the job search/listing page.
- IFRAMES: embedded pages (applicant tracking systems are often embedded).
- PAGINATION CONTROLS: buttons or links that may load the next page of results.

Choose ONE action:
- "select_job_links": the current page lists individual job postings. Give job_group_id \
(the group whose links are individual postings, e.g. titles like "Financial Analyst") and \
next_control_id for the control that loads the NEXT page of results (null if none).
- "follow_url": the job list is elsewhere. Give follow_url copied exactly from a \
navigation link or iframe (prefer an unfiltered "search all jobs" / "view all openings" page).
- "give_up": no route to a job list exists.
Never choose links to news, events, benefits, login, or application forms. Answer in JSON."""


def _summarize(view: dict) -> tuple[str, list, list]:
    groups: dict[str, list] = {}
    for a in view["anchors"]:
        if a["text"]:
            groups.setdefault(a["sig"], []).append(a)
    ranked = sorted((g for g in groups.items() if len(g[1]) >= 3), key=lambda g: -len(g[1]))[:15]
    lines = [f"PAGE: {view['title']} | {view['url']}", "", "LINK GROUPS:"]
    for i, (sig, items) in enumerate(ranked):
        samples = "; ".join(f"\"{x['text'][:60]}\" -> {x['href'][:90]}" for x in items[:5])
        lines.append(f"[{i}] {len(items)} links | {samples}")
    nav = [a for a in view["anchors"]
           if re.search(r"job|career|search|opening|position|opportunit|vacanc|employment",
                        a["text"] + " " + a["href"], re.I)][:30]
    lines += ["", "NAVIGATION LINKS:"] + [f"- \"{a['text'][:60]}\" -> {a['href'][:150]}" for a in nav]
    lines += ["", "IFRAMES:"] + [f"- {u[:200]}" for u in view["iframes"][:5]]
    controls = view["controls"][:20]
    lines += ["", "PAGINATION CONTROLS:"] + [f"[{i}] \"{c['text'] or c['aria']}\"" for i, c in enumerate(controls)]
    return "\n".join(lines), ranked, controls


class Navigator:
    def __init__(self, llm: LocalLLM, robots: RobotsPolicy, cache_dir: Path,
                 verifier: Verifier | None = None, max_pages: int = MAX_PAGES):
        self.max_pages = max_pages
        self.llm = llm
        self.verifier = verifier or Verifier(llm)
        self.robots = robots
        self.cache_dir = cache_dir
        cache_dir.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------- public
    def enumerate(self, hospital: str, listing_url: str, history: list[int] | None = None,
                  homepage: str | None = None) -> tuple[list[JobRecord], dict]:
        """Returns (records, run_info). run_info records whether the cached recipe
        worked or the agent had to (re)learn one, for the robustness analysis."""
        info = {"hospital": hospital, "recipe_source": None, "agent_calls": 0, "error": None}
        cache = self.cache_dir / (re.sub(r"\W+", "_", hospital) + ".json")
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page(user_agent=self.robots.user_agent)
            try:
                if cache.exists():
                    recipe = json.loads(cache.read_text())
                    recs = self._execute(page, hospital, recipe)
                    v = self.verifier.check(hospital, recipe["start_url"], recs, history)
                    info["verifications"] = [v]
                    if v["ok"]:
                        info["recipe_source"] = "cached"
                        cache.write_text(json.dumps(recipe, indent=2))  # keeps a learned page_param
                        return recs, info
                    info["cached_recipe_failed"] = v["issues"]
                # Self-healing: if the stored listing URL is dead or leads nowhere, start
                # again from the employer's homepage, as a human would.
                for start in [listing_url] + ([homepage] if homepage else []):
                    feedback = []
                    for _ in range(MAX_LEARN_ATTEMPTS):
                        recipe = self._learn(page, start, info, feedback)
                        if recipe is None:
                            break
                        recs = self._execute(page, hospital, recipe)
                        v = self.verifier.check(hospital, start, recs, history)
                        info.setdefault("verifications", []).append(v)
                        if v["ok"]:
                            recipe["learned_at"] = time.strftime("%Y-%m-%d")
                            recipe["learned_from"] = start
                            cache.write_text(json.dumps(recipe, indent=2))
                            info["recipe_source"] = "learned" if start == listing_url else "learned_from_homepage"
                            return recs, info
                        feedback.append(
                            f"Previous attempt started at {recipe['start_url']} and was REJECTED by "
                            f"the verifier ({', '.join(v['issues'])}): "
                            f"{(v.get('llm') or {}).get('rationale', '')} Do not repeat it.")
                info["recipe_source"] = "failed"
                return [], info
            except Exception as e:
                info["error"] = f"{type(e).__name__}: {str(e)[:200]}"
                return [], info
            finally:
                browser.close()

    # -------------------------------------------------------------- internals
    def _goto(self, page, url):
        if not self.robots.allowed(url):
            raise PermissionError(f"robots.txt disallows {url}")
        self.robots.wait(url)
        page.goto(url, wait_until="domcontentloaded", timeout=60000)
        try:
            page.wait_for_load_state("networkidle", timeout=15000)
        except Exception:
            pass

    def _learn(self, page, url, info, feedback: list[str] | None = None) -> dict | None:
        for _ in range(MAX_AGENT_STEPS):
            try:
                self._goto(page, url)
            except Exception as e:
                info.setdefault("trace", []).append({"url": url, "error": str(e)[:200]})
                return None
            text, groups, controls = _summarize(page.evaluate(PAGE_VIEW_JS))
            if feedback:
                text = "FEEDBACK FROM VERIFIER:\n" + "\n".join(feedback) + "\n\n" + text
            res = self.llm.chat([{"role": "system", "content": SYSTEM},
                                 {"role": "user", "content": text}],
                                schema=SCHEMA, think=False, tag=f"navigate:{info['hospital']}")
            info["agent_calls"] += 1
            d = res.parsed or {}
            info.setdefault("trace", []).append({"url": url, "decision": d})
            if d.get("action") == "follow_url" and d.get("follow_url"):
                url = d["follow_url"]
                continue
            if d.get("action") == "select_job_links" and d.get("job_group_id") is not None \
                    and 0 <= d["job_group_id"] < len(groups):
                nxt = d.get("next_control_id")
                ctrl = controls[nxt] if nxt is not None and 0 <= nxt < len(controls) else None
                return {"start_url": url, "job_link_signature": groups[d["job_group_id"]][0],
                        "next_control": ctrl, "model": self.llm.model}
            return None
        return None

    def _collect(self, page, hospital, sig, seen, out) -> int:
        new = 0
        for a in page.evaluate(PAGE_VIEW_JS)["anchors"]:
            if a["sig"] == sig and a["text"] and a["href"] not in seen:
                if not self.robots.allowed(a["href"]):
                    continue
                seen.add(a["href"])
                new += 1
                m = re.search(r"(\d{4,})", a["href"])
                out.append(JobRecord(hospital=hospital, source="navigator", title=clean_title(a["text"]),
                                     url=a["href"], req_id=m.group(1) if m else None))
        return new

    def _execute(self, page, hospital, recipe) -> list[JobRecord]:
        """Run a recipe. If clicking 'next' reveals a URL page parameter (e.g. ?pg=2),
        the recipe switches to direct URL paging, which is faster and reproducible."""
        sig = recipe["job_link_signature"]
        seen, out = set(), []
        self._goto(page, recipe["start_url"])
        self._collect(page, hospital, sig, seen, out)

        if recipe.get("page_param") is None and recipe.get("next_control"):
            if self._click_next(page, recipe["next_control"], sig):
                m = re.search(r"[?&]([A-Za-z_]+)=2(?:&|$)", page.url)
                if m:
                    recipe["page_param"] = m.group(1)
                self._collect(page, hospital, sig, seen, out)

        misses = 0
        if recipe.get("page_param"):
            sep = "&" if "?" in recipe["start_url"] else "?"
            for n in range(2, self.max_pages + 1):
                url = f"{recipe['start_url']}{sep}{recipe['page_param']}={n}"
                try:
                    self._goto(page, url)
                except PermissionError:
                    break
                except Exception:  # transient network error: keep what was collected so far
                    break
                misses = 0 if self._collect(page, hospital, sig, seen, out) else misses + 1
                if misses >= 2:
                    break
        elif recipe.get("next_control"):
            for _ in range(self.max_pages):
                try:
                    ok = self._click_next(page, recipe["next_control"], sig) or \
                        self._click_next(page, recipe["next_control"], sig)  # one retry
                except Exception:
                    ok = False
                if not ok:
                    break
                misses = 0 if self._collect(page, hospital, sig, seen, out) else misses + 1
                if misses >= 2:
                    break
        return out

    def _click_next(self, page, ctrl, job_sig) -> bool:
        """Click the element matching the recipe's control (same layout signature and
        label), then wait until the first job link changes: works for full reloads and
        for in-place (AJAX) result updates alike."""
        first_job = page.evaluate(FIRST_JOB_JS, job_sig)
        self.robots.wait(page.url)
        clicked = page.evaluate(CLICK_JS, [ctrl["sig"], ctrl["text"], ctrl.get("aria", "")])
        if not clicked:
            return False
        try:
            page.wait_for_function("([sig, prev]) => (" + FIRST_JOB_JS + ")(sig) !== prev",
                                   arg=[job_sig, first_job], timeout=20000)
        except Exception:
            return False
        try:
            page.wait_for_load_state("networkidle", timeout=10000)
        except Exception:
            pass
        return True
