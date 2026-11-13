"""TitleScan: the keyword-based title tracker used as the baseline (B0) in the paper.

26 keyword queries per site through a headless browser, then title inclusion/exclusion
rules (GOOD_TERMS / BAD_TERMS). Outputs go to ./outputs. Run: python titlescan/titlescan.py
"""
from pathlib import Path
from datetime import datetime
from urllib.parse import quote_plus, urljoin, urlparse, urlunparse
import re
import pandas as pd
from playwright.sync_api import sync_playwright

OUT_DIR = Path("outputs")
OUT_DIR.mkdir(exist_ok=True)

RUN_DT = datetime.now()
TODAY = RUN_DT.strftime("%Y_%m_%d")
RUN_MONTH = RUN_DT.strftime("%Y-%m")
SEEN_FILE = OUT_DIR / "seen_jobs.csv"

KEYWORDS = [
    "data analyst", "data scientist",
    "business analyst", "business intelligence",
    "financial analyst", "financial analysis", "finance analyst",
    "operations analyst", "financial operations analyst",
    "project manager", "project management",
    "quality improvement", "performance improvement", "process improvement",
    "systems analyst", "system analyst", "system analytics",
    "application analyst", "epic analyst", "reporting analyst",
    "strategic planning",
    "supply chain analyst",
    "utilization analyst",
    "productivity analyst",
    "management engineer",
    "decision scientist",
]

SITES = [
    {"hospital": "Children’s Hospital of Philadelphia", "url": "https://careers.chop.edu/us/en/search-results?keywords={kw}", "base": "https://careers.chop.edu"},
    {"hospital": "Northwell Health", "url": "https://jobs.northwell.edu/job-search-results/?keyword={kw}", "base": "https://jobs.northwell.edu"},
    {"hospital": "New York-Presbyterian", "url": "https://careers.nyp.org/search-jobs/{kw}", "base": "https://careers.nyp.org"},
    {"hospital": "Memorial Sloan Kettering", "url": "https://careers.mskcc.org/search-jobs/?search={kw}", "base": "https://careers.mskcc.org"},
    {"hospital": "NYU Langone Health", "url": "https://jobs.nyulangone.org/job-search-results/?keyword={kw}", "base": "https://jobs.nyulangone.org"},
    {"hospital": "Montefiore Medical Center", "url": "https://montefiore.wd12.myworkdayjobs.com/en-US/MMC?q={kw}", "base": "https://montefiore.wd12.myworkdayjobs.com"},
    {"hospital": "Hackensack Meridian Health", "url": "https://jobs.hackensackmeridianhealth.org/job-search-results/?keyword={kw}", "base": "https://jobs.hackensackmeridianhealth.org"},
    {"hospital": "Holy Name", "url": "https://www.holyname.org/careers/search.aspx?keyword={kw}", "base": "https://www.holyname.org"},
    {"hospital": "New Bridge Medical Center", "url": "https://recruiting.ultipro.com/BER1003BRMC/JobBoard/7362b0d4-9214-406f-86b5-85f44c6f1238/?q={kw}", "base": "https://recruiting.ultipro.com"},
    {"hospital": "Valley Health System", "url": "https://www.valleyhealthcareers.com/job-search-results/?keyword={kw}", "base": "https://www.valleyhealthcareers.com"},
    {"hospital": "St. Joseph’s Wayne Hospital", "url": "https://careers-stjosephshealth.icims.com/jobs/search?ss=1&searchKeyword={kw}", "base": "https://careers-stjosephshealth.icims.com"},
    {"hospital": "Englewood Hospital", "url": "https://careers.englewoodhealth.org/search/?q={kw}", "base": "https://careers.englewoodhealth.org"},
    {"hospital": "St. Mary’s Hospital for Children", "url": "https://www.stmaryskids.org/careers/?q={kw}", "base": "https://www.stmaryskids.org"},
]

GOOD_TERMS = [
    "data analyst", "data scientist", "business analyst", "business intelligence",
    "financial analyst", "finance analyst", "financial operations analyst",
    "operations analyst", "project manager", "project management",
    "quality improvement", "performance improvement", "process improvement",
    "systems analyst", "system analyst", "application analyst", "epic analyst",
    "reporting analyst", "strategic planning", "supply chain analyst",
    "utilization analyst", "productivity analyst", "management engineer",
    "decision scientist", "analytics", "informatics", "revenue cycle systems analyst",
    "decision support", "radiology it", "data & analytics", "data and analytics",
]

BAD_TERMS = [
    "nurse", "rn", "registered nurse", "clinical nurse", "nursing assistant",
    "physician", "provider", "phlebotomy", "laboratory", "lab scientist",
    "medical laboratory", "technologist", "technician", "rehabilitation aide",
    "behavior analyst", "billing compliance", "care coordinator",
    "clinical supply chain coordinator", "supply chain coordinator",
    "supply chain associate", "account representative", "patient engagement trainer",
    "medical director", "research assistant", "postdoctoral", "staff scientist",
    "scientist i", "scientist ii", "animal research", "cafeteria", "security",
    "driver", "food", "pharmacy technician", "wayfinding", "signage",
]

def clean(text):
    text = str(text)
    text = text.replace("Save for Later ", "")
    return " ".join(text.split()).strip()

def canonical_url(url):
    """
    Removes query strings such as ?q=data+analyst.
    This prevents the same job from appearing multiple times from different keyword searches.
    """
    try:
        p = urlparse(url)
        return urlunparse((p.scheme, p.netloc, p.path.rstrip("/") + "/", "", "", ""))
    except Exception:
        return str(url).split("?")[0].rstrip("/") + "/"

def extract_job_id(url):
    patterns = [
        r"/job(?:-\d+)?/(\d+)",
        r"/job/[^/]+/[^/]+/(\d+)/",
        r"/vacancies/(\d+)-",
        r"_(JR?\d+)",
        r"_(\d{5,})",
        r"JR(\d+)",
        r"/(\d{5,})/",
    ]
    for pat in patterns:
        m = re.search(pat, url, re.I)
        if m:
            return m.group(1)
    return canonical_url(url)

def is_relevant(title):
    t = clean(title).lower()
    if len(t) < 4:
        return False
    if any(bad in t for bad in BAD_TERMS):
        return False
    return any(good in t for good in GOOD_TERMS)

def looks_like_job_link(href):
    h = href.lower()
    return any(x in h for x in [
        "/job/", "/job-", "/vacancies/", "opportunitydetail",
        "myworkdayjobs.com", "icims.com/jobs"
    ])

def safe_goto(page, url):
    try:
        page.goto(url, wait_until="domcontentloaded", timeout=60000)
        page.wait_for_timeout(2500)
        return True
    except Exception as e:
        print(f"    ERROR: {e}")
        return False

def scrape_page(page, site, keyword):
    rows = []
    kw = quote_plus(keyword)
    url = site["url"].format(kw=kw)

    if not safe_goto(page, url):
        return rows

    anchors = page.locator("a").all()
    for a in anchors:
        try:
            title = clean(a.inner_text(timeout=1000))
            href = a.get_attribute("href")
            if not title or not href:
                continue

            full_url = canonical_url(urljoin(site["base"], href))
            if not looks_like_job_link(full_url):
                continue
            if not is_relevant(title):
                continue

            rows.append({
                "run_date": TODAY,
                "run_month": RUN_MONTH,
                "date_found": TODAY,
                "posted_date": None,
                "hospital": site["hospital"],
                "keyword": keyword,
                "job_title": title,
                "job_id": extract_job_id(full_url),
                "url": full_url,
            })
        except Exception:
            continue

    return rows

def load_seen():
    if SEEN_FILE.exists():
        return pd.read_csv(SEEN_FILE)["job_key"].astype(str).tolist()
    return []

def save_seen(df):
    seen = pd.DataFrame({"job_key": sorted(df["job_key"].astype(str).unique())})
    seen.to_csv(SEEN_FILE, index=False)

def main():
    print("Starting IE/Analytics hospital job search...\n")
    all_rows = []

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()

        for site in SITES:
            print(f"\nChecking: {site['hospital']}")
            for kw in KEYWORDS:
                print(f"  Searching: {kw}")
                rows = scrape_page(page, site, kw)
                print(f"    Found: {len(rows)}")
                all_rows.extend(rows)

        browser.close()

    if not all_rows:
        print("\nNo clean jobs found.")
        return

    df = pd.DataFrame(all_rows)

    df["canonical_url"] = df["url"].apply(canonical_url)
    df["job_key"] = df["hospital"].astype(str) + "|" + df["canonical_url"].astype(str)

    df = df.drop_duplicates(subset=["job_key"]).copy()
    df = df.sort_values(["hospital", "job_title"]).reset_index(drop=True)

    seen_keys = set(load_seen())
    new_df = df[~df["job_key"].isin(seen_keys)].copy()

    all_excel = OUT_DIR / f"hospital_jobs_ALL_{TODAY}.xlsx"
    new_excel = OUT_DIR / f"hospital_jobs_NEW_{TODAY}.xlsx"
    txt_file = OUT_DIR / f"new_postings_{TODAY}.txt"

    df.to_excel(all_excel, index=False)
    new_df.to_excel(new_excel, index=False)

    with open(txt_file, "w", encoding="utf-8") as f:
        if len(new_df) == 0:
            f.write(f"No new IE/analytics/health-systems jobs found for run month {RUN_MONTH}.\n")
        else:
            f.write(f"New IE/analytics/health-systems jobs found on {TODAY} for run month {RUN_MONTH}\n\n")
            for _, r in new_df.iterrows():
                f.write(f"{r['job_title']}, {r['hospital']}:\n{r['url']}\n\n")

    save_seen(df)

    print(f"\nTotal clean jobs: {len(df)}")
    print(f"New jobs since last run: {len(new_df)}")
    print(f"Run month: {RUN_MONTH}")
    print(f"All Excel: {all_excel}")
    print(f"New Excel: {new_excel}")
    print(f"Saved: {txt_file}")

if __name__ == "__main__":
    main()
