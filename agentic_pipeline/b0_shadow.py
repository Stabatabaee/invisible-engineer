"""
Run TitleScan (B0, titlescan/titlescan.py) exactly as deployed, for the longitudinal
comparison, with one change: sites whose robots.txt disallows the search URL
are removed, so the research never crawls a disallowed site. Run with the
working directory set to data/longitudinal/b0/ (its outputs go to ./outputs).
"""
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ise_agents.compliance import RobotsPolicy  # noqa: E402

spec = importlib.util.spec_from_file_location("b0", HERE.parent / "titlescan" / "titlescan.py")
b0 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b0)

robots = RobotsPolicy()
allowed = [s for s in b0.SITES if robots.allowed(s["url"].format(kw="data+analyst"))]
for s in b0.SITES:
    if s not in allowed:
        print(f"B0 shadow: skipping {s['hospital']} (robots.txt disallows)")
b0.SITES = allowed
b0.main()
