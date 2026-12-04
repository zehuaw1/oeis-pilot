"""Methods pilot (Haiku only): response format x thinking mode, on the 16 pilot example sets.
list   : K=12 participants/set  (each sees all 100 numbers -> ~12 responses per number)
form30 : K=40 participants/set  (30 numbers each      -> ~12 responses per number, human-matched)
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from harness import run_jobs

ROOT = Path(__file__).resolve().parents[2]
sets = json.loads((ROOT / "data/e7_llm/pick.json").read_text())["sets"]
jobs = []
for s in sets:
    ex = s["ex"]
    for mode in ("direct", "think"):
        for fmt, K in (("list", 12), ("form30", 40)):
            for rep in range(K):
                jobs.append((f"{s['key']}|{fmt}|{mode}|{rep}", ex, fmt, mode))
run_jobs(jobs, ROOT / "data/e9_api/pilot.jsonl", workers=int(sys.argv[1]) if len(sys.argv) > 1 else 8)
