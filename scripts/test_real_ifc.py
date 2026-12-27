"""
Final test on the REAL IFC files (data/real/**/*.ifc, never used for training). Since 22.10.2026:
data/real/ifc-bench/<project>/arc.ifc (huggingface.co/datasets/sylvainHellin/ifc-bench, CC BY 4.0;
each model keeps its own license.txt). Multi-storey files: only the entrance storey (the scope).

    python scripts/test_real_ifc.py                         # gnn agents, main agent from the config
    python scripts/test_real_ifc.py --provider rule --limit 10

For every file: read it, run the check, write the report, and record whether it worked.
Real files have no labels, so as a REFERENCE the rule engine is run on the same values. The
verdict of the whole building says little here, one narrow door is enough for "not accessible"
and nearly every public model has one. So the agreement is counted per door rule and per room.
Ground truth for a sample of the files should be checked by hand (open question).

Output: experiments/<time>_real/ : summary.csv, reports/<file>_report.md, summary.json. The totals also go
to results/public_models.json, under the name of the agents that were run.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ada.ifc_reader import read_ifc  # noqa: E402
from src.ada.rules import evaluate  # noqa: E402
from src.agents.main_agent import load_config, path_search  # noqa: E402
from src.pipeline import check_building  # noqa: E402


def agreement(findings: dict, reference: dict) -> dict:
    """Door rules and rooms on which the agents and the rule engine (evaluate()) say the same."""
    rules = [((p >= 0.5), any(f["rule"] == rule for f in reference["door_failures"][d["id"]]))
             for d in findings["doors"] for rule, p in d["fail_prob"].items() if p is not None]
    reached, _ = path_search(findings)
    return {"door_rules": len(rules), "door_rules_same": sum(a == b for a, b in rules),
            "rooms_same": sum((r["id"] in reached) == (reference["labels"][r["id"]] == "reachable")
                              for r in findings["rooms"])}


def main(a):
    folder = Path(a.folder)
    cfg = load_config()
    cfg["agents"]["models_dir"] = a.models_dir or cfg["agents"]["models_dir"]
    files = sorted(folder.rglob("*.ifc"))  # also data/real/<collection>/<project>/arc.ifc
    if a.limit:
        files = files[:a.limit]
    if not files:
        raise SystemExit(f"No .ifc files in {a.folder}")
    out = ROOT / "experiments" / f"{time.strftime('%Y%m%d_%H%M%S')}_real"
    (out / "reports").mkdir(parents=True, exist_ok=True)
    rows = []
    for i, f in enumerate(files, 1):
        name = "_".join(f.relative_to(folder).with_suffix("").parts)  # many files are called arc.ifc
        row = {"file": name, "read_ok": False, "storey": "", "storeys": 0, "rooms": 0, "doors": 0, "issues": 0,
               "verdict": "", "failing_rules": "", "reference_verdict": "", "agree": "",
               "door_rules": 0, "door_rules_same": 0, "rooms_same": 0, "seconds": "", "error": ""}
        t0 = time.time()
        try:
            b = read_ifc(str(f), storey=a.storey)
            b["building_id"] = name
            row.update(read_ok=True, storey=b["storey"]["name"] or "", storeys=b["storey"]["storeys_in_file"],
                       rooms=len(b["rooms"]), doors=len(b["doors"]), issues=len(b["issues"]))
            res = check_building(b, agents=a.agents, provider=a.provider, cfg=cfg)
            d, reference = res["decision"], evaluate(b)
            ref = reference["verdict"]["label"]
            row.update(verdict=d["label"], reference_verdict=ref, agree=int(ref == d["label"]),
                       failing_rules="; ".join(f"{x['element']} {x['rule']}" for x in d["failing_rules"]),
                       **agreement(res["findings"], reference))
            (out / "reports" / f"{name}_report.md").write_text(res["report"], encoding="utf-8")
        except Exception as e:
            row["error"] = f"{e.__class__.__name__}: {e}"
            (out / "reports" / f"{name}_error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        row["seconds"] = round(time.time() - t0, 2)
        rows.append(row)
        print(f"[{i}/{len(files)}] {name}: {row['rooms']} rooms, {row['doors']} doors on '{row['storey']}' "
              f"(of {row['storeys']}): " + (row["verdict"] or "ERROR " + row["error"]))
    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as g:
        w = csv.DictWriter(g, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    done = [r for r in rows if r["verdict"]]
    total = {k: sum(r[k] for r in done) for k in ("rooms", "rooms_same", "door_rules", "door_rules_same")}
    s = {"models_dir": cfg["agents"]["models_dir"],
         "files": len(rows), "read_ok": sum(r["read_ok"] for r in rows), "report_made": len(done),
         "files_with_data_issues": sum(1 for r in rows if r["issues"]),
         "not_accessible": sum(r["verdict"] == "not_accessible" for r in done),
         "agreement_with_rule_engine": {"files": sum(r["agree"] for r in done), **total},
         "mean_seconds": sum(r["seconds"] for r in rows) / len(rows)}
    (out / "summary.json").write_text(json.dumps(s, indent=1), encoding="utf-8")
    print(json.dumps(s, indent=1))
    print(f"saved {out}")
    if a.out:
        a.out.parent.mkdir(exist_ok=True)
        known = json.loads(a.out.read_text(encoding="utf-8")) if a.out.exists() else {}
        known[s["models_dir"]] = {k: v for k, v in s.items() if k not in ("models_dir", "mean_seconds")}
        a.out.write_text(json.dumps(known, indent=1), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", default=str(ROOT / "data" / "real"))
    ap.add_argument("--agents", choices=["gnn", "oracle"], default="gnn")
    ap.add_argument("--models-dir", default=None, help="trained agents (default: config/pipeline.yaml)")
    ap.add_argument("--provider", choices=["auto", "local", "openai", "rule"], default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--storey", default="entrance",
                    help='"entrance" (the scope is one storey), "all", or a storey name')
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "public_models.json")
    main(ap.parse_args())
