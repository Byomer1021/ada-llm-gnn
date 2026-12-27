"""
Verified LLM buildings, and buildings drawn by code -> graph dataset for the three GNN agents.

For every LLM record the IFC file written by generate.py is READ BACK with the IFC reader
(so the agents train on exactly what they will see on a real file) and the graph is built.
The targets come from the rule engine, run again on the record: a rule that changed since the
buildings were generated has to reach the training data (28 of the 2,244 verdicts changed when
"straight through" came to mean that the doors face each other).

The LLM only writes two-room buildings. --plans adds drawn ones with corridors and more rooms
(src/ada/layouts.py), labelled by the same rule engine.

Split: by building, 70 / 15 / 15, fixed seed (never by node or door). The two sources are split
separately, so the LLM test buildings stay the same 336 whatever --plans says.

    python -m src.agents.dataset --plans 4000                     # + teacher_verified + student_verified
    python -m src.agents.dataset --sources teacher_verified       # e.g. before the student exists
    python -m src.agents.dataset --sources teacher_dryrun_verified   # fake data of --dry-run (testing only)
Output: data/datasets/graphs.pt, data/datasets/split.json
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.ada.graph_builder import build_graph, to_pyg  # noqa: E402
from src.ada.layouts import sample  # noqa: E402
from src.ada.rules import load_rules, make_labels  # noqa: E402

LLM = ROOT / "data" / "llm"
OUT = ROOT / "data" / "datasets"


def records(sources: list[str]):
    """(IFC folder, record) of every verified building, with labels from the rules as they are now."""
    seen, rules = set(), load_rules()
    for src in sources:
        path = LLM / f"{src}.jsonl"
        if not path.exists():
            print(f"skip {path.name} (not found)")
            continue
        role = src.rsplit("_", 1)[0]  # IFC folder: teacher_verified -> teacher, teacher_dryrun_verified -> teacher_dryrun
        with open(path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r["id"] not in seen and r.get("labels"):
                    seen.add(r["id"])
                    yield role, r | {"labels": make_labels(r["building"], rules)}


def load_building(role: str, rec: dict, from_json: bool) -> tuple[dict, str]:
    ifc = ROOT / "data" / "synthetic" / role / f"{rec['id']}.ifc"
    if from_json or not ifc.exists():
        return {**rec["building"], "building_id": rec["id"]}, "json"
    from src.ada.ifc_reader import read_ifc
    b = read_ifc(str(ifc))
    b["building_id"] = rec["id"]
    return b, "ifc"


def split_ids(ids: list[str], seed: int, frac=(0.7, 0.15, 0.15)) -> dict:
    ids = sorted(ids)
    random.Random(seed).shuffle(ids)
    n_tr, n_va = round(frac[0] * len(ids)), round(frac[1] * len(ids))
    return {"seed": seed, "train": ids[:n_tr], "val": ids[n_tr:n_tr + n_va], "test": ids[n_tr + n_va:]}


def main(args):
    import torch

    rules = load_rules()
    graphs, skipped, from_ifc = [], [], 0
    for role, rec in records(args.sources):
        b, how = load_building(role, rec, args.from_json)
        lab = rec["labels"]
        if {r["id"] for r in b["rooms"]} != set(lab["room_reachable"]) or \
                {d["id"] for d in b["doors"]} != set(lab["door_rule_fails"]):
            skipped.append(rec["id"])  # IFC read back does not match the record
            continue
        graphs.append(to_pyg(build_graph(b, lab, rules)))
        from_ifc += how == "ifc"
    if not graphs and not args.plans:
        raise SystemExit("No graphs. Run src.llm.generate (with --write-ifc) first, or draw some with --plans.")
    drawn = [to_pyg(build_graph(b, make_labels(b, rules), rules))
             for b in sample(args.plans, args.plan_rooms, args.seed, rules)]
    split = split_ids([g.building_id for g in graphs], args.seed)
    more = split_ids([g.building_id for g in drawn], args.seed)
    split |= {part: split[part] + more[part] for part in ("train", "val", "test")}
    graphs += drawn
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(graphs, OUT / "graphs.pt")
    (OUT / "split.json").write_text(json.dumps(split, indent=1), encoding="utf-8")
    acc = sum(int(g.building_y.item() == 1) for g in graphs)
    print(f"{len(graphs)} graphs ({from_ifc} read from IFC, {len(drawn)} drawn, "
          f"{len(graphs) - from_ifc - len(drawn)} from JSON); "
          f"accessible {acc}, not accessible {len(graphs) - acc}; skipped {len(skipped)}")
    print(f"split: train {len(split['train'])} / val {len(split['val'])} / test {len(split['test'])} -> {OUT}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", nargs="+", default=["teacher_verified", "student_verified"],
                    help="record files in data/llm/ (without .jsonl)")
    ap.add_argument("--from-json", action="store_true", help="use the JSON building instead of reading the IFC")
    ap.add_argument("--plans", type=int, default=0, help="also draw this many buildings (src/ada/layouts.py)")
    ap.add_argument("--plan-rooms", type=int, nargs="+", default=[2, 3, 4, 5, 6, 7, 8],
                    help="numbers of rooms of the drawn buildings, in turn")
    ap.add_argument("--seed", type=int, default=0)
    main(ap.parse_args())
