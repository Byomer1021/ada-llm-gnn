"""
Example buildings for the web UI / the Hugging Face demo -> app/examples/.

Synthetic, from the test split (data/datasets/split.json; the agents never saw these buildings), checked
with what the demo runs (IFC -> reader -> GNN agents from config/pipeline.yaml -> rule main agent):
  - per generation scenario (9), the first building in split order that the system gets right
    (verdict and failing rules), and
  - the first building in split order that the system gets wrong, shown as such.
So the examples are chosen by result; the UI says so and gives the numbers on the whole test split.
Each example keeps its label (rule engine, with the rules as they are now), shown next to the result.

Drawn (src/ada/layouts.py): the first two buildings of 12 and of 20 rooms from a seed used nowhere
else, one accessible and one not. No agent was trained on more than 8 rooms. These are not picked by result.

Real: two small public files from IFC-Bench (data/real/ifc-bench/). They are not copied into the repo
(real IFC files stay out of git); the entries name their source, and scripts/deploy_space.py uploads them
with their license text. They have no ground truth.

    python scripts/make_demo_examples.py
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ada.ifc_reader import read_ifc  # noqa: E402
from src.ada.ifc_writer import write_ifc  # noqa: E402
from src.ada.layouts import sample  # noqa: E402
from src.ada.rules import evaluate  # noqa: E402
from src.agents.dataset import records  # noqa: E402
from src.agents.main_agent import load_config  # noqa: E402
from src.pipeline import check_building  # noqa: E402

OUT = ROOT / "app" / "examples"

TITLES = {
    "all_ok": "Every value complies",
    "d1_fails": "Entrance door D1 fails a rule",
    "d2_width": "Door D2 too narrow",
    "d2_threshold": "Door D2 threshold too high",
    "d2_hardware": "Door D2 hardware at the wrong height",
    "d2_maneuvering": "Door D2 maneuvering clearance too short",
    "r1_small_turn": "R1 too small to turn, doors on adjacent walls",
    "r1_small_straight": "R1 too small to turn, doors on opposite walls",
    "r2_small": "Last room R2 too small to turn",
}

PLAN_ROOMS, PLAN_SEED = [12, 20], 2612

REAL = [
    {"file": "real/fzk_house.ifc", "source_path": "data/real/ifc-bench/fzk_house/arc.ifc",
     "license_path": "data/real/ifc-bench/fzk_house/license.txt",
     "title": "FZK-Haus: a two-storey house (KIT, ArchiCAD 20)",
     "credit": "Institute for Automation and Applied Informatics (IAI) / Karlsruhe Institute of Technology "
               "(KIT). Unrestricted use; via IFC-Bench (huggingface.co/datasets/sylvainHellin/ifc-bench)."},
    {"file": "real/duplex.ifc", "source_path": "data/real/ifc-bench/duplex/arc.ifc",
     "license_path": "data/real/ifc-bench/duplex/license.txt",
     "title": "Duplex apartment (buildingSMART, Revit)",
     "credit": "BSI (2020) \"Duplex Apartment Test Files\", buildingSMART International. CC BY 4.0; "
               "via IFC-Bench (huggingface.co/datasets/sylvainHellin/ifc-bench)."},
]


def rules(v: dict) -> set:
    return {(f["element"], f["rule"]) for f in v["failing_rules"]}


def main() -> None:
    cfg = load_config()
    test = json.loads((ROOT / "data/datasets/split.json").read_text(encoding="utf-8"))["test"]
    known = {r["id"]: (role, r) for role, r in records(["teacher_verified", "student_verified"])}

    right, wrong, tried = {}, None, 0
    for bid in test:
        if bid not in known:                                # a drawn building
            continue
        role, r = known[bid]
        sc = r["scenario"]
        if sc in right and wrong:
            continue
        if len(right) == len(TITLES) and wrong:
            break
        path = ROOT / "data/synthetic" / role / f"{bid}.ifc"
        b = read_ifc(str(path))
        d = check_building(b, agents="gnn", provider="rule", cfg=cfg)["decision"]
        tried += 1
        truth = r["labels"]["verdict"]
        ok = d["label"] == truth["label"] and rules(d) == rules(truth)
        if ok and sc not in right:
            right[sc] = (bid, path, truth)
        elif not ok and wrong is None:
            wrong = (bid, path, truth, sc)
    print(f"checked {tried} test buildings ({cfg['agents']['models_dir']}, rule main agent)")
    if set(TITLES) - set(right):
        sys.exit(f"no building the system gets right for {sorted(set(TITLES) - set(right))}")

    if OUT.exists():
        for f in OUT.glob("*.ifc"):
            f.unlink()
    OUT.mkdir(parents=True, exist_ok=True)
    entries = []
    for sc in TITLES:
        bid, path, truth = right[sc]
        shutil.copyfile(path, OUT / f"{sc}.ifc")
        entries.append({"file": f"{sc}.ifc", "kind": "synthetic", "title": TITLES[sc], "scenario": sc,
                        "source_id": bid, "system_right": True, "truth": truth})
    if wrong:
        bid, path, truth, sc = wrong
        shutil.copyfile(path, OUT / "system_wrong.ifc")
        entries.append({"file": "system_wrong.ifc", "kind": "synthetic",
                        "title": f"A building the system gets wrong: {TITLES[sc]}", "scenario": sc,
                        "source_id": bid, "system_right": False, "truth": truth})
    plans = []
    for b in sample(2 * len(PLAN_ROOMS), PLAN_ROOMS, PLAN_SEED):
        truth = evaluate(b)["verdict"]
        truth = {"label": truth["label"], "failing_rules": truth["failing_rules"], "warnings": truth["warnings"]}
        rooms, good = len(b["rooms"]), truth["label"] == "accessible"
        name = f"plan_{rooms}_rooms_{'ok' if good else 'blocked'}.ifc"
        write_ifc(b, str(OUT / name))
        d = check_building(read_ifc(str(OUT / name)), agents="gnn", provider="rule", cfg=cfg)["decision"]
        plans.append({"file": name, "kind": "synthetic", "scenario": "plan", "source_id": b["building_id"],
                      "title": f"{rooms} rooms and corridors, " + ("all of them reachable" if good else "some out of reach"),
                      "system_right": d["label"] == truth["label"] and rules(d) == rules(truth), "truth": truth})
    entries = plans + entries
    entries += [{"kind": "real", **e} for e in REAL]
    (OUT / "examples.json").write_text(json.dumps(entries, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    for e in entries:
        print(f"{e['file']:24} {e.get('source_id', e.get('source_path'))}")


if __name__ == "__main__":
    main()
