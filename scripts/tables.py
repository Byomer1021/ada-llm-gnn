"""
The tables of README.md and docs/bigger-buildings.md, written from results/*.json.

    python scripts/tables.py

tests/test_results.py checks that every line printed here is in the document it belongs to, so a number
in the text can only change together with the measurement behind it.

results/by_size.json          scripts/by_size.py          verdict by building size
results/learned_limits.json   scripts/learned_limits.py   limits read back from the agents
results/paper_buildings.json  scripts/missing_data.py     the 336 two-room test buildings of the paper
results/public_models.json    scripts/test_real_ifc.py    20 public IFC models
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

README, BIGGER = "README.md", "docs/bigger-buildings.md"

#: key in results/learned_limits.json -> what the reader calls it
LIMITS = [("clear_width_mm 815", "Door, clear width at least 815"),
          ("threshold_height_mm 13", "Door, threshold at most 13"),
          ("hardware_height_mm 865", "Door, handle not lower than 865"),
          ("hardware_height_mm 1220", "Door, handle not higher than 1220"),
          ("maneuvering_pull_mm 1525", "Door, clearance on the pull side at least 1525"),
          ("maneuvering_push_mm 1220", "Door, clearance on the push side at least 1220"),
          ("turning_space_diameter_mm 1525", "Room, turning space at least 1525")]


def load(name: str) -> dict:
    return json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))


def table(head: list[str], rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(r) + " |" for r in (head, ["---"] * len(head), *rows)]


def sizes_table(part: dict, rows: list[tuple[str, str]]) -> list[str]:
    """One line per system, one column per building size."""
    return table(["Rooms", *part], [[text, *(f"{part[n][key]['macro_f1']:.3f}" for n in part)] for text, key in rows])


def mistakes(part: dict, key: str) -> list[str]:
    return [f"{part[n][key]['missed']} / {part[n][key]['false_alarms']}" for n in part]


def readme_sizes() -> list[str]:
    r = load("by_size")
    full, holes = r["complete"], r["with_missing"]
    return sizes_table(full, [("Version 1", "v1"), ("**Version 2**", "v2")]) + table(
        ["", *holes], [["Version 2, 30% of the values missing", *(f"{holes[n]['v2']['macro_f1']:.3f}" for n in holes)]])[2:]


def complete() -> list[str]:
    r = load("by_size")
    part, rows = r["complete"], []
    for text, key in (("Version 1", "v1"), ("Version 1's networks, trained on the new buildings", "old_design"),
                      ("**Version 2**", "v2"), ("Version 1's route agent alone, trained on the new buildings", "old_design route"),
                      ("Version 2's route agent alone", "v2 route")):
        wrong = sum(part[n][key]["missed"] + part[n][key]["false_alarms"] for n in part)
        rows.append([text, *(f"{part[n][key]['macro_f1']:.3f}" for n in part), f"{wrong:,}"])
    return table(["Rooms", *part, f"Wrong, of {r['buildings_per_size'] * len(part):,}"], rows)


def missing() -> list[str]:
    part = load("by_size")["with_missing"]
    lines = sizes_table(part, [("Version 1", "v1"), ("**Version 2**", "v2"),
                               ("Rule engine, skips what it cannot check", "rule skips"),
                               ("Rule engine, counts it as a failure", "rule fails")])
    return lines + table(["", *part], [["Version 2: missed / false alarms", *mistakes(part, "v2")]])[2:]


def limits() -> list[str]:
    r, rows = load("learned_limits"), []

    def cell(x: dict) -> str:
        low, high = x["range90"]
        return f"{x['median']:.1f} ({low:.1f} to {high:.1f})"

    for key, text in LIMITS:
        own = r["door"].get(key) or r["room"][key]
        rows.append([text, f"{own['true_flip']:.1f}", cell(own), cell(r["route"][key])])
    return table(["Limit (mm)", "Exact answer changes at", "Door or room agent", "Route agent"], rows)


def paper(frac: str = "0.3") -> list[str]:
    r, rows = load("paper_buildings"), []
    t, blocked = r["table"], r["not_accessible"]
    for text, key in (("Version 1, skips the rule", "v1"), ("Version 1, guesses", "v1_infer"), ("**Version 2**", "v2"),
                      ("Rule engine, skips the rule", "rule_not_checked"), ("Rule engine, counts it as a failure", "rule_fail")):
        c = t[key][frac]
        rows.append([text, f"{c['macro_f1']['mean']:.3f}", f"{c['missed']['mean']:.0f}", f"{c['false_alarms']['mean']:.0f}"])
    return table([f"{float(frac):.0%} of the values deleted", "Macro F1", f"Missed, of {blocked}",
                  f"False alarms, of {r['buildings'] - blocked}"], rows)


def public() -> list[str]:
    r = load("public_models")
    old, new = (r[k]["agreement_with_rule_engine"] | {"checked": r[k]["report_made"]}
                for k in ("models/missing", "models/v2"))
    rows = [["Same verdict as the rule engine", *(f"{x['files']} of {x['checked']}" for x in (old, new))],
            ["Same answer about a door rule", *(f"{x['door_rules_same']} of {x['door_rules']}" for x in (old, new))],
            ["Same answer about a room", *(f"{x['rooms_same']} of {x['rooms']}" for x in (old, new))]]
    return table(["", "Version 1", "Version 2"], rows)


#: document -> the tables that must be in it
TABLES = {README: [readme_sizes], BIGGER: [complete, limits, missing, paper, public]}


if __name__ == "__main__":
    for document, parts in TABLES.items():
        for part in parts:
            print(f"\n{document}: {part.__name__}\n\n" + "\n".join(part()))
