r"""
Does the check hold up when the building gets bigger?

    python scripts/by_size.py                                    # version 2, only printed
    python scripts/by_size.py --agent-sets v1=models/missing old_design=models/old_design v2=models/v2 \
        --out results/by_size.json                               # the table in docs/bigger-buildings.md

Draws fresh plans with 2 to 20 rooms (src/ada/layouts.py, a seed the training data never uses),
half of them accessible at every size, and asks for the verdict. The agents were trained on at
most 8 rooms, so the right half of the table is about sizes nobody showed them. Everything runs
twice: on complete buildings, and with --missing of the measured values deleted (the truth stays
that of the complete building, as in scripts/missing_data.py).

Systems:
  <set>          door + room agents, path tracing: the settings of config/pipeline.yaml, no LLM
  <set> guesses  the same, but for a missing value the agent's guess always counts
  <set> route    the route agent alone
  rule skips     rule engine, a missing value is not checked   (baseline, only shown for missing values:
  rule fails     rule engine, a missing value counts as a fail  on complete data it IS the label)

Output (--out): every score with a 95% interval (bootstrap over buildings). For missing values also how often
<set> is right where "rule skips" is wrong, and the other way round.
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from missing_data import drop_values  # noqa: E402

from src.ada.layouts import sample  # noqa: E402
from src.ada.rules import NOT_ACCESSIBLE, evaluate, load_rules  # noqa: E402
from src.agents.gnn_agents import load_agents, run_agents  # noqa: E402
from src.agents.main_agent import rule_decide  # noqa: E402

#: The training data uses seed 0 (src/agents/dataset.py).
SEED = 9000


def macro_f1(truth: np.ndarray, said: np.ndarray) -> float:
    """Mean F1 of the two verdicts (as sklearn, 0 where a class is neither there nor predicted)."""
    f = []
    for c in (0, 1):
        hit, n = np.sum((truth == c) & (said == c)), np.sum(truth == c) + np.sum(said == c)
        f.append(2 * hit / n if n else 0.0)
    return float(np.mean(f))


def score(truth, said, rng) -> dict:
    t, s = (np.array([x == NOT_ACCESSIBLE for x in v], int) for v in (truth, said))
    draws = [macro_f1(t[i], s[i]) for i in rng.integers(0, len(t), (1000, len(t)))]
    return {"macro_f1": round(macro_f1(t, s), 6), "ci": [round(float(q), 4) for q in np.quantile(draws, [0.025, 0.975])],
            "missed": int(np.sum((t == 1) & (s == 0))), "false_alarms": int(np.sum((t == 0) & (s == 1)))}


def verdicts(buildings: list[dict], agents: dict, R: dict, holes: bool) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for name, ag in agents.items():
        found = [run_agents(b, ag, R) for b in buildings]
        out[name] = [rule_decide(f, 0.5, "paths")["label"] for f in found]
        out[f"{name} route"] = [rule_decide(f, 0.5, "route")["label"] for f in found]
        if holes:
            found = [run_agents(b, ag, R, missing="infer") for b in buildings]
            out[f"{name} guesses"] = [rule_decide(f, 0.5, "paths")["label"] for f in found]
    if holes:
        strict = copy.deepcopy(R)
        strict["missing_values"]["policy"] = "fail"
        out["rule skips"] = [evaluate(b, R)["verdict"]["label"] for b in buildings]
        out["rule fails"] = [evaluate(b, strict)["verdict"]["label"] for b in buildings]
    return out


def main(a):
    R = load_rules()
    agents = {name: load_agents(ROOT / d) for name, d in (s.split("=", 1) for s in a.agent_sets)}
    rng = np.random.default_rng(0)
    result = {"buildings_per_size": a.count, "seed": SEED, "missing": a.missing, "agent_sets": a.agent_sets,
              "complete": {}, "with_missing": {}}
    for size in a.sizes:
        plans = sample(a.count, [size], SEED + size, R)
        truth = [evaluate(b, R)["verdict"]["label"] for b in plans]
        gaps = random.Random(SEED + size)
        holes = [drop_values(b, a.missing, gaps)[0] for b in plans]
        for part, buildings in (("complete", plans), ("with_missing", holes)):
            said = verdicts(buildings, agents, R, part == "with_missing")
            table = {k: score(truth, v, rng) for k, v in said.items()}
            for name in agents if part == "with_missing" else ():
                right = [(a == t, r == t) for a, r, t in zip(said[name], said["rule skips"], truth)]
                table[name]["right_where_rule_skips_is_wrong"] = right.count((True, False))
                table[name]["wrong_where_rule_skips_is_right"] = right.count((False, True))
            result[part][str(size)] = table
            print(f"{size:>2} rooms, {part:<13}" + "  ".join(f"{k} {v['macro_f1']:.3f}" for k, v in table.items()), flush=True)
    if a.out:
        a.out.parent.mkdir(exist_ok=True)
        a.out.write_text(json.dumps(result, indent=1), encoding="utf-8")
        print(f"-> {a.out}")
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--agent-sets", nargs="+", default=["v2=models/v2"], metavar="NAME=MODELS_DIR")
    ap.add_argument("--sizes", type=int, nargs="+", default=[2, 3, 4, 6, 8, 12, 16, 20])
    ap.add_argument("--count", type=int, default=400, help="buildings per size")
    ap.add_argument("--missing", type=float, default=0.3)
    ap.add_argument("--out", type=Path, default=None, help="write the scores to this JSON file")
    main(ap.parse_args())
