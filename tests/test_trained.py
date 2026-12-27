"""The trained agents in the repository (models/v2) still do what the README says.

Small versions of scripts/by_size.py and scripts/learned_limits.py, on plans drawn for this test only."""
import random
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("torch_geometric")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from by_size import macro_f1  # noqa: E402
from learned_limits import door_flips, room_flips  # noqa: E402
from missing_data import drop_values  # noqa: E402

from src.ada.layouts import sample  # noqa: E402
from src.ada.rules import ACCESSIBLE, NOT_ACCESSIBLE, evaluate, load_rules, make_labels  # noqa: E402
from src.agents.gnn_agents import load_agents, run_agents  # noqa: E402
from src.agents.main_agent import decide, rule_decide  # noqa: E402
from tests.test_rules import two_rooms  # noqa: E402

RULES = load_rules()
SEED = 515151


@pytest.fixture(scope="module")
def agents():
    return load_agents(ROOT / "models" / "v2")


@pytest.fixture(scope="module")
def plans():
    """Three times as many rooms as in the training data (at most 8)."""
    return sample(40, [24], SEED, RULES)


def verdicts(buildings, agents, how="paths"):
    return np.array([rule_decide(run_agents(b, agents, RULES), 0.5, how)["label"] == NOT_ACCESSIBLE
                     for b in buildings], int)


@pytest.fixture(scope="module")
def truth(plans):
    return np.array([evaluate(b, RULES)["verdict"]["label"] == NOT_ACCESSIBLE for b in plans], int)


@pytest.mark.parametrize("how", ["paths", "route"])
def test_the_verdict_holds_for_a_size_nobody_trained_on(agents, plans, truth, how):
    assert truth.sum() == 20 and macro_f1(truth, verdicts(plans, agents, how)) >= 0.9


def test_a_missing_value_is_no_reason_to_condemn_a_building(agents, plans, truth):
    gaps = random.Random(SEED)
    said = verdicts([drop_values(b, 0.3, gaps)[0] for b in plans], agents)
    assert ((truth == 0) & (said == 1)).sum() <= 2          # false alarms, 20 of 20 before flood.Agent.unweight
    assert macro_f1(truth, said) >= 0.8


def test_an_unknown_value_is_reported_and_a_known_failure_is_not_forgotten(agents):
    unknown = two_rooms(d2={"hardware_height_mm": None})
    d = decide(run_agents(unknown, agents, RULES), provider="rule")
    assert d["label"] == ACCESSIBLE and d["not_checked"] == [{"element": "D2", "rule": "ADA 404.2.7"}]
    half = two_rooms(d2={"maneuvering_pull_mm": 1000, "maneuvering_push_mm": None})      # one of the two is too small
    d = decide(run_agents(half, agents, RULES), provider="rule")
    assert d["failing_rules"] == [{"element": "D2", "rule": "ADA 404.2.4"}] and d["not_checked"] == []


def test_the_limits_were_learned_to_a_few_millimetres(agents):
    d, limit = RULES["door"]["clear_width_min_mm"], RULES["room"]["turning_diameter_min_mm"]
    doors, rooms = [], []
    for b in sample(30, [4, 6], SEED, RULES):
        fine = [i for i, x in enumerate(b["doors"]) if not any(make_labels(b, RULES)["door_rule_fails"][x["id"]].values())]
        doors += [door_flips(agents["door"], b, i, "clear_width_mm", d, RULES) for i in fine[:1]]
        rooms.append(room_flips(agents["room"], b, 0, limit, RULES))
    for flips, at in ((doors, d), (rooms, limit)):
        assert None not in flips and abs(np.median(flips) - (at - 0.5)) < 3


@pytest.mark.parametrize("how", ["paths", "route"])
def test_a_property_that_no_door_has_condemns_nobody(agents, how):
    """Real exports write a property for every door or for none. No public model tried so far has handle heights."""
    fine = [b for b in sample(40, [6, 12], SEED + 1, RULES) if evaluate(b, RULES)["verdict"]["label"] == ACCESSIBLE]
    assert len(fine) == 20
    for b in fine:
        for d in b["doors"]:
            d["hardware_height_mm"] = None
    assert verdicts(fine, agents, how).sum() <= 1
    for d in run_agents(fine[0], agents, RULES)["doors"]:
        assert "ADA 404.2.7" in d["not_checked"]
