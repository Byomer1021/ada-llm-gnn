"""Drawn plans (src/ada/layouts.py): sound geometry, both sides of the limits, the same after a trip through IFC."""
import random

import pytest

from src.ada.ifc_reader import read_ifc
from src.ada.ifc_writer import _edges, wall_pieces, write_ifc
from src.ada.layouts import draw, sample
from src.ada.rules import ACCESSIBLE, EXTERIOR, evaluate, load_rules, make_labels

RULES = load_rules()


@pytest.fixture(scope="module")
def plans():
    return sample(60, sizes=[2, 5, 9, 14, 20], seed=3)


def test_rooms_do_not_overlap_and_all_are_connected(plans):
    for b in plans:
        rooms = b["rooms"]
        for i, a in enumerate(rooms):
            for c in rooms[i + 1:]:
                assert (a["x_mm"] + a["width_mm"] <= c["x_mm"] or c["x_mm"] + c["width_mm"] <= a["x_mm"] or
                        a["y_mm"] + a["length_mm"] <= c["y_mm"] or c["y_mm"] + c["length_mm"] <= a["y_mm"])
        seen = {EXTERIOR}
        while more := {x for d in b["doors"] if seen & set(d["connects"]) for x in d["connects"]} - seen:
            seen |= more
        assert seen == {EXTERIOR} | {r["id"] for r in rooms}


def test_every_door_is_in_one_piece_of_wall_between_its_rooms(plans):
    for b in plans:
        pieces = wall_pieces(b["rooms"])
        for d in b["doors"]:
            x, y = d["x_mm"] / 1000, d["y_mm"] / 1000
            on = [ids for (ori, c, s, t), ids in pieces.items()
                  if abs((y if ori == "h" else x) - c) < 1e-6 and s + 0.6 < (x if ori == "h" else y) < t - 0.6]
            assert len(on) == 1 and set(on[0]) == set(d["connects"]) - {EXTERIOR}, (b["building_id"], d["id"])


def test_wall_pieces_cover_every_edge_once(plans):
    for b in plans:
        pieces = wall_pieces(b["rooms"])
        lines = {}
        for ori, c, s, t in pieces:
            lines.setdefault((ori, c), []).append((s, t))
        for spans in lines.values():
            spans.sort()
            assert all(t <= s for (_, t), (s, _) in zip(spans, spans[1:]))
        edges = sum(t - s for r in b["rooms"] for _, _, s, t in _edges(r))
        assert sum((t - s) * len(ids) for (_, _, s, t), ids in pieces.items()) == pytest.approx(edges)


def test_half_accessible_at_every_size(plans):
    by_size = {}
    for b in plans:
        by_size.setdefault(len(b["rooms"]), []).append(evaluate(b, RULES)["verdict"]["label"] == ACCESSIBLE)
    assert set(by_size) == {2, 5, 9, 14, 20}
    assert all(sum(v) == len(v) / 2 for v in by_size.values())


def test_every_rule_is_broken_somewhere_and_mostly_kept():
    fails = {}
    for b in sample(150, sizes=[6], seed=4):
        lab = make_labels(b, RULES)
        for rules in lab["door_rule_fails"].values():
            for rule, f in rules.items():
                fails.setdefault(rule, []).append(f)
        fails.setdefault("turning", []).extend(lab["room_turning_fails"].values())
    assert len(fails) == 5 and all(0 < sum(v) < 0.4 * len(v) for v in fails.values())


def test_same_seed_same_plan():
    assert draw(7, random.Random(5), RULES) == draw(7, random.Random(5), RULES)


@pytest.mark.parametrize("k", [1, 2, 3, 4])
def test_big_plans_survive_ifc(tmp_path, plans, k):
    b = plans[k]
    write_ifc(b, str(tmp_path / "b.ifc"))
    back = read_ifc(str(tmp_path / "b.ifc"))
    assert back["issues"] == []
    assert make_labels(back, RULES) == make_labels(b, RULES)
