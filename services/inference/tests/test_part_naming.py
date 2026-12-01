"""Name search rules (no model needed) and, when the OWLv2 model is installed, a real run."""

from pathlib import Path

import pytest
from vi_inference import part_naming
from vi_inference.part_proposal_routes import clean_names

BREAKER, BUSBAR = 0, 1


def test_weak_boxes_are_dropped_relative_to_the_best_of_their_name():
    boxes = [
        (0, 0, 50, 100, 0.34, BREAKER),
        (60, 0, 110, 100, 0.20, BREAKER),
        (120, 0, 170, 100, 0.12, BREAKER),  # under half of 0.34
        (300, 0, 320, 300, 0.09, BUSBAR),  # under the floor
    ]
    kept = part_naming.keep_best(boxes)
    assert [box[4] for box in kept] == [0.34, 0.20]


def test_one_box_per_part_the_higher_score_names_it():
    boxes = [(0, 0, 100, 100, 0.30, BREAKER), (2, 2, 98, 101, 0.25, BUSBAR)]
    assert part_naming.keep_best(boxes) == [(0, 0, 100, 100, 0.30, BREAKER)]


def test_a_box_around_a_row_of_parts_is_dropped():
    row = [(x, 0, x + 50, 200, 0.3, BREAKER) for x in range(0, 400, 60)]
    around = (0, 0, 400, 200, 0.32, BREAKER)
    kept = part_naming.keep_best([*row, around])
    assert around not in kept and len(kept) == len(row)


def test_a_part_with_small_same_named_details_is_kept():
    bar = (0, 0, 40, 600, 0.24, BUSBAR)
    teeth = [(30, y, 40, y + 10, 0.2, BUSBAR) for y in range(20, 600, 50)]
    kept = part_naming.keep_best([bar, *teeth])
    assert bar in kept


def test_names_are_trimmed_unique_and_limited():
    assert clean_names(["  Bolt ", "bolt", "", "Circuit   breaker"]) == ["Bolt", "Circuit breaker"]
    assert len(clean_names([f"part {i}" for i in range(30)])) == 20
    assert len(clean_names(["x" * 200])[0]) == 80


@pytest.mark.skipif(not part_naming.available(), reason="OWLv2 naming model is not installed")
def test_names_parts_on_a_drawn_panel():
    pytest.importorskip("ultralytics")
    from vi_inference import part_proposals

    if not Path(part_proposals.proposal_weights()).is_file():
        pytest.skip("FastSAM weights are not installed")
    from tests.test_part_proposals import panel

    image, truth = panel()
    names = ["bolt", "wire", "fan"]
    parts = part_proposals.propose(image, names)
    assert all(part.label in (None, *names) for part in parts)
    width, height = image.size
    wires = [box for kind, box in truth if kind == "wire"]
    named = [part for part in parts if part.label == "wire" and not part.inner]
    hits = [
        wire
        for wire in wires
        if any(
            part_naming.box_iou(wire, (p.x1 * width, p.y1 * height, p.x2 * width, p.y2 * height))
            > 0.3
            for p in named
        )
    ]
    assert len(hits) >= 3, "drawn wires are found and named 'wire'"
    # Named parts share a group per name; other boxes are still suggested, unnamed.
    assert len({part.group for part in named}) == 1
    assert any(part.label is None for part in parts)
