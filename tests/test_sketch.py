"""Sketch engine guarantees on synthetic plates (few edits, so it stays quick)."""

import numpy as np
from shapely.geometry import Point, box

from frcpocket import geom2d, sketch, validator
from frcpocket.handDraw import draw
from frcpocket.plate import Plate, PocketParams

params = PocketParams()


def boltPlate():
    holes = [Point(x, y).buffer(0.1005, quad_segs=16) for x in (0.4, 7.6) for y in (0.4, 3.6)]
    holes += [Point(x, 2.0).buffer(0.5625, quad_segs=32) for x in (2.4, 5.6)]
    return Plate(outline=box(0, 0, 8, 4), features=holes, thicknessIn=0.25)


def test_designs_are_valid_and_symmetric():
    plate = boltPlate()
    layouts = sketch.SketchEngine(count=500).propose(plate, params, count=2)
    assert layouts
    for layout in layouts:
        assert validator.validateLayout(plate, params, layout.pockets).passed
        assert geom2d.symmetryScore(plate.outline, layout.pockets) > 0.95


def test_edits_lower_the_cost():
    drawing = sketch.Sketch(boltPlate(), params)
    drawing.start()
    first = drawing.cost()
    assert drawing.run(400) < first


def test_loose_holes_and_packed_ribs_cost_more():
    drawing = sketch.Sketch(boltPlate(), params)
    drawing.maps = []
    nodes = [[*drawing.anchorOf(k), "h", k] for k in range(6)]
    walls = [[4.0, 3.9, "w", None], [4.0, 0.1, "w", None], [2.4, 3.9, "w", None], [2.4, 0.1, "w", None]]
    nodes += walls
    tied = {(4, 5), (0, 4), (1, 4), (2, 5), (3, 5)}
    good = drawing.cost(nodes, tied)
    assert drawing.cost(nodes, {(4, 5)}) > good  # both bores hang on one rib and reach no wall
    detail = drawing.cost(nodes, tied, detail=True)[1]
    assert detail["blob"] < 0.05 and np.isfinite(good)


def test_hand_drawn_paths_split_at_junctions():
    plate = boltPlate()
    used, layout = draw(plate, {"ribs": ["h0-h4-h5-h2", "h1-h4", "h5-h3", "w4,0-p4,2-w4,4"]})
    assert validator.validateLayout(plate, used, layout.pockets).passed
    middle = [k for k, node in enumerate(layout.graph.nodes) if abs(node.x - 4) < 1e-6 and abs(node.y - 2) < 1e-6]
    assert len(middle) == 1 and sum(middle[0] in rib for rib in layout.ribs) == 4


def test_thin_strap_gives_no_error():
    holes = [Point(x + 0.5, 0.5).buffer(0.1005, quad_segs=16) for x in range(12)]
    strap = Plate(outline=box(0, 0, 12, 1), features=holes, thicknessIn=0.25)
    for layout in sketch.SketchEngine(count=200).propose(strap, params, count=1):
        assert validator.validateLayout(strap, params, layout.pockets).passed


def test_mirror_images_keep_off_an_odd_hole():
    plate = boltPlate()
    plate.features.append(Point(6.6, 2.9).buffer(0.1005, quad_segs=16))
    drawing = sketch.Sketch(plate, params)
    assert drawing.maps, "one odd hole should not break the symmetry"
    drawing.run(500)
    layout = drawing.layout()
    odd = plate.features[-1]
    for a, b in layout.ribs:
        ends = {layout.graph.nodes[k].featureIndex for k in (a, b)}
        if len(plate.features) - 1 not in ends:
            assert layout.graph.segment((a, b)).distance(odd) > 0.1


def test_an_odd_hole_has_no_mirror_image():
    plate = boltPlate()
    plate.features.append(Point(6.6, 2.9).buffer(0.1005, quad_segs=16))
    drawing = sketch.Sketch(plate, params)
    odd = len(plate.features) - 1
    for images in drawing.images:
        assert images[odd] is None
        assert odd not in images
        assert None not in images[:odd]


def test_spare_sketches_fill_a_short_list_and_weak_designs_go_last():
    from frcpocket.pocketer import Pocketer

    def design(name, sound=True):
        return {"name": name, "sound": sound}

    shown = Pocketer.withSketches([design("s1"), design("s2")], [design("m1"), design("weak", False)], 5,
                                  spare=[design("s3"), design("s4")])
    assert [d["name"] for d in shown] == ["s1", "s2", "m1", "s3", "s4"]
    assert [d["name"] for d in Pocketer.withSketches([design("s1")], [design("weak", False)], 6)] == ["s1", "weak"]
