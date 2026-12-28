"""Designs drawn by hand, rib by rib, built with the same pocket builder as the ML designs.

data/curation/handDrawn.json maps a plate id to its rib paths:

    {"d9da2eedc1_384": {"ribs": ["h3-h7-w4.2,0", "w0,1.5-p2.1,1.4-h5"], "note": "..."}}

A path is a chain of straight ribs between points, in inches from the outline's lower left
corner (never negative): h<k> is the centre of hole k, w<x>,<y> the nearest point of the wall's centre line,
p<x>,<y> a free point. A point on another rib becomes a T-junction there. Optional
"params" override PocketParams (e.g. {"ribIn": 0.125}).

    python -I -m frcpocket.handDraw build --out H1     # checks every design, writes the sheet round
"""

import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path

from shapely.geometry import LineString, Point

from frcpocket import fea, polish, validator
from frcpocket.generator import fillJunkPockets
from frcpocket.layout import CandidateGraph, Node, makeLayout, removedFraction, wallCenterline
from frcpocket.plate import PocketParams, featureCenter, plateFromRecord
from frcpocket.splits import isHoldout, loadRecords
from frcpocket.trainGenerator import coarseMeshFactor, isSound

specPath = Path("data/curation/handDrawn.json")
sheetRoot = Path("data/curation/sheets")
onRibIn = 0.03  # a point this close to a rib's centre line is on that rib


def pointOf(token, plate, rings):
    """(x, y, kind, hole index) of one path token, in plate coordinates."""
    minX, minY, _, _ = plate.outline.bounds
    if token[0] == "h":
        hole = int(token[1:])
        centre = featureCenter(plate.features[hole])
        return (centre.x, centre.y, "feature", hole)
    x, y = map(float, token[1:].split(","))
    point = Point(x + minX, y + minY)
    if token[0] == "w":
        ring = min(rings, key=lambda candidate: candidate.distance(point))
        point = ring.interpolate(ring.project(point))
        return (point.x, point.y, "anchor", None)
    return (point.x, point.y, "interior", None)


def graphOf(plate, params, paths):
    """The candidate graph holding exactly the drawn ribs, split where a rib ends on another."""
    rings = wallCenterline(plate, params)
    nodes, ribs = [], []

    def nodeAt(x, y, kind, hole):
        for index, node in enumerate(nodes):
            if math.dist(node.point, (x, y)) < onRibIn:
                return index
        nodes.append(Node(x, y, kind=kind, featureIndex=hole))
        return len(nodes) - 1

    for path in paths:
        chain = [nodeAt(*pointOf(token, plate, rings)) for token in path.split("-")]
        ribs += [(a, b) for a, b in zip(chain, chain[1:]) if a != b]
    split = []
    for a, b in ribs:
        line = LineString([nodes[a].point, nodes[b].point])
        inner = [k for k in range(len(nodes)) if k not in (a, b) and line.distance(Point(nodes[k].point)) < onRibIn]
        chain = [a, *sorted(inner, key=lambda k: line.project(Point(nodes[k].point))), b]
        split += [tuple(sorted(pair)) for pair in zip(chain, chain[1:])]
    edges = sorted(set(split))
    return CandidateGraph(nodes=nodes, edges=edges, isDelaunay=[True] * len(edges))


def draw(plate, spec):
    params = PocketParams(**spec.get("params", {}))
    graph = graphOf(plate, params, spec["ribs"])
    layout = makeLayout(plate, params, graph, graph.edges, name="hand")
    return params, fillJunkPockets(plate, params, layout)


def check(plate, params, layout):
    """Validator and structural floor, the same ones the ML designs have to pass."""
    report = validator.validateLayout(plate, params, layout.pockets)
    out = {"valid": bool(layout.pockets) and report.passed, "sound": None, "stiffnessKept": None, "stressIncrease": None,
           "problems": [f"{result.rule} {result.detail}".strip() for result in report.failures]}
    if out["valid"] and not polish.Polisher(plate, params, layout).exportMatches(
            polish.Design(layout.graph, layout.ribs, layout.ribWidths), layout):
        out.update(valid=False, problems=["the 3D export would cut different pockets"])
    if out["valid"]:
        structure = fea.analyze(plate, layout.pockets, params, meshSize=fea.defaultMeshSize(plate, params) * coarseMeshFactor)
        out.update(stiffnessKept=structure.stiffnessKept, stressIncrease=structure.stressIncrease,
                   sound=isSound(structure.stiffnessKept, structure.stressIncrease))
    return out


def ring(polygon):
    return [[round(x, 4), round(y, 4)] for x, y in polygon.simplify(0.002, preserve_topology=True).exterior.coords]


def rowOf(plateId, plate, params, layout, source):
    from frcpocket.ratingSheets import plateKey

    nodes = layout.graph.nodes
    return {"sheet": plateId, "plateKey": plateKey(plate), "plateId": plateId, "thicknessIn": plate.thicknessIn,
            "outline": ring(plate.outline), "holes": [ring(hole) for hole in plate.features], "candidate": 1,
            "source": source, "params": asdict(params), "pockets": [ring(pocket) for pocket in layout.pockets],
            "ribs": [[list(nodes[a].point), list(nodes[b].point)] for a, b in layout.ribs], "ribWidths": None,
            "removed": round(removedFraction(plate, layout.pockets), 3), "relaxed": None}


def platesFor(ids):
    records = {record["id"]: record for record in loadRecords("data/processed/plates.jsonl") if record["id"] in set(ids)}
    return {plateId: plateFromRecord(records[plateId]) for plateId in ids}


def buildJob(item):
    plateId, plate, spec = item
    params, layout = draw(plate, spec)
    return rowOf(plateId, plate, params, layout, "drawn by hand"), check(plate, params, layout)


def build(outName, only=None):
    """Draw and check every design; the sheet round holds the ones that pass everything."""
    import multiprocessing

    specs = {plateId: spec for plateId, spec in json.loads(specPath.read_text()).items() if not only or plateId in only}
    assert not any(isHoldout(plateId) for plateId in specs), "held-out plates are never drawn on"
    plates = platesFor(specs)
    with multiprocessing.get_context("spawn").Pool(4) as pool:
        done = pool.map(buildJob, [(plateId, plates[plateId], spec) for plateId, spec in specs.items()], chunksize=1)
    good = []
    for row, result in done:
        ok = result["valid"] and result["sound"]
        good += [row] if ok else []
        numbers = "" if result["stiffnessKept"] is None else f"stiffness {result['stiffnessKept']:.2f}, stress x{result['stressIncrease']:.1f}"
        print(f"{'ok  ' if ok else 'FAIL'} {row['plateId']:24s} {len(row['pockets']):2d} pockets, {row['removed']:.0%} removed, {numbers} {result['problems'] or ''}")
    if outName:
        folder = sheetRoot / outName
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "candidates.jsonl").write_text("".join(json.dumps(row, separators=(",", ":")) + "\n" for row in good))
        print(f"{len(good)} of {len(done)} designs -> {folder}")
    return done


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["build"])
    parser.add_argument("plates", nargs="*", help="only these plates")
    parser.add_argument("--out", default=None, help="sheet round to write, e.g. H1 (default: only check)")
    args = parser.parse_args()
    build(args.out, args.plates)


if __name__ == "__main__":
    main()
