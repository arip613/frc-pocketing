"""Sketch engine: draws a rib network the way a person does, then improves it move by move.

It starts from ribs between holes, evenly spaced wall points and (only where the plate is
wide open) a few free points, triangulated, and then tries small edits: add, drop, flip or
re-aim a rib, slide a point, put in an X. Simulated annealing keeps the edits that lower a
style cost made only of penalties, whose weights were fitted to the expert's own ratings,
picks and hand edits (2026-12-28; held out by plate the cost sides with him on 69% of his
preferences, the live taste model on 67%). In order of weight, he marks down: leaving weight
in, asymmetry on a symmetric plate, big pockets, ribs running every which way, grids,
unpocketed blobs, bent pockets, and ribs that meet away from holes. See docs/designNotes.md section 18.

    SketchEngine().propose(plate, params, count=4)   # same interface as RibGenerator.propose

On a symmetric plate every rib is drawn together with its mirror images. Pockets are built by
layout.makeLayout from the final ribs, like every other design.
"""

import math
import time
from concurrent.futures.process import BrokenProcessPool
from dataclasses import replace

import numpy as np
import shapely
from scipy.spatial import Delaunay, QhullError
from shapely.geometry import LineString, Point
from shapely.ops import unary_union

from frcpocket import designFeatures, geom2d
from frcpocket.layout import CandidateGraph, Node, arcSegments, makeLayout, mirrorGeometry, wallCenterline
from frcpocket.plate import featureCenter, isOpening
from frcpocket.workers import workerPool

# Penalty weights, fitted to the expert's preferences with every weight held at or above zero.
# big/small are measured against sizeFactor x the gold pocket size for the plate.
weights = {"heavy": 11.5, "big": 9.0, "small": 0.4, "spread": 0.2, "long": 0.6, "concave": 3.2, "grid": 5.2,
           "blob": 20.0, "lost": 10.0, "free": 0.7, "directions": 4.3, "offHole": 3.8, "uneven": 0.9, "thin": 2.8}
sizeFactor = 1.1
# Not from his data (no design he saw breaks these): what makes a layout cuttable and sound.
sharpWeight, angleWeight, looseHoleWeight, singleRibWeight, deadEndWeight, bendWeight = 1.0, 0.6, 3.0, 0.4, 1.0, 0.25
crumbShare = 0.1  # pockets below this share of the target size are left solid (they read as stray dots)
closeWeight = 5.0  # per pair of pockets less than a rib apart (the pocket builder would cut one away)
neckIn, neckWeight = 0.25, 2.0  # a pocket shouldn't pinch narrower than this between two wide parts
# He splits long pockets by hand from about 2.2 long to 1 wide (round E1), which his ratings
# alone barely show: few designs he rated have them.
corridorWeight, corridorLimit = 2.0, 2.2
minNodeDegrees, minHoleDegrees, minCrossDegrees, minWallDegrees = 38.0, 25.0, 50.0, 32.0
goldArea = (-0.27188515, 0.70203026, 4.1159163)  # gold pocket size against plate size, as the looks scorer fitted it
symmetryThreshold = 0.95  # material IoU with its image above this counts as symmetric
steps = 6000  # edits tried per design (about 2 ms each)
timeLimit = 60.0  # seconds per design: plates with very many holes stop here, cooled all the same
hot, cold = 0.16, 0.006  # annealing temperatures, in cost units
variants = ((1.0, 0), (0.85, 1), (1.15, 2), (0.7, 3), (1.0, 4), (0.85, 5))  # (pocket size factor, seed) of each design


def targetArea(plate, params, size=1.0):
    scale = math.sqrt(plate.materialArea)
    return math.exp(goldArea[0] + goldArea[1] * math.log(scale / goldArea[2])) * params.pocketSizeFactor * sizeFactor * size


def mainEdges(polygon):
    """A pocket's long edges, its fillets taken off: (exterior turns between them, directions
    0-180, lengths), all in order; None when it has no three."""
    c = shapely.get_coordinates(shapely.simplify(shapely.get_exterior_ring(polygon), 0.03))[:-1]
    if len(c) < 3:
        return None
    x, y = c.T
    if (x * np.roll(y, -1) - np.roll(x, -1) * y).sum() < 0:
        c = c[::-1]
    v = np.roll(c, -1, 0) - c
    length = np.hypot(v[:, 0], v[:, 1])
    main = length > 0.22 * math.sqrt(polygon.area)
    if main.sum() < 3:
        return None
    d = v[main] / length[main, None]
    n = np.roll(d, -1, 0)
    turns = np.degrees(np.arctan2(d[:, 0] * n[:, 1] - d[:, 1] * n[:, 0], (d * n).sum(1)))
    return turns, np.degrees(np.arctan2(d[:, 1], d[:, 0])) % 180, length[main]


def spreadOfDirections(directions, lengths):
    """0 when every edge runs one way, 1 when the edges run evenly in all directions."""
    total = 0.0
    for offset in (0.0, 5.0):  # two binnings, so a small turn can't jump a bin edge for free
        h = np.bincount((((directions + offset) % 180) // 10).astype(int), weights=lengths, minlength=18)
        h = h[h > 0] / h.sum()
        total -= 0.5 * (h * np.log(h)).sum() / math.log(18)
    return total


def thinness(polygon):
    """0 for a disk, toward 1 as the pocket's largest inside circle fills less of it."""
    radius = shapely.length(shapely.maximum_inscribed_circle(polygon, tolerance=0.04 * math.sqrt(polygon.area)))
    return 1 - math.pi * radius**2 / polygon.area


def pocketShape(polygon):
    """((elongation, solidity, sharpest corner shortfall, is a rectangle, thinness),
    edge directions, edge lengths)."""
    box = shapely.get_coordinates(polygon.minimum_rotated_rectangle)
    sides = np.hypot(*(box[1:3] - box[:2]).T) if len(box) >= 4 else np.array([1.0, 1.0])
    solidity = polygon.area / max(polygon.convex_hull.area, 1e-9)
    edges = mainEdges(polygon)
    sharp = grid = 0.0
    directions, lengths = np.zeros(0), np.zeros(0)
    if edges is not None:
        turns, directions, lengths = edges
        corners = turns[turns > 15]
        if len(corners):
            sharp = max(0.0, (40 - (180 - corners.max())) / 40)
            grid = float(len(corners) == 4 and np.abs(corners - 90).max() < 12)
    return (sides.max() / max(sides.min(), 1e-6), solidity, sharp, grid, thinness(polygon)), directions, lengths


class Sketch:
    def __init__(self, plate, params, size=1.0, seed=0):
        self.plate, self.params = plate, params
        self.rng = np.random.default_rng(seed)
        self.rib = params.ribIn
        self.target = targetArea(plate, params, size)
        self.side = 1.52 * math.sqrt(self.target) + self.rib  # side of a triangle holding a target pocket
        self.inner = plate.outline.buffer(-params.wallIn, quad_segs=6)
        self.rings = wallCenterline(plate, params)
        self.centre = plate.outline.buffer(-0.45 * params.wallIn, quad_segs=6)
        shapely.prepare(self.centre)
        self.roomy = plate.outline.buffer(-0.2 * params.wallIn, quad_segs=6)  # mirror images may land a little off
        shapely.prepare(self.roomy)
        self.deep = plate.outline.buffer(-params.wallIn - 1.3 * self.rib, quad_segs=6)
        shapely.prepare(self.deep)
        self.holes = np.array(plate.features, dtype=object)
        self.bosses = [feature.buffer(params.ringFor(feature), quad_segs=6) for feature in plate.features]
        self.bossUnion = unary_union(self.bosses) if self.bosses else shapely.Point(1e9, 1e9).buffer(0.01)
        self.open = self.inner.difference(self.bossUnion)
        # Where a solid patch shows: away from the wall and every hole.
        around = [hole.buffer(1.3 * params.wallIn, quad_segs=4) for hole in plate.features]
        self.middle = plate.outline.buffer(-params.wallIn, quad_segs=4).difference(unary_union(around) if around else Point(1e9, 1e9))
        self.walls = {}
        self.cluster, self.onWall = self.clusters()
        self.maps = self.symmetries()
        # Which hole each hole lands on in every mirror image (None: no hole there).
        centres = np.array([featureCenter(hole).coords[0] for hole in plate.features]).reshape(-1, 2)
        self.images = [[int(np.argmin(np.hypot(*(centres - (m[:, :2] @ c + m[:, 2])).T))) for c in centres] for m in self.maps]
        self.anchors = anchors = np.array([self.anchorOf(k) for k in range(len(centres))]).reshape(-1, 2)
        for m, images in zip(self.maps, self.images):  # an odd hole lands on no other
            for k, c in enumerate(anchors):
                reach = params.boss + math.sqrt(plate.features[images[k]].area / math.pi)
                if math.dist(m[:, :2] @ c + m[:, 2], anchors[images[k]]) > reach:
                    images[k] = None
        self.crumb = max(params.minPocketArea, 0.2 * designFeatures.referencePocketArea(math.sqrt(plate.materialArea)) * params.pocketSizeFactor)
        self.crumb = max(self.crumb, crumbShare * targetArea(plate, params))
        self.minWidth = params.minPocketWidth
        self.shapes = {}
        self.nodes = []  # [x, y, kind ("h", "w", "f"), hole index]
        self.edges = set()

    # ---------- the plate ------------------------------------------------------------

    def clusters(self):
        """Holes whose boss rings overlap move as one; which of those groups touch the wall."""
        count = len(self.bosses)
        group = list(range(count))

        def find(k):
            while group[k] != k:
                k = group[k]
            return k

        for a in range(count):
            for b in range(a + 1, count):
                if self.bosses[a].intersects(self.bosses[b]):
                    group[find(a)] = find(b)
        cluster = [find(k) for k in range(count)]
        touching = {cluster[k] for k in range(count) if not self.inner.contains(self.bosses[k])}
        return cluster, touching

    def symmetries(self):
        """The plate's symmetries as 2x3 maps of points. The axes are looked for along the
        outline's own long edges too: the principal axis alone misses plates that one odd hole
        or a notch turns by a few degrees."""
        centre = self.plate.outline.centroid
        c = np.array(self.plate.outline.exterior.simplify(0.03).coords)
        v = np.diff(c, axis=0)
        length = np.hypot(v[:, 0], v[:, 1])
        edges = np.degrees(np.arctan2(v[:, 1], v[:, 0]))[np.argsort(-length)[:4]] % 90
        best = (0.0, geom2d.principalAngle(self.plate.outline), [])
        for angle in [best[1], *edges]:
            scores = {}
            for transform in ("x", "y", "rot"):
                scores[transform] = geom2d.iou(self.plate.material, mirrorGeometry(self.plate.material, centre, angle, transform))
            found = [name for name, score in scores.items() if score >= symmetryThreshold]
            if sum(scores[name] for name in found) > best[0] + 1e-6:
                best = (sum(scores[name] for name in found), angle, found)
        _, self.angle, found = best
        maps = []
        for transform in found:
            o, x, y = (np.array(mirrorGeometry(Point(p), centre, self.angle, transform).coords[0]) for p in ((0, 0), (1, 0), (0, 1)))
            maps.append(np.column_stack([x - o, y - o, o]))
        return maps

    def isOriginal(self, point):
        """Of a point and its mirror images, the one the sketch starts from (its images follow)."""
        turn = math.radians(self.angle)
        centre = np.array(self.plate.outline.centroid.coords[0])

        def rank(p):
            d = np.asarray(p) - centre
            return (round(d[0] * math.cos(turn) + d[1] * math.sin(turn), 2), round(d[1] * math.cos(turn) - d[0] * math.sin(turn), 2))

        return all(rank(point) <= rank(m[:, :2] @ point + m[:, 2]) for m in self.maps)

    def anchorOf(self, k):
        """Where ribs aim at hole k: its centre, or on the mirror line for a small hole of a
        group that straddles it (so the rib and its image are one rib, not a wedge)."""
        c = featureCenter(self.plate.features[k])
        p = np.array([c.x, c.y])
        for m, images in zip(self.maps, self.images):
            image = m[:, :2] @ p + m[:, 2]
            middle = 0.5 * (p + image)
            twin = featureCenter(self.plate.features[images[k]])
            if images[k] != k and math.dist(image, (twin.x, twin.y)) < 0.5 * self.rib:
                continue  # a real pair of holes: each keeps its own ribs
            if np.linalg.det(m[:, :2]) < 0 and 0.02 < math.dist(p, image) < 0.6 * self.side:
                if self.bosses[k].distance(Point(middle)) < 1.5 * self.rib and self.bossUnion.contains(Point(middle)):
                    p = middle
        return float(p[0]), float(p[1])

    def onRing(self, point):
        ring = min(self.rings, key=lambda candidate: candidate.distance(Point(point)))
        p = ring.interpolate(ring.project(Point(point)))
        return p.x, p.y

    def wallDirection(self, x, y):
        key = (round(x, 3), round(y, 3))
        if key not in self.walls:
            self.walls[key] = self._wallDirection(x, y)
        return self.walls[key]

    def _wallDirection(self, x, y):
        ring = min(self.rings, key=lambda candidate: candidate.distance(Point(x, y)))
        s = ring.project(Point(x, y))
        a, b = ring.interpolate((s + 0.05) % ring.length), ring.interpolate((s - 0.05) % ring.length)
        d = np.array([a.x - b.x, a.y - b.y])
        return d / max(np.hypot(*d), 1e-9)

    # ---------- which ribs are allowed ------------------------------------------------

    def allowed(self, i, j, nodes=None):
        """A rib may run from i to j: inside the plate, past no other hole, not along the wall."""
        nodes = nodes or self.nodes
        a, b = nodes[i], nodes[j]
        length = math.hypot(a[0] - b[0], a[1] - b[1])
        if length < 1.6 * self.rib or length > 4.2 * self.side:
            return False
        line = LineString([a[:2], b[:2]])
        if not self.centre.covers(line):
            return False
        if a[2] == "h" and b[2] == "h" and self.cluster[a[3]] == self.cluster[b[3]]:
            return False
        ends = {self.cluster[n[3]] for n in (a, b) if n[2] == "h"}
        if not self.clearOfHoles(line, ends):
            return False
        for m, images in zip(self.maps, self.images):  # its mirror images have to fit too
            p, q = (m[:, :2] @ n[:2] + m[:, 2] for n in (a, b))
            line = LineString([p, q])
            lands = {self.cluster[images[n[3]]] for n in (a, b) if n[2] == "h" and images[n[3]] is not None}
            if not self.roomy.covers(line) or not self.clearOfHoles(line, lands):
                return False
        return not self.hugsWall(a, b)

    def clearOfHoles(self, line, ends):
        """The line keeps off every hole outside the groups it ends at."""
        if not len(self.holes):
            return True
        near = np.nonzero(shapely.distance(self.holes, line) < self.params.boss + 0.35 * self.rib)[0]
        return all(self.cluster[k] in ends for k in near)

    def hugsWall(self, a, b):
        """Most of the rib runs beside a wall, too near for a pocket between them. A rib across
        a narrow arm is near the wall too, but runs square to it."""
        d = np.array([b[0] - a[0], b[1] - a[1]])
        d = d / max(math.hypot(*d), 1e-9)
        beside = 0
        for f in (0.25, 0.5, 0.75):
            x, y = a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1])
            if self.plate.outline.exterior.distance(Point(x, y)) < self.params.wallIn + 1.3 * self.rib:
                beside += abs(float(self.wallDirection(x, y) @ d)) > 0.85
        return beside >= 2

    # ---------- start -----------------------------------------------------------------

    def start(self):
        nodes = []
        for k, feature in enumerate(self.plate.features):
            nodes.append([*self.anchors[k].tolist(), "h", k])
        taken = [n[:2] for n in nodes]
        for ring in self.rings:
            count = max(3, int(round(ring.length / self.side)))
            offset = self.rng.uniform(0, 1)
            coords = np.array(ring.simplify(0.02).coords)[:-1]
            turn = np.roll(coords, -1, 0) - coords
            heading = np.degrees(np.arctan2(turn[:, 1], turn[:, 0]))
            corner = np.abs((heading - np.roll(heading, 1) + 180) % 360 - 180) > 35
            points = [tuple(c) for c in coords[corner]] + [ring.interpolate((k + offset) / count, normalized=True).coords[0] for k in range(count)]
            for p in points:
                if all(math.dist(p, q) > 0.55 * self.side for q in taken):
                    nodes.append([p[0], p[1], "w", None])
                    taken.append(p)
        # Free points only where the plate is open: a triangular lattice clear of everything placed.
        angle = math.radians(self.angle)
        centre = self.plate.outline.centroid
        minX, minY, maxX, maxY = self.plate.outline.bounds
        reach = int(math.hypot(maxX - minX, maxY - minY) / self.side) + 2
        shift = self.rng.uniform(-0.5, 0.5, 2) if not self.maps else (0.0, 0.0)
        for r in range(-reach, reach + 1):
            for c in range(-reach, reach + 1):
                u, v = (c + 0.5 * (r % 2) + shift[0]) * self.side, (r + shift[1]) * self.side * 0.866
                p = (centre.x + u * math.cos(angle) - v * math.sin(angle), centre.y + u * math.sin(angle) + v * math.cos(angle))
                if self.deep.contains(Point(p)) and all(math.dist(p, q) > 0.8 * self.side for q in taken):
                    nodes.append([p[0], p[1], "f", None])
        self.nodes = nodes
        points = np.array([n[:2] for n in nodes])
        self.edges = set()
        try:
            simplices = Delaunay(points).simplices if len(points) >= 4 else []
        except QhullError:  # every point on one line (a thin strap): start without ribs
            simplices = []
        if len(simplices):
            for simplex in simplices:
                for a, b in ((0, 1), (1, 2), (0, 2)):
                    i, j = sorted((int(simplex[a]), int(simplex[b])))
                    if self.allowed(i, j) and self.isOriginal(0.5 * (points[i] + points[j])):
                        self.edges.add((i, j))

    # ---------- cost ------------------------------------------------------------------

    def segments(self, nodes, edges):
        points = np.array([n[:2] for n in nodes], dtype=float).reshape(-1, 2)
        pairs = np.array(sorted(edges), dtype=int).reshape(-1, 2)
        s = points[pairs]  # (ribs, 2, 2)
        full = [s] + [s @ m[:, :2].T + m[:, 2] for m in self.maps]
        return np.concatenate(full) if len(s) else np.zeros((0, 2, 2))

    def regions(self, segments):
        if not len(segments):
            return shapely.get_parts(self.open)
        bands = shapely.buffer(shapely.linestrings(segments), self.rib / 2, cap_style="flat")
        return shapely.get_parts(shapely.difference(self.open, shapely.union_all(bands)))

    def cost(self, nodes=None, edges=None, detail=False):
        nodes, edges = nodes or self.nodes, self.edges if edges is None else edges
        s = self.segments(nodes, edges)
        parts = self.regions(s)
        area = shapely.area(parts)
        parts, area = parts[area > 1e-3], area[area > 1e-3]
        c = shapely.get_coordinates(shapely.centroid(parts))
        shapes = []
        for polygon, a, (x, y) in zip(parts, area, c):
            key = (round(a, 4), round(x, 3), round(y, 3))
            shape = self.shapes.get(key)
            if shape is None:
                worth = a >= self.crumb and not polygon.buffer(-0.5 * self.minWidth, quad_segs=2).is_empty
                shape = self.shapes[key] = (*pocketShape(polygon), polygon.buffer(1.05 * self.rib, quad_segs=2), self.necks(polygon)) if worth else ()
            shapes.append(shape)
        good = np.array([bool(shape) for shape in shapes])
        material = self.plate.materialArea
        if not good.any():
            return (99.0, {}) if detail else 99.0
        lost = area[~good].sum() / material
        area, c, kept = area[good], c[good], parts[good]
        shapes = [shape for shape in shapes if shape]
        elongation, solidity, sharp, grid, thin = np.array([shape[0] for shape in shapes]).T
        directions, lengths = np.concatenate([shape[1] for shape in shapes]), np.concatenate([shape[2] for shape in shapes])
        share = area / area.sum()
        ratio = np.log(area / self.target)
        t = {"heavy": 1 - area.sum() / material, "big": (share * np.maximum(0, ratio - 0.35)).sum(),
             "small": np.maximum(0, -ratio - 0.5).mean(), "spread": ratio.std(), "long": np.maximum(0, elongation - 1.8).mean(),
             "concave": 5 * np.maximum(0, 0.93 - solidity).mean(), "grid": (share * grid).sum(), "thin": thin.mean(),
             "blob": self.patches(kept, [shape[3] for shape in shapes]) / material, "lost": lost, "directions": spreadOfDirections(directions, lengths) if len(lengths) else 1.0}
        t["uneven"] = 0.0
        if len(area) > 3:  # each pocket against its three nearest neighbours
            near = np.argsort(np.hypot(*(c[:, None] - c[None]).transpose(2, 0, 1)), 1)[:, 1:4]
            t["uneven"] = np.abs(ratio[:, None] - ratio[near]).mean()
        free, atHole, atWall, extra = self.networkTerms(nodes, edges, s)
        extra += corridorWeight * (share * np.maximum(0, elongation - corridorLimit)).sum()
        pairs = shapely.STRtree(kept).query(kept, predicate="dwithin", distance=0.97 * self.rib)
        extra += closeWeight * (pairs[0] < pairs[1]).sum() + sum(shape[4] for shape in shapes)
        t["free"] = free / len(area)
        t["offHole"] = 1 - atHole / max(atHole + atWall + free, 1)
        total = sum(weights[name] * value for name, value in t.items()) + sharpWeight * sharp.mean() + extra
        return (total, dict(t, extra=extra, sharp=sharp.mean())) if detail else total

    def necks(self, polygon):
        """Penalty for a pocket that pinches: pieces the cutter can't join ending up less than a
        rib apart, or a neck under neckIn wide with a bulb behind it."""
        def pieces(radius):
            parts = shapely.get_parts(polygon.buffer(-radius, quad_segs=4).buffer(radius, quad_segs=4))
            return [piece for piece in parts if piece.area > 0.01]

        cut = pieces(1.3 * self.params.cornerRadiusIn)
        apart = any(a.distance(b) < 0.97 * self.rib for k, a in enumerate(cut) for b in cut[k + 1:])
        return closeWeight * apart + neckWeight * (len(pieces(neckIn / 2)) > 1)

    def patches(self, kept, grown):
        """Solid area more than a rib from every pocket, and away from holes and the wall."""
        rest = shapely.get_parts(shapely.difference(self.middle, shapely.union_all(grown)))
        return shapely.area(rest[~shapely.is_empty(shapely.buffer(rest, -0.03, quad_segs=1))]).sum()

    def networkTerms(self, nodes, edges, s):
        """(junctions in open plate, ribs ending at holes, wall points used, for ribs
        that can't stay as they are)."""
        extra, free, atHole, atWall = 0.0, 0, 0, 0
        around, tied = {}, {}
        for i, j in edges:
            d = np.array([nodes[j][0] - nodes[i][0], nodes[j][1] - nodes[i][1]])
            d = d / max(math.hypot(*d), 1e-9)
            around.setdefault(i, []).append(d)
            around.setdefault(j, []).append(-d)
            tied.setdefault(i, set()).add(j)
            tied.setdefault(j, set()).add(i)
        copies = 1 + len(self.maps)
        for i, ds in around.items():
            kind = nodes[i][2]
            limit = minHoleDegrees if kind == "h" else minNodeDegrees
            if len(ds) > 1:
                dots = np.array(ds) @ np.array(ds).T
                worst = np.degrees(np.arccos(np.clip(dots[np.triu_indices(len(ds), 1)], -1, 1)))
                extra += angleWeight * (np.maximum(0, limit - worst) / limit).sum()
                bend = 180 - worst.max()
            else:
                bend = 180
            if kind == "h":
                atHole += copies * len(ds)
            if kind == "w":
                atWall += copies
                along = np.degrees(np.arccos(np.clip(np.abs(np.array(ds) @ self.wallDirection(*nodes[i][:2])), 0, 1)))
                extra += angleWeight * (np.maximum(0, minWallDegrees - along) / minWallDegrees).sum()
            if kind == "f":
                onAxis = any(math.dist(m[:, :2] @ nodes[i][:2] + m[:, 2], nodes[i][:2]) < 0.3 * self.rib for m in self.maps)
                if len(ds) == 1 and not onAxis:
                    extra += deadEndWeight
                elif len(ds) == 2 and not onAxis:
                    extra += bendWeight * (bend > 12)
                else:
                    free += 1 if onAxis else copies
        # Ribs crossing (or an image crossing its own rib): a junction of four.
        if len(s) > 1:
            p, r = s[:, 0], s[:, 1] - s[:, 0]
            cross = r[:, None, 0] * r[None, :, 1] - r[:, None, 1] * r[None, :, 0]
            q = p[None] - p[:, None]
            with np.errstate(divide="ignore", invalid="ignore"):
                a = (q[..., 0] * r[None, :, 1] - q[..., 1] * r[None, :, 0]) / cross
                b = (q[..., 0] * r[:, None, 1] - q[..., 1] * r[:, None, 0]) / cross
            hit = np.triu((np.abs(cross) > 1e-9) & (a > 0.02) & (a < 0.98) & (b > 0.02) & (b < 0.98), 1)
            if hit.any():
                k, m = np.nonzero(hit)
                length = np.hypot(r[:, 0], r[:, 1])
                degrees = np.degrees(np.arcsin(np.clip(np.abs(cross[k, m]) / (length[k] * length[m]), 0, 1)))
                free += len(k)
                extra += 2 * angleWeight * (np.maximum(0, minCrossDegrees - degrees) / minCrossDegrees).sum()
        # Every hole off the wall is held by two ribs or more and tied to the wall.
        parent = {}

        def find(k):
            while parent.setdefault(k, k) != k:
                k = parent[k]
            return k

        def group(i):
            kind, hole = nodes[i][2], nodes[i][3]
            if kind == "w" or (kind == "h" and self.cluster[hole] in self.onWall):
                return "wall"
            return ("h", self.cluster[hole]) if kind == "h" else ("f", i)

        def image(i, m):
            """The group a rib's end lands on in mirror image m (None: the rib as drawn)."""
            g = group(i)
            if m is None or g == "wall":
                return g
            if g[0] == "h":
                hole = self.images[m][nodes[i][3]]
                if hole is None:
                    return ("f", i, m)
                return "wall" if self.cluster[hole] in self.onWall else ("h", self.cluster[hole])
            q = self.maps[m][:, :2] @ nodes[i][:2] + self.maps[m][:, 2]
            return g if math.dist(q, nodes[i][:2]) < 0.3 * self.rib else (*g, m)

        ribs = {}
        drawn = {tuple(sorted((nodes[i][3], nodes[j][3]))) for i, j in edges if nodes[i][2] == nodes[j][2] == "h"}
        for m in [None, *range(len(self.maps))]:
            for i, j in edges:
                a, b = image(i, m), image(j, m)
                if a == b:
                    continue
                if m is not None:  # a rib lying on the mirror line is its own image
                    here, there = (np.array([nodes[i][:2], nodes[j][:2]]) for _ in range(2))
                    there = there @ self.maps[m][:, :2].T + self.maps[m][:, 2]
                    if min(np.abs(here - there).max(), np.abs(here - there[::-1]).max()) < 0.3 * self.rib:
                        continue
                if m is not None and nodes[i][2] == nodes[j][2] == "h":  # an image already drawn itself
                    twin = {self.images[m][nodes[i][3]], self.images[m][nodes[j][3]]}
                    if None not in twin and tuple(sorted(twin)) in drawn:
                        continue
                for g in {a, b}:
                    ribs[g] = ribs.get(g, 0) + 1
                parent[find(a)] = find(b)
        for c in set(self.cluster) - self.onWall:
            g = ("h", c)
            if ribs.get(g, 0) == 0 or find(g) != find("wall"):
                extra += looseHoleWeight
            elif ribs[g] == 1:
                extra += singleRibWeight
        return free, atHole, atWall, extra

    # ---------- edits -----------------------------------------------------------------

    def near(self, i, reach):
        points = np.array([n[:2] for n in self.nodes])
        d = np.hypot(*(points - points[i]).T)
        return [int(k) for k in np.nonzero((d < reach) & (d > 1e-6))[0]]

    def tidy(self, nodes, edges):
        """Drop points no rib uses (holes stay)."""
        used = {k for e in edges for k in e}
        keep = [k for k, n in enumerate(nodes) if n[2] == "h" or k in used]
        index = {k: new for new, k in enumerate(keep)}
        return [nodes[k] for k in keep], {tuple(sorted((index[i], index[j]))) for i, j in edges}

    def edit(self):
        """One random edit: (nodes, edges), or None when it isn't allowed."""
        rng, nodes, edges = self.rng, self.nodes, set(self.edges)
        kind = rng.random()
        pick = lambda items: items[int(rng.integers(len(items)))]
        if not edges or kind < 0.20:  # add a rib
            i = int(rng.integers(len(nodes)))
            options = self.near(i, 2.6 * self.side)
            if not options:
                return None
            e = tuple(sorted((i, pick(options))))
            return (nodes, edges | {e}) if e not in edges and self.allowed(*e) else None
        rib = pick(sorted(edges))
        if kind < 0.38:  # drop one
            return nodes, edges - {rib}
        if kind < 0.52:  # re-aim one end
            keep = rib[int(rng.integers(2))]
            options = [k for k in self.near(keep, 2.4 * self.side) if k not in rib]
            if not options:
                return None
            e = tuple(sorted((keep, pick(options))))
            return (nodes, (edges - {rib}) | {e}) if e not in edges and self.allowed(*e) else None
        if kind < 0.60:  # flip the diagonal of a quadrilateral
            tied = lambda k: {a if b == k else b for a, b in edges if k in (a, b)}
            common = sorted(tied(rib[0]) & tied(rib[1]))
            if len(common) < 2:
                return None
            e = tuple(sorted(rng.choice(common, 2, replace=False).tolist()))
            return (nodes, (edges - {rib}) | {e}) if e not in edges and self.allowed(*e) else None
        if kind < 0.86:  # slide a wall or free point
            movable = [k for k in {k for e in edges for k in e} if nodes[k][2] != "h"]
            if not movable:
                return None
            k = pick(sorted(movable))
            step = self.side * (0.35 if rng.random() < 0.35 else 0.1)
            x, y = nodes[k][0] + rng.normal(0, step), nodes[k][1] + rng.normal(0, step)
            if nodes[k][2] == "w":
                x, y = self.onRing((x, y))
            else:
                for m in self.maps:  # a free point next to a mirror line belongs on it
                    image = m[:, :2] @ (x, y) + m[:, 2]
                    if 0 < math.dist(image, (x, y)) < 0.5 * self.side and np.linalg.det(m[:, :2]) < 0:
                        x, y = (np.array((x, y)) + image) / 2
            moved = [list(n) for n in nodes]
            moved[k][:2] = [float(x), float(y)]
            if any(q != k and math.dist(moved[q][:2], (x, y)) < 1.5 * self.rib for q in range(len(nodes))):
                return None
            return (moved, edges) if all(self.allowed(i, j, moved) for i, j in edges if k in (i, j)) else None
        if kind < 0.94:  # a new wall or free point with ribs to its neighbours
            i = int(rng.integers(len(nodes)))
            angle, reach = rng.uniform(0, 2 * math.pi), self.side * rng.uniform(0.6, 1.8)
            p = (nodes[i][0] + reach * math.cos(angle), nodes[i][1] + reach * math.sin(angle))
            wall = rng.random() < 0.7
            if wall:
                p = self.onRing(p)
            elif not self.deep.contains(Point(p)):
                return None
            if any(math.dist(n[:2], p) < 0.4 * self.side for n in nodes):
                return None
            grown = nodes + [[float(p[0]), float(p[1]), "w" if wall else "f", None]]
            order = sorted(range(len(nodes)), key=lambda q: math.dist(nodes[q][:2], p))
            new = set()
            for q in order[:7]:
                if len(new) < (int(rng.integers(1, 3)) if wall else 3) and self.allowed(q, len(nodes), grown):
                    new.add((q, len(nodes)))
            return (grown, edges | new) if len(new) >= (1 if wall else 3) else None
        points = [k for k in range(len(nodes)) if nodes[k][2] == "f"]
        if not points:
            return None
        k = pick(points)  # take a free point out; sometimes run its ribs to a hole or wall point instead
        rest = {e for e in edges if k not in e}
        if rng.random() < 0.6:
            options = [q for q in self.near(k, 1.3 * self.side) if nodes[q][2] != "f"]
            if options:
                to = pick(options)
                for i, j in edges - rest:
                    e = tuple(sorted((to, j if i == k else i)))
                    if e[0] != e[1] and self.allowed(*e):
                        rest.add(e)
        return nodes, rest

    def run(self, count=steps):
        self.start()
        now = self.cost()
        best = (now, [list(n) for n in self.nodes], set(self.edges))
        started = time.monotonic()
        for k in range(count):
            done = max(k / max(count - 1, 1), (time.monotonic() - started) / timeLimit)
            if done > 1:
                break
            heat = hot * (cold / hot) ** done
            trial = self.edit()
            if trial is None:
                continue
            value = self.cost(*trial)
            if value < now or self.rng.random() < math.exp((now - value) / heat):
                self.nodes, self.edges = self.tidy(*trial)
                now = value
                if now < best[0] - 1e-9:
                    best = (now, [list(n) for n in self.nodes], set(self.edges))
        now, self.nodes, self.edges = best
        return now

    # ---------- result ----------------------------------------------------------------

    def layout(self):
        """The drawn ribs (with their images) as a layout; crossings become shared points."""
        nodes, chains = [], []

        def at(x, y, kind="interior", hole=None):
            for k, node in enumerate(nodes):
                if math.dist(node.point, (x, y)) < 0.02:
                    return k
            nodes.append(Node(float(x), float(y), kind=kind, featureIndex=hole))
            return len(nodes) - 1

        for k, feature in enumerate(self.plate.features):
            c = featureCenter(feature)
            nodes.append(Node(c.x, c.y, kind="feature", featureIndex=k))
        kinds = {"w": "anchor", "f": "interior", "h": "feature"}
        snap = 0.04 * math.sqrt(self.plate.materialArea)
        for m in [None] + self.maps:
            for i, j in sorted(self.edges):
                ends = []
                for n in (self.nodes[i], self.nodes[j]):
                    x, y = n[:2] if m is None else m[:, :2] @ n[:2] + m[:, 2]
                    if n[2] == "h" and math.dist(nodes[n[3]].point, n[:2]) > 0.02:
                        ends.append(at(x, y, "feature", n[3]))
                        continue
                    if n[2] == "h" and m is not None:  # an image of a hole is the hole there
                        near = shapely.distance(np.array(self.bosses, dtype=object), Point(x, y))
                        hole = int(np.argmin([math.dist(node.point, (x, y)) for node in nodes[:len(self.bosses)]]))
                        if math.dist(nodes[hole].point, (x, y)) >= snap:  # small holes needn't mirror exactly
                            hole = int(np.argmin(near))
                        if near[hole] < 1.5 * self.rib:
                            ends.append(hole)
                            continue
                    ends.append(at(x, y, kinds[n[2]] if m is None or n[2] != "h" else "interior", n[3] if m is None else None))
                if ends[0] != ends[1]:
                    chains.append(tuple(sorted(ends)))
        chains = sorted(set(chains))
        lines = {e: LineString([nodes[e[0]].point, nodes[e[1]].point]) for e in chains}
        cuts = {e: [] for e in chains}
        for a in range(len(chains)):
            for b in range(a + 1, len(chains)):
                e, f = chains[a], chains[b]
                if not set(e) & set(f) and lines[e].intersects(lines[f]):
                    p = lines[e].intersection(lines[f])
                    if p.geom_type == "Point":
                        k = at(p.x, p.y)
                        cuts[e].append(k)
                        cuts[f].append(k)
        edges = set()
        for e in chains:
            inner = sorted(set(cuts[e]) - set(e), key=lambda k: lines[e].project(Point(nodes[k].point)))
            chain = [e[0], *inner, e[1]]
            edges |= {tuple(sorted(pair)) for pair in zip(chain, chain[1:]) if pair[0] != pair[1]}
        graph = CandidateGraph(nodes=nodes, edges=sorted(edges), isDelaunay=[True] * len(edges))
        return makeLayout(self.plate, self.params, graph, graph.edges, name="sketch")


def sketchJob(plate, params, size, seed, count):
    """One design (in a worker process): (its cost at the plain pocket size, layout or None).
    A plate the geometry library trips over gets no sketch rather than an error."""
    try:
        return sketchOne(plate, params, size, seed, count)
    except (shapely.errors.GEOSException, ValueError, IndexError):
        return 99.0, None


def sketchOne(plate, params, size, seed, count):
    from frcpocket import polish, validator
    from frcpocket.generator import fillJunkPockets

    sketch = Sketch(plate, params, size=size, seed=seed)
    sketch.run(count)
    layout = fillJunkPockets(plate, params, sketch.layout())
    layout.pockets = [pocket for pocket in layout.pockets if pocket.area >= 0.95 * sketch.crumb]
    if not layout.pockets or not validator.validateLayout(plate, params, layout.pockets).passed:
        return 99.0, None
    if not polish.Polisher(plate, params, layout).exportMatches(polish.Design(layout.graph, layout.ribs, layout.ribWidths), layout):
        return 99.0, None  # the STEP export would cut different pockets
    sketch.target = targetArea(plate, params)
    return float(sketch.cost()), layout


class SketchEngine:
    """Proposes sketched layouts, best first; drop-in for RibGenerator in Pocketer.generators.
    The designs of one plate are drawn side by side in `workers` processes."""

    def __init__(self, count=steps, workers=1):
        self.count, self.workers, self.pool = count, workers, None

    def propose(self, plate, params, count=6, seed=0, **_):
        if not wallCenterline(plate, params):
            return []
        plate = replace(plate, cad=None)  # the CAD solid would load the CAD library in every worker (about 500 MB)
        jobs = [(plate, params, size, 1000 * seed + extra, self.count) for size, extra in variants[:max(1, count)]]
        if self.workers > 1:
            done = self.spread(jobs)
        else:
            done = [sketchJob(*job) for job in jobs]
        done = sorted((item for item in done if item[1] is not None), key=lambda item: item[0])
        for cost, layout in done:
            layout.name = f"sketch {cost:.2f}"
        return [layout for _, layout in done]

    def spread(self, jobs):
        """The jobs over the worker processes; a crashed pool is started again once."""
        for _ in range(2):
            if self.pool is None:
                self.pool = workerPool(self.workers)
            try:
                return list(self.pool.map(sketchJob, *zip(*jobs)))
            except BrokenProcessPool:
                self.pool = None
        return []
