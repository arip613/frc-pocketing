"""2D plate geometry helpers shared by the extractor, scorer, and validator.

All functions here work in inches unless a name says otherwise.
"""

import math

import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import Polygon
from shapely.ops import unary_union
from shapely.validation import make_valid

minPocketAreaIn2 = 0.15  # below this an inner loop is a feature (hex hole, zip-tie slot)
slotMaxWidthIn = 0.6
maxShaftBoreAreaIn2 = 0.6


def toPolygon(coords):
    polygon = Polygon(coords)
    if not polygon.is_valid:
        polygon = make_valid(polygon)
        if polygon.geom_type != "Polygon":
            polygon = max(getattr(polygon, "geoms", [polygon]), key=lambda part: part.area)
    return polygon


def circularity(polygon):
    """4*pi*A / P^2: 1 for a circle, ~0.6 for an equilateral triangle."""
    return 4 * math.pi * polygon.area / polygon.length**2 if polygon.length > 0 else 0.0


def isCircleLoop(loop, polygon):
    radii = loop.get("arcRadii", [])
    if loop.get("nLines", 0) == 0 and radii and max(radii) - min(radii) < 1e-3 * max(radii):
        return True
    return loop.get("nLines", 0) == 0 and circularity(polygon) > 0.97


def inscribedWidth(geometry):
    """Diameter of the largest circle that fits inside the shape (shapely >= 2.1)."""
    return 2 * shapely.maximum_inscribed_circle(geometry, tolerance=0.002).length


def isSlotLoop(loop, polygon):
    """Straight or curved slot: constant width w, so area = w*P/2 - pi*w^2/4, and
    semicircular ends, so no arc is much tighter than w/2. A rounded-triangle or
    kidney pocket of the same size fails one of the two tests."""
    radii = loop.get("arcRadii", [])
    if loop.get("nLines", 0) > 2 or len(radii) < 2:
        return False
    width = inscribedWidth(polygon)
    if width > slotMaxWidthIn:
        return False
    constantWidthArea = width * polygon.length / 2 - math.pi * width**2 / 4
    if abs(polygon.area - constantWidthArea) > 0.03 * polygon.area:
        return False
    return min(radii) > 0.4 * width


def fillsEnclosingCircle(polygon, minFill=0.85):
    """A bore with a keyway, flat or notch still fills most of its enclosing circle."""
    radius = shapely.minimum_bounding_radius(polygon)
    return radius > 0 and polygon.area >= minFill * math.pi * radius**2


def straightRuns(polygon, minLength=0.1, maxTurnDegrees=1.0):
    """Lengths of straight runs longer than minLength in a flattened ring."""
    coords = np.asarray(polygon.exterior.coords)
    segments = np.diff(coords, axis=0)
    lengths = np.hypot(segments[:, 0], segments[:, 1])
    keep = lengths > 1e-9
    segments, lengths = segments[keep], lengths[keep]
    if len(segments) == 0:
        return []
    angles = np.degrees(np.arctan2(segments[:, 1], segments[:, 0]))
    runs = []
    runLength = lengths[0]
    for index in range(1, len(segments)):
        turn = abs((angles[index] - angles[index - 1] + 180) % 360 - 180)
        if turn <= maxTurnDegrees:
            runLength += lengths[index]
        else:
            runs.append(runLength)
            runLength = lengths[index]
    runs.append(runLength)
    # The ring starts mid-run as often as not; merge the wrap-around pieces.
    closingTurn = abs((angles[0] - angles[-1] + 180) % 360 - 180)
    if len(runs) > 1 and closingTurn <= maxTurnDegrees:
        runs[0] += runs.pop()
    return [length for length in runs if length > minLength]


def straightRunCount(polygon, minLength=0.1, maxTurnDegrees=1.0):
    return len(straightRuns(polygon, minLength, maxTurnDegrees))


def isShaftBore(polygon):
    """Hex or square shaft bores: 4 or 6 equal straight sides, at most ~0.75 in across."""
    runs = straightRuns(polygon, minLength=0.05)
    if len(runs) not in (4, 6) or polygon.area > maxShaftBoreAreaIn2:
        return False
    return (max(runs) - min(runs)) < 0.08 * max(runs)


def isGearOutline(outline):
    """Gears and sprockets: many teeth around a nearly round hull."""
    hull = outline.convex_hull
    toothy = outline.area / hull.area < 0.97 and outline.length / hull.length > 1.15
    return toothy and circularity(hull) > 0.93


def classifyLoop(loop, polygon):
    """'pocket' for lightening cuts, 'hole' for everything that must be preserved."""
    if circularity(polygon) > 0.95:
        return "hole"
    if isCircleLoop(loop, polygon) or isSlotLoop(loop, polygon):
        return "hole"
    if polygon.area < minPocketAreaIn2:
        return "hole"
    if isShaftBore(polygon):
        return "hole"
    if loop.get("nLines", 0) < 2 and circularity(polygon) > 0.85 and fillsEnclosingCircle(polygon):
        return "hole"  # big round-ish bore, e.g. a bearing or a pass-through
    if len(loop.get("arcRadii", [])) < 3:
        # Sharp-cornered: a window that fills its bounding rectangle (tube pass-through, motor
        # window) or a concave cut (L-shaped clearance, logo) stays; triangles, hexagons and
        # other convex sharp cuts are lightening pockets.
        if polygon.area > 0.9 * polygon.minimum_rotated_rectangle.area or polygon.area < 0.95 * polygon.convex_hull.area:
            return "hole"
    return "pocket"


def isBandLike(outline, inner, thicknessIn):
    """Belts, rings and bent loops: one opening takes over half the outline and the material
    left is a thin band (its widest point under 1.25x the extrusion thickness)."""
    if not inner or max(polygon.area for polygon in inner) < 0.5 * outline.area:
        return False
    material = outline.difference(unary_union(inner))
    return material.is_empty or inscribedWidth(material) < 1.25 * (thicknessIn or 0.25)


def principalAngle(polygon):
    coords = np.asarray(polygon.exterior.coords)[:-1]
    centered = coords - coords.mean(axis=0)
    covariance = centered.T @ centered
    eigenValues, eigenVectors = np.linalg.eigh(covariance)
    major = eigenVectors[:, np.argmax(eigenValues)]
    return math.degrees(math.atan2(major[1], major[0]))


def iou(a, b):
    try:
        union, shared = a.union(b).area, a.intersection(b).area
    except shapely.errors.GEOSException:  # nearly coincident edges: drop detail under 0.001 in
        a, b = a.simplify(1e-3), b.simplify(1e-3)
        shared = a.intersection(b).area
        union = a.area + b.area - shared
    return shared / union if union > 0 else 1.0


def symmetryScore(outline, pockets):
    """Best IoU of the pocket set with its mirror (either principal axis) or 180° turn."""
    if not pockets:
        return 0.0
    pocketUnion = unary_union(pockets)
    center = outline.centroid
    angle = principalAngle(outline)
    aligned = affinity.rotate(pocketUnion, -angle, origin=center)
    candidates = [
        affinity.scale(aligned, xfact=-1, yfact=1, origin=center),
        affinity.scale(aligned, xfact=1, yfact=-1, origin=center),
        affinity.rotate(aligned, 180, origin=center),
    ]
    return max(iou(aligned, candidate) for candidate in candidates)


def pocketStats(outline, holes, pockets):
    """Measurements that describe a pocketing layout (inches)."""
    holeArea = sum(hole.area for hole in holes)
    pocketArea = sum(pocket.area for pocket in pockets)
    solidArea = outline.area - holeArea
    walls = [outline.exterior.distance(pocket) for pocket in pockets]
    ribs = []
    for index, pocket in enumerate(pockets):
        others = [other for otherIndex, other in enumerate(pockets) if otherIndex != index]
        if others:
            ribs.append(min(pocket.distance(other) for other in others))
    bosses = [min(hole.distance(pocket) for pocket in pockets) for hole in holes] if pockets else []
    return {
        "outlineAreaIn2": outline.area,
        "holeCount": len(holes),
        "pocketCount": len(pockets),
        "removedFraction": pocketArea / solidArea if solidArea > 0 else 0.0,
        "wallIn": walls,
        "ribIn": ribs,
        "bossIn": bosses,
        "symmetry": symmetryScore(outline, pockets),
        "pocketCircularity": [circularity(pocket) for pocket in pockets],
    }
