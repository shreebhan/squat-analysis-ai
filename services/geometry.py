import math
from typing import Optional, Tuple

Point = Tuple[float, float]


def calculate_angle(a: Point, b: Point, c: Point) -> Optional[float]:
    ba = (a[0] - b[0], a[1] - b[1])
    bc = (c[0] - b[0], c[1] - b[1])

    magnitude_ba = math.hypot(*ba)
    magnitude_bc = math.hypot(*bc)

    if magnitude_ba == 0 or magnitude_bc == 0:
        return None

    cosine = (
        ba[0] * bc[0] + ba[1] * bc[1]
    ) / (magnitude_ba * magnitude_bc)

    cosine = max(-1.0, min(1.0, cosine))
    return round(math.degrees(math.acos(cosine)), 2)


def calculate_torso_angle(
    shoulder: Point, hip: Point
) -> Optional[float]:
    dx = shoulder[0] - hip[0]
    dy = hip[1] - shoulder[1]

    if dx == 0 and dy == 0:
        return None

    return round(math.degrees(math.atan2(abs(dy), abs(dx))), 2)


def midpoint(a: Point, b: Point) -> Point:
    return (
        (a[0] + b[0]) / 2,
        (a[1] + b[1]) / 2,
    )


def is_visible(
    visibility: Optional[float], threshold: float = 0.6
) -> bool:
    return visibility is not None and visibility >= threshold
