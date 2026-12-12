import numpy as np
from src.settings import CFG


def candidates_at(objects, ego, rotation):
    candidates = []
    for key, point in objects.items():
        x, y = (point - ego) @ rotation
        if 0 < x < CFG["forward_m"] and abs(y) < CFG["lateral_m"]:
            candidates.append((x, y, key))
    return candidates
