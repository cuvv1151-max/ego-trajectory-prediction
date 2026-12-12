"""Read nuScenes Trainval metadata without loading images or lidar blobs."""

import math, json
from collections import defaultdict


def load(root):
    def rows(table):
        # Stream the official JSON arrays without materializing the multi-GB tables.
        decoder = json.JSONDecoder()
        with (root / (table + ".json")).open(encoding="utf8") as f:
            tail = ""
            while True:
                block = f.read(1 << 20)
                buf = tail + block
                pos = 0
                while pos < len(buf):
                    if buf[pos] in " \r\n\t,[]":
                        pos += 1
                        continue
                    try:
                        obj, pos = decoder.raw_decode(buf, pos)
                    except json.JSONDecodeError:
                        if not block:
                            raise
                        break
                    yield obj
                tail = buf[pos:]
                if not block:
                    break

    samples = defaultdict(list)
    for r in rows("sample"):
        samples[r["scene_token"]].append((r["timestamp"], r["token"]))
    scan = {
        r["ego_pose_token"]: (r["sample_token"], r["timestamp"])
        for r in rows("sample_data")
        if r["is_key_frame"] and r["filename"].startswith("samples/LIDAR_TOP/")
    }
    poses = {}
    for r in rows("ego_pose"):
        if r["token"] in scan:
            s, t = scan[r["token"]]
            w, x, y, z = r["rotation"]
            poses[s] = (
                r["translation"][:2],
                math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)),
                t,
            )
    cars = {r["token"] for r in rows("category") if r["name"] == "vehicle.car"}
    instances = {r["token"] for r in rows("instance") if r["category_token"] in cars}
    objects = defaultdict(dict)
    for r in rows("sample_annotation"):
        if r["instance_token"] in instances:
            objects[r["sample_token"]][r["instance_token"]] = r["translation"][:2]

    return samples, poses, objects
