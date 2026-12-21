"""Stream official flat nuScenes tables. Cache only entries in the local part."""
import json
import sys
from pathlib import Path


def rows(path):
    # Each official record is a flat object (fields may include arrays).
    decoder = json.JSONDecoder()
    with path.open(encoding='utf8') as f:
        tail = ''
        while True:
            block = f.read(1 << 20)
            buf = tail + block
            pos = 0
            while pos < len(buf):
                if buf[pos] in ' \r\n\t,[]':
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


def subset(root):
    meta = root / 'meta'
    # Use the LiDAR membership to find every expected camera, even if missing.
    lidar = {s for s in (root/'index.txt').read_text().splitlines()
             if s.startswith('samples/LIDAR_TOP/')}
    by_sample = {}
    for row in rows(meta/'sample_data.json'):
        if row['is_key_frame'] and row['filename'].startswith(('samples/CAM_', 'samples/LIDAR_TOP/')):
            by_sample.setdefault(row['sample_token'], []).append(row)
    selected = {k:v for k,v in by_sample.items() if any(r['filename'] in lidar for r in v)}
    print('samples', len(selected), flush=True)
    tokens = {r['ego_pose_token'] for v in selected.values() for r in v}
    poses = {p['token']:p for p in rows(meta/'ego_pose.json') if p['token'] in tokens}
    (root/'subset.json').write_text(json.dumps([selected,poses]))
    print('poses', len(poses))


if __name__ == '__main__':
    subset(Path(sys.argv[1]))

