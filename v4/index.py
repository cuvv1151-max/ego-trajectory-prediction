"""Scan the keyframe archive and optionally cache a single paired example."""
import gzip
import json
import sys
import tarfile
from pathlib import Path
from collections import Counter


def index(archive, out, example=None):
    counts = Counter()
    names = set()
    partial = out.with_suffix('.partial')
    with gzip.open(archive) as stream, tarfile.open(fileobj=stream, mode='r|', bufsize=1024*1024) as tar:
        with partial.open('w') as f:
            for member in tar:
                if not member.isfile() or not member.name.startswith(('samples/CAM_', 'samples/LIDAR_TOP/')):
                    continue
                if member.name in names or member.size <= 0:
                    raise ValueError(member.name)
                names.add(member.name)
                channel = member.name.split('/')[1]
                counts[channel] += 1
                print(member.name, file=f)
                if example and member.name in example:
                    (out.parent / Path(member.name).name).write_bytes(tar.extractfile(member).read())
            while stream.read(1024*1024):
                pass
    partial.replace(out)
    print(json.dumps(counts))


if __name__ == '__main__':
    root = Path(sys.argv[2])
    example = None
    if '--example' in sys.argv:
        subset, _ = json.loads((root/'subset.json').read_text())
        example = {r['filename'] for r in subset[min(subset)]}
    index(sys.argv[1], root/'index.txt', example)
