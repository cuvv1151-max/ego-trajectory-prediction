"""Stage only the six official metadata tables in private scratch storage."""
import sys
import shutil
import tarfile
from pathlib import Path


def stage(archive, out):
    wanted = {'v1.0-trainval/' + x + '.json' for x in
              ('sample_data','sample','ego_pose','sensor','calibrated_sensor','scene')}
    out.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, 'r|*', bufsize=1024*1024) as tar:
        for m in tar:
            if m.name in wanted and m.isfile():
                print(m.name, m.size, flush=True)
                with (out / Path(m.name).name).open('xb') as f:
                    shutil.copyfileobj(tar.extractfile(m), f, 1024*1024)
                wanted.remove(m.name)
            if not wanted:
                return
    raise ValueError(wanted)


if __name__ == '__main__':
    stage(sys.argv[1], Path(sys.argv[2]))
