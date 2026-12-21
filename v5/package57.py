"""Package only the images, manifest and inference code."""
import json
import shutil
import zipfile
from pathlib import Path
from v5.prepare57 import KIT, OUT


def main():
    tasks = json.loads((KIT/'tasks.json').read_text())
    assert len(tasks)==72 and len({t['image'] for t in tasks})==72
    shutil.copyfile(Path(__file__).with_name('ground57.py'),KIT/'ground57.py')
    with zipfile.ZipFile(OUT/'v57_gpu.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in ['ground57.py','tasks.json']+[t['image'] for t in tasks]:
            z.write(KIT/f,f)
    with zipfile.ZipFile(OUT/'v57_gpu.zip') as z:
        if len(z.namelist())!=74 or z.testzip():
            raise ValueError('Invalid archive')


if __name__=='__main__':
    main()
