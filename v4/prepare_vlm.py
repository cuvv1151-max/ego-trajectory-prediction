"""Build a private subset from the exact V4.2 frame ordering."""
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

from PIL import Image, ImageDraw

from v4.audit import CAMS


def prepare(root=Path('artifacts')):
    out = root/'v43'
    kit = out/'pilot'
    (kit/'images').mkdir(exist_ok=True, parents=True)
    rows = {r['sample_token']:r for r in map(json.loads,(root/'v41/manifest.jsonl').read_text().splitlines())}
    frames = json.loads((root/'v42/v42.json').read_text())
    sheet = Image.new('RGB',(1280, 384*((len(frames)+1)//2)))
    tasks = []
    for i,f in enumerate(frames):
        row = rows[f['token']]
        if f['lidar_us'] != row['lidar_us']:
            raise ValueError('Timestamp mismatch')
        for channel in CAMS:
            name = Path(row['files'][channel]).name
            src = root/'v42/cache'/name
            dest = kit/'images'/name
            with Image.open(src) as im:
                im.load()
                if channel == 'CAM_FRONT':
                    x,y = i%2*640,i//2*384
                    sheet.paste(im.resize((640,360)),(x,y+24))
                    ImageDraw.Draw(sheet).text((x+10,y+5),f'{i+1}   {channel}   +{(f["lidar_us"]-frames[0]["lidar_us"])/1e6:.2f}s')
            shutil.copyfile(src,dest)
            tasks.append(dict(scene=row['scene'],frame=i+1,token=f['token'],camera=channel,
                              camera_us=row['lidar_us']+row['camera_minus_lidar_us'][channel],
                              image='images/'+name,sha256=hashlib.sha256(dest.read_bytes()).hexdigest()))
    sheet.save(out/'front.jpg',quality=95)
    (kit/'tasks.json').write_text(json.dumps(tasks,indent=2))
    print(len(tasks),'images')
    return kit


if __name__ == '__main__':
    kit = prepare()
    shutil.copyfile(Path(__file__).with_name('vlm.py'), kit/'vlm.py')
    shutil.copyfile(Path(__file__).with_name('review.py'), kit/'review.py')
    files = [kit/'vlm.py',kit/'tasks.json',kit/'review.py']
    files += [kit/r['image'] for r in json.loads((kit/'tasks.json').read_text())]
    with zipfile.ZipFile(kit.parent/'v43_pilot.zip','w',zipfile.ZIP_DEFLATED) as out:
        for path in files:
            out.write(path,path.relative_to(kit).as_posix())
