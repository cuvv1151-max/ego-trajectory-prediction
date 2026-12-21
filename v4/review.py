"""Offline review page for a single Qwen run. Missing predictions stay blank."""
import base64
import json
from html import escape
from pathlib import Path
from vlm import FIELDS, parse, digest


def review(root):
    tasks = json.loads((root/'tasks.json').read_text())
    records = {}
    settings = None
    for path in (root/'predictions').glob('*.json'):
        rec = json.loads(path.read_text(encoding='utf8'))
        if rec['input'] not in tasks:
            continue
        if settings is not None and settings != rec['settings']:
            raise ValueError('Separate model runs before reviewing')
        settings = rec['settings']
        if parse(rec['raw']) != rec['result']:
            raise ValueError('Result does not match raw output')
        records[rec['input']['image']] = rec['result']
    labels = ['机动车','行人','骑行者','让行标志','临时路障','湿路面','镜头遮挡']
    states = {'visible':'可见','not_seen':'未观察到','uncertain':'不确定'}
    page = ['''<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width">
    <title>V4.3 场景复核</title><style>
    body{font:16px system-ui;background:#101924;color:#eef5ff;max-width:1140px;margin:auto;padding:20px}
    article{display:grid;grid-template-columns:56% auto;gap:20px;padding:20px 0;border-top:1px solid #344353}
    img{width:100%}b{color:#5fe6cd}small{color:#afbdcc}span{display:inline-block;margin:3px;padding:6px;background:#203042}
    .visible{color:#68edd0}.uncertain{color:#ffd476}@media(max-width:720px){article{display:block}}
    </style><b>nuScenes　/　V4.3</b><h1>相机画面与语义复核</h1>''']
    page.append(f'<p>已生成 {len(records)} / {len(tasks)} 张 · 未观察到不代表不存在 · 单帧结果仅用于离线分析</p>')
    if settings:
        page.append(escape(settings['model']))
    for task in sorted(tasks,key=lambda t:(t['camera']!='CAM_FRONT', t['frame'])):
        image = (root/task['image']).read_bytes()
        if digest(image)!=task['sha256']:
            raise ValueError(task['image'])
        page.append('<article><img loading="lazy" src="data:image/jpeg;base64,'+base64.b64encode(image).decode()+'"><div>')
        page.append(f"<b>{escape(task['scene'])} · {task['frame']} / {escape(task['camera'])}</b><p>")
        record = records.get(task['image'])
        if record:
            for k,label in zip(FIELDS,labels):
                value = record[k]
                page.append(f'<span class="{value}">{label} · {states[value]}</span>')
            page.append('<p>'+escape(record['evidence'])+'</p>')
        else:
            page.append('尚无有效模型输出')
        page.append('<p><small>'+escape(task['token'])+'</small></div></article>')
    (root/'review.html').write_text(''.join(page),encoding='utf8')


if __name__ == '__main__':
    review(Path(__file__).resolve().parent)
