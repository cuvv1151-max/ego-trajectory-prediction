"""Metric bird's-eye view with separate recorded, simulated and planned paths."""
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from matplotlib import get_data_path

from src.models.bicycle import CENTER, LENGTH, WIDTH

BG, CARD, ROAD, EDGE = "#0A111F", "#121F33", "#253851", "#425970"
WHITE, MUTED, MINT, GOLD, PINK, BLUE = "#F0F5FF", "#ABBDD3", "#40E5CA", "#FFC667", "#FF899B", "#85AEFF"
S = 2
W, H = 1280, 720


@lru_cache(None)
def font(size, bold):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(Path(get_data_path()) / "fonts/ttf" / name), size*S)


def text(draw, x, y, label, size=16, color=WHITE, bold=False, anchor="lm"):
    draw.text((x*S, y*S), label, font=font(size, bold), fill=color, anchor=anchor)


def line(draw, pts, color, width=2):
    if len(pts) > 1:
        draw.line([tuple(p) for p in np.asarray(pts)*S], fill=color, width=round(width*S), joint="curve")


def dot(draw, x, y, color, radius=4):
    draw.ellipse(tuple(np.array([x-radius, y-radius, x+radius, y+radius])*S), fill=color)


def rot(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]])


def project(points, origin):
    """Local metres, forward to the right and slightly up on screen."""
    xy = (np.asarray(points)[..., :2] - origin[:2]) @ rot(origin[2] - .22)
    return xy * [24, -24] + [200, 224]


def car(draw, origin, pose, length, width, color, solid=True):
    x, y, yaw = pose[:3]
    def shape(coords):
        local = np.array(coords) * [length, width]
        return [tuple(p) for p in S*project(local @ rot(-yaw) + [x, y], origin)]
    body = shape([(-.5,-.47),(.37,-.47),(.5,-.35),(.5,.35),(.37,.47),(-.5,.47)])
    draw.polygon(body, fill=color if solid else None, outline=color, width=2*S)
    if solid:
        draw.polygon(shape([(-.33,-.36),(.18,-.36),(.31,-.28),(.31,.28),(.18,.36),(-.33,.36)]),fill=BG)
        draw.polygon(shape([(-.20,-.29),(.10,-.29),(.10,.29),(-.20,.29)]),fill=color)
    draw.line(shape([(.33,-.23),(.42,0),(.33,.23)]),fill=BG if solid else color,width=2*S)


def ego_center(pose):
    return pose[:3] + CENTER*np.array([np.cos(pose[2]), np.sin(pose[2]), 0])


def map_layer(d):
    img = Image.new("RGB", (794*S, 366*S), "#122337")
    a = ImageDraw.Draw(img)
    origin = d["poses"][4]
    lanes = [project(d[k], origin) for k in d if k.startswith("lane_")]
    for pts in lanes:
        a.polygon([tuple(p) for p in pts*S], fill=ROAD)
    for pts in lanes:
        line(a, pts, EDGE, 1.5)
    for k in d:
        if k.startswith("line_"):
            pts = project(d[k], origin)
            arc = np.r_[0, np.linalg.norm(np.diff(pts, axis=0), axis=1).cumsum()]
            for x in np.arange(0, arc[-1], 23):
                segment = np.array([np.interp([x, x+10], arc, v) for v in pts.T]).T
                line(a, segment, "#698098", 1)
    return img


def tick_info(d, tick):
    j = min(tick//5, 11)
    # Log boxes are indexed by the same replay frames as the controller.
    offsets = d["offsets"]
    boxes = d["boxes"][offsets[4+tick]:offsets[5+tick]]
    lead = d["leads"][j]
    key = None
    if lead[0]:
        pose = d["trace"][5*j]
        source = d["boxes"][offsets[4+5*j]:offsets[5+5*j]]
        local = (source[:, 1:3]-pose[:2]) @ rot(pose[2])
        idx = np.linalg.norm(local-lead[1:], axis=1).argmin()
        np.testing.assert_allclose(local[idx], lead[1:], atol=1e-5)
        key = source[idx, 0]
    return j, boxes, key


def scene(layer, d, tick):
    img = layer.copy()
    a = ImageDraw.Draw(img)
    origin = d["poses"][4]
    j, boxes, key = tick_info(d, tick)
    for row in boxes:
        car(a, origin, row[1:4], row[4], row[5], GOLD if row[0] == key else "#71879F")
    b = d["base"][tick]
    t = d["trace"][tick]
    car(a, origin, ego_center(b), LENGTH, WIDTH, PINK, False)
    car(a, origin, ego_center(t), LENGTH, WIDTH, MINT)
    line(a, project(d["poses"][:5], origin), BLUE, 5)
    for pos in project(d["poses"][:5], origin):
        dot(a, *pos, BLUE, 4)
    truth = project(d["poses"][4:], origin)
    line(a, truth, WHITE, 2)
    for p in truth[::5]:
        dot(a, *p, WHITE, 3)
    line(a, project(d["trace"][:tick+1], origin), MINT, 4)
    plan = project(np.vstack([d["trace"][5*j,:2], d["plans"][j]]), origin)
    line(a, plan, BLUE, 2)
    for p in plan[1:]:
        dot(a, *p, BLUE, 4)
    for p, c in [(project(b,origin), PINK), (project(t,origin), MINT), (truth[tick], WHITE)]:
        dot(a, *p, BG, 7)
        dot(a, *p, c, 4.5)
    a.rounded_rectangle((14*S,14*S,186*S,46*S),radius=6*S,fill=BG)
    text(a, 26, 30, "BOSTON   /   DEV", 15, WHITE, True)
    a.rounded_rectangle((631*S,307*S,781*S,355*S),radius=6*S,fill=BG)
    line(a, [(646,341),(766,341)], WHITE, 2)
    for x in (646,766):
        line(a, [(x,336),(x,346)],WHITE)
    text(a,706,322,"5 m",14,WHITE,True,"mm")
    return img


def frame(d, layer, tick):
    img = Image.new("RGB", (W*S,H*S), BG)
    a = ImageDraw.Draw(img)
    def card(x,y,w,h):
        a.rounded_rectangle((x*S,y*S,(x+w)*S,(y+h)*S),radius=14*S,fill=CARD)
    text(a,32,36,"Starting from rest",32,WHITE,True)
    text(a,34,74,f"nuPlan   /   {d['token']}   /   Seed {d['seed']}   /   Nonreactive replay",16,MUTED)
    text(a,1246,42,f"{tick/10:04.1f}   /   6.0 s",24,WHITE,True,"rm")
    line(a,[(864,74),(1246,74)],EDGE,4)
    line(a,[(864,74),(864+382*tick/60,74)],MINT,4)
    img.paste(scene(layer,d,tick),(32*S,100*S))
    for x,name,c in [(38,"Logged ego",WHITE),(192,"Weighted",MINT),(326,"Base",PINK),
                     (421,"Lead candidate",GOLD),(615,"History / 3 s plan",BLUE)]:
        dot(a,x,490,c,5)
        text(a,x+13,490,name,15)
    card(32,515,794,181)
    text(a,54,542,"Distance from start",18,WHITE,True)
    text(a,800,542,"REAR AXLE   /   m",14,MUTED,True,"rm")
    paths = [np.linalg.norm(p[:,:2]-d["poses"][4,:2], axis=1)
             for p in (d["poses"][4:],d["base"],d["trace"])]
    top = max(2, int(np.ceil(np.max(paths)/2))*2)
    for v in (0,top//2,top):
        y = 657-87*v/top
        line(a,[(91,y),(796,y)],EDGE,1)
        text(a,77,y,str(v),14,MUTED,False,"rm")
    for sec in range(7):
        text(a,91+117.5*sec,677,f"{sec} s",13,MUTED,False,"mm")
    xx = 91+np.arange(61)*11.75
    line(a,[(xx[tick],562),(xx[tick],662)],MUTED,1)
    for v,c in zip(paths,[WHITE,PINK,MINT]):
        xvalues = 91+d["times"][4:]*117.5 if c==WHITE else xx
        pts = np.c_[xvalues,657-87*v/top]
        line(a,pts if c==WHITE else pts[:tick+1],c,3)
        dot(a,*pts[tick],c,5)
    card(848,100,400,166)
    j = min(tick//5,11)
    gate = d["active"][j]
    text(a,872,130,"Start gate",19,WHITE,True)
    text(a,1222,130,"OPEN" if gate else "CLOSED",16,MINT if gate else MUTED,True,"rm")
    for k in range(12):
        x=872+k*29.5
        a.rounded_rectangle((x*S,154*S,(x+24)*S,165*S),radius=2*S,
                            fill=(MINT if d["active"][k] else EDGE) if k<=j else BG)
    lead = d["leads"][j]
    for y,label,value,c in [(197,"Lead offset at replan",f"{lead[1]:.1f} m" if lead[0] else "None",GOLD),
                            (235,"Simulated ego speed",f"{d['trace'][tick,3]:.2f} m/s",MINT)]:
        text(a,872,y,label,16,MUTED)
        text(a,1222,y,value,18,c,True,"rm")
    card(848,282,400,224)
    text(a,872,312,"Four student candidates",19,WHITE,True)
    text(a,872,341,"Initial forecast   /   forward position (m)",15,MUTED)
    ys = np.column_stack([np.zeros(4),d["candidates"][:,:,0]])
    lo,hi = np.floor(ys.min()),max(1,np.ceil(ys.max()))
    for v in (lo,hi):
        y=464-93*(v-lo)/(hi-lo)
        line(a,[(907,y),(1180,y)],EDGE,1)
        text(a,895,y,f"{v:.0f}",14,MUTED,False,"rm")
    labels = 464-93*(ys[:, -1]-lo)/(hi-lo)
    order = np.argsort(labels)
    for index, k in enumerate(order):
        lower = labels[order[index-1]]+17 if index else 371
        labels[k] = np.clip(labels[k], lower, 464-(3-index)*17)
    for k, (v,c) in enumerate(zip(ys,[BLUE,"#C599FD","#70CFEF","#F9AE72"])):
        pts=np.c_[np.linspace(907,1180,7),464-93*(v-lo)/(hi-lo)]
        line(a,pts,c,2.5)
        dot(a,*pts[-1],c,4)
        text(a,1192,labels[k],f"{v[-1]:.1f}",13,c,True)
    for i in range(4):
        text(a,907+i*91,486,f"{i} s",13,MUTED,False,"mm")
    card(848,522,400,174)
    text(a,872,552,"6 s mean position error",19,WHITE,True)
    text(a,872,580,"Full clip   /   lower is better",15,MUTED)
    for i,(label,c) in enumerate([("Base gate",PINK),("Weighted expert",MINT)]):
        text(a,872,619+i*42,label,17,c,True)
        text(a,1222,619+i*42,f"{d['errors'][i]:.2f} m",22,c,True,"rm")
    return img.resize((W,H),Image.Resampling.LANCZOS)


def render(d, out):
    import cv2
    out.mkdir(exist_ok=True, parents=True)
    layer = map_layer(d)
    video = cv2.VideoWriter(str(out/"boston.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (W,H))
    if not video.isOpened():
        raise RuntimeError("OpenCV requires MP4 video support")
    frames = []
    try:
        for tick in range(61):
            img = frame(d,layer,tick)
            video.write(cv2.cvtColor(np.asarray(img),cv2.COLOR_RGB2BGR))
            frames.append(img.resize((960,540),Image.Resampling.LANCZOS))
    finally:
        video.release()
    # Share a palette so static panels keep the same colors throughout the GIF.
    swatch = Image.new("RGB", (960, 540))
    for i in range(4):
        swatch.paste(frames[i*20].resize((480,270)), (480*(i%2),270*(i//2)))
    palette = swatch.quantize(192)
    frames = [im.quantize(palette=palette, dither=Image.Dither.NONE) for im in frames]
    frames[0].save(out/"boston.gif",save_all=True,append_images=frames[1:],
                   duration=[100]*60+[1200],loop=0,optimize=True)
    print("Saved replay to",out)
