"""Post hoc diagnostics on fixed seed-17 candidates. No future data in replay."""
import numpy as np

from src.models.bicycle import world_plan
from v3_reports.v34_full_report import write
from v3_reports.v38_draws import initial
from v3_reports.v34_rank import observed_traffic, penalties
from v3_reports.v37_adaptive import scales, r


def interpolate(d, actor, seconds):
    times, boxes = [], []
    for j, t in enumerate(d["times"][0]):
        rows = d["boxes"][d["offsets"][j]:d["offsets"][j+1]]
        found = rows[rows[:,0] == actor,1:]
        if len(found) == 1:
            times.append(t)
            boxes.append(found[0])
    k = np.searchsorted(times,seconds)
    if k < len(times) and times[k] == seconds:
        return boxes[k]
    if k == 0 or k == len(times) or times[k]-times[k-1] > .21:
        return None
    frac = (seconds-times[k-1])/(times[k]-times[k-1])
    delta = boxes[k]-boxes[k-1]
    delta[2] = np.angle(np.exp(1j*delta[2]))
    return boxes[k-1]+frac*delta


def diagnose(d, draws, area):
    ctx = initial(d)
    state = ctx.state
    ep, boxes, vel = traffic = observed_traffic(ctx,d["times"])
    _, indices = r.mpc.frame_rows(ctx.offsets,np.array([4]))
    ids = ctx.boxes[indices,0].astype(int)
    np.testing.assert_array_equal(ctx.boxes[indices,1:],boxes)
    p = r.torch.from_numpy(draws)
    gaps = r.torch.linalg.norm(p[:,None]-p[None],dim=-1).mean(-1).mean(1).numpy()
    fixed = penalties(draws[None],state[:,:3],area,traffic,"M2")[0]
    a = penalties(draws[None],state[:,:3],area,traffic,"M1")[0]
    b = fixed-a
    rows = []
    for name, keep in (("all",ids>=-np.inf),("exclude51",ids!=51),("only3",ids==3)):
        road, cars = scales(state, (ep[keep],boxes[keep],vel[keep]), "D3")
        cost = gaps + (fixed+(road.item()-1)*a+(cars.item()-1)*b)
        rows.append([name,cars.item(),cost.argmin(),cost[1],cost[10]])
    write("v38c_weights.csv","scale_source multiplier chosen cost1 cost10",rows)
    actor, = np.flatnonzero(ids==3)
    xy = world_plan(np.repeat(state[:,:3],2,axis=0),draws[[1,10]])
    delta = np.diff(xy,axis=1,prepend=np.broadcast_to(state[0,:2],(2,1,2)))
    yaw = np.where(np.linalg.norm(delta,axis=-1)>.05,np.arctan2(delta[...,1],delta[...,0]),state[0,2])
    ego = np.concatenate([xy,yaw[...,None]],axis=-1)
    audit = []
    for j, seconds in enumerate(np.arange(1,7)*.5):
        cv = boxes[actor].astype(float).copy()
        cv[:2] += vel[actor]*seconds
        log = interpolate(d,3,seconds)
        def hits(box):
            return r.mpc.overlaps(ego[:,j],box,r.mpc.LENGTH,r.mpc.WIDTH).astype(int)
        extra = ["","",""] if log is None else [np.linalg.norm(log[:2]-cv[:2]),*hits(log)]
        audit.append([seconds,*hits(cv),*extra])
    write("v38c_actor3.csv","seconds cv_hit1 cv_hit10 center_error_m logged_box_hit1 logged_box_hit10",audit)
