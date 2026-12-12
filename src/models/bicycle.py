"""Batched kinematic bicycle and tracking controller. Angles in radians."""
import numpy as np

DT = .1
WHEELBASE = 3.0
LENGTH, WIDTH, CENTER = 5.0, 2.0, 1.4


def step(state, command):
    """State columns are rear x, rear y, yaw, speed, steering and acceleration."""
    x,y,heading,v,steer,acc = state.T
    a = acc + np.clip(command[:,0]-acc,-4*DT,4*DT)
    a = np.clip(a,-5.,2.5)
    delta = steer + np.clip(command[:,1]-steer,-.55*DT,.55*DT)
    delta = np.clip(delta,-.55,.55)
    new_v = np.maximum(v+DT*a,0)
    travel = (v+new_v)*.5*DT
    turn = travel*np.tan(delta)/WHEELBASE
    mid = heading+turn/2
    return np.column_stack([x+travel*np.cos(mid),y+travel*np.sin(mid),
                            heading+turn,new_v,delta,(new_v-v)/DT])


def world_plan(pose, local):
    c,s = np.cos(pose[:,2]),np.sin(pose[:,2])
    rot = np.stack([c,-s,s,c],1).reshape(-1,2,2)
    return np.einsum("nij,ntj->nti",rot,local)+pose[:,None,:2]


def pursuit(state, plan, elapsed):
    """Track the fixed 1 s speed target and 1.5 s lookahead point until replanning."""
    x,y,yaw,v = state[:,:4].T
    c,s = np.cos(yaw),np.sin(yaw)
    target = plan[:,2]-state[:,:2]
    lat = target[:,1]*c-target[:,0]*s
    d2 = (target**2).sum(1)
    delta = np.arctan2(2*WHEELBASE*lat,np.maximum(4.,d2))
    speed_goal = np.linalg.norm(plan[:,1]-state[:,:2],axis=1)/(1.-elapsed)
    forward = ((plan[:,1]-state[:,:2])*np.column_stack([c,s])).sum(1)
    accel = 2*(np.where(forward>0,speed_goal,0)-v)/(1.-elapsed)
    return np.column_stack([accel,delta])


def intersects(ego, actors):
    """Separating-axis test, paired rear poses and [center x,y,yaw,length,width]."""
    c,s = np.cos(ego[:,2]),np.sin(ego[:,2])
    dx = actors[:,0]-ego[:,0]-CENTER*c
    dy = actors[:,1]-ego[:,1]-CENTER*s
    u,v = c*dx+s*dy,c*dy-s*dx
    h = actors[:,2]-ego[:,2]
    a,b = np.cos(h),np.sin(h)
    l,w = actors[:,3]/2,actors[:,4]/2
    return ((abs(u)<=LENGTH/2+l*abs(a)+w*abs(b)) &
            (abs(v)<=WIDTH/2+l*abs(b)+w*abs(a)) &
            (abs(u*a+v*b)<=l+LENGTH/2*abs(a)+WIDTH/2*abs(b)) &
            (abs(v*a-u*b)<=w+LENGTH/2*abs(b)+WIDTH/2*abs(a)))
