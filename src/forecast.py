from dataclasses import dataclass
from itertools import product
import math
import random
import numpy as np
from scipy.optimize import linear_sum_assignment

def cheb(a,b):
    return max(abs(a[0]-b[0]),abs(a[1]-b[1]))

def stages(task):
    if task is None:
        return []
    if task.drop is None:
        return [(task.point,task.priority,True,task.release)]
    return [(task.point,task.priority,False,task.release),(task.drop,task.priority,True,task.release)]

def queues(network, starts, view):
    result=[stages(t) for t in view.current]
    free=[]
    for p,queue in zip(starts,result):
        t=0
        for target,_,_,_ in queue:
            t+=max(1,int(network.distances_to(target)[p[1],p[0]]))
            p=target
        free.append((t,p))
    pending=list(view.pending)
    for t in sorted({v[0] for v in free}):
        group=[i for i,v in enumerate(free) if v[0]==t]
        if not pending:
            break
        cost=np.array([[cheb(free[i][1],job.point)+.002*(view.tick-job.release)*-1
                        for job in pending] for i in group])
        gi,jj=linear_sum_assignment(cost)
        for k,j in zip(gi,jj):
            result[group[k]].extend(stages(pending[j]))
        used=set(jj)
        pending=[v for j,v in enumerate(pending) if j not in used]
    return result

def forecast_queues(known,view,S,D,rng):
    n=len(known)
    count=max(map(len,known),default=0)+2*(D+2)+1
    points=np.zeros((n,S,count,2),dtype=np.int16)
    prio=np.ones((n,S,count),float)
    pays=np.ones((n,S,count),bool)
    release=np.zeros((n,S,count),dtype=int)
    nominal=[]
    locations=view.public_locations
    for i,queue in enumerate(known):
        for s in range(S):
            seq=list(queue)
            ready=view.tick
            while len(seq)<count:
                if not locations:
                    seq.append(((0,0),1,True,view.tick+10_000))
                    continue
                if view.demand=="legacy":


                    seq.append((rng.choice(locations),rng.randint(1,3),True,view.tick))
                else:
                    ready+=1+int(math.log(max(1e-12,rng.random()))/math.log1p(-min(.999,view.rate)))
                    p=rng.choice(locations)
                    far=[q for q in locations if cheb(p,q)>=6]

                    q=rng.choice(far) if far else p
                    if not far:
                        ready+=D
                    priority=rng.randint(1,3)
                    seq.extend(((p,priority,False,ready),(q,priority,True,ready)))
            for k,(p,priority,paid,r) in enumerate(seq[:count]):
                points[i,s,k]=p
                prio[i,s,k]=priority
                pays[i,s,k]=paid
                release[i,s,k]=r
            if s==0:
                nominal.append(seq[:count])
    return points,prio,pays,release,nominal

def joint_samples(law,n,D,S,rng,exact=False):
    if exact:
        if n*D>12:
            raise ValueError("exact flag enumeration limited to twelve binary coordinates")
        one=list(product((0,1),repeat=n))
        mass={u:law.mass(u) for u in one}
        branches=list(product(one,repeat=D))
        flags=np.asarray(branches,dtype=bool)
        weights=np.asarray([math.prod(mass[x] for x in b) for b in branches])
        return flags.transpose(2,0,1),weights
    flags=np.asarray([[law.draw(n,rng) for _ in range(D)] for _ in range(S)],dtype=bool)
    return flags.transpose(2,0,1),np.full(S,1/S)

def route_menus(network,starts,nominal,D,view):
    menus=[]
    for i,start in enumerate(starts):
        jobs=nominal[i]
        fields={}
        def dist(p,goal):
            if goal not in fields:
                fields[goal]=network.distances_to(goal)
            return int(fields[goal][p[1],p[0]])
        def rank(p,index):
            goal=jobs[index][0]
            d=dist(p,goal)
            after=jobs[min(index+1,len(jobs)-1)][0]

            return (d,cheb(p,after) if d<=1 else 0,
                    (p[0]-goal[0])**2+(p[1]-goal[1])**2,p)
        def extend(first,wait_second=False):
            path=[start,first]
            idx=int(dist(first,jobs[0][0])==0 and jobs[0][3]<=view.tick)
            for h in range(1,D):
                p=path[-1]
                if wait_second and h==1:
                    q=p
                else:
                    q=min((p,*network.successors(p)),key=lambda v:rank(v,idx))
                path.append(q)
                if dist(q,jobs[idx][0])==0 and jobs[idx][3]<=view.tick+h:
                    idx+=1
            return tuple(path)
        neighbors=network.successors(start)
        ranked=sorted(neighbors,key=lambda p:rank(p,0))


        goal=jobs[0][0]
        standard=sorted(neighbors,key=lambda p:(dist(p,goal),
                    (p[0]-goal[0])**2+(p[1]-goal[1])**2,p))[:3]
        firsts=list(dict.fromkeys([start]+ranked+standard))
        paths=[(start,)*(D+1)]
        paths.extend(extend(q) for q in firsts)
        if D>=2 and ranked:
            paths.append(extend(ranked[0],True))
        menus.append(tuple(dict.fromkeys(paths)))
    return menus

def close_sweep(dx,dy,vx,vy):
    before=16*(dx*dx+dy*dy)-9
    after=16*((dx+vx)**2+(dy+vy)**2)-9
    dot=dx*vx+dy*vy
    vv=vx*vx+vy*vy
    return (before<0)|(after<0)|((dot<0)&(-dot<vv)&(before*vv<16*dot*dot))

@dataclass
class Branches:
    menus: list
    xy: np.ndarray
    earned: np.ndarray
    terminal: np.ndarray
    weights: np.ndarray
    flags: np.ndarray

def branches(network,starts,view,law,depth=3,samples=6,exact=False,fixed_menus=None,
             deterministic_jobs=False):
    D=min(depth,view.remaining)
    n=len(starts)

    seed=321667+view.tick*1777+sum((i+1)*(37*p[0]+p[1]) for i,p in enumerate(starts))
    rng=random.Random(seed)
    flags,weights=joint_samples(law,n,D,samples,rng,exact)
    S=len(weights)
    known=queues(network,starts,view)
    count=1 if deterministic_jobs else S
    goals,priority,pays,release,nominal=forecast_queues(known,view,count,D,rng)
    if deterministic_jobs:
        goals,priority,pays,release=[np.repeat(a,S,axis=1) for a in (goals,priority,pays,release)]
    menus=fixed_menus or route_menus(network,starts,nominal,D,view)
    K=max(map(len,menus))
    paths=np.array([list(row)+[row[0]]*(K-len(row)) for row in menus],dtype=np.int16)
    agents=np.arange(n)[:,None,None]
    candidates=np.arange(K)[None,:,None]
    scen=np.arange(S)[None,None,:]
    shape=(n,K,S)
    path_idx=np.zeros(shape,dtype=np.int16)
    job_idx=np.zeros(shape,dtype=np.int16)
    positions=np.broadcast_to(paths[:,:,None,0,:],(*shape,2)).copy()
    xy=[positions]
    earned=[]
    for h in range(D):
        proposed=paths[agents,candidates,path_idx+1]
        hover=(proposed==positions).all(axis=-1)
        path_idx+=(hover|flags[:,None,:,h])
        prev=positions
        positions=paths[agents,candidates,path_idx]
        xy.append(positions)
        target=goals[agents,scen,job_idx]
        gap=positions-target
        available=release[agents,scen,job_idx]<=view.tick+h
        served=((gap*gap).sum(axis=-1)<=1)&available
        age=np.clip(view.tick+h-release[agents,scen,job_idx],0,30)
        priority_now=priority[agents,scen,job_idx]

        line=(served*pays[agents,scen,job_idx]*(1+.035*(priority_now-1))
              -.0015*available*(~served)*(1+age/10)*priority_now
              -.001*(prev!=positions).any(axis=-1))
        earned.append(line)
        job_idx+=served
    remaining=view.remaining-D
    target=goals[agents,scen,job_idx]
    diff=abs(positions-target)

    leg=np.maximum(0,diff.max(axis=-1)-1)+(diff.min(axis=-1)>0)*.35
    until=np.maximum(0,release[agents,scen,job_idx]-(view.tick+D))
    delay=np.maximum(1.,leg/(1-np.array([law.threshold(i) for i in range(n)])[:,None,None]/100))
    pickup=~pays[agents,scen,job_idx]
    next_pt=goals[agents,scen,job_idx+1]
    following=np.maximum(1.,abs(target-next_pt).max(axis=-1)-1)
    eta=until+delay+pickup*following
    rate=.77 if view.demand=="legacy" else min(view.rate,1/8)

    first=np.clip(remaining-eta+1,0,1)*(1+.035*(priority[agents,scen,job_idx]-1))
    terminal=first+rate*np.maximum(0,remaining-eta)
    return Branches(menus,np.stack(xy,axis=-2),np.stack(earned,axis=-1),terminal,weights,flags)
