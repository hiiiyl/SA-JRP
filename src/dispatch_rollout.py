from functools import lru_cache
import random
import numpy as np
from numba import njit
from forecast import cheb
from geometry import interaction
from model import SCALE
from reference import TRACKING_MOVES, _goal_distance_map

@lru_cache(maxsize=6)
def graph_arrays(shape,raw):
    mask=np.frombuffer(raw,dtype=bool).reshape(shape)
    h,w=shape
    yy,xx=np.indices(shape)
    neighbors=np.full((h*w,9),-1,dtype=np.int32)
    for m,(dx,dy) in enumerate(TRACKING_MOVES):
        y,x=yy+dy,xx+dx
        ok=(y>=0)&(y<h)&(x>=0)&(x<w)&~mask
        a,b=yy[ok],xx[ok]
        c,d=y[ok],x[ok]
        clear=~mask[c,d]
        if dx and dy:
            clear &= ~mask[c,b]&~mask[a,d]
        neighbors[a[clear]*w+b[clear],m]=c[clear]*w+d[clear]
    codes=np.zeros((5,5,9,9),dtype=np.int16)
    for dx in range(-2,3):
        for dy in range(-2,3):
            for m,a in enumerate(TRACKING_MOVES):
                for o,b in enumerate(TRACKING_MOVES):
                    hard,maskbits=interaction((dx,dy),(dx+a[0],dy+a[1]),(0,0),b)
                    codes[dx+2,dy+2,m,o]=maskbits+16*hard
    return neighbors,codes

@njit(cache=True)
def match(cost,n,m):

    if not n or not m:
        return np.full(n,-1,np.int32)
    transposed=n>m
    a=cost.T if transposed else cost
    nr,nc=(m,n) if transposed else (n,m)
    u=np.zeros(nr+1)
    v=np.zeros(nc+1)
    owner=np.zeros(nc+1,np.int32)
    prev=np.zeros(nc+1,np.int32)
    for i in range(1,nr+1):
        owner[0]=i
        j=0
        slack=np.full(nc+1,1.e12)
        seen=np.zeros(nc+1,np.bool_)
        while True:
            seen[j]=True
            k=owner[j]
            delta=1.e12
            pick=0
            for h in range(1,nc+1):
                if not seen[h]:
                    value=a[k-1,h-1]-u[k]-v[h]
                    if value<slack[h]:
                        slack[h]=value
                        prev[h]=j
                    if slack[h]<delta:
                        delta=slack[h]
                        pick=h
            for h in range(nc+1):
                if seen[h]:
                    u[owner[h]]+=delta
                    v[h]-=delta
                else:
                    slack[h]-=delta
            j=pick
            if owner[j]==0:
                break
        while j:
            k=prev[j]
            owner[j]=owner[k]
            j=k
    out=np.full(n,-1,np.int32)
    for j in range(1,nc+1):
        if owner[j]:
            if transposed:
                out[j-1]=owner[j]-1
            else:
                out[owner[j]-1]=j-1
    return out

@njit(cache=True)
def assign(agents,state,gid,release,p,clock,dist):
    idle=np.where(agents<0)[0]
    pending=np.where((state==1)&(release<=clock))[0]
    if not len(idle) or not len(pending):
        return
    costs=np.empty((len(idle),len(pending)),np.int32)
    for x,i in enumerate(idle):
        for y,j in enumerate(pending):
            costs[x,y]=dist[gid[j],p[i]]
    result=match(costs,len(idle),len(pending))
    for x,y in enumerate(result):
        if y>=0:
            j=pending[y]
            state[j]=2
            agents[idle[x]]=j

@njit(cache=True)
def fleet_value(p,agents,gid,second,priority,dist,points,w,remaining,rate,speeds):
    score=0.
    for i,job in enumerate(agents):
        if job<0:

            score+=rate*max(0.,remaining-1/max(.01,rate))
            continue
        g=gid[job]
        eta=max(1.,dist[g,p[i]]/speeds[i])
        if second[job]>=0:
            eta+=max(1.,dist[second[job],points[g]]-1)/speeds[i]
        credit=1+.035*(priority[job]-1)
        score+=credit*min(1.,max(0.,remaining-eta+1))+rate*max(0.,remaining-eta)
    return score

@njit(cache=True)
def next_moves(p,agents,gid,dist,zero_dist,paths,picks,depth,adj,codes,w,priorities,tick):

    n=len(p)
    move=np.zeros(n,np.int32)
    ordering=np.empty(n,np.float64)
    for i,job in enumerate(agents):
        ordering[i]=(0 if job<0 else 2+priorities[job]*.03)+((i+tick)%n)*.0001
    for i in np.argsort(-ordering):
        job=agents[i]
        if job<0:
            continue
        g=gid[job]
        waypoint=paths[i,picks[i],depth+1]
        best=1.e12
        for m in range(9):
            q=adj[p[i],m]
            if q<0:
                continue

            geo=dist[g,q]
            follow=max(abs(q%w-waypoint%w),abs(q//w-waypoint//w))
            penalty=geo*10+follow*.22+zero_dist[g,q]*.12+(m!=0)*.025
            if penalty>=best:
                continue
            ok=True
            if m!=0:
                for j in range(n):
                    if i==j:
                        continue
                    dx=p[i]%w-p[j]%w
                    dy=p[i]//w-p[j]//w
                    if abs(dx)<=2 and abs(dy)<=2 and codes[dx+2,dy+2,m,move[j]]!=0:
                        ok=False
                        break
            if ok:
                best=penalty
                move[i]=m
    return move

@njit(cache=True)
def walk(picks,paths,starts,adj,codes,w,dist,zero_dist,points,base_ids,base_status,
         targets,second_targets,releases,priorities,next_release,flags,weights,
         remaining,tick,legacy,rate,speeds,absorb,precise_root,risk,tail_enabled):
    n,S,D=flags.shape
    total=0.
    surviving_mass=0.
    for s in range(S):
        pos=starts.copy()
        agents=base_ids.copy()
        state=base_status.copy()
        gid=targets[s].copy()
        drops=second_targets[s].copy()
        release=releases[s].copy()
        prio=priorities[s]
        cursor=next_release
        earned=0.
        died=False
        for h in range(D):
            if h:
                assign(agents,state,gid,release,pos,tick+h,zero_dist)
                move=next_moves(pos,agents,gid,dist,zero_dist,paths,picks,h,adj,codes,w,prio,tick+h)
            else:
                move=np.zeros(n,np.int32)
                for i in range(n):
                    q=paths[i,picks[i],1]
                    for m in range(9):
                        if adj[pos[i],m]==q:
                            move[i]=m
                            break
            nxt=pos.copy()
            for i in range(n):
                if flags[i,s,h]:
                    nxt[i]=adj[pos[i],move[i]]
            if absorb:
                for i in range(n):
                    for j in range(i):
                        dx=pos[i]%w-pos[j]%w
                        dy=pos[i]//w-pos[j]//w
                        if abs(dx)<=2 and abs(dy)<=2:
                            code=codes[dx+2,dy+2,move[i],move[j]]
                            bit=2*int(flags[i,s,h])+int(flags[j,s,h])
                            if (code & (1<<bit))!=0:
                                died=True
                                break
                    if died:
                        break
            if died:
                break
            if h==0:
                surviving_mass+=weights[s]
            for i,job in enumerate(agents):
                earned-=.001*(nxt[i]!=pos[i])
                if job<0:
                    continue
                if dist[gid[job],nxt[i]]==0:
                    if drops[job]>=0:
                        gid[job]=drops[job]
                        drops[job]=-1
                    else:
                        earned+=1+.035*(prio[job]-1)
                        agents[i]=-1
                        state[job]=3
                        if legacy and cursor<len(state):
                            state[cursor]=1
                            release[cursor]=tick+h+1
                            cursor+=1
                else:
                    earned-=.0015*(1+min(30,tick+h-release[job])/10)*prio[job]
            pos=nxt
        if not died and remaining>D and tail_enabled:
            assign(agents,state,gid,release,pos,tick+D,zero_dist)
            earned+=fleet_value(pos,agents,gid,drops,prio,dist,points,w,remaining-D,rate,speeds)
        total+=weights[s]*earned
    if absorb and not precise_root:
        return (1-risk/SCALE)*total/surviving_mass if surviving_mass else 0.
    return total

@njit(cache=True)
def evaluate_batch(options,risks,paths,starts,adj,codes,w,dist,zero_dist,points,
                   base_ids,base_status,targets,second,releases,priorities,cursor,
                   flags,weights,remaining,tick,legacy,rate,speeds,absorb,precise,tail):
    out=np.empty(len(options),np.float64)
    for k,p in enumerate(options):
        out[k]=walk(p,paths,starts,adj,codes,w,dist,zero_dist,points,base_ids,base_status,
                    targets,second,releases,priorities,cursor,flags,weights,remaining,tick,
                    legacy,rate,speeds,absorb,precise,risks[k],tail)
    return out

class DispatchModel:
    def __init__(self,net,starts,view,law,menus,flags,weights,deterministic=False):
        n,S,D=flags.shape
        w=net.mask.shape[1]
        adj,codes=graph_arrays(net.mask.shape,net.key)
        idx=lambda p:p[1]*w+p[0]
        K=max(map(len,menus))
        paths=np.array([[[idx(p) for p in path] for path in list(m)+[m[0]]*(K-len(m))]
                        for m in menus],np.int32)
        tasks=[t for t in view.current if t]+list(view.pending)
        lookup={t.key:i for i,t in enumerate(tasks)}
        agents=np.array([lookup[t.key] if t else -1 for t in view.current],np.int32)
        count=len(tasks)+n*(D+1)
        state=np.zeros(count,np.int32)
        state[:len(tasks)]=1
        state[agents[agents>=0]]=2
        if view.demand!="legacy":
            state[len(tasks):]=1
        target=np.zeros((S,count),np.int32)
        second=np.full((S,count),-1,np.int32)
        releases=np.full((S,count),1000000,np.int32)
        priority=np.ones((S,count),np.int32)
        points=[]
        indexes={}
        def at(p):
            if p not in indexes:
                indexes[p]=len(points)
                points.append(p)
            return indexes[p]
        for k,t in enumerate(tasks):
            target[:,k]=at(t.point)
            second[:,k]=at(t.drop) if t.drop else -1
            priority[:,k]=t.priority
            releases[:,k]=t.release
        public=sorted(set(view.public_locations)|set(starts))


        locations=sorted(set(public)|{q for p in public for q in net.successors(p)})
        legacy=view.demand=="legacy"
        rng=random.Random(48271+view.tick+sum(idx(p)*(i+1) for i,p in enumerate(starts)))


        possible=rng.sample(locations,min(len(locations),max(12,n)))
        for s in range(1 if deterministic else S):
            for j in range(count-len(tasks)):
                k=j+len(tasks)
                p=rng.choice(possible)
                target[s,k]=at(p)
                priority[s,k]=rng.randint(1,3)
                if not legacy:
                    far=[q for q in possible if cheb(q,p)>=6]
                    if far and rng.random()<view.rate:
                        second[s,k]=at(rng.choice(far))
                        releases[s,k]=view.tick+1+j//n
        if deterministic:
            for a in (target,second,releases,priority):
                a[1:]=a[0]
        points=points or [starts[0]]
        dist=np.stack([np.minimum(10000,net.distances_to(p)).ravel() for p in points]).astype(np.int16)
        zero=np.stack([np.minimum(10000,_goal_distance_map(net.mask.shape,net.key,p,0.)).ravel()
                       for p in points]).astype(np.int16)
        self.args=(paths,np.array(list(map(idx,starts)),np.int32),adj,codes,w,dist,zero,
                   np.array(list(map(idx,points)),np.int32),agents,state,target,second,releases,priority,
                   len(tasks),np.ascontiguousarray(flags),weights,view.remaining,view.tick,legacy,
                   .78 if legacy else min(view.rate,.115),np.array([1-law.threshold(i)/100 for i in range(n)]))
