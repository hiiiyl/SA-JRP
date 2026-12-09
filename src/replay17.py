from collections import Counter, deque
import numpy as np

def outcomes(row):
    h = row["design"]["steps"]
    releases = row["release_counts"]
    if len(releases) != h or any(x < 0 for x in releases):
        raise ValueError("scheduled release counts missing or negative")
    eligible = sum(releases[:max(0,h-29)])
    finishes = row["finishes"]
    if any(not 0 <= release < end <= h for end,release,_,_ in finishes):
        raise ValueError("impossible completion clock")
    if any(count > releases[release] for release,count in Counter(f[1] for f in finishes).items()):
        raise ValueError("more completions than orders at the recorded release")
    ontime = sum((end-release <= 30 and release+30 <= h) for end,release,_,_ in finishes)
    if not eligible:
        raise ValueError("zero eligible orders for the 30-tick endpoint")
    values = dict(throughput=len(finishes)/h, eligible30=eligible, ontime30=ontime, rate30=ontime/eligible)
    for key,v in values.items():
        if row[key] != v:
            raise ValueError("endpoint computed from raw releases and finishes differs: "+key)
    return values

def independent_ceiling(tape):
    n,h = tape.d.n,tape.d.steps
    width,height = tape.net.mask.shape[1],tape.net.mask.shape[0]
    def disk(point):
        x,y=point
        return [(a,b) for a,b in ((x,y),(x+1,y),(x-1,y),(x,y+1),(x,y-1))
                if 0<=a<width and 0<=b<height and not tape.net.mask[b,a]]

    fields={}
    moves_by_time=[]
    advance_suffix=np.zeros(n,np.int64)
    for release in range(h-1,-1,-1):
        work=[]
        for origin,target,_ in tape.arrivals[release]:
            if target not in fields:
                queue=deque(disk(target))
                dist=dict.fromkeys(queue,0)
                while queue:
                    p=queue.popleft()
                    for q in tape.net.successors(p):
                        if q not in dist:
                            dist[q]=dist[p]+1
                            queue.append(q)
                fields[target]=dist
            minimum=min(fields[target].get(p,10**9) for p in disk(origin))
            if minimum<=int(advance_suffix.max()):
                work.append(minimum)
        advance_suffix+=tape.flags[release]
        if work:
            moves_by_time.append((n*(h-release),int(advance_suffix.sum()),work))
    individual=sum(len(work) for _,_,work in moves_by_time)
    bounds={}
    for tick_cost,move_cost in ((1,0),(0,1),(1,1),(2,1),(1,2)):


        infinity=np.iinfo(np.int64).max//2
        best=np.full(individual+1,infinity,dtype=np.int64)
        best[0]=0
        for ticks,advances,work in moves_by_time:
            cap=tick_cost*ticks+move_cost*advances
            for count in work:
                demand=tick_cost*(1+count)+move_cost*count
                best[1:]=np.minimum(best[1:],best[:-1]+demand)
            best[best>cap]=infinity
        bounds[f"{tick_cost},{move_cost}"]=int(np.flatnonzero(best<infinity)[-1])
    return dict(upper=min(bounds.values()),individual=individual,projections=bounds)
