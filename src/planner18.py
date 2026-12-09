from functools import lru_cache
from time import perf_counter
import numpy as np
from numba import njit
from scipy.optimize import linear_sum_assignment
import planner17
from planner17 import Decision, SCALE, exact_price, recourse
from rollout18 import rollout

@lru_cache(maxsize=8)
def service_disks(shape, key, sites):
    _, _, dist, _, _ = recourse.district_fields(shape, key, sites)

    disks = np.full((len(sites), 5), -1, np.int32)
    for k, row in enumerate(dist):
        access = np.flatnonzero(row == 0)
        disks[k, :len(access)] = access
    return disks

def forecast_pickups(view, index, target, pos, dist, cells):
    next_pickup = np.full(len(pos), -1, np.int32)
    if view.remaining <= 1 or not view.pending:
        return next_pickup
    origins = np.array([index[j.point] for j in view.pending], np.int32)
    endpoint = np.where(target >= 0, cells[np.maximum(target, 0)], pos)
    travel = dist[origins[:, None], endpoint].T.astype(float)


    age = np.array([view.tick-j.release for j in view.pending])
    agents, selected = linear_sum_assignment(travel-.015*np.minimum(age, 60))
    next_pickup[agents] = origins[selected]
    return next_pickup

@njit(cache=True)
def chain_fields(pickup, target, future, dist, route, disks):
    size = dist.shape[1]
    cost = np.zeros((3, size))
    if future >= 0:
        cost[2] = .30*dist[future]
    for stage in range(1, -1, -1):
        goal = pickup if stage == 0 else target
        if goal < 0:
            cost[stage] = cost[stage+1]
            continue
        onward = 1.e6
        for q in disks[goal]:
            if q >= 0:
                onward = min(onward, cost[stage+1,q])
        for p in range(size):
            travel = .70*dist[goal,p]+.30*route[goal,p]


            bound = max(onward, cost[stage+1,p]-dist[goal,p])
            cost[stage,p] = travel+bound
    return cost

@njit(cache=True)
def repair_path(start, pickup, target, adj, blocked, dist, pressure, potential):
    depth, size, _ = blocked.shape
    inf = 1.e15
    values = np.full((3,size), inf)
    back = np.full((depth,3,size), -1, np.int32)
    stage0 = 2 if target < 0 else int(pickup < 0)
    values[stage0,start] = 0.
    for h in range(depth):
        layer = np.full_like(values, inf)
        for stage in range(3):
            g = pickup if stage == 0 else target
            for p in range(size):
                if values[stage,p] >= inf:
                    continue
                for m,q in enumerate(adj[p]):
                    if q < 0 or blocked[h,p,m]:
                        continue
                    after = stage+int(stage < 2 and dist[g,q] == 0)


                    cost = (values[stage,p]+.26*(after == 0)+.95*(after < 2)
                            +.11*potential[after,q]+.065*(m != 0)+.16*pressure[q]/(1.+.3*h))
                    if cost < layer[after,q]:
                        layer[after,q] = cost
                        back[h,after,q] = (stage*size+p)*9+m
        values = layer
    best = inf
    last, cell = stage0, start
    for stage in range(3):
        for p in range(size):
            score = values[stage,p]+potential[stage,p]
            if score < best:
                best,last,cell = score,stage,p
    if best >= inf:
        raise ArithmeticError("continuation repair has no feasible path")
    path = np.empty(depth,np.int32)
    for h in range(depth-1,-1,-1):
        transition = back[h,last,cell]
        path[h] = transition%9
        last,cell = (transition//9)//size,(transition//9)%size
    return path

@njit(cache=True)
def reserve_path(blocked, codes, width, adj, p, path, sign):
    for h,m in enumerate(path):
        planner17._reserve(blocked,codes,width,h,p,m,sign)
        p = adj[p,m]

@njit(cache=True)
def repair_paths(pos, pickup, target, future, adj, codes, width, dist, route,
                 disks, pressure, paths, tick):
    n, depth = paths.shape
    blocked = np.zeros((depth,len(adj),9), np.int16)
    urgency = np.empty(n)
    for i,p in enumerate(pos):
        reserve_path(blocked,codes,width,adj,p,paths[i],1)


        g = pickup[i] if pickup[i] >= 0 else target[i]
        stalled = g >= 0 and dist[g,adj[p,paths[i,0]]] >= dist[g,p]
        urgency[i] = 2.*stalled + (g >= 0) + .35*(pickup[i] < 0) + .01*((tick+i)%n)/n
    repaired = paths.copy()
    for i in np.argsort(-urgency):
        p = pos[i]
        reserve_path(blocked,codes,width,adj,p,repaired[i],-1)
        potential = chain_fields(pickup[i],target[i],future[i],dist,route,disks)
        repaired[i] = repair_path(p,pickup[i],target[i],adj,blocked,dist,pressure,potential)
        reserve_path(blocked,codes,width,adj,p,repaired[i],1)
    return repaired

def plan(network, starts, view, law, ledger, variant="sa-jrp", *, depth=5, samples=4,
         deadline=None, price=0.):
    reserve = ledger.cap*2//5
    cap = 0 if variant == "no-pooling" else ledger.remaining-reserve

    def checkpoint():
        if deadline is not None and perf_counter() >= deadline:
            raise TimeoutError("expired before fleet commitment")

    try:
        checkpoint()
        if cap < 0 or depth < 1 or samples < 1 or view.remaining < 1 or price < 0 or not np.isfinite(price):
            raise ValueError("invalid planning arguments")
        sites = view.waves.sites
        index = {p:k for k,p in enumerate(sites)}
        adj,codes,dist,center,cells = recourse.district_fields(network.mask.shape,network.key,sites)
        disks = service_disks(network.mask.shape,network.key,sites)
        width = network.mask.shape[1]
        pos = np.array([y*width+x for x,y in starts],np.int32)
        pickup = np.array([index[j.point] if j and j.drop is not None else -1 for j in view.current],np.int32)
        target = np.array([index[j.drop or j.point] if j else -1 for j in view.current],np.int32)
        priority = np.array([j.priority if j else 1 for j in view.current],np.int32)
        release = np.array([j.release if j else view.tick for j in view.current],np.int32)
        future = forecast_pickups(view,index,target,pos,dist,cells)
        window = min(depth,view.remaining)
        scene = recourse.scenarios(starts,view,law,window,samples)
        jobs,_,goals,drops,_,priorities,_,_ = scene
        route,pressure = recourse.congestion_fields(adj,dist,pos,jobs,goals[0])
        masses = recourse.mass_table(law,len(pos))
        speeds = np.array([1.-law.threshold(i)/100 for i in range(len(pos))])
        renewal = min(.14,view.waves.batch/(view.waves.period*len(pos)))
        offers = {}
        for limit in sorted({0,cap}):
            for mode in range(4):
                checkpoint()
                act,debit = recourse.moves(pos,jobs,goals[0],drops[0],priorities[0],adj,codes,
                                    width,dist,center,route,pressure,masses,limit,view.tick,mode)
                offers[tuple(act)] = int(debit)
        for mode in range(2):
            checkpoint()
            paths,_ = planner17.reservation_paths(pos,pickup,target,priority,release,adj,codes,width,
                                   dist,route,pressure,cells,window,view.tick,mode)
            offers[tuple(paths[:,0])] = 0
            if mode == 0:
                checkpoint()
                repaired = repair_paths(pos,pickup,target,future,adj,codes,width,dist,route,
                                        disks,pressure,paths,view.tick)
                offers[tuple(repaired[:,0])] = 0
        best,chosen,bill = -np.inf,None,0
        for act,debit in offers.items():
            checkpoint()
            score = rollout(np.array(act),debit,pos,adj,codes,width,dist,center,cells,
                             route,pressure,masses,speeds,*scene,view.tick,view.remaining,
                             view.waves.period,renewal)-price*debit/SCALE
            if (round(score,10),-debit) > (round(best,10),-bill):
                best,chosen,bill = score,act,debit
        if not np.isfinite(best):
            raise ArithmeticError("no finite service return")
        cmd = tuple(None if m == 0 else (int(adj[p,m])%width,int(adj[p,m])//width)
                    for p,m in zip(pos,chosen))
        debits = exact_price(starts,cmd,network,law)
        if sum(debits.values()) != bill or bill > cap:
            raise ArithmeticError("fleet commitment disagrees with exact repricing")
        checkpoint()
        return Decision(cmd,debits,best,price,len(offers),len(offers),reserve)
    except (ArithmeticError,ValueError,RuntimeError,TimeoutError) as error:
        hover = (None,)*len(starts)
        return Decision(hover,exact_price(starts,hover,network,law),0.,0.,0,0,reserve,True,str(error))
