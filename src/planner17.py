from time import perf_counter
import numpy as np
from numba import njit
import recourse
from model import SCALE
from survival import Decision, exact_price

@njit(cache=True)
def _reserve(blocked, codes, width, tick, cell, move, delta):
    height = blocked.shape[1] // width
    x, y = cell % width, cell // width
    for dy in range(max(-2, -y), min(2, height-1-y)+1):
        for dx in range(max(-2, -x), min(2, width-1-x)+1):
            p = cell + dx + dy*width
            for m in range(9):
                code = codes[dx+2,dy+2,m,move]


                if code and (tick == 0 or code & 24):
                    blocked[tick,p,m] += delta

@njit(cache=True)
def _potential(p, stage, pickup, target, dist, route, cells):
    if stage == 2:
        return 0.
    g = pickup if stage == 0 else target
    eta = .60 * dist[g,p] + .40 * route[g,p]
    if stage == 0:
        eta += max(1., dist[target,cells[pickup]]-.7)
    return eta

@njit(cache=True)
def _path(start, pickup, target, priority, adj, blocked, dist, route, pressure, cells):
    horizon, size, _ = blocked.shape
    unreachable = 1.e15
    values = np.full((3,size), unreachable)
    transitions = np.full((horizon,3,size), -1, dtype=np.int32)
    initial = 2 if target < 0 else int(pickup < 0)
    values[initial,start] = 0.
    for h in range(horizon):
        new = np.full_like(values, unreachable)
        for stage in range(3):
            goal = pickup if stage == 0 else target
            for p in range(size):
                if values[stage,p] >= unreachable:
                    continue
                for m,q in enumerate(adj[p]):
                    if q < 0 or blocked[h,p,m]:
                        continue
                    reached = stage < 2 and dist[goal,q] == 0
                    after = stage+int(reached)
                    eta = _potential(q,after,pickup,target,dist,route,cells)


                    cost = (values[stage,p] + (after < 2) + .085*eta +
                            .07*(m != 0) + .28*pressure[q])
                    if cost < new[after,q]:
                        new[after,q] = cost
                        transitions[h,after,q] = (stage*size+p)*9+m
        values = new
    best = unreachable
    last_stage, last_cell = initial, start
    for stage in range(3):
        for p in range(size):
            if values[stage,p] >= unreachable:
                continue
            value = values[stage,p] + _potential(p,stage,pickup,target,dist,route,cells)
            if value < best:
                best, last_cell, last_stage = value, p, stage
    if best >= unreachable:
        raise ArithmeticError("no reservation path including the hover")
    path = np.zeros(horizon,np.int32)
    for h in range(horizon-1,-1,-1):
        back = transitions[h,last_stage,last_cell]
        path[h] = back % 9
        last_stage, last_cell = (back//9)//size, (back//9)%size
    return path, best*(1.+.1*(priority-1))

@njit(cache=True)
def reservation_paths(pos, pickup, target, priority, release, adj, codes, width,
                      dist, route, pressure, cells, depth, tick, mode):
    n = len(pos)
    blocked = np.zeros((depth,len(adj),9),np.int16)
    for p in pos:
        for h in range(depth):
            _reserve(blocked,codes,width,h,p,0,1)
    rank = np.empty(n)
    for i,p in enumerate(pos):
        if target[i] < 0:
            urgency = -10.
        elif mode == 0:
            urgency = 2.*(pickup[i] < 0) + .1*priority[i] + .012*(tick-release[i])
        else:
            urgency = pressure[p] + .6*(pickup[i] < 0) + .09*priority[i]
        rotating = (i+tick) % n if mode == 0 else (n-1-i+tick) % n
        rank[i] = urgency + .01*rotating/n
    paths = np.zeros((n,depth),np.int32)
    total = 0.
    for i in np.argsort(-rank):
        p = pos[i]
        for h in range(depth):
            _reserve(blocked,codes,width,h,p,0,-1)
        path,value = _path(p,pickup[i],target[i],priority[i],adj,blocked,dist,route,pressure,cells)
        total += value
        for h,m in enumerate(path):
            paths[i,h] = m
            _reserve(blocked,codes,width,h,p,m,1)
            p = adj[p,m]
    return paths, total

def _plan(network, starts, view, law, ledger, variant, depth, samples, deadline, price, nominal):
    reserve = ledger.cap*2//5
    cap = 0 if variant == "no-pooling" else ledger.remaining-reserve
    def checkpoint():
        if deadline is not None and perf_counter() >= deadline:
            raise TimeoutError("reservation deadline expired")
    try:
        checkpoint()
        if cap < 0 or depth < 1 or samples < 1 or price < 0 or not np.isfinite(price):
            raise ValueError("invalid planning arguments")
        width = network.mask.shape[1]
        pos = np.array([y*width+x for x,y in starts], np.int32)
        sites = view.waves.sites
        index = {p:i for i,p in enumerate(sites)}
        adj,codes,dist,center,cells = recourse.district_fields(network.mask.shape,network.key,sites)
        pickup = np.array([index[j.point] if j and j.drop is not None else -1 for j in view.current],np.int32)
        target = np.array([index[j.drop or j.point] if j else -1 for j in view.current],np.int32)
        priority = np.array([j.priority if j else 1 for j in view.current],np.int32)
        release = np.array([j.release if j else view.tick for j in view.current],np.int32)
        jobs = np.where(target >= 0,np.arange(len(pos)),-1)
        root_goals = np.where(pickup >= 0,pickup,target)
        route,pressure = recourse.congestion_fields(adj,dist,pos,jobs,root_goals)
        window = min(depth,view.remaining)
        alternatives = {}
        if not nominal:
            scene = recourse.scenarios(starts,view,law,window,samples)
            jobs,_,goals,drops,_,priorities,_,_ = scene
            masses = recourse.mass_table(law,len(pos))
            speeds = np.array([1.-law.threshold(i)/100 for i in range(len(pos))])
            renewal = min(.14,view.waves.batch/(view.waves.period*len(pos)))

            for limit in sorted({0,cap}):
                for mode in range(4):
                    checkpoint()
                    action,debit = recourse.moves(pos,jobs,goals[0],drops[0],priorities[0],adj,codes,
                                  width,dist,center,route,pressure,masses,limit,view.tick,mode)
                    alternatives[tuple(action)] = int(debit)
        best, chosen, cost = -np.inf,None,0
        for mode in range(2):
            checkpoint()
            paths,nominal_cost = reservation_paths(pos,pickup,target,priority,release,adj,codes,width,
                                dist,route,pressure,cells,window,view.tick,mode)
            action = tuple(paths[:,0])
            alternatives[action] = 0
            if nominal and -nominal_cost > best:
                best,chosen = -nominal_cost,action
        if not nominal:
            for action,debit in alternatives.items():
                checkpoint()
                value = recourse.rollout(np.array(action),debit,pos,adj,codes,width,dist,center,
                                cells,route,pressure,masses,speeds,*scene,view.tick,view.remaining,
                                view.waves.period,renewal)-price*debit/SCALE
                if (round(value,10),-debit) > (round(best,10),-cost):
                    best,chosen,cost = value,action,debit
        if not np.isfinite(best):
            raise ArithmeticError("no finite fleet proposal")
        cmd = tuple(None if m == 0 else (int(adj[p,m])%width,int(adj[p,m])//width)
                    for p,m in zip(pos,chosen))
        debits = exact_price(starts,cmd,network,law)
        if sum(debits.values()) != cost or cost > cap:
            raise ArithmeticError("final fleet repricing disagrees")
        checkpoint()
        return Decision(cmd,debits,best,price,len(alternatives),len(alternatives),reserve)
    except (ArithmeticError,ValueError,RuntimeError,TimeoutError) as error:
        cmd = (None,)*len(starts)
        return Decision(cmd,exact_price(starts,cmd,network,law),0.,0.,0,0,reserve,True,str(error))

def plan(network, starts, view, law, ledger, variant="sa-jrp", *, depth=5, samples=4,
         deadline=None, price=0.):
    return _plan(network,starts,view,law,ledger,variant,depth,samples,deadline,price,False)

def reservation(network, starts, view, law, ledger, variant="sa-jrp", *, depth=5, samples=4,
                deadline=None, price=0.):
    return _plan(network,starts,view,law,ledger,variant,depth,samples,deadline,price,True)
