import numpy as np
from numba import njit
from planner17 import recourse, SCALE
from dispatch_rollout import match

@njit(cache=True)
def rematch(jobs,state,goals,drops,release,priority,pos,clock,dist,cells):
    idle = np.where(jobs < 0)[0]
    pending = np.where((state == 1) & (release <= clock))[0]
    if not len(idle) or not len(pending):
        return
    cost = np.empty((len(idle),len(pending)))
    congestion = np.zeros(len(cells))
    for j in jobs:
        if j >= 0:
            congestion[goals[j]] += 1.
    for a,i in enumerate(idle):
        for b,j in enumerate(pending):
            g = goals[j]
            loaded = max(1.,dist[drops[j],cells[g]]-.5) if drops[j]>=0 else 0.
            effort = max(1.,dist[g,pos[i]])+loaded
            cost[a,b] = effort/(1+.1*(priority[j]-1))-.035*min(90,clock-release[j])+1.2*congestion[g]
    mapping = match(cost,len(idle),len(pending))
    for a,b in enumerate(mapping):
        if b >= 0:
            j = pending[b]
            jobs[idle[a]], state[j] = j,2

@njit(cache=True)
def exit_delay(i,pos,goal,adj,dist,codes,width):
    p = pos[i]
    distance = dist[goal,p]
    if distance == 0:
        return 0.
    gain = -1.
    downhill = 0.
    for m,q in enumerate(adj[p]):
        if m == 0 or q < 0:
            continue
        step = distance-dist[goal,q]
        if step < gain:
            continue
        free = True
        for k,r in enumerate(pos):
            if i == k:
                continue
            dx,dy = p%width-r%width,p//width-r//width
            if abs(dx)<=2 and abs(dy)<=2 and codes[dx+2,dy+2,m,0]:
                free = False
                break
        if free:
            gain = max(gain,step)
            downhill += step > 0
    return max(0.,1.-gain)*1.8 + .45/(1.+downhill)

@njit(cache=True)
def rollout(first,risk,pos0,adj,codes,width,dist,center,cells,route,pressure,masses,
            speeds,jobs0,state0,goals0,drops0,release,priorities,flags,weights,
            tick,remaining,period,renewal):
    horizon = tick+remaining
    n,samples,depth = flags.shape
    total, survived = 0.,0.
    for s in range(samples):
        pos,jobs,state = pos0.copy(),jobs0.copy(),state0.copy()
        goals,drops,priority = goals0[s].copy(),drops0[s].copy(),priorities[s]
        earned,alive = 0.,True
        for h in range(depth):
            if h == 0:
                action = first
            else:
                rematch(jobs,state,goals,drops,release,priority,pos,tick+h,dist,cells)
                action,_ = recourse.moves(pos,jobs,goals,drops,priority,adj,codes,width,
                                   dist,center,route,pressure,masses,0,tick+h,2)
            if h == 0 and risk:
                for i in range(n):
                    for k in range(i):
                        dx,dy = pos[i]%width-pos[k]%width,pos[i]//width-pos[k]//width
                        if abs(dx)<=2 and abs(dy)<=2:
                            bit = 2*int(flags[i,s,h])+int(flags[k,s,h])
                            if codes[dx+2,dy+2,action[i],action[k]] & (1<<bit):
                                alive = False
                                break
                    if not alive:
                        break
            if not alive:
                break
            if h == 0:
                survived += weights[s]
            for i,j in enumerate(jobs):
                if flags[i,s,h]:
                    pos[i] = adj[pos[i],action[i]]
                if j >= 0 and dist[goals[j],pos[i]] == 0:
                    if drops[j] >= 0:
                        goals[j],drops[j] = drops[j],-1
                    else:
                        earned += recourse.service_value(priority[j],tick+h+1-release[j],horizon)
                        jobs[i],state[j] = -1,3
        if alive and remaining > depth:
            clock,left = tick+depth,remaining-depth
            rematch(jobs,state,goals,drops,release,priority,pos,clock,dist,cells)
            for i,j in enumerate(jobs):
                if j < 0:
                    wait = period-clock%period
                    earned += 1.05*renewal*max(0.,left-wait-1./renewal)
                    continue
                g = goals[j]
                eta = max(1.,(.72*dist[g,pos[i]]+.28*route[g,pos[i]] +
                              exit_delay(i,pos,g,adj,dist,codes,width))/speeds[i])
                if drops[j] >= 0:
                    eta += max(1.,(dist[drops[j],cells[g]]-.7)/speeds[i])
                credit = recourse.service_value(priority[j],clock-release[j]+eta,horizon)
                earned += credit*max(0.,min(1.,(left-eta+2.)/3.))
                earned += 1.05*renewal*max(0.,left-eta)
        total += weights[s]*earned
    return (1.-risk/SCALE)*total/survived if survived else 0.
