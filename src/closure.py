from time import perf_counter_ns
import networkx as nx
import numpy as np
from numba import njit

def solve(gains, edges):


    ratios = [float(x).as_integer_ratio() for x in gains]
    scale = max((d for _, d in ratios), default=1)
    weights = [a * (scale // d) for a, d in ratios]
    n = len(weights)
    positive = {i for i, w in enumerate(weights) if w > 0}
    if all(i not in positive or j in positive for i, j in edges):
        return positive
    graph = nx.DiGraph()
    source, sink = n, n + 1
    graph.add_nodes_from(range(n + 2))
    infinite = 1 + sum(weights[i] for i in positive)
    for i,w in enumerate(weights):
        if w > 0:
            graph.add_edge(source,i,capacity=w)
        if w < 0:
            graph.add_edge(i,sink,capacity=-w)
    for i,j in sorted(edges):
        graph.add_edge(i,j,capacity=infinite)
    residual = nx.algorithms.flow.preflow_push(graph,source,sink)
    reached, queue = {source}, [source]
    while queue:
        for j, arc in residual[queue.pop()].items():
            if j not in reached and arc["capacity"] > arc["flow"]:
                reached.add(j)
                queue.append(j)
    return reached - {source}

@njit(cache=True)
def relations(a,b,pos,codes,width,masses):
    n=len(pos)
    links=np.zeros((n,n),np.bool_)
    groups=np.arange(n)
    for i in range(n):
        for j in range(i):
            dx=pos[i]%width-pos[j]%width
            dy=pos[i]//width-pos[j]//width
            if abs(dx)>2 or abs(dy)>2:
                continue
            for m,k in ((a[i],a[j]),(b[i],b[j])):
                c=codes[dx+2,dy+2,m,k]
                if c>=16 or masses[i,j,c&15]:
                    raise ValueError("infeasible parent")
            ij=codes[dx+2,dy+2,b[i],a[j]]
            ji=codes[dx+2,dy+2,a[i],b[j]]
            links[i,j]=ij>=16 or masses[i,j,ij&15]>0
            links[j,i]=ji>=16 or masses[i,j,ji&15]>0
            if ij or ji:
                x,y=i,j
                while groups[x]!=x: x=groups[x]
                while groups[y]!=y: y=groups[y]
                groups[x]=y
    for i in range(n):
        while groups[i]!=groups[groups[i]]: groups[i]=groups[groups[i]]
    return links,groups

def mix(acts,credits,pos,codes,width,masses,seed,records,checkpoint):
    a=acts[seed].copy()
    incumbent=credits[seed].copy()
    for row,b in enumerate(acts):
        checkpoint()
        if np.array_equal(a,b): continue
        gains=np.where(a!=b,credits[row]-incumbent,0.)
        start=perf_counter_ns()
        graph,groups=relations(a,b,pos,codes,width,masses)
        edges=list(zip(*np.nonzero(graph)))
        cut=perf_counter_ns()
        selected=sorted(solve(gains,edges))
        stop=perf_counter_ns()
        mask=np.zeros(len(a),dtype=bool)
        mask[selected]=True
        if any(mask[i] and not mask[j] for i,j in edges): raise ArithmeticError("closure violation")
        positive=np.bincount(groups,weights=np.maximum(gains,0))
        negative=np.bincount(groups,weights=np.maximum(-gains,0))
        exact=float(gains[mask].sum())
        weak=float(np.maximum(positive-negative,0).sum())
        bound=float(np.minimum(positive,negative).sum())
        if not -1e-9 <= exact-weak <= bound+1e-9: raise ArithmeticError("bound violation")
        changed=mask & (a!=b)
        records.append([exact,weak,bound,int(changed.sum()),int(np.bincount(groups).max()),
                        (cut-start)/1e6,(stop-cut)/1e6])
        a[changed]=b[changed]
        incumbent[changed]=credits[row,changed]
    return a
