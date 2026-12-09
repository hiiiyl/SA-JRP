from dataclasses import dataclass
from itertools import combinations, product
from math import prod
from time import perf_counter
import numpy as np
from forecast import branches, cheb, close_sweep
from dispatch_rollout import DispatchModel, evaluate_batch
from geometry import ConflictGraph, interaction
from model import SCALE
from optimizer import solve as solve_v1

VARIANTS=("sa-jrp","no-absorption","one-step","no-price","no-repair","no-pooling","no-staging")

class Pricing:
    def __init__(self,menus,law):
        self.n=len(menus)
        self.K=max(map(len,menus))
        self.pairs=[]
        self.incident=[[] for _ in menus]
        costs=[]
        for i,j in combinations(range(self.n),2):
            a,c=menus[i][0][0],menus[j][0][0]
            if cheb(a,c)>2:
                continue
            ends_i=[p[1] for p in menus[i]]
            ends_j=[p[1] for p in menus[j]]
            table={}
            for b,d in product(set(ends_i),set(ends_j)):
                hard,mask=interaction(a,b,c,d)
                table[b,d]=SCALE+1 if hard else law.debit(i,j,mask)
            if not any(table.values()):
                continue
            arr=np.zeros((self.K,self.K),dtype=np.int64)
            arr[:len(ends_i),:len(ends_j)]=[[table[b,d] for d in ends_j] for b in ends_i]
            e=len(costs)
            self.incident[i].append((e,j,False))
            self.incident[j].append((e,i,True))
            self.pairs.append((i,j))
            costs.append(arr)
        self.cost=np.array(costs,dtype=np.int64)
        self.left=[i for i,j in self.pairs]
        self.right=[j for i,j in self.pairs]

    def total(self,picks):
        if not self.pairs:
            return np.zeros(len(picks),dtype=np.int64)
        return self.cost[np.arange(len(self.pairs)),picks[:,self.left],picks[:,self.right]].sum(axis=1)

    def incident_costs(self,i,picks):
        row=np.zeros(self.K,dtype=np.int64)
        for e,j,reverse in self.incident[i]:
            row+=self.cost[e,picks[j],:] if reverse else self.cost[e,:,picks[j]]
        return row

def interaction_envelopes(b):
    xy=b.xy
    n,K,S,T,_=xy.shape

    low=xy.min(axis=(1,2,3))
    high=xy.max(axis=(1,2,3))
    pair=[(i,j) for i,j in combinations(range(n),2) if
          high[i,0]>=low[j,0] and high[j,0]>=low[i,0] and
          high[i,1]>=low[j,1] and high[j,1]>=low[i,1]]
    return pair

class Objective:
    def __init__(self,b,law,variant,dispatch,exact=False):
        self.b,self.variant,self.exact=b,variant,exact
        self.risk=Pricing(b.menus,law)
        self.envelopes=interaction_envelopes(b)
        self.n=len(b.menus)
        self.D=b.earned.shape[-1]
        self.local=(b.earned.sum(axis=-1)+b.terminal)@b.weights
        self.nodes=0
        self.dispatch=dispatch

    def exposure(self,picks):
        if not self.envelopes:
            return []
        left,right=map(list,zip(*self.envelopes))
        pos=self.b.xy[np.arange(self.n),picks].astype(np.int32)
        rel=pos[left]-pos[right]
        vel=np.diff(rel,axis=-2)
        hit=close_sweep(rel[...,:-1,0],rel[...,:-1,1],vel[...,0],vel[...,1])
        first=np.where(hit.any(axis=-1),hit.argmax(axis=-1),self.D)
        return (1-first/self.D)@self.b.weights

    def evaluate(self,picks,cap,price):
        picks=np.asarray(picks,dtype=np.intp)
        risk=self.risk.total(picks)
        valid=np.flatnonzero(risk<=cap)
        values=np.full(len(picks),-np.inf)
        if not len(valid):
            return values,risk
        options=picks[valid]
        estimate=evaluate_batch(options,risk[valid],*self.dispatch.args,
                                self.variant!="no-absorption",self.exact,self.variant!="one-step")
        values[valid]=estimate-price*risk[valid]/SCALE
        self.nodes+=len(valid)
        return values,risk

@dataclass
class Decision:
    command: tuple
    debits: dict
    value: float
    shadow: float
    evaluated: int
    proposals: int
    margin: int
    fallback: bool = False
    reason: str | None = None

def exact_price(starts,command,network,law):
    if len(starts)!=len(command) or len(set(starts))!=len(starts):
        raise ValueError("invalid fleet commitment")
    ends=tuple(a if q is None else q for a,q in zip(starts,command))
    for a,b in zip(starts,ends):
        if a!=b and b not in network.successors(a):
            raise ValueError("illegal committed motion")
    debits={}
    for i,j in combinations(range(len(starts)),2):
        if cheb(starts[i],starts[j])>2:
            continue
        hard,mask=interaction(starts[i],ends[i],starts[j],ends[j])
        if hard:
            raise ValueError("incompatible nominal commitment")
        if mask:
            amount=law.debit(i,j,mask)
            if amount:
                debits[i,j]=amount
    return debits

def construct(obj,cap,order):
    picks=np.zeros(obj.n,dtype=int)
    spent=0
    for i in order:
        cost=obj.risk.incident_costs(i,picks)[:len(obj.b.menus[i])]
        others=spent-int(cost[picks[i]])
        ranks=np.where(others+cost<=cap,obj.local[i,:len(cost)],-np.inf)
        k=int(np.argmax(ranks))
        picks[i]=k
        spent=others+int(cost[k])
    return picks

def marginal_price(obj,anchor,cap,ticks):
    proposals=[]
    for i in range(obj.n):
        cost=obj.risk.incident_costs(i,anchor)[:len(obj.b.menus[i])]
        delta=cost-cost[anchor[i]]
        gain=obj.local[i,:len(cost)]-obj.local[i,anchor[i]]
        mask=(delta>0)&(delta<=cap)
        if mask.any():
            ids=np.flatnonzero(mask)
            k=ids[np.argmax(gain[ids]/delta[ids])]
            trial=anchor.copy()
            trial[i]=k
            proposals.append(trial)
    if not proposals:
        return 0.
    value,debits=obj.evaluate([anchor,*proposals],cap,0.)
    bids=[((score-value[0])*SCALE/(cost-debits[0]),int(cost-debits[0]))
          for score,cost in zip(value[1:],debits[1:]) if score>value[0] and cost>debits[0]]
    return clearing_price(bids,cap,ticks)

def clearing_price(bids,cap,ticks):
    available=cap/max(1,ticks)
    for value,debit in sorted(bids,reverse=True):
        if debit>available:
            return value
        available-=debit
    return 0.

def repair_component(obj,best,allowed,conflict,cap,price,order):
    if not conflict:
        return []
    scoring=sorted(conflict,reverse=True)
    _,a,b=scoring[0]
    group={a,b}
    for _,i,j in scoring:
        if len(group)>=5:
            break
        if (i in group) != (j in group):
            group.update((i,j))
    sequence=[i for i in order if i in group]
    beam=best[None,:].copy()
    beam[:,sequence]=0
    unresolved=set(sequence)
    for i in sequence:
        unresolved.remove(i)
        actions=np.flatnonzero(allowed[i,:len(obj.b.menus[i])])
        rows=np.repeat(beam,len(actions),axis=0)
        rows[:,i]=np.tile(actions,len(beam))
        active=[e for e,(u,v) in enumerate(obj.risk.pairs) if u not in unresolved and v not in unresolved]
        left=[obj.risk.left[e] for e in active]
        right=[obj.risk.right[e] for e in active]
        costs=(obj.risk.cost[active,rows[:,left],rows[:,right]].sum(axis=1)
               if active else np.zeros(len(rows),dtype=int))
        legal=np.flatnonzero(costs<=cap)
        if not len(legal):
            return []
        proxy=obj.local[np.arange(obj.n),rows[legal]].sum(axis=1)-price*costs[legal]/SCALE
        economic=legal[np.argsort(-proxy,kind="stable")[:6]]
        frugal=legal[np.lexsort((-proxy,costs[legal]))[:2]]
        beam=rows[np.unique(np.r_[economic,frugal])]
    return beam

def fixed_seed(obj,network,starts,view,law,cap):
    menus=[]
    for p,g in zip(starts,view.current):
        menus.append(network.menu(p,g.point if g else p,g.priority if g else 1,
                                  view.tick-g.release if g else 0,4))
    graph=ConflictGraph(menus)

    old=solve_v1(graph,(law,),0,seed=view.tick)
    seed=[]
    for i,row in enumerate(obj.b.menus):
        end=menus[i][old.picks[i]].end
        options=[k for k,path in enumerate(row) if path[1]==end]
        seed.append(max(options,key=lambda k:obj.local[i,k]) if options else 0)
    return seed

def choose(obj,network,starts,view,law,cap,variant,deadline=None,exhaustive=False):
    menus=obj.b.menus
    domains=[range(len(m)) for m in menus]
    order=sorted(range(obj.n),key=lambda i:-float(np.ptp(obj.local[i,:len(menus[i])])))
    zero=construct(obj,0,order)
    best=np.zeros(obj.n,dtype=int)
    best_score=-np.inf
    best_risk=0
    proposals=0
    anchor=np.asarray(fixed_seed(obj,network,starts,view,law,cap))
    price=0. if variant in ("no-price","no-pooling") else marginal_price(obj,anchor,cap,view.remaining)
    allowed=np.zeros_like(obj.local,dtype=bool)
    for i,row in enumerate(menus):
        goal=view.current[i]
        if goal is None:
            allowed[i,:len(row)]=True
            continue
        field=network.distances_to(goal.point)
        levels=np.array([field[p[1][1],p[1][0]] for p in row])
        allowed[i,:len(row)]=levels<=levels[anchor[i]]
        if variant=="no-staging":
            original=network.menu(starts[i],goal.point,goal.priority,view.tick-goal.release,4)
            ends={p.end for p in original}
            allowed[i,:len(row)]&=np.array([p[1] in ends for p in row])
    idx=np.arange(obj.n)
    full=exhaustive or prod(map(len,menus))<=96
    def select(batch,limit=9):
        nonlocal best,best_score,best_risk,proposals
        if deadline is not None and perf_counter()>=deadline:
            raise TimeoutError
        batch=np.unique(np.asarray(batch,dtype=int),axis=0)
        proposals+=len(batch)
        if not full:
            risks=obj.risk.total(batch)
            valid=(risks<=cap)&allowed[idx,batch].all(axis=1)
            batch,risks=batch[valid],risks[valid]
            if not len(batch):
                return
            if len(batch)>limit:
                proxy=obj.local[idx,batch].sum(axis=1)-(price+view.remaining*obj.n*.7)*risks/SCALE
                batch=batch[np.argsort(-proxy,kind="stable")[:limit]]
        values,risks=obj.evaluate(batch,cap,price)
        k=np.lexsort((risks,-np.round(values,10)))[0]
        if (round(values[k],10),-risks[k])>(round(best_score,10),-best_risk):
            best,best_score,best_risk=batch[k].copy(),float(values[k]),int(risks[k])
    if full:
        all_picks=product(*domains)
        from itertools import islice
        while batch:=list(islice(all_picks,128)):
            select(batch)
        return best,best_score,best_risk,price,proposals
    initial=[best,zero,construct(obj,0,order[::-1]),construct(obj,cap,order),
             construct(obj,cap,order[::-1]),anchor]
    for budget in (0,cap):

        choices=anchor.copy()
        for i in order:
            row=menus[i]
            costs=obj.risk.incident_costs(i,choices)[:len(row)]
            spent=obj.risk.total(choices[None,:])[0]
            ok=allowed[i,:len(row)]&(spent+costs-costs[choices[i]]<=budget)
            choices[i]=np.argmax(np.where(ok,obj.local[i,:len(row)],-np.inf))
        initial.append(choices)
    select(initial)
    if variant!="no-repair":


        productivity={"component":0.,"pair":0.}
        edges={pair:e for e,pair in enumerate(obj.risk.pairs)}
        for sweep in range(2):

            single=np.repeat(best[None,:],sum(map(len,menus)),axis=0)
            cursor=0
            for i,d in enumerate(domains):
                single[cursor:cursor+len(d),i]=d
                cursor+=len(d)
            select(single)
            conflict=[]
            for exposure,(i,j) in zip(obj.exposure(best),obj.envelopes):
                e=edges.get((i,j))
                if e is None and exposure==0:
                    continue
                debit=0 if e is None else obj.risk.cost[e,best[i],best[j]]/SCALE
                gain=max(obj.local[i,:len(menus[i])])-obj.local[i,best[i]]
                gain+=max(obj.local[j,:len(menus[j])])-obj.local[j,best[j]]
                conflict.append(((exposure+debit)*obj.n+gain,i,j))
            if not conflict:
                continue
            for operator in sorted(productivity,key=productivity.get,reverse=True):
                before,nodes=best_score,obj.nodes
                if operator=="component":
                    subset=repair_component(obj,best,allowed,conflict,cap,price,order if not sweep else order[::-1])
                    if len(subset):
                        select(subset)
                else:
                    for _,i,j in sorted(conflict,reverse=True)[:2]:
                        actions=np.asarray(list(product(domains[i],domains[j])))
                        joint=np.repeat(best[None,:],len(actions),axis=0)
                        joint[:,i],joint[:,j]=actions[:,0],actions[:,1]
                        select(joint)
                improvement=(best_score-before)/max(1,obj.nodes-nodes)
                productivity[operator]=.5*(productivity[operator]+improvement)
    return best,best_score,best_risk,price,proposals

def plan(network,starts,view,law,ledger,variant="sa-jrp",*,depth=3,samples=6,deadline=None,
         exhaustive=False,exact_scenarios=False):
    if variant not in VARIANTS:
        raise ValueError(variant)
    reserve=ledger.cap*2//5
    cap=max(0,ledger.remaining-reserve)
    if variant=="no-pooling":
        cap=0
    if variant=="one-step":
        depth=1
    try:
        if deadline is not None and perf_counter()>=deadline:
            raise TimeoutError
        b=branches(network,starts,view,law,depth,samples,exact_scenarios,
                   deterministic_jobs=exact_scenarios)
        if variant=="one-step":
            b.terminal.fill(0)
        dispatch=DispatchModel(network,starts,view,law,b.menus,b.flags,b.weights,exact_scenarios)
        obj=Objective(b,law,variant,dispatch,exact_scenarios)
        picks,value,risk,price,count=choose(obj,network,starts,view,law,cap,variant,deadline,exhaustive)
        if not np.isfinite(value):
            raise ArithmeticError("no finite certified portfolio")
        command=tuple(None if b.menus[i][k][1]==starts[i] else b.menus[i][k][1]
                      for i,k in enumerate(picks))
        debits=exact_price(starts,command,network,law)
        if sum(debits.values())!=risk or risk>cap:
            raise ArithmeticError("candidate pricing failed final certificate")
        if deadline is not None and perf_counter()>=deadline:
            raise TimeoutError
        return Decision(command,debits,value,price,obj.nodes,count,reserve)
    except (TimeoutError,ArithmeticError,ValueError,RuntimeError,np.linalg.LinAlgError) as error:
        command=(None,)*len(starts)
        return Decision(command,exact_price(starts,command,network,law),0.,0.,0,0,reserve,True,
                        type(error).__name__+": "+str(error))
