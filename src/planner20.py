from time import perf_counter
import numpy as np
from planner18 import Decision, SCALE, exact_price, recourse, planner17, service_disks, forecast_pickups, repair_paths
from service20 import rollout
from closure import mix as exact_mix
import networkx as nx
from recombine19 import mix
from vacancy19 import Observations, vacancy_costs, move_costs, pair_improve

def plan(network, starts, view, law, ledger, variant="no-pooling", *, depth=5, samples=4,
         deadline=None, price=0., mixer="exact", terminal=True, trace=None, paired_scores=False):
    reserve = ledger.cap*2//5
    cap = 0 if variant == "no-pooling" else ledger.remaining-reserve

    def checkpoint():
        if deadline is not None and perf_counter() >= deadline:
            raise TimeoutError("expired before fleet commitment")

    try:
        checkpoint()
        if cap < 0 or depth < 1 or samples < 1 or view.remaining < 1 or price < 0 or not np.isfinite(price):
            raise ValueError("invalid planning arguments")
        prepared=perf_counter()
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
        masses = recourse.mass_table(law,len(pos))
        speeds = np.array([1.-law.threshold(i)/100 for i in range(len(pos))])
        renewal = min(.14,view.waves.batch/(view.waves.period*len(pos)))
        observations = getattr(ledger,"_r19_observations",None)
        if observations is None:
            observations = Observations(len(pos))
            ledger._r19_observations = observations
        root_goals=np.where(pickup>=0,pickup,target)
        observations.update(view.tick,[j.key if j else None for j in view.current],pos,root_goals,dist)
        visits=observations.visits(len(adj))
        age=view.tick-observations.last_progress
        extra,load=vacancy_costs(adj,pos,root_goals,dist,speeds,visits,age)
        move_cost=move_costs(pos,pickup,target,dist,extra,load,visits,age,adj)
        route,pressure=recourse.congestion_fields(adj,dist,pos,jobs,goals[0])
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
        congestion_path,_=planner17.reservation_paths(pos,pickup,target,priority,release,adj,codes,width,
                                dist,extra,load,cells,window,view.tick,1)
        offers[tuple(congestion_path[:,0])]=0
        offers[tuple(pair_improve(congestion_path[:,0],pos,adj,codes,width,move_cost,view.tick))]=0
        generated=perf_counter()
        def credit(act,debit):
            checkpoint()
            return rollout(np.array(act),debit,pos,adj,codes,width,dist,center,cells,
                             route,pressure,masses,speeds,*scene,view.tick,view.remaining,
                             view.waves.period,renewal,terminal)

        best,chosen,bill = -np.inf,None,0
        safe,values=[],[]
        for act,debit in offers.items():
            credits=credit(act,debit)
            score=credits.sum()-price*debit/SCALE
            if debit==0:
                safe.append(act)
                values.append(credits)
            if (round(score,10),-debit) > (round(best,10),-bill):
                best,chosen,bill = score,act,debit
        def certify(action,charge):
            cmd=tuple(None if m==0 else (int(adj[p,m])%width,int(adj[p,m])//width)
                      for p,m in zip(pos,action))
            debits=exact_price(starts,cmd,network,law)
            if sum(debits.values())!=charge or charge>cap:
                raise ArithmeticError("independent fleet repricing failed")
            return cmd,debits

        scored=perf_counter()
        parent_cmd,parent_debits=certify(chosen,bill)
        cmd,debits=parent_cmd,parent_debits
        if len(safe)>1 and mixer!="none":
            candidates=np.asarray(safe)
            estimates=np.asarray(values)
            incumbent=int(np.argmax(estimates.sum(axis=1)))
            records=[]
            exchange_start=perf_counter()
            try:
                if mixer=="exact":
                    act=tuple(exact_mix(candidates,estimates,pos,codes,width,masses,incumbent,records,checkpoint))
                elif mixer=="weak":
                    act=tuple(mix(candidates,estimates,pos,codes,width,incumbent))
                else:
                    raise ValueError("unknown mixer")
                checkpoint()
                verification_start=perf_counter()
                proposed_cmd,proposed_debits=certify(act,0)
                verified=perf_counter()
            except (ArithmeticError, ValueError, RuntimeError, nx.NetworkXException) as error:
                checkpoint()
                return Decision(parent_cmd,parent_debits,best,price,len(offers),len(offers),reserve,True,str(error))
            if trace is not None:
                detail=dict(tick=view.tick,records=records,baseline=float(best),accepted=False,
                    generate_ms=1000*(generated-prepared),score_ms=1000*(scored-generated),
                    verify_ms=1000*((exchange_start-scored)+(verified-verification_start)))
                if paired_scores:
                    weak=tuple(mix(candidates,estimates,pos,codes,width,incumbent))
                    detail.update(weak_score=float(credit(weak,0).sum()),exact_score=float(credit(act,0).sum()),
                        weak_changes=int(np.count_nonzero(candidates[incumbent]!=weak)),
                        exact_changes=int(np.count_nonzero(candidates[incumbent]!=act)))
                trace.append(detail)

            if act not in offers:
                offers[act]=0
                score=credit(act,0).sum()
                if (round(score,10),0)>(round(best,10),-bill):
                    best,chosen,bill=score,act,0
                    cmd,debits=proposed_cmd,proposed_debits
                    if trace is not None: trace[-1]["accepted"]=True
        if not np.isfinite(best):
            raise ArithmeticError("no finite service return")

        checkpoint()
        return Decision(cmd,debits,best,price,len(offers),len(offers),reserve)
    except (ArithmeticError,ValueError,RuntimeError,TimeoutError) as error:
        hover = (None,)*len(starts)
        return Decision(hover,exact_price(starts,hover,network,law),0.,0.,0,0,reserve,True,str(error))
