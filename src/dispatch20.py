import numpy as np
from balanced18 import BalancedAllocator, BalancedDemand, quota_matching
from dispatch18 import service_fields, select_orders
from planner18 import recourse
from prefix_matching19 import prefixes, committed_cost, exchange

class FlowAllocator(BalancedAllocator):
    lookahead=True

    def allocate(self,buildings,positions,idle,pending):
        if not idle or not pending:
            return []
        self.positions=np.asarray(positions)
        self.available=np.asarray(idle)
        return super().allocate(buildings,positions,idle,pending)

    def service_cost(self,cost,p,d):
        xy=np.asarray(self.sites)
        net=self.owner.inputs.net
        width=net.mask.shape[1]
        _,access,to_disk=service_fields(net.mask.shape,net.key,self.sites)
        vehicles=self.positions[self.available]
        ids=vehicles[:,1]*width+vehicles[:,0]
        approach=to_disk[p[:,None],ids].T


        commitments=list(self.owner.assignments.items())
        direction_cost=np.zeros_like(cost)
        if commitments:
            busy=np.array([i for i,k in commitments])
            tasks=[self.owner.descriptions[k] for i,k in commitments]
            starts=self.positions[busy]
            goals=np.array([o.point for o in tasks])
            end=xy[p]
            candidate=end[None,:,:]-vehicles[:,None,:]
            heading=goals-starts
            heading=heading/np.maximum(1,np.linalg.norm(heading,axis=1))[:,None]
            candidate=candidate/np.maximum(1,np.linalg.norm(candidate,axis=2))[:,:,None]

            near=1/(1+np.linalg.norm((vehicles[:,None,:]+end[None,:,:])[:,:,None,:]*.5
                                     -(starts+goals)[None,None,:,:]*.5,axis=3))
            direction_cost=(np.maximum(0,-(candidate@heading.T))*near**2).sum(axis=2)
        adjusted=cost+.7*approach+2.*direction_cost
        if self.lookahead:


            demand_sites=np.unique(p)
            continuation=to_disk[demand_sites[:,None,None],access[d][None,:,:]].min(axis=(0,2))
            adjusted=adjusted+.45*continuation
            if commitments:


                loaded=[(i,k) for i,k in commitments if self.owner.descriptions[k].drop is None]
                if loaded:
                    carriers=np.array([i for i,k in loaded])
                    targets=np.array([self.index[self.owner.descriptions[k].point] for i,k in loaded])
                    here=self.positions[carriers]
                    eta=np.maximum(1.,to_disk[targets,here[:,1]*width+here[:,0]])
                    revisit=to_disk[p[:,None,None],access[targets][None,:,:]].min(axis=2)+eta
                    advantage=np.maximum(0,approach.min(axis=0)-revisit.min(axis=1))
                    adjusted=adjusted+advantage
        return adjusted

    def match(self,cost,p,d,keys):
        adjusted=self.service_cost(cost,p,d)
        base=select_orders(adjusted,p,d,self.overlap)
        return quota_matching(adjusted,np.array([k in self.eligible for k in keys]),self.required,base)

class JointAllocator(FlowAllocator):
    committed=True
    pairs=True
    """Price pickup accessibility and nominal interference before committing jobs."""
    def match(self,cost,p,d,keys):
        net=self.owner.inputs.net
        width=net.mask.shape[1]
        adj,codes,dist,_,_=recourse.district_fields(net.mask.shape,net.key,self.sites)
        starts=self.positions[:,1]*width+self.positions[:,0]
        active=list(self.owner.assignments.items())
        jobs=np.full(len(starts),-1,dtype=np.int32)
        targets=[]
        drops=[]
        for i,key in active:
            job=self.owner.descriptions[key]
            jobs[i]=len(targets)
            targets.append(self.index[job.point])
            drops.append(self.index[job.drop] if job.drop is not None else -1)
        targets=np.array(targets,dtype=np.int32)
        route,_=recourse.congestion_fields(adj,dist,starts.astype(np.int32),jobs,targets)
        vehicles=starts[self.available]
        approach=route[p[:,None],vehicles].T
        free=dist[p[:,None],vehicles].T
        service=self.service_cost(cost,p,d)+1.6*(approach-free)+.65*approach
        depth=min(self.owner.inputs.waves.period,self.owner.inputs.d.steps-self.clock)
        paths=prefixes(vehicles,p,d,dist,route,adj,depth)
        if active and self.committed:
            busy=prefixes(starts[[i for i,k in active]],targets,np.asarray(drops,np.int32),
                          dist,route,adj,depth,paired=True)
            service+=committed_cost(paths,busy,codes,width)
        initial=select_orders(service,p,d,self.overlap)
        long=np.array([k in self.eligible for k in keys])
        a,j=quota_matching(service,long,self.required,initial)
        if len(a)>1 and self.pairs:
            j=exchange(a,j,service,paths,codes,width)
        if len(a)>1 and not self.pairs:

            for sweep in range(2):
                improved=False
                for i,x in enumerate(a):
                    for k in range(i):
                        y=a[k]
                        u,v=j[i],j[k]
                        if service[x,v]+service[y,u]-service[x,u]-service[y,v] < -1.e-7:
                            j[i],j[k]=v,u
                            improved=True
                if not improved:
                    break
        return a,j

class Demand20(BalancedDemand):
    committed=True
    pairs=True
    def __init__(self,tape):
        super().__init__(tape)
        self.allocator=JointAllocator(self)
        self.allocator.committed=self.committed
        self.allocator.pairs=self.pairs
