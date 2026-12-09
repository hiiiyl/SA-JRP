import numpy as np
from scipy.optimize import linear_sum_assignment
from dispatch18 import CompletionAllocator, ServiceDemand18
from opportunity18 import OpportunityAllocator

def quota_matching(cost,long,required,incumbent):
    a,j=incumbent
    if long[j].sum()>=required:
        return a,j
    if required==len(a):
        columns=np.flatnonzero(long)
        v,w=linear_sum_assignment(cost[:,columns])
        return v,columns[w]
    high=(np.ptp(cost)+1.)*(len(a)+1)
    lo=0.
    best=None
    best_value=np.inf
    for k in range(15):
        credit=high if k==0 else .5*(lo+high)
        i,j=linear_sum_assignment(cost-credit*long[None,:])
        if long[j].sum()>=required:
            high=credit
            value=cost[i,j].sum()
            if value<best_value:
                best_value=value
                best=(i,j)
        else:
            lo=credit
    if best is None:
        raise ValueError("unattainable long-service admission count")
    return best

class BalancedAllocator(OpportunityAllocator):
    def allocate(self,buildings,positions,idle,pending):
        if not idle or not pending:
            return []
        self.eligible,self.required=self.quota(idle,pending)
        result=CompletionAllocator.allocate(self,buildings,positions,idle,pending)
        self.assigned.update(self.length(k) for _,k in result)
        return result

    def match(self,cost,p,d,keys):
        initial=super().match(cost,p,d,keys)
        long=np.array([k in self.eligible for k in keys])
        return quota_matching(cost,long,self.required,initial)

class BalancedDemand(ServiceDemand18):
    def __init__(self,tape):
        super().__init__(tape)
        self.allocator=BalancedAllocator(self)
