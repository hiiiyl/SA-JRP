import missions

ARMS = ("r18","zero18","r17","reservation","r16","fixed","rcsr","rhcr",
        "r17-dispatch","reservation-dispatch","r18-legacy")

NEW_DISPATCH = frozenset(("r18","zero18","r17-dispatch","reservation-dispatch"))

def demand_for(arm):
    from balanced18 import BalancedDemand
    if arm not in ARMS:
        raise ValueError(arm)
    return BalancedDemand if arm in NEW_DISPATCH else missions.ServiceDemand
