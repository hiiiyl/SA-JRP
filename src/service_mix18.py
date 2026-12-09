from collections import Counter
import study18
from reference import track

def released_orders(tape):
    net = tape.net
    height, width = net.mask.shape
    disks = {}
    for x, y in tape.waves.sites:
        disks[x,y] = [(i,j) for i,j in ((x,y),(x-1,y),(x+1,y),(x,y-1),(x,y+1))
                      if 0 <= i < width and 0 <= j < height and not net.mask[j,i]]
    legs = {}
    orders = {}
    for tick, batch in enumerate(tape.arrivals):
        for p, q, priority in batch:
            if (p,q) not in legs:
                to_drop = net.distances_to(q)
                legs[p,q] = int(min(to_drop[y,x] for x,y in disks[p]))
            orders[2*len(orders)] = (tick, priority, legs[p,q])

    lengths = sorted(trip for _,_,trip in orders.values())
    threshold = lengths[(3*len(lengths)-1)//4]
    return orders,threshold

def recover(tape,row):
    if (row["tape"] != tape.digest or row["surface"] != "common-absorbing"
            or len(row["commands"]) != row["cycles"]):
        raise ValueError("unmatched execution coordinates")
    collision = row["contact_tick"]
    if ((collision is not None) != bool(row["collision"])
            or row["cycles"] != (tape.d.steps if collision is None else collision+1)):
        raise ValueError("inconsistent absorbing interval")
    demand = study18.demand_for(row["arm"])(tape)
    pos = observed = tape.starts
    width = tape.net.mask.shape[1]
    arrivals = {}
    fulfilled = {}
    for tick, commands in enumerate(row["commands"]):
        observed = arrivals.pop(tick,observed)
        demand.announce(tick)
        demand.dispatch(observed,tick)
        if tick == collision:
            break
        refs = [None if c == -1 else (c%width,c//width) for c in commands]
        ends = tuple(track(tape.net,p,q) if flag else p
                     for p,q,flag in zip(pos,refs,tape.flags[tick]))
        carried = [key for key in demand.assignments.values() if demand.descriptions[key].drop is None]
        previous = len(demand.finished)
        demand.advance(pos,ends,tick+1)
        dropped = [key-1 for key in carried if key not in demand.pool.active]
        entries = demand.finished[previous:]
        if len(entries) != len(dropped):
            raise ValueError("could not recover delivered shipment IDs")
        for key,entry in zip(dropped,entries):
            if key in fulfilled or entry[0] != tick+1:
                raise ValueError("duplicate or mistimed delivery")
            fulfilled[key] = entry
        pos = ends
        if tape.link[tick] is not None:
            arrivals[tape.link[tick]] = ends
    if ([list(e) for e in fulfilled.values()] != row["finishes"]
            or len(fulfilled) != row["completed"]):
        raise ValueError("replayed delivery times, priorities or loaded travel differ")
    return fulfilled

def count_orders(tape, row, orders, threshold):
    finished = recover(tape,row)
    stats = Counter()
    for key,(release,priority,work) in orders.items():
        selected = ("all","priority"+str(priority))
        if work >= threshold:
            selected += ("long",)
        if release == 0:
            selected += ("first",)
        for name in selected:
            stats[name+"_released"] += 1
        if row["contact_tick"] is not None and release > row["contact_tick"]:
            stats["post_absorption_released"] += 1
        if key in finished:
            finish,r,p,distance = finished[key]
            if (p,r) != (priority,release) or distance <= 0:
                raise ValueError("delivery linked to different priority, release or physical leg")
            for name in selected:
                stats[name+"_done"] += 1
            stats["loaded_length"] += distance
            stats["leg_work"] += work
            stats["complete_wait"] += finish-release
        else:
            finish = tape.d.steps
        stats["all_wait"] += finish-release
    if (stats["all_done"] != row["completed"] or stats["all_released"] != row["released"]
            or stats["complete_wait"] != row["response_sum"]
            or stats["all_wait"]-stats["all_done"] != row["backlog_ticks"]
            or sum(k*stats["priority"+str(k)+"_done"] for k in (1,2,3))
              != sum(p for _,_,p,_ in row["finishes"])):
        raise ValueError("priority totals, clock or full-horizon release denominator differ")
    stats["collisions"] = row["collision"]
    return stats
