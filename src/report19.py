from inference19 import contrast

def factorial_effects(groups):
    names=("r19","r19-olddispatch","zero18-newdispatch","zero18")
    weights={"trajectory_new":(1,0,-1,0),"trajectory_old":(0,1,0,-1),
             "dispatch_new":(1,-1,0,0),"dispatch_old":(0,0,1,-1),"interaction":(1,-1,-1,1)}
    effects={}
    for label,w in weights.items():
        paired=[]
        for group in groups:
            rows={r["arm"]:r for r in group}
            a=rows["r19"]
            delta=sum(v*rows[k]["completed"] for k,v in zip(names,w))
            unit={k:a[k] for k in ("seed","tape","cell")}
            paired.append([dict(**unit,arm="contrast",value=delta/a["design"]["steps"]),
                           dict(**unit,arm="origin",value=0.)])
        effects[label]=contrast(paired,"contrast","origin","value")
    return effects
