from hashlib import sha256
import json
from math import sqrt
from statistics import mean, variance
from unittest.mock import patch
from scipy.stats import t
import external19
import study19
from external17 import MAPS

ARMS = ("r19", "zero18-newdispatch")

HORIZON = 120

def cases():
    for m, name in enumerate(MAPS):
        for cell in range(4):
            for j in range(8):
                index = 4 * (j % 4) + 2 * (j // 4) + cell % 2
                yield name, cell, 18190000 + 1000*m + 100*cell + j, index

def fingerprints(tape):
    mask = tape.net.mask
    orders = json.dumps(tape.arrivals, separators=(",", ":")).encode()
    return dict(source_sha256=MAPS[tape.map_id], crop_offset=list(tape.offset),
                crop_shape=list(mask.shape), crop_sha256=sha256(mask.tobytes()).hexdigest(),
                orders_sha256=sha256(orders).hexdigest())

def execute(item):
    archive, case = item
    name, cell, seed, index = case
    design, tape = external19.materialize(archive, name, cell, seed, index)
    with patch.object(study19, "ARMS", ARMS), patch.object(study19, "Tape17", return_value=tape):
        rows = study19.work((cell, seed, design))
    for row in rows:
        row.update(design_index=index, **fingerprints(tape))
    return seed, rows

def estimate(groups):
    if any(len(g) != 8 for g in groups):
        raise ValueError("each registered map and condition must contain eight paired tapes")
    count = len(groups)
    samples = [[p["delta"]/HORIZON for p in g] for g in groups]
    center = mean(mean(g) for g in samples)
    components = [variance(g)/(len(g)*count**2) for g in samples]
    total = sum(components)
    df = total**2/sum(c**2/(len(g)-1) for c, g in zip(components, samples)) if total else None
    half = float(t.ppf(.975, df))*sqrt(total) if total else 0.
    records = [p for g in groups for p in g]
    return dict(mean=center, ci95=[center-half, center+half], df=df, pairs=len(records),
                revised=mean(p["revised"]/HORIZON for p in records),
                prior=mean(p["prior"]/HORIZON for p in records),
                wtl=[sum(p["delta"]>0 for p in records), sum(p["delta"]==0 for p in records),
                     sum(p["delta"]<0 for p in records)])
