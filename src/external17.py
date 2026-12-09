from hashlib import sha256
from zipfile import ZipFile
import numpy as np

ARCHIVE_SHA="9da2e4c5ce03aa4e063b3a283ce874590b36cc4f31a297fe7ecb00d105abf288"

MAPS={
    "Berlin_1_256.map":"c1be6a222e9b138e64d65ad50da92fca447f75191af9aa3022994fe3487abe56",
    "Paris_1_256.map":"85ec535004685c9fb474954a24bd14395a21cea338bdcfdf7d9a2f21c587f87d",
    "room-64-64-16.map":"983df5c9bf0c59799daa107feb1b2d3ed81c5d32bf4b23d019f06161d0be6092",
    "warehouse-10-20-10-2-1.map":"c8d1b2f24788ed6bd1ccf45065b96b4ce82d65f88c72de750e03e2758637bff0",
}

def load_mask(archive,name):
    with ZipFile(archive) as z:
        raw=z.read(name)
    if sha256(raw).hexdigest()!=MAPS[name]:
        raise ValueError("unrecognized external source map: "+name)
    lines=raw.splitlines()
    if lines[0]!=b"type octile" or lines[3]!=b"map":
        raise ValueError("unexpected map format")
    h,w=int(lines[1].split()[1]),int(lines[2].split()[1])
    rows=lines[4:]
    if len(rows)!=h or any(len(r)!=w or set(r)-set(b".@T") for r in rows):
        raise ValueError("unexpected dimensions or terrain alphabet")
    mask=np.frombuffer(b"".join(rows),np.uint8).reshape(h,w)!=ord(".")
    mask.flags.writeable=False
    return mask
