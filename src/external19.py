from dataclasses import replace
from unittest.mock import patch
import study19
from external17 import MAPS, load_mask
from workload17 import Tape17, design17
import district
import workload17

def cases():
    return [(name,(m+j)%4,13330000+100*m+j,4*m+j) for m,name in enumerate(MAPS) for j in range(4)]

def materialize(archive,name,cell,seed,idx):
    source=load_mask(archive,name)
    d=replace(design17(24,120,cell,idx),map_id=name)
    with patch.object(workload17,"MAPS",tuple(MAPS)),patch.object(district,"map_mask",return_value=source):
        tape=Tape17(d,seed)
    return d,tape

def evaluate(spec):
    archive,name,cell,seed,idx=spec
    d,tape=materialize(archive,name,cell,seed,idx)
    with patch.object(study19,"Tape17",return_value=tape):
        rows=study19.work((cell,seed,d))
    for r in rows:
        r.update(source_sha256=MAPS[name],crop_offset=list(tape.offset))
    return rows
