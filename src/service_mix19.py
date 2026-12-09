from unittest.mock import patch
import study19
import service_mix18
from workload17 import Design17, Tape17

def assess(rows):
    first=rows[0]
    tape=Tape17(Design17(**first["design"]),first["seed"])
    orders,cutoff=service_mix18.released_orders(tape)

    with patch.object(service_mix18,"study18",study19):
        arms={r["arm"]:dict(service_mix18.count_orders(tape,r,orders,cutoff)) for r in rows}
    return dict(cell=first["cell"],seed=first["seed"],tape=tape.digest,long_cutoff=cutoff,arms=arms)
