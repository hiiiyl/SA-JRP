import json

import numpy as np

from reference import SIM, track
from workload17 import Design17, Tape17


SCENE_SEED = 19390215
SCENE_STEPS = 12


def urban_scene(row):
    if row["seed"] != SCENE_SEED or row["arm"] != "r19/r19":
        raise ValueError("Expected the proposed policy on the wide-district figure mission")
    tape = Tape17(Design17(**row["design"]), row["seed"])
    if tape.digest != row["tape"] or tape.map_id != 9403:
        raise ValueError("The figure mission does not match its archived simulator inputs")
    if len(row["commands"]) < SCENE_STEPS:
        raise ValueError("Incomplete command trace for the plotted interval")
    source = SIM / "tapes" / f"seed_{tape.map_id}" / "tape.json"
    city = json.loads(source.read_bytes())["initial_state"]
    width = tape.net.mask.shape[1]
    positions = tape.starts
    history = [positions]
    for tick, command in enumerate(row["commands"][:SCENE_STEPS]):
        targets = [None if cell < 0 else (cell % width, cell // width) for cell in command]
        positions = tuple(
            track(tape.net, start, target) if advances else start
            for start, target, advances in zip(positions, targets, tape.flags[tick], strict=True)
        )
        history.append(positions)
    city_positions = np.asarray(history) + tape.offset
    pickups = np.unique([order[0] for order in tape.arrivals[0]], axis=0) + tape.offset
    return {
        "seed": row["seed"],
        "map_id": tape.map_id,
        "building_heights": city["building_heights"],
        "building_mask": city["building_mask"],
        "positions": city_positions.tolist(),
        "pickups": pickups.tolist(),
    }
