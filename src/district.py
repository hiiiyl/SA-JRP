from collections import deque
from dataclasses import dataclass
import numpy as np
from workload import Demand, Design, MAPS, Network, View, map_mask, stream

@dataclass(frozen=True)
class Waves:
    sites: tuple
    destinations: tuple
    period: int
    batch: int

    def job(self, wave, rng):

        if rng.random() < .55:
            origin = (3 * wave + rng.randrange(4)) % len(self.sites)
        else:
            origin = rng.randrange(len(self.sites))
        return self.sites[origin], rng.choice(self.destinations[origin]), rng.randint(1, 3)

@dataclass(frozen=True)
class WaveView(View):
    waves: Waves

class ServiceDemand(Demand):
    def dispatch(self, positions, tick):
        view = super().dispatch(positions, tick)
        return WaveView(**vars(view), waves=self.inputs.waves)

def district(map_id, area, rng):
    walls = map_mask(map_id)
    free = np.argwhere(~walls)
    for _ in range(200):
        y, x = map(int, free[rng.randrange(len(free))])
        frontier = deque([(x, y)])
        seen = {(x, y)}
        cells = []
        while frontier and len(cells) < area:
            x, y = frontier.popleft()
            cells.append((x, y))
            neighbors = [(x+1, y), (x-1, y), (x, y+1), (x, y-1)]
            rng.shuffle(neighbors)
            for qx, qy in neighbors:
                if (0 <= qy < walls.shape[0] and 0 <= qx < walls.shape[1]
                        and not walls[qy, qx] and (qx, qy) not in seen):
                    seen.add((qx, qy))
                    frontier.append((qx, qy))
        if len(cells) != area:
            continue
        x0, y0 = min(x for x, _ in cells)-1, min(y for _, y in cells)-1
        local = tuple((x-x0, y-y0) for x, y in cells)
        mask = np.ones((max(y for _, y in local)+2, max(x for x, _ in local)+2), bool)
        for x, y in local:
            mask[y, x] = False
        mask.flags.writeable = False
        return Network(mask), local, (x0, y0)
    raise ValueError("insufficient connected free cells")
