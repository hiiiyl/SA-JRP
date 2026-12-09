def frontier(labels):

    best = -1
    result = []
    for risk, value, path in sorted(labels, key=lambda x: (x[0], -x[1], x[2])):
        if value > best:
            result.append((risk, value, path))
            best = value
    return result

def options(rows):
    return [frontier((r, s, (i,)) for i, (r, s) in enumerate(job)) for job in rows]

def propagate(rows, cap, bins=None):
    labels = [(0, 0, ())]
    for choices in options(rows):
        expanded = ((r + cost, s + value, path + pick)
                    for r, s, path in labels for cost, value, pick in choices if r + cost <= cap)
        if bins is None:
            labels = frontier(expanded)
        else:

            kept = {}
            for r, s, path in expanded:
                bucket = r * bins // (cap + 1)
                candidate = (-s, r, path)
                if bucket not in kept or candidate < kept[bucket]:
                    kept[bucket] = candidate
            labels = frontier((r, -neg, p) for neg, r, p in kept.values())
    return labels
