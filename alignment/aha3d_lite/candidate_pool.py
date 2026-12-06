def select_pools(costs, marco_complete):
    base = [name for name in costs if name not in ('marco', 'marco_joint')]
    assert 'base_joint' in base and 'base' in base
    off = min(base, key=costs.get)
    added = ['marco', 'marco_joint'] if marco_complete else []
    # Give the existing winner precedence when fit CD ties.
    on = min([off, *added], key=costs.get)
    return off, on
