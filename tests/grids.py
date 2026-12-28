"""Which settings the tests combine with which strategies."""

STRATEGIES = ["trajectory", "step", "causal"]


def each_once(settings, others=STRATEGIES):
    """``(other, setting)`` pairs: the first setting, which is the default, with every one of ``others``, and the
    rest of the settings with one each, in turn. So all of both are tested, but not every combination."""
    first = [(other, settings[0]) for other in others]
    return first + [(others[k % len(others)], s) for k, s in enumerate(settings) if k]
