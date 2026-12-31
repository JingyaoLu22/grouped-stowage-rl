"""Exact small-stack packing within one container class and length."""

from functools import lru_cache
from itertools import accumulate


def can_fill_bins(boxes, bins) -> bool:
    """Can all (mass_t, needs_power) boxes fill the (slots, plugs, remaining_t) bins?

    Plug positions are interchangeable inside each bin. Dry boxes may use spare
    plugs. All boxes must be placed, with no slots left over.
    """
    if any(n < 0 or p < 0 or cap < 0 for n, p, cap in bins):
        return False
    # Plugs beyond the remaining slots are redundant. Container and stack
    # identities do not affect this check, so cache permutations together.
    bins = tuple(sorted((n, min(n, p), cap) for n, p, cap in bins if n))
    return _pack(tuple(sorted(boxes, reverse=True)), bins)


@lru_cache(maxsize=16384)
def _pack(boxes, bins):
    if sum(n for n, _, _ in bins) != len(boxes):
        return False
    plugs = sum(p for _, p, _ in bins)
    active = sum(live for _, live in boxes)
    slack = sum(cap for _, _, cap in bins) - sum(m for m, _ in boxes)
    if active > plugs or slack < 0:
        return False
    if len(bins) <= 1:
        return True

    # Place reefers before ordinary boxes so no late plug conflict can force
    # a search over dry permutations. Use descending mass within each class.
    light = list(accumulate((m for m, _ in reversed(boxes)), initial=0))
    if any(cap < light[n] for n, _, cap in bins):
        return False
    ordered = [m for m, live in boxes if live] + [m for m, live in boxes if not live]
    prefix = list(accumulate(ordered, initial=0))
    dry_light = list(accumulate(reversed(ordered[active:]), initial=0))
    failed = set()

    def search(i, free, slack):
        if len(free) <= 1:
            return True  # total remaining capacity and plug count suffice
        live = i < active
        if not live:
            # Even the n heaviest remaining dry boxes cannot use more than
            # this much capacity in a bin. Excess allowance is wasted.
            waste = 0
            for n, _, cap in free:
                if dry_light[n] > cap:
                    return False
                waste += max(0, cap - (prefix[i + n] - prefix[i]))
            if waste > slack:
                return False
        # Identical stacks are interchangeable. Once reefers are placed,
        # ignore the remaining plug counts to recover more symmetries.
        key = tuple(sorted(free))
        if key in failed:
            return False
        mass = ordered[i]
        lower = light if live else dry_light
        previous = None
        for j, state in sorted(enumerate(key), key=lambda x: x[1][2] / x[1][0], reverse=True):
            n, p, cap = state
            if state == previous or cap - mass < lower[n - 1] or live > p:
                continue
            previous = state
            waste = cap - mass if n == 1 else 0
            if waste > slack:
                continue
            rest = key[:j] + key[j + 1 :]
            if n > 1:
                rest += ((n - 1, p - 1 if live else 0, cap - mass),)
            if i + 1 == active:
                rest = tuple((n, 0, cap) for n, _, cap in rest)
            if search(i + 1, rest, slack - waste):
                return True
        failed.add(key)
        return False

    return search(0, bins, slack)
