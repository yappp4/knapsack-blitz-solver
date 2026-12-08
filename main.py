#!/usr/bin/env python3
"""Exact 0/1 knapsack solver (make.fun: 0/1 Knapsack Blitz).

Reads one batch of cases from /input/<id>.in (the only file in /input)
and writes one answer line per case to /output/<id>.out. Falls back to
stdin/stdout when /input is absent (local runs only; the grader always
mounts /input). Standard library only, no network.

Per case the solver is exact and picks the cheapest method the case's
bounds allow:
  * every usable item fits            -> sum of values
  * n <= 30 (and cheapest)           -> meet in the middle
  * n * W small                      -> DP over capacities
  * n * total-value small            -> DP over values
  * otherwise (should not happen per the rules) -> Pareto frontier DP
Zero-weight items with positive value are taken outright; items heavier
than W and zero-value items are dropped before solving.
"""

import os
import sys
from bisect import bisect_right

INF = 10 ** 19


def _dp_capacity(items, W):
    """0/1 knapsack by DP over capacities. dp[c] = best value at weight c."""
    dp = [0] * (W + 1)
    for w, v in items:
        # new[c] = max(old[c], old[c - w] + v) for c >= w; one list
        # comprehension per item, RHS fully built before assignment.
        dp[w:] = [a if a >= b + v else b + v for a, b in zip(dp[w:], dp)]
    return dp[W]


def _dp_value(items, W, sum_v):
    """0/1 knapsack by DP over values. dp[x] = min weight for value x."""
    dp = [INF] * (sum_v + 1)
    dp[0] = 0
    for w, v in items:
        dp[v:] = [a if a <= b + w else b + w for a, b in zip(dp[v:], dp)]
    ok = [d <= W for d in dp]
    return len(ok) - 1 - ok[::-1].index(True)


def _mitm(items, W):
    """Meet in the middle: enumerate both halves, prune dominated pairs."""
    n = len(items)
    half = n // 2

    def enum_part(part):
        pairs = [(0, 0)]
        for w, v in part:
            pairs += [(pw + w, pv + v) for pw, pv in pairs if pw + w <= W]
        pairs.sort(key=lambda p: (p[0], -p[1]))
        pruned = []
        best = -1
        for w, v in pairs:
            if v > best:
                pruned.append((w, v))
                best = v
        return pruned

    left = enum_part(items[:half])
    right = enum_part(items[half:])
    rw = [w for w, _ in right]
    rv = [v for _, v in right]
    ans = 0
    for w, v in left:
        i = bisect_right(rw, W - w) - 1
        if i >= 0:
            total = v + rv[i]
            if total > ans:
                ans = total
    return ans


def _frontier(items, W):
    """Pareto-frontier DP: exact fallback, keeps nondominated (w, v)."""
    pairs = [(0, 0)]
    for w, v in items:
        cand = [(pw + w, pv + v) for pw, pv in pairs if pw + w <= W]
        # Sort by weight, highest value first within a weight: the prune
        # below then keeps at most one pair per weight (its max value),
        # so the frontier can never hold two pairs of the same weight.
        merged = sorted(pairs + cand, key=lambda p: (p[0], -p[1]))
        pruned = []
        best = -1
        for pw, pv in merged:
            if pv > best:
                pruned.append((pw, pv))
                best = pv
        pairs = pruned
    return pairs[-1][1] if pairs else 0


def solve_case(items, W):
    """Maximum total value of a subset of items with total weight <= W."""
    base = 0
    usable = []
    sum_w = 0
    sum_v = 0
    for w, v in items:
        if w > W:
            continue
        if w == 0:
            if v > 0:
                base += v
            continue
        if v == 0:
            continue
        usable.append((w, v))
        sum_w += w
        sum_v += v
    if not usable:
        return base
    if sum_w <= W:
        return base + sum_v
    n = len(usable)
    cost_cap = n * W
    cost_val = n * sum_v
    if n <= 30:
        cost_mitm = (1 << (n // 2)) + (1 << (n - n // 2))
        if cost_mitm <= cost_cap and cost_mitm <= cost_val:
            return base + _mitm(usable, W)
    if cost_cap <= cost_val:
        if cost_cap <= 4000000:
            return base + _dp_capacity(usable, W)
    elif cost_val <= 4000000:
        return base + _dp_value(usable, W, sum_v)
    return base + _frontier(usable, W)


def solve_all(data):
    """Parse the whole batch and return the answers as bytes."""
    nums = list(map(int, data.split()))
    if not nums:
        return b""
    t = nums[0]
    idx = 1
    out = []
    for _ in range(t):
        n = nums[idx]
        W = nums[idx + 1]
        idx += 2
        items = []
        for _ in range(n):
            items.append((nums[idx], nums[idx + 1]))
            idx += 2
        out.append(str(solve_case(items, W)))
    return ("\n".join(out) + "\n").encode()


def main():
    in_path = None
    out_path = None
    try:
        names = os.listdir("/input")
    except OSError:
        names = []
    ins = [nm for nm in names if nm.endswith(".in")]
    if ins:
        in_path = "/input/" + ins[0]
        out_path = "/output/" + ins[0][:-3] + ".out"
    if in_path is not None:
        with open(in_path, "rb") as f:
            data = f.read()
    else:
        data = sys.stdin.buffer.read()
    result = solve_all(data)
    if out_path is not None:
        os.makedirs("/output", exist_ok=True)
        with open(out_path, "wb") as f:
            f.write(result)
    else:
        sys.stdout.buffer.write(result)


if __name__ == "__main__":
    main()
