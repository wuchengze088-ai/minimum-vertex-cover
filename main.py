#!/usr/bin/env python3
"""Exact minimum vertex cover, pure stdlib.

Reads /input/*.in -> /output/*.out when /input has .in files,
otherwise stdin -> stdout (public sample format).
Each input: T then T graphs, each 'N M' + M edge lines.
Output: one exact minimum cover size per line.
"""
import os
import sys
sys.setrecursionlimit(10000)


def mis_size(n, adj):
    """Exact maximum independent set size (fast on sparse graphs)."""
    memo = {}

    def components(mask):
        comps = []
        m = mask
        while m:
            lsb = m & -m
            comp = 0
            stack = lsb
            seen = lsb
            while stack:
                b = stack & -stack
                stack &= stack - 1
                comp |= b
                v = b.bit_length() - 1
                new = adj[v] & m & ~seen
                seen |= new
                stack |= new
            comps.append(comp)
            m &= ~comp
        return comps

    def solve(mask):
        add = 0
        while True:
            changed = False
            m = mask
            while m:
                b = m & -m
                v = b.bit_length() - 1
                nb = adj[v] & mask
                d = nb.bit_count()
                if d == 0:
                    add += 1
                    mask &= ~b
                    changed = True
                elif d == 1:
                    # Some maximum independent set contains a leaf.
                    add += 1
                    mask &= ~b & ~nb
                    changed = True
                    break
                m &= m - 1
            if not changed or not mask:
                break
        if not mask:
            return add
        got = memo.get(mask)
        if got is not None:
            return add + got
        comps = components(mask)
        if len(comps) > 1:
            total = sum(solve(c) for c in comps)
            memo[mask] = total
            return add + total
        bv = -1
        bd = -1
        bnb = 0
        m = mask
        while m:
            b = m & -m
            v = b.bit_length() - 1
            nb = adj[v] & mask
            d = nb.bit_count()
            if d > bd:
                bd = d
                bv = v
                bnb = nb
            m &= m - 1
        inc = 1 + solve(mask & ~(1 << bv) & ~bnb)
        if inc < mask.bit_count():
            exc = solve(mask & ~(1 << bv))
            best = inc if inc >= exc else exc
        else:
            best = inc
        memo[mask] = best
        return add + best

    return solve((1 << n) - 1)


def solve_one(n, adj):
    """adj: list of neighbor bitmasks. Return exact MVC size."""
    if n == 0:
        return 0
    edges2 = sum(a.bit_count() for a in adj)
    if edges2 <= 6 * n:
        # Sparse: complement formulation branches far better.
        return n - mis_size(n, adj)
    return mvc_dense(n, adj)


def mvc_dense(n, adj):
    memo = {}

    def matching_lb(mask):
        # Greedy maximal matching size = lower bound.
        cnt = 0
        m = mask
        while m:
            lsb = m & -m
            v = lsb.bit_length() - 1
            nb = adj[v] & m
            if nb:
                u_lsb = nb & -nb
                cnt += 1
                m &= ~lsb & ~u_lsb
            else:
                m &= ~lsb
        return cnt

    def greedy_ub(mask):
        # Greedy max-degree cover.
        cnt = 0
        m = mask
        while m:
            best_v = -1
            best_d = 0
            mm = m
            while mm:
                lsb = mm & -mm
                v = lsb.bit_length() - 1
                d = (adj[v] & m).bit_count()
                if d > best_d:
                    best_d = d
                    best_v = v
                mm &= mm - 1
            if best_d == 0:
                break
            cnt += 1
            m &= ~(1 << best_v)
        return cnt

    def components(mask):
        comps = []
        m = mask
        while m:
            lsb = m & -m
            comp = 0
            stack = lsb
            seen = lsb
            while stack:
                b = stack & -stack
                stack &= stack - 1
                comp |= b
                v = b.bit_length() - 1
                new = adj[v] & m & ~seen
                seen |= new
                stack |= new
            comps.append(comp)
            m &= ~comp
        return comps

    def solve(mask):
        # Leaf / isolated reductions.
        add = 0
        while True:
            changed = False
            m = mask
            while m:
                lsb = m & -m
                v = lsb.bit_length() - 1
                nb = adj[v] & mask
                d = nb.bit_count()
                if d == 0:
                    mask &= ~lsb
                    changed = True
                elif d == 1:
                    # Some optimum contains the sole neighbor.
                    add += 1
                    mask &= ~lsb & ~nb
                    changed = True
                    break
                m &= m - 1
            if not changed or not mask:
                break
        if not mask:
            return add
        got = memo.get(mask)
        if got is not None:
            return add + got
        comps = components(mask)
        if len(comps) > 1:
            total = add + sum(solve(c) for c in comps)
            memo[mask] = total - add
            return total
        lb = matching_lb(mask)
        ub = greedy_ub(mask)
        if lb >= ub:
            memo[mask] = ub
            return add + ub
        # Branch on max-degree vertex v:
        #  include v, or exclude v (then all neighbors must be in).
        best_v = -1
        best_d = -1
        best_nb = 0
        m = mask
        while m:
            lsb = m & -m
            v = lsb.bit_length() - 1
            nb = adj[v] & mask
            d = nb.bit_count()
            if d > best_d:
                best_d = d
                best_v = v
                best_nb = nb
            m &= m - 1
        vbit = 1 << best_v
        # Branch 1: include v.
        best = 1 + solve(mask & ~vbit)
        if best > lb:
            # Branch 2: exclude v -> include all neighbors.
            rest = mask & ~vbit & ~best_nb
            if best_d + matching_lb(rest) < best:
                cand = best_d + solve(rest)
                if cand < best:
                    best = cand
        if best > ub:
            best = ub
        memo[mask] = best
        return add + best

    return solve((1 << n) - 1)


def process(text):
    data = list(map(int, text.split()))
    if not data:
        return ""
    it = iter(data)
    t = next(it)
    out = []
    for _ in range(t):
        try:
            n = next(it); m = next(it)
        except StopIteration:
            break
        adj = [0] * n
        for _ in range(m):
            try:
                u = next(it); v = next(it)
            except StopIteration:
                break
            if u != v and 0 <= u < n and 0 <= v < n:
                adj[u] |= 1 << v
                adj[v] |= 1 << u
        out.append(str(solve_one(n, adj)))
    return "\n".join(out) + ("\n" if out else "")


def main():
    inp = "/input"
    if os.path.isdir(inp):
        files = sorted(f for f in os.listdir(inp) if f.endswith(".in"))
        if files:
            os.makedirs("/output", exist_ok=True)
            for f in files:
                with open(os.path.join(inp, f)) as fh:
                    result = process(fh.read())
                with open(os.path.join("/output", f[:-3] + ".out"), "w") as fh:
                    fh.write(result)
            return
    sys.stdout.write(process(sys.stdin.read()))


if __name__ == "__main__":
    main()
