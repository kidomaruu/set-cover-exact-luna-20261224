"""Exact minimum set cover solver.

Method: fractional packing lower bound (dual weights from several
coordinate-ascent passes), greedy/dive/beam upper bounds, then
iterative-deepening DFS branching on the rarest uncovered element with
packing-bound, weight-threshold and gain-threshold pruning, candidate
dominance filtering and a transposition memo.  Disconnected instances
are split into components and solved separately.
"""

import math
import os
import sys

sys.setrecursionlimit(10000)


def solve_instance(U, raw_masks, raw_elems):
    full = (1 << U) - 1
    union = 0
    masks = []
    elems = []
    seen = set()
    for m, es in zip(raw_masks, raw_elems):
        if m and m not in seen:
            seen.add(m)
            masks.append(m)
            elems.append(es)
            union |= m
    if union != full:
        return -1
    if U == 0:
        return 0

    # Conflict masks (elements that can share a subset with e); also used
    # to split disconnected instances into independent components.
    conflict = [0] * U
    for m, es in zip(masks, elems):
        for e in es:
            conflict[e] |= m
    if U > 1:
        unseen = full
        comps = []
        while unseen:
            frontier = unseen & -unseen
            comp = 0
            while frontier:
                comp |= frontier
                unseen &= ~frontier
                nxt = 0
                mm = frontier
                while mm:
                    b = mm & -mm
                    nxt |= conflict[b.bit_length() - 1]
                    mm ^= b
                frontier = nxt & unseen
            comps.append(comp)
        if len(comps) > 1:
            total = 0
            for comp in comps:
                els = []
                mm = comp
                while mm:
                    b = mm & -mm
                    els.append(b.bit_length() - 1)
                    mm ^= b
                pos0 = {e: i for i, e in enumerate(els)}
                sub_masks = []
                sub_elems = []
                for m, es in zip(masks, elems):
                    if m & comp:
                        ses = [pos0[e] for e in es if comp >> e & 1]
                        sub_elems.append(ses)
                        sub_masks.append(sum(1 << e for e in ses))
                r = solve_instance(len(els), sub_masks, sub_elems)
                if r < 0:
                    return -1
                total += r
            return total

    # Relabel elements rarest-first (ties: smaller conflict set first),
    # so the lowest set bit of the uncovered mask is the branch element
    # and the packing bound scans in a good order.
    freq = [0] * U
    for es in elems:
        for e in es:
            freq[e] += 1
    order = sorted(range(U), key=lambda e: (freq[e], conflict[e].bit_count()))
    pos = [0] * U
    remap = [0] * U
    for new, old in enumerate(order):
        pos[old] = new
        remap[old] = 1 << new
    masks = [sum(map(remap.__getitem__, es)) for es in elems]
    elems = [[pos[e] for e in es] for es in elems]
    idxs = sorted(range(len(masks)), key=lambda i: -len(elems[i]))
    masks = [masks[i] for i in idxs]
    elems = [elems[i] for i in idxs]
    maxsize = len(elems[0])

    cover_idx = [[] for _ in range(U)]
    conflict = [0] * U
    for i, (m, es) in enumerate(zip(masks, elems)):
        for e in es:
            cover_idx[e].append(i)
            conflict[e] |= m
    conf_sz = [conflict[e].bit_count() for e in range(U)]
    freq_r = [len(cover_idx[e]) for e in range(U)]

    # Fractional packing bound: dual weights w >= 0 with every subset
    # weight <= 1, so sum(w) lower-bounds any cover.  Several starting
    # weightings, each pushed to maximality by coordinate ascent
    # (raise w[e] until some subset containing e becomes tight).
    bases = [
        [1.0 / conf_sz[e] for e in range(U)],
        [1.0 / freq_r[e] for e in range(U)],
        [1.0] * U,
        [1.0 / math.sqrt(conf_sz[e]) for e in range(U)],
    ]
    order_c = sorted(range(U), key=conf_sz.__getitem__)
    best_w = None
    best_sum = -1.0
    for base in bases:
        ss = [sum(map(base.__getitem__, es)) for es in elems]
        mx = max(ss)
        w = [x / mx for x in base]
        ss = [s / mx for s in ss]
        get_ss = ss.__getitem__
        for e in order_c:
            ci = cover_idx[e]
            delta = 1.0 - max(map(get_ss, ci))
            if delta > 1e-12:
                w[e] += delta
                for i in ci:
                    ss[i] += delta
        s = sum(w)
        if s > best_sum:
            best_sum = s
            best_w = w
    w = best_w
    lb = math.ceil(best_sum - 1e-9)

    # Upper bounds: plain greedy and a rarest-element dive.
    uncovered = full
    ub = 0
    while uncovered:
        best = 0
        bg = -1
        for m in masks:
            g = (m & uncovered).bit_count()
            if g > bg:
                bg = g
                best = m
        uncovered &= ~best
        ub += 1
    uncovered = full
    dive = 0
    while uncovered:
        e = (uncovered & -uncovered).bit_length() - 1
        best = 0
        bg = -1
        for i in cover_idx[e]:
            m = masks[i]
            g = (m & uncovered).bit_count()
            if g > bg:
                bg = g
                best = m
        uncovered &= ~best
        dive += 1
    if dive < ub:
        ub = dive

    comp = [full ^ conflict[e] for e in range(U)]
    # Root packing bound: greedily pick uncovered elements no two of
    # which can share a subset; each needs its own subset.
    cand = full
    cnt = 0
    while cand:
        e = (cand & -cand).bit_length() - 1
        cnt += 1
        cand &= comp[e]
    if cnt > lb:
        lb = cnt
    size_lb = -(-U // maxsize)
    if size_lb > lb:
        lb = size_lb
    if lb >= ub:
        return ub

    sub_w = [sum(map(w.__getitem__, es)) for es in elems]
    cover_t = []
    for e in range(U):
        lst = [(sub_w[i], masks[i], len(elems[i])) for i in cover_idx[e]]
        cover_t.append(sorted(lst, reverse=True))

    # Beam search for a better upper bound (often optimal, which saves
    # proving/finding one whole IDDFS level).
    if ub > lb:
        width = 12
        states = {full: best_sum}
        depth = 0
        while states and depth < ub - 1:
            cand = {}
            for unc, wsum in states.items():
                e = (unc & -unc).bit_length() - 1
                covered = full ^ unc
                for W, m, sz in cover_t[e]:
                    pw = W
                    mm = m & covered
                    while mm:
                        b = mm & -mm
                        pw -= w[b.bit_length() - 1]
                        mm ^= b
                    nunc = unc & ~m
                    if nunc not in cand:
                        cand[nunc] = wsum - pw
            depth += 1
            if 0 in cand:
                ub = depth
                break
            if len(cand) > width:
                states = dict(
                    sorted(
                        cand.items(),
                        key=lambda kv: kv[1] + 0.01 * kv[0].bit_count(),
                    )[:width]
                )
            else:
                states = cand
        if lb >= ub:
            return ub

    memo = {}

    def dfs(uncovered, budget, wsum, pop,
            _cover=cover_t, _comp=comp, _w=w, _full=full,
            _max=maxsize, _memo=memo):
        if not uncovered:
            return True
        if budget == 1:
            e = (uncovered & -uncovered).bit_length() - 1
            for W, m, sz in _cover[e]:
                if m & uncovered == uncovered:
                    return True
            return False
        if wsum > budget + 1e-9 or pop > budget * _max:
            return False
        prev = _memo.get(uncovered)
        if prev is not None and prev >= budget:
            return False
        # Packing bound; first packing element is the branch element.
        cand = uncovered
        cnt = 0
        e = -1
        while cand:
            ee = (cand & -cand).bit_length() - 1
            if e < 0:
                e = ee
            cnt += 1
            if cnt > budget:
                _memo[uncovered] = budget
                return False
            cand &= _comp[ee]
        need_g = pop - (budget - 1) * _max
        need_w = wsum - (budget - 1) - 1e-9
        covered = _full ^ uncovered
        cands = []
        for W, m, sz in _cover[e]:
            if W < need_w:
                break
            if sz < need_g:
                continue
            part = m & uncovered
            g = part.bit_count()
            if g < need_g:
                continue
            if g + g < sz:
                pw = 0.0
                mm = part
                while mm:
                    b = mm & -mm
                    pw += _w[b.bit_length() - 1]
                    mm ^= b
            else:
                pw = W
                mm = m & covered
                while mm:
                    b = mm & -mm
                    pw -= _w[b.bit_length() - 1]
                    mm ^= b
            if pw >= need_w:
                cands.append((pw + 0.05 * g, pw, g, part, m))
        cands = sorted(cands, reverse=True)
        parts = []
        for _, pw, g, part, m in cands:
            for p in parts:
                if part | p == p:
                    break
            else:
                parts.append(part)
                if dfs(uncovered & ~m, budget - 1, wsum - pw, pop - g):
                    return True
        if prev is None or budget > prev:
            _memo[uncovered] = budget
        return False

    for k in range(lb, ub):
        if dfs(full, k, best_sum, U):
            return k
    return ub


def solve_bytes(data):
    nums = list(map(int, data.split()))
    if not nums:
        return b""
    idx = 1
    n = len(nums)
    out = []
    for _ in range(nums[0]):
        if idx >= n:
            break
        U = nums[idx]
        M = nums[idx + 1]
        idx += 2
        masks = []
        elems = []
        for _ in range(M):
            k = nums[idx]
            idx += 1
            m = 0
            es = []
            for _ in range(k):
                e = nums[idx]
                idx += 1
                m |= 1 << e
                es.append(e)
            masks.append(m)
            elems.append(es)
        out.append(str(solve_instance(U, masks, elems)))
    return ("\n".join(out) + "\n").encode()


def main():
    names = os.listdir("/input")
    name = names[0]
    with open(os.path.join("/input", name), "rb") as f:
        data = f.read()
    result = solve_bytes(data)
    out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    with open(os.path.join("/output", out_name), "wb") as f:
        f.write(result)


if __name__ == "__main__":
    main()
