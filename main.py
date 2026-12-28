"""Exact minimum set cover (pure stdlib).

Reads /input/<id>.in and writes /output/<id>.out when the grader runs in file
mode; falls back to stdin/stdout otherwise.
"""

import os
import sys


def _solve(u, masks):
    full = (1 << u) - 1
    cov_all = 0
    for m in masks:
        cov_all |= m
    if cov_all != full:
        return -1

    # drop empties, dedupe, and remove sets contained in another set
    ms = sorted({m for m in masks if m}, key=lambda x: -x.bit_count())
    keep = []
    for m in ms:
        for k in keep:
            if m & ~k == 0:
                break
        else:
            keep.append(m)
    ms = keep
    if full in ms:
        return 1

    # element dominance: element a is redundant when some b has cov[b] <= cov[a]
    cov = [0] * u
    for i, m in enumerate(ms):
        b = m
        while b:
            low = b & -b
            cov[low.bit_length() - 1] |= 1 << i
            b ^= low
    kept = []
    for e in sorted(range(u), key=lambda e: cov[e].bit_count()):
        ce = cov[e]
        for k in kept:
            if cov[k] & ~ce == 0:
                break
        else:
            kept.append(e)

    target = full
    if len(kept) < u:
        target = 0
        for e in kept:
            target |= 1 << e
        ms = sorted({m & target for m in ms} - {0}, key=lambda x: -x.bit_count())
        keep = []
        for m in ms:
            for k in keep:
                if m & ~k == 0:
                    break
            else:
                keep.append(m)
        ms = keep
        if target in ms:
            return 1

    # greedy upper bound
    unc = target
    ub = 0
    while unc:
        best = 0
        bestm = 0
        for m in ms:
            g = (m & unc).bit_count()
            if g > best:
                best = g
                bestm = m
        if not best:
            break
        unc &= ~bestm
        ub += 1
    if ub <= 1:
        return ub

    # per-element candidate sets and conflict masks (union of covering sets)
    by_elem = [[] for _ in range(u)]
    for m in ms:
        b = m
        while b:
            low = b & -b
            by_elem[low.bit_length() - 1].append(m)
            b ^= low
    conflict = [0] * u
    for e in range(u):
        c = 0
        for m in by_elem[e]:
            c |= m
        conflict[e] = c

    # size lower bound: fewest sets whose total size covers the target
    sizes = sorted((m.bit_count() for m in ms), reverse=True)
    need = target.bit_count()
    lb = 1
    tot = 0
    for i, sz in enumerate(sizes):
        tot += sz
        if tot >= need:
            lb = i + 1
            break
    maxsz = sizes[0]

    # packing lower bounds (two deterministic orders)
    pool = target
    cnt = 0
    while pool:
        e = (pool & -pool).bit_length() - 1
        cnt += 1
        pool &= ~conflict[e]
    if cnt > lb:
        lb = cnt
    pool = target
    cnt = 0
    while pool:
        beste = (pool & -pool).bit_length() - 1
        bestn = 1 << 30
        b = pool
        while b:
            low = b & -b
            e = low.bit_length() - 1
            n = (conflict[e] & pool).bit_count()
            if n < bestn:
                bestn = n
                beste = e
            b ^= low
        cnt += 1
        pool &= ~conflict[beste]
    if cnt > lb:
        lb = cnt

    if lb >= ub:
        return ub

    cnt_e = [len(by_elem[e]) for e in range(u)]
    bc = int.bit_count
    memo = {}

    def can(unc, k):
        if not unc:
            return True
        if k <= 0:
            return False
        prev = memo.get(unc)
        if prev is not None and prev >= k:
            return False
        if (bc(unc) + maxsz - 1) // maxsz > k:
            memo[unc] = k
            return False
        # packing prune
        pool = unc
        c = 0
        while pool:
            c += 1
            if c > k:
                memo[unc] = k
                return False
            pool &= ~conflict[(pool & -pool).bit_length() - 1]
        # branch on the element whose set-family has the smallest union within unc
        # (local-conflict heuristic: sets covering e should collectively cover fewest
        # unc elements so choosing them doesn't waste coverage budget)
        beste = (unc & -unc).bit_length() - 1
        bestn = 1 << 30
        b = unc & ~(1 << beste)
        while b:
            low = b & -b
            e = low.bit_length() - 1
            ce = conflict[e] & unc
            # tiebreak: prefer fewer global sets, then larger individual gain
            n = bc(ce)
            t = (n, cnt_e[e], -bc(ce))
            if t < (bestn, 1 << 30, -1):
                bestn = n
                beste = e
            b ^= low
        cand = []
        for m in by_elem[beste]:
            x = m & unc
            if x:
                cand.append(x)
        cand.sort(key=bc, reverse=True)
        pick = []
        for x in cand:
            for p in pick:
                if x & ~p == 0:
                    break
            else:
                pick.append(x)
        for x in pick:
            if can(unc & ~x, k - 1):
                return True
        memo[unc] = k
        return False

    for k in range(lb, ub):
        if can(target, k):
            return k
    return ub


def solve_batch(data):
    vals = list(map(int, data.split()))
    pos = 0
    t = vals[pos]
    pos += 1
    out = []
    for _ in range(t):
        u = vals[pos]
        n = vals[pos + 1]
        pos += 2
        masks = []
        for _ in range(n):
            k = vals[pos]
            pos += 1
            m = 0
            for j in range(pos, pos + k):
                m |= 1 << vals[j]
            pos += k
            masks.append(m)
        out.append(str(_solve(u, masks)))
    return ("\n".join(out) + "\n").encode()


def run_files(indir, outdir):
    names = sorted(n for n in os.listdir(indir) if n.endswith(".in"))
    if names:
        os.makedirs(outdir, exist_ok=True)
    for name in names:
        with open(os.path.join(indir, name), "rb") as f:
            data = f.read()
        res = solve_batch(data)
        with open(os.path.join(outdir, name[:-3] + ".out"), "wb") as f:
            f.write(res)


def main():
    indir = "/input"
    if os.path.isdir(indir) and any(n.endswith(".in") for n in os.listdir(indir)):
        run_files(indir, "/output")
        return
    sys.stdout.buffer.write(solve_batch(sys.stdin.buffer.read()))


if __name__ == "__main__":
    main()
