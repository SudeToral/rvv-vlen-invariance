#!/usr/bin/env python3
"""R7 reference cache simulator: replays a csim trace (csim.c trace=PATH) with plain Python LRU.

Written from csim's documented semantics, not its code: 64-byte lines; per level set-associative
true LRU (an OrderedDict per set, no time stamps); write-allocate, write-back; only level 1 sees
the write, lower levels are filled clean; a dirty victim is written back into the next level
(allocating there, dirty, possibly evicting further) before the miss goes on to that level; a
dirty line evicted from the last level is a memory write-back. A miss at a level is one line
filled into it. Only counted (kernel) accesses add to the counters; all accesses update state.
Page mapping: splitmix64 frame per 4 KiB page (seed as csim), or virtual (--map virt).
Kernel-written data (R7): a dirty line remembers whether a counted access wrote it (dirty 2 > 1);
mem_wbk counts memory write-backs of such lines by any access, flushk the distinct such lines
still dirty in any level at the end.

usage: pysim.py TRACE SPEC [SPEC ...] [--map hash|virt] [--seed N] [--full] [--kernel-only]
  SPEC     name:L1KB:L1WAYS:L2KB:L2WAYS[:L3KB:L3WAYS], as csim's cache=
  --full         every level fully associative with the same capacity (capacity vs conflict misses)
  --kernel-only  drop accesses outside the kernel (pressure from the rest of the program)
Prints lines in csim's format: csim cache=NAME l1_miss_lines=.. l2_miss_lines=.. mem_wb_lines=..
plus cold=.. (counted accesses to lines never accessed before).

usage: pysim.py --mt SPEC RANGES BATCH SEED TRACE0 [TRACE1 ...]
  shared-cache reference for mtsim.c (2026-11-06): L1 private per thread, lower levels shared; thread
  0's records before its first kernel record replayed, the others' skipped; each thread's kernel
  phase (first..last kernel record) interleaved round-robin, BATCH records per thread per turn;
  lines outside the RANGES (driver DRIVER_RANGES) get a per-thread tag when there are 2+ threads.
"""
import argparse
import sys
from array import array
from collections import OrderedDict

M64 = (1 << 64) - 1


def page_frame(page, seed):
    z = (page + 0x9e3779b97f4a7c15 * (seed + 1)) & M64
    z = ((z ^ (z >> 30)) * 0xbf58476d1ce4e5b9) & M64
    z = ((z ^ (z >> 27)) * 0x94d049bb133111eb) & M64
    return (z ^ (z >> 31)) & ((1 << 40) - 1)


class Level:
    def __init__(self, kib, ways, full):
        lines = kib * 1024 // 64
        self.ways = lines if full else ways
        self.nsets = lines // self.ways
        self.sets = [OrderedDict() for _ in range(self.nsets)]  # line -> dirty (0/1/2), oldest first

    def access(self, line, write):
        """write 0/1/2; returns (hit, (victim line, its dirty value) or None)"""
        s = self.sets[line % self.nsets]
        if line in s:
            s.move_to_end(line)
            if write > s[line]:
                s[line] = write
            return True, None
        victim = None
        if len(s) == self.ways:
            v, d = s.popitem(last=False)
            if d:
                victim = (v, d)
        s[line] = write
        return False, victim


class Hierarchy:
    def __init__(self, spec, full):
        f = spec.split(':')
        self.name = f[0]
        self.levels = [Level(int(f[i]), int(f[i + 1]), full) for i in range(1, len(f), 2)]
        self.misses = [0] * len(self.levels)
        self.mem_wb = 0
        self.mem_wbk = 0

    def writeback(self, lvl, line, d, counted):
        while True:
            if lvl == len(self.levels):
                self.mem_wb += counted
                self.mem_wbk += d == 2
                return
            _, victim = self.levels[lvl].access(line, d)
            if victim is None:
                return
            lvl, (line, d) = lvl + 1, victim

    def flushk(self):
        return len({ln for lv in self.levels for st in lv.sets for ln, d in st.items() if d == 2})

    def access(self, line, write, counted):
        for lvl, level in enumerate(self.levels):
            hit, victim = level.access(line, (1 + counted) if write and lvl == 0 else 0)
            if victim is not None:
                self.writeback(lvl + 1, victim[0], victim[1], counted)
            if hit:
                return
            self.misses[lvl] += counted


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('trace')
    ap.add_argument('specs', nargs='+')
    ap.add_argument('--map', default='hash', choices=['hash', 'virt'])
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--full', action='store_true')
    ap.add_argument('--kernel-only', action='store_true')
    a = ap.parse_args()
    hs = [Hierarchy(s, a.full) for s in a.specs]
    seen, cold, frames = set(), 0, {}
    with open(a.trace, 'rb') as f:
        while True:
            buf = array('Q')
            try:
                buf.fromfile(f, 1 << 20)
            except EOFError:
                pass
            if not buf:
                break
            for rec in buf:
                write, counted, vline = rec & 1, (rec >> 1) & 1, rec >> 2
                if a.kernel_only and not counted:
                    continue
                if a.map == 'virt':
                    line = vline
                else:
                    page = vline >> 6
                    fr = frames.get(page)
                    if fr is None:
                        fr = frames[page] = page_frame(page, a.seed)
                    line = fr << 6 | (vline & 63)
                if counted and line not in seen:
                    cold += 1
                seen.add(line)
                for h in hs:
                    h.access(line, write, counted)
            if len(buf) < (1 << 20):
                break
    for h in hs:
        lv = ' '.join(f'l{i + 1}_miss_lines={m}' for i, m in enumerate(h.misses))
        print(f'csim cache={h.name} {lv} mem_wb_lines={h.mem_wb} mem_wbk_lines={h.mem_wbk} '
              f'flushk_lines={h.flushk()} cold={cold}')


def load(path):
    a = array('Q')
    with open(path, 'rb') as f:
        a.frombytes(f.read())
    return a


def mt_main(argv):
    spec, ranges, batch, seed, paths = argv[0], argv[1], int(argv[2]), int(argv[3]), argv[4:]
    f = spec.split(':')
    name, sizes = f[0], [(int(f[i]), int(f[i + 1])) for i in range(1, len(f), 2)]
    n = len(paths)
    l1s = [Level(*sizes[0], False) for _ in range(n)]
    shared = [Level(kib, ways, False) for kib, ways in sizes[1:]]
    nlev = len(sizes)
    misses, wb, wbk = [0] * nlev, [0], [0]
    rng = []
    for line in open(ranges):
        lo, hi = (int(x, 16) for x in line.split())
        rng.append((lo // 64, (hi + 63) // 64))

    def lev(t, i):
        return l1s[t] if i == 0 else shared[i - 1]

    def writeback(t, i, line, d, counted):
        while i < nlev:
            _, victim = lev(t, i).access(line, d)
            if victim is None:
                return
            i, (line, d) = i + 1, victim
        wb[0] += counted
        wbk[0] += d == 2

    frames = {}

    def replay(t, rec):
        write, counted, vline = rec & 1, (rec >> 1) & 1, rec >> 2
        if n > 1 and not any(lo <= vline < hi for lo, hi in rng):
            vline |= (t + 1) << 52
        page = vline >> 6
        if page not in frames:
            frames[page] = page_frame(page, seed)
        line = frames[page] << 6 | (vline & 63)
        for i in range(nlev):
            hit, victim = lev(t, i).access(line, (1 + counted) if write and i == 0 else 0)
            if victim is not None:
                writeback(t, i + 1, victim[0], victim[1], counted)
            if hit:
                return
            misses[i] += counted

    traces = [load(p) for p in paths]
    kern = [None] * len(traces)
    for t, tr in enumerate(traces):
        idx = [j for j, r in enumerate(tr) if (r >> 1) & 1]
        kern[t] = (idx[0], idx[-1]) if idx else None
    for j in range(kern[0][0] if kern[0] else len(traces[0])):
        replay(0, traces[0][j])
    pos = [k[0] if k else 0 for k in kern]
    end = [k[1] + 1 if k else 0 for k in kern]
    while any(pos[t] < end[t] for t in range(n)):
        for t in range(n):
            stop = min(pos[t] + batch, end[t])
            for j in range(pos[t], stop):
                replay(t, traces[t][j])
            pos[t] = max(pos[t], stop)
    dirty = {ln for lv in l1s + shared for st in lv.sets for ln, d in st.items() if d == 2}
    lv = ' '.join(f'l{i + 1}_miss_lines={m}' for i, m in enumerate(misses))
    print(f'csim cache={name} {lv} mem_wb_lines={wb[0]} mem_wbk_lines={wbk[0]} flushk_lines={len(dirty)}')


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == '--mt':
        sys.exit(mt_main(sys.argv[2:]))
    sys.exit(main())
