#!/usr/bin/env python3
"""R7 reference cache simulator: replays a csim trace (csim.c trace=PATH) with plain Python LRU.

Written from csim's documented semantics, not its code: 64-byte lines; per level set-associative
true LRU (an OrderedDict per set, no time stamps); write-allocate, write-back; only level 1 sees
the write, lower levels are filled clean; a dirty victim is written back into the next level
(allocating there, dirty, possibly evicting further) before the miss goes on to that level; a
dirty line evicted from the last level is a memory write-back. A miss at a level is one line
filled into it. Only counted (kernel) accesses add to the counters; all accesses update state.
Page mapping: splitmix64 frame per 4 KiB page (seed as csim), or virtual (--map virt).

usage: pysim.py TRACE SPEC [SPEC ...] [--map hash|virt] [--seed N] [--full] [--kernel-only]
  SPEC     name:L1KB:L1WAYS:L2KB:L2WAYS[:L3KB:L3WAYS], as csim's cache=
  --full         every level fully associative with the same capacity (capacity vs conflict misses)
  --kernel-only  drop accesses outside the kernel (pressure from the rest of the program)
Prints lines in csim's format: csim cache=NAME l1_miss_lines=.. l2_miss_lines=.. mem_wb_lines=..
plus cold=.. (counted accesses to lines never accessed before).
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
        self.sets = [OrderedDict() for _ in range(self.nsets)]  # line -> dirty, oldest first

    def access(self, line, write):
        """returns (hit, dirty victim or None)"""
        s = self.sets[line % self.nsets]
        if line in s:
            s.move_to_end(line)
            if write:
                s[line] = True
            return True, None
        victim = None
        if len(s) == self.ways:
            v, d = s.popitem(last=False)
            if d:
                victim = v
        s[line] = bool(write)
        return False, victim


class Hierarchy:
    def __init__(self, spec, full):
        f = spec.split(':')
        self.name = f[0]
        self.levels = [Level(int(f[i]), int(f[i + 1]), full) for i in range(1, len(f), 2)]
        self.misses = [0] * len(self.levels)
        self.mem_wb = 0

    def writeback(self, lvl, line, counted):
        while True:
            if lvl == len(self.levels):
                self.mem_wb += counted
                return
            _, victim = self.levels[lvl].access(line, True)
            if victim is None:
                return
            lvl, line = lvl + 1, victim

    def access(self, line, write, counted):
        for lvl, level in enumerate(self.levels):
            hit, victim = level.access(line, write and lvl == 0)
            if victim is not None:
                self.writeback(lvl + 1, victim, counted)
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
        print(f'csim cache={h.name} {lv} mem_wb_lines={h.mem_wb} cold={cold}')


if __name__ == '__main__':
    sys.exit(main())
