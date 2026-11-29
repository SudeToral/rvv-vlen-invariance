// Shared-cache replay of N per-thread csim traces (4-thread method fix, 2026-11-06; review of R7, M4).
//
// usage: mtsim RANGES BATCH SPEC@SEED[,SPEC@SEED...] TRACE0 [TRACE1 ...]
//   RANGES driver's DRIVER_RANGES file (shared buffers); lines outside it are private to a thread
//   BATCH  records taken from each thread in turn (round-robin interleave)
//   SPEC   name:L1KB:L1WAYS:L2KB:L2WAYS[:L3KB:L3WAYS]: L1 private per thread, lower levels shared;
//          SEED = page-hash seed as csim's seed=N; several hierarchies are simulated at once;
//          SPEC@SEED/rand or /plru replaces LRU in every level of that hierarchy (replacement
//          sensitivity, 2026-11-06): rand = random victim (xorshift64, seeded by SEED), plru = tree
//          pseudo-LRU (ways a power of 2); both fill invalid ways first. Default LRU = csim/pysim.
//   TRACEi csim trace=... of thread i (files or FIFOs)
// Thread 0's records before its first kernel access (eviction, warm-up) are replayed first; the
// other threads' records before their first kernel access are skipped; each thread's records after
// its last kernel access are dropped. The kernel phases (first to last kernel record of each thread)
// are then interleaved: BATCH records of thread 0, of thread 1, ..., round-robin, until all end.
// Cache semantics as csim.c (LRU, write-allocate, write-back, non-inclusive, only L1 sees writes,
// dirty victim written back before the fill continues; dirty value 2 = kernel-written data).
// Prints csim's counters per hierarchy, summed over threads. With one trace (no private tagging) the
// fill and mem_wb counts equal csim's exactly; mem_wbk + flushk equals csim's sum (the dropped tail
// only moves lines between the two). Reference implementation: pysim.py --mt.
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_T      16
#define MAX_H      8
#define MAX_LEVELS 3

typedef struct {
    uint64_t * tags;  // line + 1, 0 = invalid
    uint64_t * stamp;
    uint8_t *  dirty;
    uint64_t   sets, ways, clock;
    int        policy;  // 0 LRU, 1 random, 2 tree PLRU
    uint64_t   rng;
    uint8_t *  plru;    // ways - 1 tree bits per set (1 = victim search goes right)
} cache;

typedef struct {
    char *   name;
    uint64_t seed;
    cache    l1[MAX_T], lower[MAX_LEVELS - 1];
    int      nlower;
    uint64_t misses[MAX_LEVELS], mem_wb, mem_wbk;
} hierarchy;

static hierarchy hier[MAX_H];
static int       nhier, nthreads;

static void cache_init(cache * c, uint64_t kib, uint64_t ways, int policy, uint64_t seed) {
    const uint64_t lines = kib * 1024 / 64;
    c->ways   = ways;
    c->sets   = lines / ways;
    c->tags   = calloc(lines, sizeof(uint64_t));
    c->stamp  = calloc(lines, sizeof(uint64_t));
    c->dirty  = calloc(lines, 1);
    c->policy = policy;
    c->rng    = 0x9e3779b97f4a7c15ull * (seed + 1) | 1;
    c->plru   = policy == 2 ? calloc(c->sets * ways, 1) : NULL;
}

// tree PLRU: on a touch, point every node on the path away from way w
static void plru_touch(cache * c, uint64_t set, uint64_t w) {
    uint8_t * t = c->plru + set * c->ways;
    uint64_t  node = 0;
    for (uint64_t lo = 0, n = c->ways; n > 1; n /= 2) {
        const int right = w >= lo + n / 2;
        t[node] = (uint8_t) !right;
        node    = 2 * node + 1 + right;
        lo += right ? n / 2 : 0;
    }
}

static uint64_t plru_victim(cache * c, uint64_t set) {
    const uint8_t * t = c->plru + set * c->ways;
    uint64_t        node = 0, lo = 0;
    for (uint64_t n = c->ways; n > 1; n /= 2) {
        const int right = t[node];
        node = 2 * node + 1 + right;
        lo += right ? n / 2 : 0;
    }
    return lo;
}

static uint64_t victim_way(cache * c, uint64_t set, uint64_t lru) {
    const uint64_t base = set * c->ways;
    if (c->policy == 0) return lru;
    for (uint64_t w = 0; w < c->ways; w++) {
        if (!c->tags[base + w]) return w;
    }
    if (c->policy == 2) return plru_victim(c, set);
    c->rng ^= c->rng << 13;
    c->rng ^= c->rng >> 7;
    c->rng ^= c->rng << 17;
    return c->rng % c->ways;
}

// returns 1 on hit; *vd = victim's dirty value (0 if none), *v = victim line
static int cache_access(cache * c, uint64_t line, int write, int * vd, uint64_t * v) {
    const uint64_t set = line % c->sets, base = set * c->ways;
    uint64_t       lru = 0;
    *vd = 0;
    c->clock++;
    for (uint64_t w = 0; w < c->ways; w++) {
        if (c->tags[base + w] == line + 1) {
            c->stamp[base + w] = c->clock;
            if (write > c->dirty[base + w]) c->dirty[base + w] = (uint8_t) write;
            if (c->plru) plru_touch(c, set, w);
            return 1;
        }
        if (c->stamp[base + w] < c->stamp[base + lru]) lru = w;
    }
    const uint64_t vw = victim_way(c, set, lru), i = base + vw;
    if (c->tags[i] && c->dirty[i]) {
        *vd = c->dirty[i];
        *v  = c->tags[i] - 1;
    }
    c->tags[i]  = line + 1;
    c->stamp[i] = c->clock;
    c->dirty[i] = (uint8_t) write;
    if (c->plru) plru_touch(c, set, vw);
    return 0;
}

static cache * level(hierarchy * h, int t, int lvl) { return lvl == 0 ? &h->l1[t] : &h->lower[lvl - 1]; }

static void writeback(hierarchy * h, int t, int lvl, uint64_t line, int d, int counted) {
    if (lvl == 1 + h->nlower) {
        h->mem_wb += counted;
        h->mem_wbk += d == 2;
        return;
    }
    int      vd;
    uint64_t v;
    cache_access(level(h, t, lvl), line, d, &vd, &v);
    if (vd) writeback(h, t, lvl + 1, v, vd, counted);
}

static void access_line(hierarchy * h, int t, uint64_t line, int write, int counted) {
    for (int lvl = 0; lvl <= h->nlower; lvl++) {
        int      vd;
        uint64_t v;
        const int hit = cache_access(level(h, t, lvl), line, lvl == 0 && write ? 1 + counted : 0, &vd, &v);
        if (vd) writeback(h, t, lvl + 1, v, vd, counted);
        if (hit) return;
        h->misses[lvl] += counted;
    }
}

static uint64_t page_frame(uint64_t page, uint64_t seed) {  // csim.c's splitmix64 mapping
    uint64_t z = page + 0x9e3779b97f4a7c15ull * (seed + 1);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return (z ^ (z >> 31)) & ((1ull << 40) - 1);
}

static uint64_t rlo[8], rhi[8];  // shared ranges, in lines
static int      nr;

static void replay(int t, uint64_t rec) {
    uint64_t vline = rec >> 2;
    int      shared = 0;
    for (int i = 0; i < nr; i++) shared |= vline >= rlo[i] && vline < rhi[i];
    if (!shared && nthreads > 1) vline |= (uint64_t) (t + 1) << 52;  // thread-private copy
    for (int i = 0; i < nhier; i++) {
        hierarchy * h = &hier[i];
        access_line(h, t, page_frame(vline >> 6, h->seed) << 6 | (vline & 63), rec & 1, (rec >> 1) & 1);
    }
}

// per-thread reader: holds back non-kernel records until the next kernel record (tail dropping)
typedef struct {
    FILE *     f;
    uint64_t * pend;
    size_t     npend, cap, out;  // pending records, of which [out, npend) not yet replayed
    int        eof;
} reader;

static int next_rec(reader * r, uint64_t * rec) {  // next record that is not in the dropped tail
    for (;;) {
        if (r->out < r->npend && (r->pend[r->npend - 1] >> 1 & 1)) {  // flushable up to a kernel record
            *rec = r->pend[r->out++];
            if (r->out == r->npend) r->out = r->npend = 0;
            return 1;
        }
        if (r->eof) return 0;
        uint64_t x;
        if (fread(&x, sizeof(x), 1, r->f) != 1) {
            r->eof = 1;
            continue;
        }
        if (r->npend == r->cap) {
            r->cap  = r->cap ? 2 * r->cap : 1 << 16;
            r->pend = realloc(r->pend, r->cap * sizeof(uint64_t));
        }
        r->pend[r->npend++] = x;
    }
}

static int cmp_u64(const void * a, const void * b) {
    const uint64_t x = *(const uint64_t *) a, y = *(const uint64_t *) b;
    return x < y ? -1 : x > y;
}

static int parse_hier(char * item) {  // name:...@seed
    if (nhier == MAX_H) return -1;
    hierarchy * h  = &hier[nhier++];
    char *      at = strchr(item, '@');
    if (!at) return -1;
    *at     = 0;
    h->seed = strtoull(at + 1, NULL, 10);
    char * pol = strchr(at + 1, '/');
    int    policy = 0;
    if (pol) {
        if (strcmp(pol, "/rand") == 0) policy = 1;
        else if (strcmp(pol, "/plru") == 0) policy = 2;
        else return -1;
    }
    char * save;
    h->name = strtok_r(item, ":", &save);
    uint64_t f[6];
    int      nf = 0;
    for (char * tok; nf < 6 && (tok = strtok_r(NULL, ":", &save));) f[nf++] = strtoull(tok, NULL, 10);
    if (nf != 4 && nf != 6) return -1;
    if (policy == 2) {
        for (int l = 0; l < nf / 2; l++) {
            if (f[1 + 2 * l] & (f[1 + 2 * l] - 1)) return -1;  // plru needs power-of-2 ways
        }
    }
    for (int t = 0; t < nthreads; t++) cache_init(&h->l1[t], f[0], f[1], policy, h->seed * 31 + (uint64_t) t);
    h->nlower = nf / 2 - 1;
    for (int l = 0; l < h->nlower; l++) cache_init(&h->lower[l], f[2 + 2 * l], f[3 + 2 * l], policy, h->seed * 31 + 17 + (uint64_t) l);
    return 0;
}

static uint64_t flushk(hierarchy * h) {  // distinct kernel-written lines still dirty anywhere
    size_t     cap = 0, n = 0;
    uint64_t * all = NULL;
    for (int c = 0; c < nthreads + h->nlower; c++) {
        cache * k = c < nthreads ? &h->l1[c] : &h->lower[c - nthreads];
        for (uint64_t j = 0; j < k->sets * k->ways; j++) {
            if (k->tags[j] && k->dirty[j] == 2) {
                if (n == cap) all = realloc(all, (cap = cap ? 2 * cap : 1 << 16) * sizeof(uint64_t));
                all[n++] = k->tags[j];
            }
        }
    }
    qsort(all, n, sizeof(uint64_t), cmp_u64);
    uint64_t d = 0;
    for (size_t i = 0; i < n; i++) d += i == 0 || all[i] != all[i - 1];
    free(all);
    return d;
}

int main(int argc, char ** argv) {
    if (argc < 5 || argc - 4 > MAX_T) {
        fprintf(stderr, "usage: mtsim RANGES BATCH SPEC@SEED[,SPEC@SEED...] TRACE0 [TRACE1 ...]\n");
        return 2;
    }
    nthreads = argc - 4;
    const long batch = atol(argv[2]);
    char *     save;
    for (char * item = strtok_r(strdup(argv[3]), ",", &save); item; item = strtok_r(NULL, ",", &save)) {
        if (parse_hier(item)) {
            fprintf(stderr, "mtsim: bad SPEC@SEED %s\n", item);
            return 2;
        }
    }
    if (batch < 1 || nhier == 0) {
        fprintf(stderr, "mtsim: bad BATCH or no hierarchy\n");
        return 2;
    }
    FILE * rf = fopen(argv[1], "r");
    if (!rf) { perror(argv[1]); return 2; }
    uint64_t lo, hi;
    while (nr < 8 && fscanf(rf, "%" SCNx64 " %" SCNx64, &lo, &hi) == 2) {
        rlo[nr] = lo >> 6;
        rhi[nr] = (hi + 63) >> 6;
        nr++;
    }
    fclose(rf);

    reader r[MAX_T] = { 0 };
    for (int t = 0; t < nthreads; t++) {
        r[t].f = fopen(argv[4 + t], "rb");
        if (!r[t].f) { perror(argv[4 + t]); return 2; }
        setvbuf(r[t].f, NULL, _IOFBF, 1 << 22);
    }
    // prefix: thread 0's setup replayed, the others' skipped (up to the first kernel record)
    uint64_t rec;
    int      live[MAX_T];
    for (int t = 0; t < nthreads; t++) {
        live[t] = 0;
        while (fread(&rec, sizeof(rec), 1, r[t].f) == 1) {
            if (rec >> 1 & 1) {  // the first kernel record starts thread t's batches
                r[t].pend    = malloc((r[t].cap = 1 << 16) * sizeof(uint64_t));
                r[t].pend[0] = rec;
                r[t].npend   = 1;
                live[t]      = 1;
                break;
            }
            if (t == 0) replay(0, rec);
        }
    }
    // kernel phase: round-robin batches
    for (int any = 1; any;) {
        any = 0;
        for (int t = 0; t < nthreads; t++) {
            for (long b = 0; live[t] && b < batch; b++) {
                if (next_rec(&r[t], &rec)) replay(t, rec); else live[t] = 0;
            }
            any |= live[t];
        }
    }
    for (int i = 0; i < nhier; i++) {
        hierarchy * h = &hier[i];
        printf("csim cache=%s seed=%" PRIu64, h->name, h->seed);
        for (int l = 0; l <= h->nlower; l++) printf(" l%d_miss_lines=%" PRIu64, l + 1, h->misses[l]);
        printf(" mem_wb_lines=%" PRIu64 " mem_wbk_lines=%" PRIu64 " flushk_lines=%" PRIu64 "\n", h->mem_wb,
               h->mem_wbk, flushk(h));
    }
    return 0;
}
