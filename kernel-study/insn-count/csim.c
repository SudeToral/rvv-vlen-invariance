// QEMU TCG plugin: data-cache simulation with kernel attribution, for traffic per MAC (E7).
//
// usage: qemu-riscv64 -plugin libcsim.so,sym=NAME[,sym=NAME...],cache=SPEC[,cache=SPEC...][,map=hash|virt][,seed=N]
//                     [,trace=PATH[,tracecoal=0]]
//   seed: varies the pseudo-random page -> frame mapping (default 0 = the E7 mapping; review R5)
//   trace: writes every accessed line, before page mapping, as uint64 vline << 2 | counted << 1 | write
//          (R7 differential test, pysim.py). Consecutive accesses to one line are merged (write OR-ed,
//          counted of the first), exact under LRU; tracecoal=0 writes them unmerged.
//   SPEC = name:L1KB:L1WAYS:L2KB:L2WAYS[:L3KB:L3WAYS]   (64-byte lines, LRU, write-allocate, write-back)
// Every data access of the program goes through every simulated hierarchy (so caches warm up as
// they would), but only accesses made by instructions inside the named functions are counted.
// A miss at one level is a 64-byte fill from the next; a dirty line evicted from the last level
// is a 64-byte write-back to memory (mem_wb_lines: write-backs caused by kernel accesses).
// Kernel-written data (R7, 2026-11-05): each dirty line remembers whether a kernel access wrote it;
// mem_wbk_lines counts memory write-backs of such lines whoever evicts them (also after the kernel),
// flushk_lines the distinct such lines still dirty at exit (they reach memory later); their sum is
// the memory write traffic of the kernel's data. map=hash (default) gives each 4 KiB page a pseudo-random
// frame, like an OS's physical pages; map=virt indexes caches by virtual address.
// One vCPU (single-threaded programs).
#include <glib.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <qemu-plugin.h>

QEMU_PLUGIN_EXPORT int qemu_plugin_version = QEMU_PLUGIN_VERSION;

#define LINE_SHIFT 6
#define MAX_SYMS   48  // 16 until 2026-11-08 (Q4_0 symbols), 32 until 2026-11-09 (PR #20723 symbols)
#define MAX_HIER   4
#define MAX_LEVELS 3

typedef struct {
    uint64_t * tags;  // sets * ways; 0 = invalid, else line number + 1
    uint64_t * stamp; // LRU time of each way
    uint8_t *  dirty;  // 0 clean, 1 dirty, 2 dirty with kernel-written data
    uint64_t   sets, ways, clock;
} cache;

typedef struct {
    char *   name;
    int      levels;
    cache    c[MAX_LEVELS];
    uint64_t misses[MAX_LEVELS];  // kernel accesses only: lines filled into level i
    uint64_t mem_writebacks;      // kernel accesses only: dirty lines written to memory
    uint64_t mem_wbk;             // any access: kernel-written lines written to memory
    uint64_t flushk;              // kernel-written lines still dirty at exit
} hierarchy;

static char *    syms[MAX_SYMS];
static int       n_syms;
static hierarchy hier[MAX_HIER];
static int       n_hier;
static uint64_t  kernel_load_bytes, kernel_store_bytes, kernel_accesses;
static int       map_virt;
static uint64_t  map_seed;
static FILE *    trace_fp;
static int       trace_coal = 1;
static uint64_t  trace_pend = UINT64_MAX;  // pending merged record

static void trace_line(uint64_t vline, int counted, int write) {
    if (trace_coal && trace_pend != UINT64_MAX && trace_pend >> 2 == vline) {
        trace_pend |= (uint64_t) write;
        return;
    }
    if (trace_pend != UINT64_MAX) fwrite(&trace_pend, sizeof(trace_pend), 1, trace_fp);
    trace_pend = vline << 2 | (uint64_t) counted << 1 | (uint64_t) write;
}

// splitmix64 finalizer: fixed pseudo-random page -> frame mapping (collisions negligible in 40 bits)
static uint64_t page_frame(uint64_t page) {
    uint64_t z = page + 0x9e3779b97f4a7c15ull * (map_seed + 1);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return (z ^ (z >> 31)) & ((1ull << 40) - 1);
}

static void cache_init(cache * c, uint64_t kib, uint64_t ways) {
    const uint64_t lines = kib * 1024 >> LINE_SHIFT;
    c->ways  = ways;
    c->sets  = lines / ways;
    c->tags  = g_new0(uint64_t, lines);
    c->stamp = g_new0(uint64_t, lines);
    c->dirty = g_new0(uint8_t, lines);
}

// Looks up a line; on a miss inserts it, evicting the LRU way. Returns 1 on hit.
// write: 0 read, 1 write, 2 write of kernel data (a line keeps the highest value it was written with).
// *victim_dirty / *victim are set (to the victim's dirty value) when a dirty line is evicted.
static int cache_access(cache * c, uint64_t line, int write, int * victim_dirty, uint64_t * victim) {
    const uint64_t set  = line % c->sets;
    uint64_t *     tags = c->tags + set * c->ways;
    uint64_t       lru  = 0;
    *victim_dirty = 0;
    c->clock++;
    for (uint64_t w = 0; w < c->ways; w++) {
        if (tags[w] == line + 1) {
            c->stamp[set * c->ways + w] = c->clock;
            if (write > c->dirty[set * c->ways + w]) c->dirty[set * c->ways + w] = (uint8_t) write;
            return 1;
        }
        if (c->stamp[set * c->ways + w] < c->stamp[set * c->ways + lru]) lru = w;
    }
    const uint64_t i = set * c->ways + lru;
    if (tags[lru] && c->dirty[i]) {
        *victim_dirty = c->dirty[i];
        *victim       = tags[lru] - 1;
    }
    tags[lru]   = line + 1;
    c->stamp[i] = c->clock;
    c->dirty[i] = (uint8_t) write;
    return 0;
}

// Write-back of a dirty line (dirty value d) into level `lvl` (or memory past the last level).
static void writeback(hierarchy * h, int lvl, uint64_t line, int d, int counted) {
    if (lvl == h->levels) {
        if (counted) h->mem_writebacks++;
        if (d == 2) h->mem_wbk++;
        return;
    }
    int      vd;
    uint64_t v;
    cache_access(&h->c[lvl], line, d, &vd, &v);
    if (vd) writeback(h, lvl + 1, v, vd, counted);
}

static void hier_access(hierarchy * h, uint64_t line, int write, int counted) {
    for (int lvl = 0; lvl < h->levels; lvl++) {
        int      vd;
        uint64_t v;
        // only level 0 sees the write; lower levels are filled clean and dirtied by write-backs
        const int hit = cache_access(&h->c[lvl], line, lvl == 0 && write ? 1 + counted : 0, &vd, &v);
        if (vd) writeback(h, lvl + 1, v, vd, counted);
        if (hit) return;
        if (counted) h->misses[lvl]++;
    }
}

static void mem_cb(unsigned int vcpu, qemu_plugin_meminfo_t info, uint64_t vaddr, void * udata) {
    (void) vcpu;
    const int      counted = udata != NULL;
    const int      write   = qemu_plugin_mem_is_store(info);
    const uint64_t size    = 1u << qemu_plugin_mem_size_shift(info);
    const uint64_t first = vaddr >> LINE_SHIFT, last = (vaddr + size - 1) >> LINE_SHIFT;
    if (counted) {
        kernel_accesses++;
        if (write) kernel_store_bytes += size; else kernel_load_bytes += size;
    }
    for (uint64_t line = first; line <= last; line++) {
        if (trace_fp) trace_line(line, counted, write);
        const uint64_t l = map_virt ? line : page_frame(line >> 6) << 6 | (line & 63);
        for (int i = 0; i < n_hier; i++) hier_access(&hier[i], l, write, counted);
    }
}

static void tb_trans(qemu_plugin_id_t id, struct qemu_plugin_tb * tb) {
    (void) id;
    const size_t n = qemu_plugin_tb_n_insns(tb);
    for (size_t i = 0; i < n; i++) {
        struct qemu_plugin_insn * insn = qemu_plugin_tb_get_insn(tb, i);
        const char * name   = qemu_plugin_insn_symbol(insn);
        void *       inside = NULL;
        for (int s = 0; name && s < n_syms; s++) {
            if (strcmp(name, syms[s]) == 0) inside = (void *) 1;
        }
        qemu_plugin_register_vcpu_mem_cb(insn, mem_cb, QEMU_PLUGIN_CB_NO_REGS, QEMU_PLUGIN_MEM_RW, inside);
    }
}

static void at_exit(qemu_plugin_id_t id, void * p) {
    (void) id;
    (void) p;
    if (trace_fp) {
        if (trace_pend != UINT64_MAX) fwrite(&trace_pend, sizeof(trace_pend), 1, trace_fp);
        fclose(trace_fp);
    }
    g_autofree char * head = g_strdup_printf("csim kernel accesses=%" PRIu64 " load_bytes=%" PRIu64
                                             " store_bytes=%" PRIu64 "\n",
                                             kernel_accesses, kernel_load_bytes, kernel_store_bytes);
    qemu_plugin_outs(head);
    for (int i = 0; i < n_hier; i++) {
        hierarchy * h = &hier[i];
        // distinct kernel-written dirty lines in any level (one memory write each, eventually)
        g_autoptr(GHashTable) seen = g_hash_table_new(g_int64_hash, g_int64_equal);
        for (int l = 0; l < h->levels; l++) {
            const cache * c = &h->c[l];
            for (uint64_t j = 0; j < c->sets * c->ways; j++) {
                if (c->tags[j] && c->dirty[j] == 2 && !g_hash_table_contains(seen, &c->tags[j])) {
                    g_hash_table_add(seen, &c->tags[j]);
                    h->flushk++;
                }
            }
        }
        GString *         s = g_string_new(NULL);
        g_string_append_printf(s, "csim cache=%s", h->name);
        for (int l = 0; l < h->levels; l++) {
            g_string_append_printf(s, " l%d_miss_lines=%" PRIu64, l + 1, h->misses[l]);
        }
        g_string_append_printf(s, " mem_wb_lines=%" PRIu64 " mem_wbk_lines=%" PRIu64 " flushk_lines=%" PRIu64 "\n",
                               h->mem_writebacks, h->mem_wbk, h->flushk);
        qemu_plugin_outs(s->str);
        g_string_free(s, TRUE);
    }
}

static int parse_cache(const char * spec) {
    if (n_hier == MAX_HIER) return -1;
    g_auto(GStrv) f = g_strsplit(spec, ":", 0);
    const int n = g_strv_length(f);
    if (n != 5 && n != 7) return -1;
    hierarchy * h = &hier[n_hier++];
    h->name   = g_strdup(f[0]);
    h->levels = (n - 1) / 2;
    for (int l = 0; l < h->levels; l++) {
        const uint64_t kib = strtoull(f[1 + 2 * l], NULL, 10), ways = strtoull(f[2 + 2 * l], NULL, 10);
        if (!kib || !ways || (kib * 1024 >> LINE_SHIFT) % ways) return -1;
        cache_init(&h->c[l], kib, ways);
    }
    return 0;
}

QEMU_PLUGIN_EXPORT int qemu_plugin_install(qemu_plugin_id_t id, const qemu_info_t * info, int argc, char ** argv) {
    (void) info;
    for (int i = 0; i < argc; i++) {
        if (strncmp(argv[i], "sym=", 4) == 0 && n_syms < MAX_SYMS) {
            syms[n_syms++] = g_strdup(argv[i] + 4);
        } else if (strncmp(argv[i], "cache=", 6) == 0 && parse_cache(argv[i] + 6) == 0) {
            continue;
        } else if (strncmp(argv[i], "seed=", 5) == 0) {
            map_seed = strtoull(argv[i] + 5, NULL, 10);
        } else if (strncmp(argv[i], "trace=", 6) == 0) {
            trace_fp = fopen(argv[i] + 6, "wb");
            if (!trace_fp) {
                perror("csim: trace");
                return -1;
            }
            setvbuf(trace_fp, NULL, _IOFBF, 1 << 22);
        } else if (strcmp(argv[i], "tracecoal=0") == 0 || strcmp(argv[i], "tracecoal=1") == 0) {
            trace_coal = argv[i][10] == '1';
        } else if (strcmp(argv[i], "map=hash") == 0 || strcmp(argv[i], "map=virt") == 0) {
            map_virt = argv[i][4] == 'v';
        } else {
            fprintf(stderr, "csim: bad argument %s\n", argv[i]);
            return -1;
        }
    }
    if (n_syms == 0 || n_hier == 0) {
        fprintf(stderr, "csim: need sym=NAME and cache=SPEC\n");
        return -1;
    }
    qemu_plugin_register_vcpu_tb_trans_cb(id, tb_trans);
    qemu_plugin_register_atexit_cb(id, at_exit, NULL);
    return 0;
}
