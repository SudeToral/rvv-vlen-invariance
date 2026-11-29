// QEMU TCG plugin (QEMU >= 9.0, register API): run-time audit of the reproducibility contract (2026-11-12).
//
// usage: qemu-riscv64 -plugin librvvaudit.so prog args
// Counts every executed RVV floating-point sum reduction, per function (ELF symbol) and opcode:
//   vfredusum / vfwredusum  unordered: the tree is implementation-defined (must not run under GGML_RVV_DET=1)
//   vfredosum / vfwredosum  ordered: the order is fixed by the specification
// For every reduction it reads the live vl and vtype and compares vl with L, the VLMAX of the same vtype at VLEN 128
// (the contract's canonical lane count, rule R1). An ordered reduction with vl > L is not wrong by itself (its elements
// may not be lane partial sums), but each such site must be explained. Single-threaded use gives exact counts; with
// more vCPUs the counters are summed atomically.
// Added 2026-11-12 (fuzz check): every executed vsetvli / vsetivli / vsetvl, per function, with the number of executions
// whose AVL lies in the window VLMAX < AVL < 2*VLMAX at the run's VLEN. Only there does RVV 1.0 let an implementation
// choose vl (ceil(AVL/2) <= vl <= VLMAX); elsewhere vl is fixed by the specification. So the window count says whether
// the RVV_FUZZ_VL setting of the fuzz QEMU can change anything in a given run.
#include <glib.h>
#include <inttypes.h>
#include <stdio.h>
#include <string.h>

#include <qemu-plugin.h>

QEMU_PLUGIN_EXPORT int qemu_plugin_version = QEMU_PLUGIN_VERSION;

enum { OP_FREDUSUM, OP_FREDOSUM, OP_FWREDUSUM, OP_FWREDOSUM, OP_VSETVL, OP_COUNT };
static const char * op_names[OP_COUNT] = { "vfredusum", "vfredosum", "vfwredusum", "vfwredosum", "vsetvl" };
static const int    op_ordered[OP_COUNT] = { 0, 1, 0, 1, 0 };

#define MAX_SITES 1024

typedef struct {
    char *   sym;
    int      op;
    uint64_t n;        // executions
    uint64_t over;     // reductions: executions with vl > L; vsetvl: executions with AVL in the vl-choice window
    uint64_t max_vl;
    uint64_t max_l;    // largest L seen (vtype may vary between executions)
} site;

static site          sites[MAX_SITES];
static int           n_sites;
static GMutex        lock;
static GHashTable *  site_of;   // "sym|op" -> site index + 1
static GHashTable *  insn_site; // vaddr -> site index + 1, so retranslation does not look up again

static struct qemu_plugin_register * reg_vl;
static struct qemu_plugin_register * reg_vtype;
static struct qemu_plugin_register * reg_x[32];  // GPRs by index (gdb names zero, ra, sp, ...)
static uint64_t vlen;

static int decode(uint32_t raw) {
    if ((raw & 0x7f) == 0x57 && ((raw >> 12) & 7) == 7) return OP_VSETVL;  // OP-V, OPCFG: vsetvli/vsetivli/vsetvl
    if ((raw & 0x7f) != 0x57 || ((raw >> 12) & 7) != 1) return -1;  // OP-V, OPFVV
    switch (raw >> 26) {
    case 0x01: return OP_FREDUSUM;
    case 0x03: return OP_FREDOSUM;
    case 0x31: return OP_FWREDUSUM;
    case 0x33: return OP_FWREDOSUM;
    default:   return -1;
    }
}

static uint64_t read_u64(struct qemu_plugin_register * r, GByteArray * buf) {
    g_byte_array_set_size(buf, 0);
    const int n = qemu_plugin_read_register(r, buf);
    g_assert(n > 0 && n <= 8);
    uint64_t v = 0;
    memcpy(&v, buf->data, n);  // target byte order = little endian
    return v;
}

static void atomic_max(uint64_t * p, uint64_t v) {
    uint64_t cur = __atomic_load_n(p, __ATOMIC_RELAXED);
    while (v > cur && !__atomic_compare_exchange_n(p, &cur, v, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
}

static uint64_t vlmax_of(uint64_t vtype, uint64_t vlen_bits) {
    const uint64_t sew = 8u << ((vtype >> 3) & 7);
    const uint32_t vlmul = vtype & 7;
    return vlmul < 4 ? (vlen_bits << vlmul) / sew : (vlen_bits >> (8 - vlmul)) / sew;
}

typedef struct { uint32_t site; uint32_t raw; } vset_info;

static void vexec(unsigned int vcpu, void * udata) {
    (void) vcpu;
    const vset_info * vi = udata;
    site * s = &sites[vi->site];
    const uint32_t raw = vi->raw, rs1 = (raw >> 15) & 31;
    uint64_t avl, vtype;
    g_autoptr(GByteArray) buf = g_byte_array_new();
    __atomic_fetch_add(&s->n, 1, __ATOMIC_RELAXED);
    if ((raw >> 30) == 3) {          // vsetivli: AVL = uimm[4:0], vtype = zimm[9:0]
        avl = rs1;
        vtype = (raw >> 20) & 0x3ff;
    } else {
        if (rs1 == 0) return;        // AVL = VLMAX (rd != x0) or keep vl (rd == x0): no choice
        avl = read_u64(reg_x[rs1], buf);
        vtype = (raw >> 31) == 0 ? (raw >> 20) & 0x7ff                          // vsetvli
                                 : read_u64(reg_x[(raw >> 20) & 31], buf);      // vsetvl: vtype in rs2
    }
    const uint64_t vlmax = vlmax_of(vtype, vlen);
    if (vlmax && avl > vlmax && avl < 2 * vlmax) __atomic_fetch_add(&s->over, 1, __ATOMIC_RELAXED);
    atomic_max(&s->max_vl, avl);
    atomic_max(&s->max_l, vlmax);
}

static void rexec(unsigned int vcpu, void * udata) {
    (void) vcpu;
    site * s = &sites[(uintptr_t) udata];
    g_autoptr(GByteArray) buf = g_byte_array_new();
    const uint64_t vl = read_u64(reg_vl, buf);
    const uint64_t vtype = read_u64(reg_vtype, buf);
    const uint64_t sew = 8u << ((vtype >> 3) & 7);
    const uint32_t vlmul = vtype & 7;
    // L = VLMAX at VLEN 128 = 128 * LMUL / SEW; LMUL = 2^vlmul for 0..3, 2^(vlmul-8) for 5..7
    const uint64_t l = vlmul < 4 ? (128u << vlmul) / sew : (128u >> (8 - vlmul)) / sew;
    __atomic_fetch_add(&s->n, 1, __ATOMIC_RELAXED);
    if (vl > l) __atomic_fetch_add(&s->over, 1, __ATOMIC_RELAXED);
    atomic_max(&s->max_vl, vl);
    atomic_max(&s->max_l, l);
}

static void tb_trans(qemu_plugin_id_t id, struct qemu_plugin_tb * tb) {
    (void) id;
    const size_t n = qemu_plugin_tb_n_insns(tb);
    for (size_t i = 0; i < n; i++) {
        struct qemu_plugin_insn * insn = qemu_plugin_tb_get_insn(tb, i);
        const size_t size = qemu_plugin_insn_size(insn);
        if (size != 4) continue;
        uint32_t raw = 0;
        qemu_plugin_insn_data(insn, &raw, 4);
        const int op = decode(raw);
        if (op < 0) continue;
        const uint64_t va = qemu_plugin_insn_vaddr(insn);
        g_mutex_lock(&lock);
        uintptr_t idx = (uintptr_t) g_hash_table_lookup(insn_site, &va);
        if (!idx) {
            const char * name = qemu_plugin_insn_symbol(insn);
            g_autofree char * key = g_strdup_printf("%s|%d", name ? name : "?", op);
            idx = (uintptr_t) g_hash_table_lookup(site_of, key);
            if (!idx) {
                if (n_sites == MAX_SITES) {
                    fprintf(stderr, "rvvaudit: more than %d sites\n", MAX_SITES);
                    abort();
                }
                sites[n_sites].sym = g_strdup(name ? name : "?");
                sites[n_sites].op = op;
                idx = (uintptr_t) ++n_sites;
                g_hash_table_insert(site_of, g_strdup(key), (gpointer) idx);
            }
            uint64_t * k = g_new(uint64_t, 1);
            *k = va;
            g_hash_table_insert(insn_site, k, (gpointer) idx);
        }
        g_mutex_unlock(&lock);
        if (op == OP_VSETVL) {
            vset_info * vi = g_new(vset_info, 1);  // per translation; small and bounded by the code size
            vi->site = (uint32_t) (idx - 1);
            vi->raw = raw;
            qemu_plugin_register_vcpu_insn_exec_cb(insn, vexec, QEMU_PLUGIN_CB_R_REGS, vi);
        } else {
            qemu_plugin_register_vcpu_insn_exec_cb(insn, rexec, QEMU_PLUGIN_CB_R_REGS, (void *) (idx - 1));
        }
    }
}

static void vcpu_init(qemu_plugin_id_t id, unsigned int vcpu) {
    (void) id;
    (void) vcpu;
    g_autoptr(GArray) regs = qemu_plugin_get_registers();
    struct qemu_plugin_register * vlenb = NULL;
    static const char * xn[32] = { "zero", "ra", "sp", "gp", "tp", "t0", "t1", "t2", "fp", "s1", "a0", "a1", "a2", "a3",
                                   "a4", "a5", "a6", "a7", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "s11",
                                   "t3", "t4", "t5", "t6" };
    for (guint i = 0; i < regs->len; i++) {
        qemu_plugin_reg_descriptor * r = &g_array_index(regs, qemu_plugin_reg_descriptor, i);
        for (int k = 1; k < 32; k++) if (strcmp(r->name, xn[k]) == 0 || (k == 8 && strcmp(r->name, "s0") == 0)) reg_x[k] = r->handle;
        if (strcmp(r->name, "vl") == 0) reg_vl = r->handle;
        else if (strcmp(r->name, "vtype") == 0) reg_vtype = r->handle;
        else if (strcmp(r->name, "vlenb") == 0) vlenb = r->handle;
    }
    for (int k = 1; k < 32; k++) {
        if (!reg_x[k]) {
            fprintf(stderr, "rvvaudit: GPR x%d not in the register list\n", k);
            abort();
        }
    }
    if (!reg_vl || !reg_vtype || !vlenb) {
        fprintf(stderr, "rvvaudit: vl/vtype/vlenb not in the register list (vector extension off?)\n");
        abort();
    }
    g_autoptr(GByteArray) buf = g_byte_array_new();
    vlen = read_u64(vlenb, buf) * 8;
}

static void at_exit(qemu_plugin_id_t id, void * p) {
    (void) id;
    (void) p;
    uint64_t tot[OP_COUNT] = { 0 }, over_ordered = 0, vl_window = 0;
    for (int i = 0; i < n_sites; i++) {
        const site * s = &sites[i];
        tot[s->op] += s->n;
        if (op_ordered[s->op]) over_ordered += s->over;
        if (s->op == OP_VSETVL) {
            vl_window += s->over;
            if (!s->over) continue;  // list only the vsetvl sites that hit the window
        }
        g_autofree char * line = g_strdup_printf(
            "rvvaudit site op=%s sym=%s n=%" PRIu64 " over=%" PRIu64 " max_vl=%" PRIu64 " max_L=%" PRIu64 "\n",
            op_names[s->op], s->sym, s->n, s->over, s->max_vl, s->max_l);
        qemu_plugin_outs(line);
    }
    g_autofree char * sum = g_strdup_printf(
        "rvvaudit summary vlen=%" PRIu64 " unordered=%" PRIu64 " ordered=%" PRIu64 " ordered_over_L=%" PRIu64
        " (vfredusum=%" PRIu64 " vfwredusum=%" PRIu64 " vfredosum=%" PRIu64 " vfwredosum=%" PRIu64 ")"
        " vsetvl=%" PRIu64 " vsetvl_window=%" PRIu64 "\n",
        vlen, tot[OP_FREDUSUM] + tot[OP_FWREDUSUM], tot[OP_FREDOSUM] + tot[OP_FWREDOSUM], over_ordered,
        tot[OP_FREDUSUM], tot[OP_FWREDUSUM], tot[OP_FREDOSUM], tot[OP_FWREDOSUM], tot[OP_VSETVL], vl_window);
    qemu_plugin_outs(sum);
}

QEMU_PLUGIN_EXPORT int qemu_plugin_install(qemu_plugin_id_t id, const qemu_info_t * info, int argc, char ** argv) {
    (void) info;
    (void) argv;
    if (argc != 0) {
        fprintf(stderr, "rvvaudit: takes no arguments\n");
        return -1;
    }
    site_of = g_hash_table_new(g_str_hash, g_str_equal);
    insn_site = g_hash_table_new(g_int64_hash, g_int64_equal);
    qemu_plugin_register_vcpu_init_cb(id, vcpu_init);
    qemu_plugin_register_vcpu_tb_trans_cb(id, tb_trans);
    qemu_plugin_register_atexit_cb(id, at_exit, NULL);
    return 0;
}
