// QEMU TCG plugin (QEMU >= 9.0, register API): vector datapath work inside chosen functions.
//
// usage: qemu-riscv64 -plugin libkdp.so,sym=NAME[,sym=NAME...] prog args
// Per symbol it prints kcount's instruction classes (same classifier, inline counters) and, for
// every executed vector instruction, the live vl and vtype (read from the CSRs):
//   bits  = vl x widest EEW of the vl-element operands (widening/narrowing 2*SEW, loads/stores
//           their EEW, x nf segments); whole-register moves/loads nr x VLEN; mask-only ops 1 bit
//           per element; scalar moves (vmv.x.s, vmv.s.x, vfmv) one SEW element.
//   occ   = the same with vl replaced by VLMAX (cost on hardware that does not shorten on vl).
//   bD/oD = sum over instructions of ceil(bits / D), ceil(occ / D) for datapath width D.
//   mbits/mD = the part of bits/bD from vector loads and stores (ALU = total - memory), and
//   wbits/wD = the part from whole-register moves vmv<nr>r.v (compiler copies), for sensitivity
//   models with a separate load/store unit or without register copies (review R2, 2026-11-04).
// vsetvl instructions have no datapath work. Single-threaded use is exact; vCPUs are summed.
#include <glib.h>
#include <inttypes.h>
#include <stdio.h>
#include <string.h>

#include <qemu-plugin.h>

QEMU_PLUGIN_EXPORT int qemu_plugin_version = QEMU_PLUGIN_VERSION;

enum { C_SCALAR, C_VSETVL, C_VMEM, C_VOTHER, C_COUNT };
static const char * class_names[C_COUNT] = { "scalar", "vsetvl", "vmem", "vother" };

#define MAX_SYMS 48  // 16 until 2026-11-08 (Q4_0 symbols), 32 until 2026-11-09 (PR #20723 symbols)
#define N_DLEN 4
static const uint64_t dlens[N_DLEN] = { 64, 128, 256, 512 };

typedef struct {
    uint64_t cls[MAX_SYMS][C_COUNT];
    uint64_t bits[MAX_SYMS];
    uint64_t occ[MAX_SYMS];
    uint64_t beats[MAX_SYMS][N_DLEN];
    uint64_t obeats[MAX_SYMS][N_DLEN];
    uint64_t mbits[MAX_SYMS];
    uint64_t mbeats[MAX_SYMS][N_DLEN];
    uint64_t wbits[MAX_SYMS];
    uint64_t wbeats[MAX_SYMS][N_DLEN];
    uint64_t vl0[MAX_SYMS];   // vector instructions executed with vl == 0
    uint64_t unk[MAX_SYMS];   // vector instructions the decoder does not know (must stay 0)
} counters;

static struct qemu_plugin_scoreboard * sb;
static char *   syms[MAX_SYMS];
static int      n_syms;

static struct qemu_plugin_register * reg_vl;
static struct qemu_plugin_register * reg_vtype;
static uint64_t vlen;   // bits, from vlenb at vCPU init

// What the instruction's work depends on. Decoded at translation time.
enum {
    K_ELEM,     // vl elements of width f x SEW
    K_MASK,     // vl elements of 1 bit
    K_SCALAR,   // one SEW element
    K_WHOLE,    // n whole registers
    K_MEM,      // vl x EEW (n) x nf
    K_MEMIDX,   // vl x max(SEW, EEW) x nf
    K_MEMMASK,  // ceil(vl/8) bytes
    K_UNKNOWN,
};

typedef struct {
    int      sym;
    int      kind;
    uint32_t n;    // f (K_ELEM), registers (K_WHOLE), EEW bits (K_MEM*)
    uint32_t nf;
    int      mem;    // vector load/store
    int      wmove;  // vmv<nr>r.v
} vdesc;

static int classify(const uint8_t * p, size_t size) {
    if (size != 4) return C_SCALAR;
    uint32_t insn;
    memcpy(&insn, p, 4);
    const uint32_t opcode = insn & 0x7f;
    const uint32_t funct3 = (insn >> 12) & 0x7;
    if (opcode == 0x57) return funct3 == 7 ? C_VSETVL : C_VOTHER;
    // LOAD-FP / STORE-FP: width 0, 5, 6, 7 are vector (8/16/32/64-bit elements)
    if ((opcode == 0x07 || opcode == 0x27) && (funct3 == 0 || funct3 >= 5)) return C_VMEM;
    return C_SCALAR;
}

static void decode_mem(uint32_t insn, vdesc * d) {
    static const uint32_t eew[8] = { 8, 0, 0, 0, 0, 16, 32, 64 };
    const uint32_t mop = (insn >> 26) & 3;
    const uint32_t umop = (insn >> 20) & 0x1f;
    d->n = eew[(insn >> 12) & 7];
    d->nf = (insn >> 29) + 1;
    if ((insn >> 28) & 1) { d->kind = K_UNKNOWN; return; }  // mew: reserved
    if (mop == 1 || mop == 3) { d->kind = K_MEMIDX; return; }
    if (mop == 2) { d->kind = K_MEM; return; }
    switch (umop) {
    case 0x00: case 0x10: d->kind = K_MEM; break;            // unit stride, fault-only-first
    case 0x08: d->kind = K_WHOLE; d->n = d->nf; d->nf = 1; break;  // vl<nf>re / vs<nf>r
    case 0x0b: d->kind = K_MEMMASK; break;                    // vlm / vsm
    default:   d->kind = K_UNKNOWN; break;
    }
}

static void decode_opv(uint32_t insn, vdesc * d) {
    const uint32_t funct3 = (insn >> 12) & 7;
    const uint32_t funct6 = insn >> 26;
    const uint32_t vs1 = (insn >> 15) & 0x1f;
    d->kind = K_ELEM;
    d->n = 1;
    d->nf = 1;
    switch (funct3) {
    case 0: case 3: case 4:  // OPIVV, OPIVI, OPIVX
        if (funct3 == 3 && funct6 == 0x27) { d->kind = K_WHOLE; d->n = vs1 + 1; d->wmove = 1; }  // vmv<nr>r.v
        else if (funct6 >= 0x2c && funct6 <= 0x2f) d->n = 2;  // vnsrl, vnsra, vnclipu, vnclip
        break;                                                // vwredsum[u] (0x30/31): vl x SEW
    case 2: case 6:          // OPMVV, OPMVX
        if (funct6 == 0x10) {
            if (funct3 == 6 || vs1 == 0) d->kind = K_SCALAR;        // vmv.s.x, vmv.x.s
            else if (vs1 == 0x10 || vs1 == 0x11) d->kind = K_MASK;  // vcpop, vfirst
            else d->kind = K_UNKNOWN;
        } else if (funct6 == 0x14 && funct3 == 2) {
            if (vs1 < 0x10) d->kind = K_MASK;                       // vmsbf, vmsof, vmsif
        } else if (funct6 >= 0x18 && funct6 <= 0x1f && funct3 == 2) {
            d->kind = K_MASK;                                       // mask logical
        } else if (funct6 >= 0x30) {
            d->n = 2;                                               // widening int
        }
        break;
    case 1: case 5:          // OPFVV, OPFVF
        if (funct6 == 0x10) d->kind = K_SCALAR;                     // vfmv.f.s, vfmv.s.f
        else if (funct6 == 0x12 && vs1 >= 0x08 && vs1 <= 0x17) d->n = 2;  // vfwcvt, vfncvt
        else if (funct6 >= 0x30 && !(funct3 == 1 && (funct6 == 0x31 || funct6 == 0x33))) d->n = 2;
        break;                                                      // vfwred*: vl x SEW
    default:
        d->kind = K_UNKNOWN;
        break;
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

static uint64_t work(const vdesc * d, uint64_t vl, uint64_t sew) {
    switch (d->kind) {
    case K_ELEM:    return vl * d->n * sew;
    case K_MASK:    return vl;
    case K_SCALAR:  return sew;
    case K_WHOLE:   return (uint64_t) d->n * vlen;
    case K_MEM:     return vl * d->n * d->nf;
    case K_MEMIDX:  return vl * (d->n > sew ? d->n : sew) * d->nf;
    case K_MEMMASK: return (vl + 7) / 8 * 8;
    }
    return 0;
}

static void vexec(unsigned int vcpu, void * udata) {
    static __thread GByteArray * buf;
    if (!buf) buf = g_byte_array_new();
    const vdesc * d = udata;
    counters * c = qemu_plugin_scoreboard_find(sb, vcpu);
    if (d->kind == K_UNKNOWN) { c->unk[d->sym]++; return; }
    const uint64_t vl = read_u64(reg_vl, buf);
    const uint64_t vtype = read_u64(reg_vtype, buf);
    const uint64_t sew = 8u << ((vtype >> 3) & 7);
    const uint32_t vlmul = vtype & 7;
    // VLMAX = LMUL * VLEN / SEW; vlmul 5,6,7 = 1/8, 1/4, 1/2
    const uint64_t vlmax = vlmul < 4 ? (vlen << vlmul) / sew : (vlen >> (8 - vlmul)) / sew;
    const uint64_t b = work(d, vl, sew);
    const uint64_t o = work(d, vlmax, sew);
    if (vl == 0) c->vl0[d->sym]++;
    c->bits[d->sym] += b;
    c->occ[d->sym] += o;
    for (int i = 0; i < N_DLEN; i++) {
        c->beats[d->sym][i] += (b + dlens[i] - 1) / dlens[i];
        c->obeats[d->sym][i] += (o + dlens[i] - 1) / dlens[i];
    }
    if (d->mem) {
        c->mbits[d->sym] += b;
        for (int i = 0; i < N_DLEN; i++) c->mbeats[d->sym][i] += (b + dlens[i] - 1) / dlens[i];
    } else if (d->wmove) {
        c->wbits[d->sym] += b;
        for (int i = 0; i < N_DLEN; i++) c->wbeats[d->sym][i] += (b + dlens[i] - 1) / dlens[i];
    }
}

static GMutex      desc_lock;
static GHashTable * descs;  // vaddr -> vdesc *, so retranslation does not allocate again

static void tb_trans(qemu_plugin_id_t id, struct qemu_plugin_tb * tb) {
    (void) id;
    const size_t n = qemu_plugin_tb_n_insns(tb);
    for (size_t i = 0; i < n; i++) {
        struct qemu_plugin_insn * insn = qemu_plugin_tb_get_insn(tb, i);
        const char * name = qemu_plugin_insn_symbol(insn);
        if (!name) continue;
        for (int s = 0; s < n_syms; s++) {
            if (strcmp(name, syms[s]) != 0) continue;
            uint32_t raw = 0;
            const size_t size = qemu_plugin_insn_size(insn);
            qemu_plugin_insn_data(insn, &raw, size < 4 ? size : 4);
            const int cl = classify((const uint8_t *) &raw, size);
            qemu_plugin_register_vcpu_insn_exec_inline_per_vcpu(
                insn, QEMU_PLUGIN_INLINE_ADD_U64,
                qemu_plugin_scoreboard_u64_in_struct(sb, counters, cls[s][cl]), 1);
            if (cl == C_VMEM || cl == C_VOTHER) {
                const uint64_t va = qemu_plugin_insn_vaddr(insn);
                g_mutex_lock(&desc_lock);
                vdesc * d = g_hash_table_lookup(descs, &va);
                if (!d) {
                    d = g_new0(vdesc, 1);
                    d->sym = s;
                    if (cl == C_VMEM) decode_mem(raw, d); else decode_opv(raw, d);
                    d->mem = cl == C_VMEM;
                    uint64_t * key = g_new(uint64_t, 1);
                    *key = va;
                    g_hash_table_insert(descs, key, d);
                }
                g_mutex_unlock(&desc_lock);
                qemu_plugin_register_vcpu_insn_exec_cb(insn, vexec, QEMU_PLUGIN_CB_R_REGS, d);
            }
            break;
        }
    }
}

static void vcpu_init(qemu_plugin_id_t id, unsigned int vcpu) {
    (void) id;
    (void) vcpu;
    g_autoptr(GArray) regs = qemu_plugin_get_registers();
    struct qemu_plugin_register * vlenb = NULL;
    for (guint i = 0; i < regs->len; i++) {
        qemu_plugin_reg_descriptor * r = &g_array_index(regs, qemu_plugin_reg_descriptor, i);
        if (strcmp(r->name, "vl") == 0) reg_vl = r->handle;
        else if (strcmp(r->name, "vtype") == 0) reg_vtype = r->handle;
        else if (strcmp(r->name, "vlenb") == 0) vlenb = r->handle;
    }
    if (!reg_vl || !reg_vtype || !vlenb) {
        fprintf(stderr, "kdp: vl/vtype/vlenb not in the register list (vector extension off?)\n");
        abort();
    }
    g_autoptr(GByteArray) buf = g_byte_array_new();
    vlen = read_u64(vlenb, buf) * 8;
}

static void at_exit(qemu_plugin_id_t id, void * p) {
    (void) id;
    (void) p;
    counters sum = { 0 };
    const int nv = qemu_plugin_num_vcpus();
    for (int v = 0; v < nv; v++) {
        const uint64_t * c = qemu_plugin_scoreboard_find(sb, v);
        uint64_t * s = (uint64_t *) &sum;
        for (size_t i = 0; i < sizeof(counters) / sizeof(uint64_t); i++) s[i] += c[i];
    }
    for (int s = 0; s < n_syms; s++) {
        uint64_t total = 0;
        for (int c = 0; c < C_COUNT; c++) total += sum.cls[s][c];
        GString * line = g_string_new(NULL);
        g_string_append_printf(line, "kdp sym=%s vlen=%" PRIu64 " total=%" PRIu64, syms[s], vlen, total);
        for (int c = 0; c < C_COUNT; c++) g_string_append_printf(line, " %s=%" PRIu64, class_names[c], sum.cls[s][c]);
        g_string_append_printf(line, " bits=%" PRIu64 " occ=%" PRIu64, sum.bits[s], sum.occ[s]);
        for (int i = 0; i < N_DLEN; i++) g_string_append_printf(line, " b%" PRIu64 "=%" PRIu64, dlens[i], sum.beats[s][i]);
        for (int i = 0; i < N_DLEN; i++) g_string_append_printf(line, " o%" PRIu64 "=%" PRIu64, dlens[i], sum.obeats[s][i]);
        g_string_append_printf(line, " vl0=%" PRIu64 " unk=%" PRIu64, sum.vl0[s], sum.unk[s]);
        g_string_append_printf(line, " mbits=%" PRIu64, sum.mbits[s]);
        for (int i = 0; i < N_DLEN; i++) g_string_append_printf(line, " m%" PRIu64 "=%" PRIu64, dlens[i], sum.mbeats[s][i]);
        g_string_append_printf(line, " wbits=%" PRIu64, sum.wbits[s]);
        for (int i = 0; i < N_DLEN; i++) g_string_append_printf(line, " w%" PRIu64 "=%" PRIu64, dlens[i], sum.wbeats[s][i]);
        g_string_append(line, "\n");
        qemu_plugin_outs(line->str);
        g_string_free(line, TRUE);
    }
}

QEMU_PLUGIN_EXPORT int qemu_plugin_install(qemu_plugin_id_t id, const qemu_info_t * info, int argc, char ** argv) {
    (void) info;
    for (int i = 0; i < argc; i++) {
        if (strncmp(argv[i], "sym=", 4) == 0 && n_syms < MAX_SYMS) {
            syms[n_syms++] = g_strdup(argv[i] + 4);
        } else {
            fprintf(stderr, "kdp: bad argument %s\n", argv[i]);
            return -1;
        }
    }
    if (n_syms == 0) {
        fprintf(stderr, "kdp: need at least one sym=NAME\n");
        return -1;
    }
    sb = qemu_plugin_scoreboard_new(sizeof(counters));
    descs = g_hash_table_new(g_int64_hash, g_int64_equal);
    qemu_plugin_register_vcpu_init_cb(id, vcpu_init);
    qemu_plugin_register_vcpu_tb_trans_cb(id, tb_trans);
    qemu_plugin_register_atexit_cb(id, at_exit, NULL);
    return 0;
}
