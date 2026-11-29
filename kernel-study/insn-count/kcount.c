// QEMU TCG plugin: dynamic instruction counts inside chosen functions, by class.
//
// usage: qemu-riscv64 -plugin libkcount.so,sym=NAME[,sym=NAME...] prog args
// Classes: scalar (incl. compressed), vsetvl (vsetvli/vsetivli/vsetvl), vector memory
// (LOAD-FP/STORE-FP with a vector width), vector other (OP-V). Counters are inline adds,
// so the counts are exact for single-threaded programs.
// mix=1 (2026-11-09, jury review): also count per mnemonic per symbol ("kmix sym=S op=OP n=N" lines).
// sym=* counts every executed instruction (whole program; not combined with mix=1).
#include <glib.h>
#include <inttypes.h>
#include <stdio.h>
#include <string.h>

#include <qemu-plugin.h>

QEMU_PLUGIN_EXPORT int qemu_plugin_version = QEMU_PLUGIN_VERSION;

enum { C_SCALAR, C_VSETVL, C_VMEM, C_VOTHER, C_COUNT };
static const char * class_names[C_COUNT] = { "scalar", "vsetvl", "vmem", "vother" };

#define MAX_SYMS 48  // 16 until 2026-11-08 (Q4_0 symbols), 32 until 2026-11-09 (PR #20723 symbols)
static char *   syms[MAX_SYMS];
static int      n_syms;
static uint64_t counts[MAX_SYMS][C_COUNT];
static int        mix;
static GHashTable * mix_counts[MAX_SYMS];  // mnemonic -> uint64_t counter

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

static void tb_trans(qemu_plugin_id_t id, struct qemu_plugin_tb * tb) {
    (void) id;
    const size_t n = qemu_plugin_tb_n_insns(tb);
    for (size_t i = 0; i < n; i++) {
        struct qemu_plugin_insn * insn = qemu_plugin_tb_get_insn(tb, i);
        const char * name = qemu_plugin_insn_symbol(insn);
        for (int s = 0; s < n_syms; s++) {
            // sym=* (2026-11-10, determinism cost): every instruction of the program, named or not
            if (strcmp(syms[s], "*") == 0 && !mix) {
                const int c = classify(qemu_plugin_insn_data(insn), qemu_plugin_insn_size(insn));
                qemu_plugin_register_vcpu_insn_exec_inline(insn, QEMU_PLUGIN_INLINE_ADD_U64, &counts[s][c], 1);
            }
        }
        if (!name) continue;
        for (int s = 0; s < n_syms; s++) {
            if (strcmp(name, syms[s]) == 0) {
                const int c = classify(qemu_plugin_insn_data(insn), qemu_plugin_insn_size(insn));
                qemu_plugin_register_vcpu_insn_exec_inline(insn, QEMU_PLUGIN_INLINE_ADD_U64, &counts[s][c], 1);
                if (mix) {
                    g_autofree char * dis = qemu_plugin_insn_disas(insn);
                    g_autofree char * op  = g_strdup(dis ? dis : "?");
                    op[strcspn(op, " \t")] = 0;
                    uint64_t * ctr = g_hash_table_lookup(mix_counts[s], op);
                    if (!ctr) {
                        ctr = g_new0(uint64_t, 1);
                        g_hash_table_insert(mix_counts[s], g_strdup(op), ctr);
                    }
                    qemu_plugin_register_vcpu_insn_exec_inline(insn, QEMU_PLUGIN_INLINE_ADD_U64, ctr, 1);
                }
                break;
            }
        }
    }
}

static void at_exit(qemu_plugin_id_t id, void * p) {
    (void) id;
    (void) p;
    for (int s = 0; s < n_syms; s++) {
        uint64_t total = 0;
        for (int c = 0; c < C_COUNT; c++) total += counts[s][c];
        g_autofree char * line = g_strdup_printf(
            "kcount sym=%s total=%" PRIu64 " %s=%" PRIu64 " %s=%" PRIu64 " %s=%" PRIu64 " %s=%" PRIu64 "\n",
            syms[s], total, class_names[0], counts[s][0], class_names[1], counts[s][1], class_names[2],
            counts[s][2], class_names[3], counts[s][3]);
        qemu_plugin_outs(line);
        if (mix) {
            GHashTableIter it;
            gpointer       k, v;
            g_hash_table_iter_init(&it, mix_counts[s]);
            while (g_hash_table_iter_next(&it, &k, &v)) {
                g_autofree char * l = g_strdup_printf("kmix sym=%s op=%s n=%" PRIu64 "\n", syms[s], (char *) k, *(uint64_t *) v);
                qemu_plugin_outs(l);
            }
        }
    }
}

QEMU_PLUGIN_EXPORT int qemu_plugin_install(qemu_plugin_id_t id, const qemu_info_t * info, int argc, char ** argv) {
    (void) info;
    for (int i = 0; i < argc; i++) {
        if (strncmp(argv[i], "sym=", 4) == 0 && n_syms < MAX_SYMS) {
            syms[n_syms++] = g_strdup(argv[i] + 4);
        } else if (strcmp(argv[i], "mix=1") == 0) {
            mix = 1;
        } else {
            fprintf(stderr, "kcount: bad argument %s\n", argv[i]);
            return -1;
        }
    }
    if (n_syms == 0) {
        fprintf(stderr, "kcount: need at least one sym=NAME\n");
        return -1;
    }
    for (int s = 0; s < n_syms; s++) mix_counts[s] = g_hash_table_new(g_str_hash, g_str_equal);
    qemu_plugin_register_vcpu_tb_trans_cb(id, tb_trans);
    qemu_plugin_register_atexit_cb(id, at_exit, NULL);
    return 0;
}
