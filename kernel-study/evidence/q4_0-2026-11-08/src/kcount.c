// QEMU TCG plugin: dynamic instruction counts inside chosen functions, by class.
//
// usage: qemu-riscv64 -plugin libkcount.so,sym=NAME[,sym=NAME...] prog args
// Classes: scalar (incl. compressed), vsetvl (vsetvli/vsetivli/vsetvl), vector memory
// (LOAD-FP/STORE-FP with a vector width), vector other (OP-V). Counters are inline adds,
// so the counts are exact for single-threaded programs.
#include <glib.h>
#include <inttypes.h>
#include <stdio.h>
#include <string.h>

#include <qemu-plugin.h>

QEMU_PLUGIN_EXPORT int qemu_plugin_version = QEMU_PLUGIN_VERSION;

enum { C_SCALAR, C_VSETVL, C_VMEM, C_VOTHER, C_COUNT };
static const char * class_names[C_COUNT] = { "scalar", "vsetvl", "vmem", "vother" };

#define MAX_SYMS 32  // 16 until 2026-11-08 (Q4_0 symbols)
static char *   syms[MAX_SYMS];
static int      n_syms;
static uint64_t counts[MAX_SYMS][C_COUNT];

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
        if (!name) continue;
        for (int s = 0; s < n_syms; s++) {
            if (strcmp(name, syms[s]) == 0) {
                const int c = classify(qemu_plugin_insn_data(insn), qemu_plugin_insn_size(insn));
                qemu_plugin_register_vcpu_insn_exec_inline(insn, QEMU_PLUGIN_INLINE_ADD_U64, &counts[s][c], 1);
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
    }
}

QEMU_PLUGIN_EXPORT int qemu_plugin_install(qemu_plugin_id_t id, const qemu_info_t * info, int argc, char ** argv) {
    (void) info;
    for (int i = 0; i < argc; i++) {
        if (strncmp(argv[i], "sym=", 4) == 0 && n_syms < MAX_SYMS) {
            syms[n_syms++] = g_strdup(argv[i] + 4);
        } else {
            fprintf(stderr, "kcount: bad argument %s\n", argv[i]);
            return -1;
        }
    }
    if (n_syms == 0) {
        fprintf(stderr, "kcount: need at least one sym=NAME\n");
        return -1;
    }
    qemu_plugin_register_vcpu_tb_trans_cb(id, tb_trans);
    qemu_plugin_register_atexit_cb(id, at_exit, NULL);
    return 0;
}
