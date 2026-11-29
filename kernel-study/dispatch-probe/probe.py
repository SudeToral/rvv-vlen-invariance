# gdb Python script: record which matmul kernels run for each MUL_MAT op.
#
# Loaded by run-probe.sh inside gdb-multiarch, attached to qemu-riscv64 -g.
# Entry breakpoints (one hit per op) record the tensor; kernel breakpoints are
# enabled only until each kernel's first hit within that op, so the millions of
# per-row vec_dot calls cost a single stop per op.
#
# Settings come from convenience variables set by run-probe.sh:
#   $probe_out (path of JSON-lines output), $probe_max_ops (stop after N ops),
#   $probe_kernels (path of a file listing kernel function names, one per line).

import json

import gdb

ENTRY_POINTS = {
    # function -> name of its ggml_tensor * argument
    "ggml_compute_forward_mul_mat": "dst",
    "forward_mul_mat": "op",  # repack tensor_traits<...>::forward_mul_mat (all instantiations)
}

GGML_TYPES = {0: "f32", 1: "f16", 2: "q4_0", 8: "q8_0"}


def conv(name):
    return gdb.convenience_variable(name)


OUT = conv("probe_out").string()
MAX_OPS = int(conv("probe_max_ops"))
KERNEL_NAMES = [line.strip() for line in open(conv("probe_kernels").string()) if line.strip()]

state = {"op": None, "n_ops": 0, "done": False}
records = []
kernel_bps = []


def tensor_info(value):
    src0, src1 = value["src"][0], value["src"][1]
    t0 = int(src0["type"])
    return {
        "tensor": value["name"].string(),
        "src0_type": GGML_TYPES.get(t0, t0),
        "k": int(src0["ne"][0]),        # reduction width
        "rows": int(src0["ne"][1]),     # weight rows (output features)
        "tokens": int(src1["ne"][1]),   # activation columns
    }


def read_tensor(frame, first_arg):
    # At -O2 the entry frame's tensor argument can be optimized out; callers
    # (compute_forward, ggml_cpu_extra_compute_forward, ggml_compute_forward) still hold it.
    errors = []
    for _ in range(6):
        if frame is None:
            break
        for arg in (first_arg, "op", "dst", "tensor"):
            try:
                return tensor_info(frame.read_var(arg).dereference())
            except (gdb.error, ValueError) as err:
                errors.append(f"{frame.name()}:{arg}: {err}")
        frame = frame.older()
    return {"error": "; ".join(errors[-3:])}


def caller_chain(depth=6):
    names, frame = [], gdb.newest_frame()
    while frame is not None and len(names) < depth:
        names.append(frame.name() or "??")
        frame = frame.older()
    return names


def finish_op():
    if state["op"] is not None:
        records.append(state["op"])
        state["op"] = None


class EntryBreakpoint(gdb.Breakpoint):
    def __init__(self, function, arg):
        super().__init__(function, internal=False)
        self.arg = arg

    def stop(self):
        finish_op()
        if state["n_ops"] >= MAX_OPS:
            state["done"] = True
            return True  # really stop; the driver loop kills the inferior
        state["n_ops"] += 1
        frame = gdb.selected_frame()
        info = read_tensor(frame, self.arg)
        info.update({"index": state["n_ops"], "entry": frame.name(), "kernels": []})
        state["op"] = info
        for bp in kernel_bps:
            bp.enabled = True
        return False


class KernelBreakpoint(gdb.Breakpoint):
    def stop(self):
        if state["op"] is not None:
            state["op"]["kernels"].append({"kernel": self.location, "chain": caller_chain()})
        self.enabled = False  # one stop per kernel per op
        return False


gdb.execute("set pagination off")
gdb.execute("set confirm off")
gdb.execute("set breakpoint pending on")
# Each breakpoint insert/remove makes QEMU discard translated code; keep them inserted.
gdb.execute("set breakpoint always-inserted on")

for function, arg in ENTRY_POINTS.items():
    EntryBreakpoint(function, arg)
for name in KERNEL_NAMES:
    bp = KernelBreakpoint(name, internal=False)
    bp.enabled = False
    kernel_bps.append(bp)

exited = {"code": None}
gdb.events.exited.connect(lambda ev: exited.update(code=getattr(ev, "exit_code", None)))

while exited["code"] is None and not state["done"]:
    try:
        gdb.execute("continue")
    except gdb.error:
        break

finish_op()
with open(OUT, "w") as f:
    for rec in records:
        f.write(json.dumps(rec) + "\n")
print(f"probe: {len(records)} ops recorded -> {OUT} (stopped early: {state['done']}, exit: {exited['code']})")

if state["done"]:
    gdb.execute("kill")
