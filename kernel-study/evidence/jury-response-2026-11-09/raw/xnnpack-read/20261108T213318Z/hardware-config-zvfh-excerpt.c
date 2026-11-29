  xnn_log_debug(
      "riscv_hwprobe: vendor_id=0x%" PRIx32 ", arch_id=0x%" PRIx32
      ", imp_id=0x%" PRIx32 ", ima_ext_0=0x%" PRIx64,
      vendor_id, arch_id, imp_id, ima_ext_0);

  *uarch = riscv_decode_vendor_uarch(vendor_id, arch_id, imp_id);
  *supports_fp16 =
      ((ima_ext_0 & RISCV_HWPROBE_EXT_ZVFH) != 0) || riscv_uarch_to_fp16(*uarch);
}
