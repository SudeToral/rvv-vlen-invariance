# Integration default = wide slices (vlax), 2026-11-08

`vla_q8_ggml_init` now enables the wide gemm slices by default. `VLA_Q8_WIDE=0` gives vlaw for the ablation. The
init line on stderr confirms the mode in use ("wide slices on").

Test setup: fork build ~/build/vla-int-nozvfh, stock QEMU 8.2.2, VLEN 128, no Zvfh.

- int-test: PASS 130/130 (int-test/log.txt). Mismatches occur only in tie tokens, with 0 unexplained.
- llama-perplexity, Qwen2.5-0.5B Q8_0, -c 128 --chunks 2 -t 4: PPL 2.0766 +/- 0.34823. This is the same value as
  vlaw, upstream 16x1 and vlaq (ppl-and-summary.txt).

Hardware predictions for this default (H1b, H7) are in docs/native-protocol.md section 7b.
