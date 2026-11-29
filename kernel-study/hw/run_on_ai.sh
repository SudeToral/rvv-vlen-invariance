#!/bin/bash
# From BSC (F. Mantovani, 2026-11-24): moves this process (and what it execs) to the SpacemiT K3 A100 cores.
echo $$ > /proc/set_ai_thread && exec "$@"
