# Decodes a patchew mbox (quoted-printable mails) into one plain patch file per mail, for the M3 cross-check
# (2026-11-08): run M. Chou's own v5 Zvqdotq series instead of our apply-qemu.py.
# usage: python3 -I split-mbox.py MBOX OUTDIR
import mailbox, os, sys
mbox, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
n = 0
for msg in mailbox.mbox(mbox):
    subj = ' '.join(str(msg['Subject']).split())
    body = msg.get_payload(decode=True) if not msg.is_multipart() else msg.get_payload(0).get_payload(decode=True)
    if b'diff --git' not in body:
        continue
    n += 1
    open(os.path.join(out, f'{n:02d}.patch'), 'wb').write(body)
    print(n, subj)
