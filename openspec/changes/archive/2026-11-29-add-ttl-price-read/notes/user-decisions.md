# User decisions: add-ttl-price-read

- 2026-11-28 (user, asked in the director thread after EXP-0138's `none`): of four options for the next step
  (an input-buying shift test; a cost probe at 120 producers; the path to a gate; a read of the TTL's price) the
  user chose **"Цена TTL"**. The option read: the learned stack at TTL 3 and 4 on fresh worlds, about
  10 vCPU-h, evidence for the user's own decision about the TTL; the rule itself does not change. That approves
  this change's planning and its implementation by the superviser.
- **Compute authority** (user, 2026-11-27): up to 100 vCPU-h per day without asking. The tranche of sizing.md
  is set under it.
- 2026-11-28 (**director decision under that authority, not asked of the user; reported to the user in the
  director thread**), on the superviser's question before task 1.3, with nothing spent and v29 not frozen:
  - **Tranche 20 → 25 vCPU-h.** The estimate stays about 13.5. At 20 the size rule allowed
    (20 − 0.5) / 1.5 = 13.0 against an estimate of about 13, so a small slowdown at TTL 4 would have cut
    TTL 3 at 42 producers. That was a sizing flaw of the plan, not new scope.
  - **Edge reading when TTL 3 is cut at a size** (design.md D4): `erodes` if g reads `short` at TTL 4,
    otherwise `undetermined_ttl_cut`; `holds` is never read from one T. The superviser's edge rules in
    notes/1.2.md stand.
- 2026-11-28 (**user**, in the director thread, after RunPod removed the read's pod with the account balance
  at −0.065 USD): first "top up later, pause"; then **"добавил новый скилл разворачивания машины в хетзнер
  пусть супервайзер использует его вместо ран под"**. The read resumes on a Hetzner worker (`hworker`).
- 2026-11-28 (**director decision**, on the superviser's three checks for that route; reported to the user):
  - One `cax41` worker (16 vCPU, arm64), 16 driver workers, cap 2.5 hours (40 vCPU-h, about 0.10 EUR),
    stop = min(1.5 × the estimate from the measured rate, the cap). Inside the user's 100 vCPU-h per day
    authority and the 40 vCPU-h per-run rule. The RunPod tranche is closed at 9.22 vCPU-h billed.
  - Every reading row is played on one architecture: the 256 rows saved from the x86 pod are set aside unread
    and replayed on the worker. Reason: a resume that mixed x86 and arm64 rows would tie the hardware to
    particular arms, sizes or TTLs if rows are not equal bit for bit across architectures, and that is untested.
    The screen and the selection lock stay.
  - After the reading is written, the set-aside x86 rows are compared with their arm64 replays (equal or not,
    per arm). Reported, never deciding: it tells later runs whether x86 reference rows reproduce on arm64.
- 2026-11-28 (**director decision**, on the superviser's stop at the estimate check; reported to the user):
  the arm64 worker ran the learned stack 5.1× slower per job than the x86 timing seed, so the read projected
  over the 2.5 hour cap and was stopped at 4.88 vCPU-h. *(Implementer note, 2026-11-28, after the ccx33 run: the 5.1× / 2.1× compare against the timing seed and are mostly job mix; on the same jobs arm64 took 2.0× / 1.2× the ccx33's time, and arm64 changed 27 of 28 learned-stack rows: notes/3.1.md, EXP-0139 RESULT.md.)* The read moves to a dedicated-vCPU **x86** Hetzner
  worker with 32 vCPU (`ccx53`; `ccx43` if 32 cannot be created), cap 40 vCPU-h of worker life, the same
  stop rule. The 64 arm64 reading rows are set aside unread; every reading row is played on x86, the screen's
  architecture. After the reading, both set-aside sets are compared with their replays (RunPod x86 against
  Hetzner x86; arm64 against Hetzner x86), reported and never deciding. The user's instruction to use Hetzner
  stands; no shared hworker script, snapshot or firewall is changed for this run.
- 2026-11-28 (**director decision**, reported to the user): Hetzner refused 32 and 16 dedicated vCPU
  (`dedicated core limit exceeded`, an account quota). The read runs on `ccx33` (8 dedicated vCPU), or on
  `cpx51` (16 shared vCPU) if that is refused too; the cap stays 40 vCPU-h and Addendum 2's other conditions
  hold. Raising the quota is the user's action and is not needed for this run.
- 2026-11-29 (**user**, asked in the director thread after EXP-0139's report): **"Push + archive
  (Recommended)"** for this change, and for the next step **"Учёт загрузки мощностей (Recommended)"** out of
  four options (capacity-load accounting; the input-buying shift test; a probe at 120 producers; the path to
  the gate). The default TTL stays 2: the director recommended against a change (about 2% for the learned
  stack, with more run-down, more held inventory and retraining) and the user chose no TTL change.
- **Planning assumptions the user has not been asked about** (raise them if they matter):
  - The estimate is about 13.5 vCPU-h, above the 10 named in the question: the 42-producer learned-stack
    episodes took 96 s in EXP-0137, and three TTLs are played.
  - The bar plays every TTL too, and TTL 2 is played again on the new worlds, so every comparison is paired.
  - Worlds are fresh draws; EXP-0137's set is left untouched.
  - Neither stack is re-tuned or retrained for TTL 3 or 4, so the result is the price without rebuilding.
- **Not decided, and outside this change:** whether to change the default TTL (a world-design decision with an
  ADR); the input-buying shift test; the cost probe at 120 producers; the gate candidate.
