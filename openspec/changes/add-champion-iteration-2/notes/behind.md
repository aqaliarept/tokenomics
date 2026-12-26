# EXP-0198: where `s7` is behind a member — pre-registration (FROZEN)

Status: **frozen** (2026-12-26). The director ordered it in the read of EXP-0197 (design D2, 91136636). Its sha256 is
`PREREG_SHA` in `behind-scripts/launch_behind.sh`. The driver is `tokenomics/tokenomics/eval/champion2_behind.py`.

**The question.** EXP-0197 found 14 worlds at 12 producers where `s7` is behind. On 13 of them a member beats it by
more than 5% on a `room` world (`s7`'s units after W under 1 / 1.05 of the best member's); the fourteenth is the world
where `s7` died. Is the shortfall `s7`'s floor's, or is `s6` already behind there?

**The worlds** (derived from EXP-0197's `reading.json` by that rule, checked by the driver; the list's sha256, the ids
in the order below joined by newlines, `a964af755330…`):
- `s7` survives (13): `ws-champion2-map-12-` 0025, 0028, 0123, 0153, 0158, 0160, 0166, 0194, 0214, 0218, 0226,
  0253, and `ws-champion2-map-heavy-calm-12-0000`;
- the dead world: `ws-champion2-map-12-0229`.

**The plays** (recorded), on EXP-0197's world-episodes under set v4's rule values (`V4_HEAVY_RULES`, W 30):
- the buffer check's four arms on `s6`: `own` (= `s6`), `buf:peak`, `buf:peak:final`, `buf:peak:mid`
  (`eval/buffer_check.arm_play`);
- `s7`, 5 × 14 = 70 plays.

The reference is EXP-0197's member rows (`members.jsonl` `fe8adb59…`): the best of the five per world, by units after W.

**The readings, stated before the play.** On the 13 worlds where `s7` survives, with the gap = the best member's fill
after W − `own`'s:
- **`floor_caused`:** the gap is 0.05 or less on at least 10 worlds;
- **`inherited`:** the gap is more than 0.05 on at least 10 worlds;
- **`mixed`:** otherwise.

**The dead world, read apart:**
- which arms die;
- what runs out first: per arm, the producers whose capacity reaches 0, in cycle order
  (`analyses/champion2_behind_death.sql`).

Reported beside: every arm's fill and gap per world.

**Validity (a miss: `invalid`, exit 2):**
- no failed play;
- every `s7` play equal to its EXP-0197 row (`rows.jsonl` `96925a6e…`);
- the dataset verifies;
- every recorded row's units equal the event query.

**The recompute** (MATCH 0 / MISMATCH 2):
- the reading rebuilt equal;
- the dataset verified;
- one episode per arm replayed exactly.

**Size:**
- **The price:** each play at its world's EXP-0197 `s7` seconds, 710 CPU-s, the longest play 22.5 s. On a **ccx23**,
  about **1.37 vCPU-h**, with a stop of about 2.06, against the line of **3 in I2**.
- **The guard:** 4.5 until `lower_stop.sh` lowers it to 1.5 × the estimate.
