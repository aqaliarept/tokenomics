# Sizing

**Tranche: 25 vCPU-h** for the whole change, billed, setup included. Set under the user's authority of
2026-11-27 (up to 100 vCPU-h per day without asking). The user may lower it.

Raised from 20 on 2026-11-28 by the director, before the pre-registration and before any spend
(notes/user-decisions.md). The estimate is unchanged. At 20 the size rule allowed a plan of
(20 − 0.5) / 1.5 = 13.0 against an estimate of about 13, so any slowdown at TTL 4 would have cut the design.
At 25 it allows 16.3, which covers TTL 3 and 4 episodes running up to about 25% slower than at TTL 2.

## Rates (EXP-0137 as run, at TTL 2)
- Learned stack: about 9 s per 12-producer episode; about 96 s per 42-producer episode at horizon 200.
- Bar: about 1.2 s and 20 s.
- At TTL 3 and 4 more orders stay alive, so episodes may be slower (**unmeasured**; the timing seed times TTL 4).

## Runs

| Task | Content | Profile | Estimate vCPU-h | Stop |
|---|---|---|---|---|
| 2.1 | Timing seed: one world per size, both arms, TTL 2 and 4, one episode | cpu4 | 0.5 | 1.0 |
| 3.1 | The read: bar screen at TTL 2, selection, both arms at TTL 2, 3, 4 | cpu32 | ≈ 13 | min(1.5 × the timed estimate, what is left of the tranche) |
| **Total** | | | **≈ 13.5** | **25** |

Stops count from job start; abort after 5 minutes of setup and retry once on a fresh pod (terminate and
recreate if the pod lands on host 185.226.156.244). Created CPU pods have no volume: pull segments as they
finish.

## Default sizes

| Part | Runs | CPU-seconds |
|---|---:|---:|
| Bar screen at TTL 2: about 80 draws at 12 and 40 at 42, × 2 episodes × 2 replicates | 480 | 2,700 |
| Learned stack at 12: 48 worlds × 2 × 2 × 3 TTLs | 576 | 5,200 |
| Learned stack at 42: 24 worlds × 2 × 2 × 3 TTLs | 288 | 27,600 |
| Bar at 12: 48 × 2 × 2 × 3 | 576 | 700 |
| Bar at 42: 24 × 2 × 2 × 3 | 288 | 5,800 |
| **Total** | | **≈ 42,000 (11.7 CPU-h)** |

On 32 workers that is about 22 minutes plus setup: about 12.5 billed vCPU-h, about 13 if TTL 4 episodes run
10% slower.

## The size rule (frozen in the pre-registration before the timing seed)

1. Compute the billed estimate from the timing seed's costs at the default sizes, with each TTL's own cost
   (TTL 3 taken as the mean of TTL 2 and 4).
2. The read may plan at most (tranche − billed so far) / 1.5.
3. If it does not fit, cut in this order:
   1. the worlds at 42 producers, from 24 down to no fewer than 16;
   2. TTL 3 at 42 producers (TTL 2 and 4 stay);
   3. the worlds at 12 producers, from 48 down to no fewer than 36.
4. Never cut: either arm, TTL 2 or TTL 4, the bar screen.
   If cut 2 is applied, the price and the edge at TTL 3 read `cut` at 42 producers, and the 42-producer edge
   reading follows design.md D4 (`erodes` or `undetermined_ttl_cut`, never `holds`).
5. **Floor:** 36 worlds at 12 producers and 16 at 42. If the rule cannot hold them, the read does not run and
   the implementer reports the shortfall and the cost of the default sizes.

## Addendum 2026-11-28: the read resumes on a Hetzner worker

RunPod removed the read's pod midway (task 3.1; account balance at −0.065 USD, notes/3.1.md). The user then
moved CPU runs to ephemeral Hetzner workers (the `hworker` skill; `/srv/research/tokenomics/CLAUDE.md`). The
read is finished there. Director decision, recorded in notes/user-decisions.md:

- **RunPod part:** closed at what the ledger shows (9.22 vCPU-h billed). The 25 vCPU-h tranche and the
  20.95 stop applied to RunPod billing and are not carried over.
- **Hetzner part:** one `cax41` worker (16 vCPU, arm64), 16 driver workers. Hard cap 2.5 hours of worker
  life (40 vCPU-h, about 0.10 EUR), counted from worker creation. After the first reading segments finish,
  estimate the whole from the measured rate; the stop is min(1.5 × that estimate, the cap). An estimate above
  the cap goes to the director before more is spent.
- **Plan unchanged:** the worlds, arms, TTL values, episodes and replicates of `sizes.json`. Nothing is cut.
  The worker count is an execution detail, not part of a reading.
- **One architecture for every reading row.** The 256 reading rows saved from the RunPod pod (x86) are moved
  out of the run directory unread and every reading row is played on the Hetzner worker (arm64). The screening
  rows and the selection lock stay: screening rows select worlds and never enter a reading.

## Addendum 2 (2026-11-28): arm64 is too slow, the read moves to an x86 Hetzner worker

The first Hetzner attempt (`cax41`, arm64) was stopped at the estimate check and the worker destroyed
(notes/3.1.md): after 64 reading rows at 42 producers the learned stack ran 5.1× slower per job than on the
x86 timing seed and the bar 2.1× slower, so the whole read projected to about 2.76 hours, over the 2.5 hour
cap. Billed: 0.305 h, 4.88 vCPU-h. *(Implementer note, 2026-11-28, after the ccx33 run: the 5.1× / 2.1× compare against the timing seed and are mostly job mix; on the same jobs arm64 took 2.0× / 1.2× the ccx33's time, and arm64 changed 27 of 28 learned-stack rows: notes/3.1.md, EXP-0139 RESULT.md.)* The dry rows (horizon 12) were equal between x86 and arm64 in every field
except timing. Director decision, recorded in notes/user-decisions.md:

- **Worker:** one dedicated-vCPU x86 Hetzner worker with 32 vCPU (`ccx53`), 32 driver workers; `ccx43`
  (16 vCPU) if the account cannot create 32. Not a shared-vCPU type: the run holds every core at full load.
  The environment is built on a plain x86 image for this run only. The worker stays tailnet-only, and no
  shared script, snapshot or firewall is changed.
- **Cap:** 40 vCPU-h of worker life from creation (1.25 h at 32 vCPU, 2.5 h at 16), environment build
  included. After the first reading segments finish, the stop is min(1.5 × the estimate from the measured
  rate, the cap); an estimate above the cap goes to the director first. Expected: about 12 vCPU-h plus the
  build.
- **One architecture for every reading row, the screen's:** the 64 arm64 reading rows are set aside unread
  with their hashes, like the 256 RunPod rows, and every reading row is played on the x86 worker.
- **Plan unchanged.** Nothing is cut.

## Addendum 3 (2026-11-28): the account's dedicated-core quota

Hetzner refused `ccx53` and `ccx43` in hel1, fsn1 and nbg1 with `dedicated core limit exceeded`: the
account's quota of dedicated cores is below 16. Nothing was created or billed. Director decision: the worker
is `ccx33` (8 dedicated vCPU, 8 driver workers; about 75 minutes plus the build, about 11 vCPU-h by the x86
timing). If `ccx33` is refused too, `cpx51` (16 shared vCPU, 16 driver workers) is allowed for this one run:
shared cores change the wall time, not a row. Every other condition of Addendum 2 holds, with the cap at
40 vCPU-h of worker life (5 h at 8 vCPU, 2.5 h at 16). If both are refused, the user is asked to raise the
quota.
