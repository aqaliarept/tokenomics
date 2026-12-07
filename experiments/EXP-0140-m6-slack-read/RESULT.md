# EXP-0140: where the lost consumer units sit, against unused capacity (add-capacity-slack-read)

Pre-registration v30 `649098be312059a12c72a07d14f7ab9493f1e83dad650640b0e4514c9d5510da`; run commit
`330ffbd79892d732e1a6b005f8b72ac492b1b1ee`; tasks 2.1 (timing, size) and 3.1 (the read). Date 2026-11-29.
Not an acceptance read; no gate, roster or champion input changed.

## Question

Both stacks lose many consumer units on EXP-0139's worlds: the learned stack (`f40_v15`: F40 + v15 turn heads) and the
bar (`k5_rf5` + MWWk). Were those units lost while producers had capacity that did no work? If idle capacity existed
and could have made the missing units, the loss is a coordination problem: routing, acceptance, input buying or
reservations got in the way. If not, it is a capacity problem: capacity was degraded and not restored, or demand
exceeded what was installed. The two call for different levers. This read asks which one it is, per size and
stack, and how many units the unused capacity could at most have made.

## Setup

- **Worlds and episodes.** EXP-0139's locked selection: 48 worlds at 12 producers and 24 at 42, 2 episodes ×
  replicates 0 / 1, horizons 100 / 200, TTL 2 only. That makes 576 replays (both stacks), on EXP-0139's job path.
  No world was drawn.
- **Observer.** A read-only wrapper on each producer's production and on cycle completion records, per producer,
  capacity type and cycle:
  - the capacity at hand and the max capacity;
  - the capacity *worked*, by order kind (consumer, input, investment);
  - the capacity *held* by reservations waiting to complete;
  - the capacity left *free*;
  - the capacity *degraded* (max − current);
  - the stock after production, and every consumer order that expired with units undelivered.
- **Four bounds.** One linear program each, per episode, over the recorded trace. Realised production is held fixed,
  and each bound counts how many lost units could have been made *in addition*:
  - F_A, from free capacity and leftover stock;
  - F_B, also from inputs made ahead on idle capacity (usable from the next cycle);
  - F_C, also from capacity released from waiting reservations;
  - F_D, also from capacity up to max (degradation undone).

  They nest: F_A ≤ F_B ≤ F_C ≤ F_D ≤ lost.
- **Five classes.** Every lost unit falls in exactly one:

  | class | units | meaning |
  |---|---|---|
  | A, fillable as is | F_A | free capacity and stock were there |
  | B, input timing | F_B − F_A | idle capacity could have made the inputs earlier |
  | C, reservation holds | F_C − F_B | capacity sat in reservations that did not complete |
  | D, below max | F_D − F_C | capacity was degraded and not restored |
  | E, beyond installed | lost − F_D | even max capacity could not make it |

  The **coordination share** is A + B + C; the **capacity share** is D + E.
- **Bound set.** Every episode at 12 (384 episodes); replicate 0 at 42 (96 of 192). Every episode is replayed.
- **Machine.** Hetzner ccx33, x86_64, 8 vCPU: AMD EPYC-Milan, Python 3.12.3, torch 2.15.0+cpu, numpy 2.5.5,
  scipy 1.18.1. These are the same versions as EXP-0139's ccx33.

## Result (plain English)

**At both sizes and for both stacks, most lost units were lost while idle capacity could have made them.** Pooled,
68–74% of the lost units are coordination losses and 26–32% capacity losses, so the point reading is `coordination`
everywhere. The largest single class is always **B, input timing**, with about half of all lost units (49–53%). It
leads the runner-up (D or C, 15–22%) by far more than the 0.10 the rule asks. Class A is almost empty (2–3%): when an
order expired, there was hardly ever both free capacity *and* the finished inputs at hand. What was missing was the
inputs, and capacity to make them sat idle in earlier cycles.

**But all four readings carry the pre-registered `unstable` flag.** The 95% bootstrap interval over worlds of the
coordination share reaches below 0.60 in every cell:
- 12: 0.588–0.804 (learned) and 0.592–0.820 (bar);
- 42: 0.497–0.972 and 0.555–0.974.

The reason is a few tight worlds that carry many of the lost units and are mostly capacity-bound. At 42, world 42-0022
alone holds 35% (learned) and 28% (bar) of all lost units, with a coordination share of only 0.29–0.34. This is the
same world that lost units at TTL 4 in EXP-0139. At 12, the three heaviest worlds (12-0071, 12-0009, 12-0045) hold
24–29% of the loss at 0.27–0.46. In the typical world the picture is clearer, but that is descriptive only:
- the median world's coordination share is 0.95 at 12 and 0.995 at 42;
- 42 of 48 worlds at 12 and 23 of 24 at 42 are at or above 0.60;
- the loosest third of worlds by tightness ρ is 98–100% coordination; the tightest third is 55–66%.

**The prize, against the units each stack actually delivered:**
- **F_A is about 1.5% of delivered units** (both stacks, both sizes). That is the most that better routing or
  acceptance alone could have recovered with the inputs that were there.
- **F_B is 29–35% for the learned stack and 45–47% for the bar.** That is how much more could have been made had
  inputs been made ahead on capacity that was idle.
- **F_C is 41–44% (learned) and 60–63% (bar).**

These are hindsight upper bounds, not reachable gains (see "What the bounds can and cannot say").

**How the capacity was spent** (reported only):
- Both stacks leave much of the installed capacity free. Learned 48% (12) / 60% (42) of max capacity; bar 37% /
  46%. Most of the free capacity sits at the *final* producers (64–75% free for the learned stack), the ones facing
  consumers. The *upstream* producers, which only make inputs, are 27–30% free.
- Only 4–6% of max capacity worked on consumer orders and 8–12% on inputs.
- The bar has more of its capacity degraded (26–27% vs 16–18%) and held in reservations (15–18% vs 10–14%).
- Inputs left in stock at the end embody under 1% of max capacity (3–5% of the capacity that worked on inputs).

**Where the learned stack's lead over the bar comes from** (paired per world, reported only):
- **At 12**, it loses 404 fewer units per episode (SE 89), and 266 of them (SE 45), about two thirds, are class B.
  D accounts for −58 (SE 27), C for −55 (SE 69) and E for −31 (SE 24).
- **At 42**, it loses 5,182 fewer (SE 1,301): B −2,888 (SE 658), C −1,525 (SE 1,249), D −976 (SE 707), E +185
  (SE 303).

So most of what RL already gained over the bar is input-timing loss, the same class that still leads.

## What the bounds can and cannot say

What the bounds relax: each one looks back over the whole episode with hindsight; it treats orders as divisible; its
extra inputs need no funding and ignore the inventory limit; and any assembler may receive them. Within these
relaxations it counts only units that could have been made in addition to everything actually produced: the realised
production is held fixed, and nothing that ran loses its capacity or inputs. So classes A to D are upper bounds on
what was recoverable, and class E is a lower bound on the loss that capacity alone explains. The bounds are not a
ceiling on what a policy could deliver: a policy that produced different units with the same capacity is not
measured, and a `coordination` reading says slack existed, not that a policy can reach it.

In particular, B is the class most exposed to these relaxations. Its inputs are made ahead without funding, without
the inventory limit, and delivered to whichever assembler needs them. So F_B − F_A says how much idle capacity existed
for inputs, not how much a buying policy could turn into units.

## Validity

- **Run: `valid`, `invalid: []`, 576 rows.** Every check passed:
  - Every replay equals its EXP-0139 TTL-2 row on every field but timing (neutrality `exp0139`).
  - The capacity identities hold on every row: worked + held + free = capacity with free ≥ 0; lost units = the
    routing tracer's; delivered = the row's units.
  - All four bounds are optimal and nest on all 480 bounded episodes.
  - No row is missing or doubled, and digests are equal.

  The driver was run under `nohup`, so its exit code was not captured. `reading.json` says `valid` with an empty
  `invalid` list, which is the driver's exit-0 state.
- **Recompute on the worker: MATCH, exit 0.** `reading.json` was rebuilt and the bounds of the registered sample
  were re-solved from their traces: 10 episodes, {12: 4, 42: 1} per stack.
- **Final pull** done twice; the second moved 0 files. The worker's and the local sha256 lists of the run dir (601
  files) are equal.
- **Recompute locally** after the destroy (`--workers 1`, research VM): **MATCH, exit 0**, 10 episodes re-solved, 67 s,
  0.26 GB. It left the run dir byte-identical.
- The traces (576 `.json.gz`, 69 MB) are under git-lfs (`git check-attr filter` = lfs).

## Readings (deciding: D6)

Rule (v30, design.md D6), per size and stack, pooled over the episodes that have bounds:
- **Shares.** A class's share = its units / all lost units.
- **Reading.** `coordination` if A + B + C ≥ 0.60, `capacity` if D + E ≥ 0.60, else `mixed`.
- **Unstable.** 95% percentile interval of the deciding share from 10,000 bootstrap draws over worlds; the reading is
  `unstable` if the interval crosses 0.60.
- **Leading class.** The largest class, if it leads the runner-up by ≥ 0.10.
- **Prize.** F_A, F_B, F_C as shares of delivered consumer units.

| size | stack | reading | unstable | leading | coordination share | 95% interval | capacity share | A | B | C | D | E | worlds | episodes |
|---|---|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 12 | f40_v15 | coordination | **yes** | B | 0.680 | 0.588 .. 0.804 | 0.320 | 0.022 | 0.512 | 0.146 | 0.167 | 0.153 | 48 | 192 |
| 12 | k5_rf5 | coordination | **yes** | B | 0.694 | 0.592 .. 0.820 | 0.306 | 0.017 | 0.532 | 0.145 | 0.164 | 0.142 | 48 | 192 |
| 42 | f40_v15 | coordination | **yes** | B | 0.716 | 0.497 .. 0.972 | 0.284 | 0.026 | 0.492 | 0.198 | 0.150 | 0.134 | 24 | 48 |
| 42 | k5_rf5 | coordination | **yes** | B | 0.744 | 0.555 .. 0.974 | 0.256 | 0.019 | 0.506 | 0.218 | 0.158 | 0.098 | 24 | 48 |

### The prize (shares of delivered consumer units)

| size | stack | F_A | F_B | F_C | F_A units | F_B units | F_C units | delivered | lost |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 12 | f40_v15 | 0.0145 | 0.3455 | 0.4399 | 10,807 | 258,292 | 328,891 | 747,631 | 483,499 |
| 12 | k5_rf5 | 0.0146 | 0.4731 | 0.5977 | 9,509 | 308,022 | 389,184 | 651,105 | 561,021 |
| 42 | f40_v15 | 0.0146 | 0.2944 | 0.4067 | 23,706 | 479,283 | 661,983 | 1,627,780 | 925,042 |
| 42 | k5_rf5 | 0.0164 | 0.4478 | 0.6336 | 22,630 | 616,830 | 872,724 | 1,377,367 | 1,173,768 |

No rejected order had partly delivered units (`partial_units` 0 in every cell).

## Reported only (never deciding)

### Shares by tightness tercile and regime (coordination share A + B + C; B in brackets)

| size | stack | ρ t1 (loosest) | ρ t2 | ρ t3 (tightest) | calm | shocked |
|---|---|---|---|---|---|---|
| 12 | f40_v15 | 0.996 (0.860) | 0.890 (0.674) | 0.561 (0.405) | 0.667 (0.498) | 0.691 (0.524) |
| 12 | k5_rf5 | 0.984 (0.806) | 0.905 (0.674) | 0.548 (0.419) | 0.696 (0.532) | 0.691 (0.532) |
| 42 | f40_v15 | 0.999 (0.850) | 0.991 (0.849) | 0.637 (0.391) | 0.559 (0.327) | 0.954 (0.744) |
| 42 | k5_rf5 | 1.000 (0.889) | 0.990 (0.794) | 0.662 (0.406) | 0.587 (0.399) | 0.957 (0.652) |

Per-world coordination share:
- median 0.952 / 0.945 at 12 (learned / bar) and 0.995 / 0.996 at 42;
- worlds at or above 0.60: 42 / 48 at 12 and 23 / 24 at 42, for each stack;
- the heaviest-loss world at 42 (42-0022): 34.5% / 28.1% of all lost units, coordination 0.293 / 0.337.

### How the capacity was spent (D5; shares of max capacity, all cycles)

Definitions (`D5_NOTE`):
- A *final* producer declares a product with consumer demand in the episode; an *upstream* one declares none.
- *Stranded input capacity* = end-stock units × the product's own per-unit capacity, one level only, so it
  understates the work that fed no delivery.

| size | stack | role | worked consumer | worked input | worked investment | held | free | degraded |
|---|---|---|---:|---:|---:|---:|---:|---:|
| 12 | f40_v15 | all | 0.063 | 0.121 | 0.008 | 0.144 | 0.483 | 0.181 |
| 12 | f40_v15 | final | 0.117 | 0.000 | 0.000 | 0.157 | 0.639 | 0.087 |
| 12 | f40_v15 | upstream | 0.000 | 0.262 | 0.018 | 0.129 | 0.301 | 0.290 |
| 12 | k5_rf5 | all | 0.058 | 0.109 | 0.008 | 0.181 | 0.373 | 0.272 |
| 12 | k5_rf5 | final | 0.117 | 0.000 | 0.000 | 0.206 | 0.469 | 0.209 |
| 12 | k5_rf5 | upstream | 0.000 | 0.215 | 0.015 | 0.158 | 0.279 | 0.333 |
| 42 | f40_v15 | all | 0.048 | 0.085 | 0.004 | 0.105 | 0.598 | 0.159 |
| 42 | f40_v15 | final | 0.074 | 0.000 | 0.000 | 0.082 | 0.752 | 0.093 |
| 42 | f40_v15 | upstream | 0.000 | 0.249 | 0.013 | 0.149 | 0.301 | 0.287 |
| 42 | k5_rf5 | all | 0.044 | 0.078 | 0.005 | 0.146 | 0.463 | 0.264 |
| 42 | k5_rf5 | final | 0.074 | 0.000 | 0.000 | 0.119 | 0.597 | 0.210 |
| 42 | k5_rf5 | upstream | 0.000 | 0.192 | 0.011 | 0.185 | 0.269 | 0.342 |

The cycles with lost units look the same (free 0.449 / 0.353 at 12, 0.578 / 0.459 at 42). Stranded input capacity
as a share of max capacity: 0.0066 / 0.0054 at 12 and 0.0026 / 0.0029 at 42. As a share of the capacity worked on
inputs: 0.055 / 0.050 and 0.031 / 0.036.

### Paired difference f40_v15 − bar per class (units per episode, mean over worlds, SE over worlds)

| size | worlds | A | B | C | D | E | lost | delivered |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 12 | 48 | +6.8 (3.5) | −265.8 (44.6) | −55.0 (69.1) | −58.5 (27.0) | −31.2 (23.7) | −403.8 (89.1) | +502.7 (80.0) |
| 42 | 24 | +22.4 (46.0) | −2,888.0 (658.2) | −1,524.9 (1,249.1) | −976.2 (707.3) | +184.8 (302.9) | −5,181.8 (1,301.2) | +5,216.9 (1,311.8) |

## What it leads to (design.md D7)

**Pre-registered branch: "`mixed` or `unstable`".** All four readings are `unstable`. The branch reads: "reported with
the shares; no single lever is named." That is the consequence this read licenses.

Descriptively, and not as a registered finding: the point reading is the same in all four cells (`coordination`, B
leading by 0.29 or more). Had the interval stayed above 0.60, that would be D7's "`coordination`, B leading" branch:
input buying is the lever, and the shift test proposed after EXP-0138 becomes the next proposal, with F_B − F_A as
its ceiling. The instability comes from a few tight, heavy-loss worlds (42-0022 above all), not from disagreement
between the stacks or the sizes. Choosing between a buying proposal, a look at the tight worlds, or neither is the
director's and the user's call.

## Cost

| run | worker | life | vCPU-h |
|---|---|---|---:|
| 2.1 timing (2 attempts) | ccx33 × 2 | 993 s | 2.207 |
| 3.1 the read + on-worker recompute | ccx33 `worker-slack31` | 3,213 s (13:05:46Z → 13:59:19Z) | 7.140 |
| **total** | | | **9.347 of 36** |

- The job ran 3,055 s (13:06:33Z → 13:57:28Z) on 8 vCPU, 24,215 CPU-s.
- sizes.json estimated a 5,001 s wall and 11.44 vCPU-h. The stop, re-derived from the first 94 rows, was 11.67 vCPU-h.
- Cost €0.168 prorated (€0.1883 billed, one started hour).

## Files

- `artifacts/run/`: `run.json`, `segments/read_*.jsonl` (18), `rows.live.jsonl`, `episode_rows.jsonl`, `reading.json`
  (format `m6-slack-reading-v1`), `selection.json`, `selection_lock.json`, `traces/{12,42}/*.json.gz` (576), and the
  driver's skeleton `RESULT.md`, left as written so the run dir stays byte-equal to the worker's.
- `artifacts/timing/`: task 2.1's `timing.json` and its 8 traces. `sizes.json` (task 2.1).
- `artifacts/hetzner_envbuild_ccx33.log`: environment for both tasks' workers. `artifacts/hetzner_task_ccx33.log`
  (2.1), `artifacts/hetzner_task_ccx33_read.log` (3.1), `artifacts/hetzner_recompute_ccx33.log` (3.1 on-worker
  recompute).

## Conclusions

1. **Lost units sit mostly where idle capacity could have made them.** On EXP-0139's worlds at TTL 2, 68–74% of the
   lost consumer units are coordination losses (pooled), for both stacks at 12 and 42 producers. About half of all
   lost units are input timing: the inputs were missing, and capacity able to make them sat idle earlier. The
   pre-registered reading is `coordination` with B leading in every cell, but `unstable` in every cell. The interval
   reaches 0.50–0.59 because a few tight worlds carry much of the loss and are mostly capacity-bound.
2. **Routing and acceptance alone have almost nothing to find.** F_A is about 1.5% of delivered units everywhere.
3. **The learned stack's lead over the bar is mostly input-timing loss it no longer has**: two thirds of the lost
   units it saves at 12, more than half at 42. Yet input timing is still the largest class it loses.
4. Under D7 the registered consequence is "no single lever named". A proposal for input buying, with F_B − F_A as a
   hindsight ceiling, is the descriptive candidate. It goes to the director.

## Addendum (director, 2026-11-29): descriptive counts over the rows, not registered

Computed after the reading from `artifacts/run/episode_rows.jsonl`; they change no reading. Script:
`/srv/research/tokenomics/openspec/changes/archive/2026-11-29-add-capacity-slack-read/notes/descriptive/shares_by_world.py` (run
from `artifacts/run/`). The registered shares and prizes reproduce from the rows.

- **The typical world's prize from input timing.** Per world, (F_B − F_A) over delivered units, median and
  quartiles: learned stack 0.30 (0.14–0.47) at 12 and 0.22 (0.10–0.33) at 42; bar 0.45 (0.21–0.63) and 0.35
  (0.18–0.63). A hindsight upper bound, like every prize here.
- **Weighting every world equally**, the classes are A 0.07 / B 0.69 / C 0.12 / D 0.07 / E 0.06 at 12 and
  0.07 / 0.76 / 0.11 / 0.03 / 0.03 at 42 for the learned stack; the bar is within 0.03 of these.
- **Without the three worlds that lose the most**, the pooled coordination share is 0.79 at 12 and 0.96 at 42
  for the learned stack (bar 0.81 and 0.97), and class E falls to 0.10 and 0.02. Those three worlds fill only
  27–48% of their orders at 12; 42-0022 fills 27%.
- **Installed capacity is mostly not working.** Learned stack, share of max capacity at 12 / 42: free
  0.48 / 0.60, worked on consumer orders 0.063 / 0.048, on inputs 0.121 / 0.086, on investment 0.008 / 0.004,
  held 0.14 / 0.10, degraded 0.18 / 0.16.

What these suggest, as a hypothesis and not a finding: on most of these worlds deliveries are limited by inputs
reaching the assembler in time, not by capacity, and a few tight worlds are limited by capacity itself. Class B
does not yet say what kind of input decision is missing. The bound lets an input be made in any earlier cycle.
It does not separate an input that could still have been made after the order appeared (a reactive purchase,
possible under today's information flow) from one that had to be made before the order existed (anticipation,
which a policy without hindsight can only do by stock or forecast), nor does it respect the inventory limit.
The saved traces hold what a split of class B by that timing needs.


## Marked by rebuild rulings 44 / 45 (2026-12-07): possibly affected at 42 producers

**The 64 accept slots declined at most 0.07% of `f40_v15`'s consumer units at 42 here; the reading stands.** At 42 (deciding, D6): `coordination`, `unstable`, class B leading, both stacks. `f40_v15`: `beyond_k` > 0 on 6 / 96 rows; in those rows 2,365 consumer-bid units and 51,480 input-bid units were declined for any reason, at most 0.07% of its consumer units at 42. Its classes are read from the learned stack's own traces, so the most exposed part is the learned stack's class split; its numbers are small. The accept turn of a producing agent (ADR-0062) had 64 bid slots when this record was played; the slot counts became a setting (`accept_slots`) only with rebuild ruling 41. Bids past the 64th are declined; carried reservations, pending claims and fund requests past their slots are only kept in default order. `beyond_k` (the env's `turn_beyond_k`) counts all of them together. The rows tell declined bids apart through the routing tracer's `trace_rejected_bid_units_*_declined`: for an arm on the default accept turn (`f40_def`), which declines nothing by policy, every declined bid unit is a bid past the slots, and an arm that declined no bid unit at all lost none past them; for `f40_v15`, whose learned accept head declines by policy too, the declined units in rows with `beyond_k` > 0 are an upper bound. The readings are not recomputed. 12-producer readings are not concerned, and the hand-written stack on the plain auction never plays the accept turn.
