# Design: gate v4

Sources: `openspec/changes/rebuild-learned-stack/design.md` rulings 37, 47, 61, 70, 82, 83;
`openspec/changes/rebuild-learned-stack/notes/gate-screen-size-82.md` (sizes, sections 5, 9, 10);
`openspec/changes/add-gate-v3/design.md` (R8 to R12, rulings 14 to 18); ADR-0072, ADR-0074, ADR-0075, ADR-0076.
Words: `/srv/research/tokenomics/GLOSSARY.md`.

## D1. World rules are recorded values of a gate set

Set v4 plays under: `fund_mechanism = spend_receipts`, `fund_use = asked`, `partial_delivery = by_part`,
`replenish_bound = headroom`, `accept_slots` 64 / 48 / 48 at 12 producers and 1,024 / 128 / 96 at 42, TTL 2,
v3's horizons, `shocks-i`. `headroom` binds only stacks that ask past the old cap (a candidate and the uncapped
members); the capped members stay capped by their own program. The accept slots bite only under the accept turn.

Today `gate_cli.RULE_COLUMNS` and `registry.with_world_rules` carry `fund_mechanism` and `partial_delivery`
only. The registry, every job row and the spec of a report or screen carry all five values. Each is applied when
the world is built and read back at every reset; a value not in force is a contract failure of the job. A value
that is unset is left out of every hash and row, so sets v1 to v3 and their reports are byte-identical (tested on
the packaged files).

## D2. Worlds: v3's candidates, the hard families selected again

Every world and seed of `worlds_v3.json` is carried into the v4 draft with the new rule values and a new hash.
No world or seed is drawn. The hard families' keep decisions (EXP-0153) were taken under `spend_cutoff`; they
are taken again under the new rules by v3's pre-screen with its staged reading (R10 ruling 8), on the 89
hard-family gate and reserve worlds (development 35, sealed 54), the rule `r10` unchanged. Estimate 5.89, stop
8.84 (one ccx33). The guard worlds (`sparse_wide`) carry over unchanged.

## D3. Roster v4 draft

The user's decision of 2026-12-09: the roster holds decentralised hand-written stacks, the uncapped reference
members included. The draft is roster v3's 36 members (H36) plus the 11 uncapped members (U11: `k5_rf5x_nocap`
with the nine orderers and `mww_keyed`, and `k5_rf5x` with `mww_keyed`).

- **Pruning** by v3's rule (`never-argmax-two-wave-v2`), on development evidence only.
- **Two waves by size.** Wave 1: every 12-producer world with the whole draft. Wave 2: every 42-producer world
  with H36, the U11 members that set a hindsight baseline on at least one 12-producer world-episode in wave 1,
  and four U members always (U4, as the sizing note's section 10.2 has it: `k5_rf5x_nocap` with
  `makeable_split`, `mww_keyed` and `random`, and `k5_rf5x` with `mww_keyed`; the capped twin of
  `k5_rf5x_nocap` × `random` set 52 of 64 gate baselines at 42 in EXP-0154). H36 stays
  whole at 42: every one of its members has set a hindsight baseline.
- **Not taken, with the reason:** R 2 for stochastic members (it raises a stochastic member's replicate noise
  1.58 times where that member sets the baseline, which falls on `no_losing_world`, the clause the candidate is
  nearest to failing); fewer episodes per shocked world (the registry's entries change and `no_losing_world`
  loses most power); U11 cut to three members by hand (the roster rule is pruning on evidence, not a chosen
  list).

## D4. The stage-B planner is a reference level, not a member

The spec already bars search teachers from the roster; the user confirmed it for the planner. A report lists the
planner apart, as the clairvoyant bound is listed. Its rows are played on the report's development worlds only:
every gate world at 12, and at 42 the gate worlds only with one episode a world. They run on their own worker
after the report, through EXP-0166's planner job path, and never enter the hindsight baseline, a clause or the
verdict. The superviser prices this cut on both bases before it is ordered.

## D5. The run-down guard reads working capacity

The user, 2026-12-07: a stack that upgrades raises its maximum, so current over max can fall while its working
capacity is above the reference's. In a v4 parameter file (`run_down_measure = working_capacity`) the paired
guard's statistic is the candidate's working capacity at the end (the sum over producers of current capacity)
over the hindsight-baseline member's on the same world-episode, capped at 1, with the margin 0.95 and the cell
rule of ADR-0072 unchanged. The projection 20 cycles past the end under restoration alone is reported and never
decides (rebuild ruling 48). A file without the field decides as today. A new ADR records the measure.

## D6. The subject `rebuilt`

A new subject beside `portable`, in a module of its own: it builds the rebuilt stack's env (producer turns, the
learned accept head, the market view, the level head with its position decode, the accumulator decode of the
toggles) from one checkpoint pinned by SHA-256. It records events on every 12-producer episode (the events-first
rule) and names the dataset in the report's spec. **Neutrality check before any reading:** two of `s6`'s recorded
validation world-episodes replayed through the subject equal EXP-0179's rows. `portable` and the baseline
subjects are untouched.

## D7. The overlap with the rebuild is named

Five development gate worlds sat in the rebuild's validation set, three of their ten episodes each
(`dev-ws_loaded-12-shocked-00` to `-03`, `dev-ws_loaded-42-shocked-00`); they were played in validation,
monitoring and probes, never in a training rollout or record. No sealed world, reserve or seed is shared. Every
development report of a rebuilt candidate names them and reports each cell with and without them.

## D8. Staging and tranche G2

Tranche **G2 = 110 vCPU-h** for this change. Freeze ledgers are booked to its reserve line (10).

| step | what | estimate | stop |
|---|---|---|---|
| 1 | code: rule values, the measure, the subject, the roster draft (no play beyond dry runs) | — | — |
| 2 | the re-selection of the hard families (D2) | 5.89 | 8.84 |
| 3 | **the preview read** | sized in task 3.1 | at most 8 |
| 4 | the development screen (D3) | 47.19 | 70.78 |
| 5 | the development report of the candidate, then the planner's reference rows (D4) | sized after 4 | — |

**The preview read (step 3)** is a dry run, marked "not an acceptance read": on the development gate worlds
kept by step 2, the candidate, U4 and the members that most often set v3's hindsight baseline: three at 12
and five at 42, where the margin is thinnest (the two more at 42 are dropped if the size passes 8). Its
hindsight baseline is the largest over these members only, so it can only be lower than the screen's and the
preview's ratios are an upper bound on the report's. The preview states how tight the bound is: the share of
EXP-0154's gate world-episodes whose baseline-setting member is in the preview's list, per size and regime.

**The director orders step 4 on the preview's tables.** Pre-stated: the screen is bought when the candidate is
at the calm and shocked margins in both 12-producer cells and within 0.03 of them in both 42-producer cells;
otherwise the director decides between more learning at 42 first and a report that is expected to fail, and
records why.

Sealed worlds are not played in this change (sealed at 12: stop 13.2; at 42 about 83). They are sized again
when a development report passes.

## D9. The gate reads the state after the start (the user, 2026-12-19)

**Decision (the user, by the ask tool: "Режим после разгона").** A gate set may record `warmup_cycles` W. Under
it every unit measure is read on the consumer orders **placed after cycle W** (cycles count from 1): the unit
clauses and their margins, the hindsight baseline per world-episode, `full_orders`, `worst_fill_ratio`, the
saturation check of the screen and the pre-screen's keep rule. Death, the run-down guard (working capacity at
the end) and resilience are read on the whole episode as before. **The start is reported, never deciding:** per
subject and cell the fill of the orders placed in cycles 1 to W and its ratio to the best member's.

- **W = 30** for set v4 on the evidence of ruling 9 (the strong stacks reach their later fill within cycles 16
  to 30). Every report also prints the fill of cycles W − 14 to W beside the fill after W; a strong stack still
  rising across them is flagged.
- **Rows.** Every subject's row carries the ordered and delivered units, the orders placed and delivered in
  full, and the per-consumer fill of the orders placed after W, computed by the env's statistics from the
  placement cycle; delivered parts count (ADR-0069). Where events are recorded, the run checks the row against
  the event query (the query is corrected to count parts on orders still open at the horizon).
- **Where it is recorded.** `warmup_cycles` in the registry (the screen and the pre-screen read it) and in the
  parameter file (the report reads it); a mixed set is refused. A set without the field decides as before,
  byte-identical.
- An ADR records the decision and its reason (ruling 9's table).
- **The screen's argmax is the report's (settled 2026-12-19, the superviser's question).** Under W the member
  that sets a world-episode's baseline is the argmax of the units after W everywhere the screen uses it: the
  saturation check, never-argmax pruning, the wave-2 winners and the member whose values X / Y monitor (its
  fill read after W, its run-down on the whole episode). A screen that pruned by the whole-episode argmax
  could drop the member that sets the report's baseline.

## D10. Worlds with room after the start

Under D9 the v4 draft registry's hard families have no room: the best member fills a median 0.999 of the orders
placed after cycle 30 on the 89 candidates even with the capped selection members (17 below 0.93, none in
`ws_wide`), and 0.99 to 1.00 on 21 of the 23 preview world-episodes with the uncapped ones. The draft registry
`dca6058b…` is not screened. Steps 4 and 5 of D8 are replaced:

1. **Code:** D9's measure in the gate, the screen and the pre-screen (additive; v1 to v3 and every recorded
   report byte-identical).
2. **The probe at 12 producers** (one run): a sample of the world space (ADR-0057's levers: capacity scale,
   consumer and quantity multipliers, heterogeneity, shock rate, magnitude and duration, demand pattern kind and
   parameters) under the rule values of D1, fresh world seeds reserved in the newest tier, one episode a world,
   horizon 100; played by U4, `k5_rf5x` x `random` and the candidate `s6`. Per world: the fill after W of the
   best member, deaths, `s6` over the best member. Classes: `saturated` (0.95 or more), `in_band` (0.50 to under
   0.93 calm / 0.88 shocked, the best member alive), `thin` (between), `dead`. Reported by lever.
3. **The reading, pre-stated:** `room_found` when at least a tenth of the sample is `in_band`, with the levers
   named on which the in-band share is 0.25 or more; else `no_room_12`: the worlds as ruled are filled after the
   start wherever a stack survives, and what the worlds should contain goes to the user with the table.
4. After `room_found`: the labeller on eight in-band worlds (is the room attainable: its units after W over the
   best member's), the same probe at 42 on the levers named, then the families and the keep rule of a new
   selection, **put to the user before any world is drawn for the gate** (what the worlds contain is his).

Allowance from G2 for steps 1 to 3: ledgers to the reserve; the probe at an estimate of at most 12, stop 1.5
times it. Sealed worlds are not played.

## D11. The hard family of set v4: heavy load on thin capacity (the user, 2026-12-19)

**Decision (the user, by the ask tool: "Угол целиком").** The gate's hard family is the corner EXP-0186 found:
demand far above the capacity installed at reset (in the probe: load, the consumer multiplier times the quantity multiplier, above 9.1 on a capacity scale of 0.5 or
less), **with the worlds whose capacity is still being built at cycle 100**; those are reported apart
(`in_band_rising`) and decide with the rest. No new world rule. The family is named `ws_heavy`.

Before any world is selected, one run measures the corner at both sizes (**the corner read**):

1. **Sample:** `ws_heavy` worlds from the world-space sampler restricted to the corner's lever ranges (taken
   from the probe's 29 corner worlds and stated in the pre-registration), load above 9.1 kept, fresh seeds reserved
   in the newest tier; calm worlds without shocks, shocked worlds under `shocks-i` as in every gate set; one
   episode, horizon 100. About 96 worlds at 12 and 32 at 42, half calm and half shocked.
2. **Stacks:** U4, `k5_rf5x` x `random`, **the hand-written member without the upgrade refusal** (EXP-0161's,
   with `makeable_split` and `mww_keyed`), and the candidate `s6`. The accept slots of the family are set from
   a timing play (the largest bid list with a margin, as rebuild ruling 47 did) so that no `s6` bid passes
   them; they become the family's recorded rule value.
3. **The labeller** (the stage-B planner with level buying) on eight in-band worlds at 12, drawn in a fixed
   order: its units after W over the best member's, beside `s6`'s. A reference, never a member (D4).
4. **Reported:** per size and regime the classes after W (`saturated`, `in_band_flat`, `in_band_rising`, `thin`,
   `low`, dead), the member that sets the baseline on each world, `s6` and the labeller over it, working
   capacity and held stock against the best member's, the fill by block after W.
5. **Pre-stated reading:**
   - **`family_stands`** when at least a third of the sample is in band in each of the four cells: the
     pre-screen of `ws_heavy` is sized from the keep rates and ordered by the director;
   - **`family_thin`** otherwise: the lever ranges are narrowed from the table once, or the cell is reported to
     the user;
   - **the roster:** a member without the upgrade refusal that sets the baseline on a tenth of the in-band
     worlds or more joins the roster draft and the pre-screen's selection members (the roster holds the
     strongest decentralised hand-written stack).

Allowance from G2: estimate at most 20, stop 1.5 times it; events on every 12-producer play, and at 42 on `s6`
and the two members that most often set the baseline at 12 if the measured cost of recording every play passes
the allowance (named in the record).

## D12. Set v4 is selected from `ws_heavy`

After the corner read (EXP-0187, ruling 16) the family is fixed and set v4 is built from it:

- **The family.** `ws_heavy`: load (k_c x m_q) **above 13.6**, capacity scale 0.25 to 0.5, the other levers as
  the world-space sampler draws them; calm worlds without shocks and with the sampler's demand pattern, shocked
  worlds `drift` under `shocks-i` (ruling 15). Sizes 12 and 42, horizon 100.
- **The registry admits the family** with its own sampler and seed source; the tightness band (ρ 0.28 to 3.1)
  and "calm means `cyclic`" are rules of the old region families and do not apply to it (ρ and the pattern are
  recorded per world). The balance of two calm gate worlds to one shocked per split and size stays, with v3's
  gate counts (development 8 calm and 4 shocked, sealed 16 and 8, at each size: 72) and **two reserves per
  split, size and regime** (24; v3's two a family, with one family now).
- **Keep rule `r11`** (the pre-screen, under W = 30): selection members `k5_rf5x_nocap` x `makeable_split` (one
  replicate) and `k5_rf5x` x `random` (two), on three selection seeds; a candidate is kept when neither dies and
  the best fill after W lies in [0.50, 0.93) calm or [0.50, 0.88) shocked; read in stages as `r10` was. Each
  kept world records whether the best member is still rising.
- **Guard worlds** stay v3's `sparse_wide` worlds. `ws_loaded` and `ws_wide` leave the set: they are filled
  after the start.
- **Rule values of the set:** D1's, with the accept slots 256 / 96 / 96 at 12 and 2,048 / 128 / 96 at 42 on
  every world of the set (a list that fits is decided the same under any slot count).
- **Order:** the code (registry, pre-screen, the draft), the pre-screen of both splits, the director's read and
  the draft registry, then the screen of roster v4, priced again from the pre-screen's seconds.

## Rulings

1. **2.1 read (EXP-0180): the selection stands, no widening now, the preview carries a headroom pre-check**
   (2026-12-09).
   - **Checked from the rows by the director**
     (`/srv/research/event-data/EXP-0180-gate-v4-rejudge/resume/rejudge/`): 933 rows on 89 worlds,
     `contract_failures.csv` header only, every row under the five v4 rule values of its size; the keep decision
     re-derived per world from `episodes.csv` (fills, members played, rule `r10` with its staged reading) equals
     `selection.json` on all 89 worlds; lock `c3f313c4…`.
   - **64 of 89 worlds are kept. All 25 drops are `line`:** under the new rules the best of the three selection
     members reaches the pre-screen line (0.93 calm, 0.88 shocked); none drops by death or by the fill floor, and
     about three in five of the dropped sit within 0.01 of the line. Keep share per cell 0.38 to 1.00, lowest in
     shocked `ws_wide` at 42 (0.40 development, 0.38 sealed).
   - **Gates:** development 23 of 24 (short by one: `ws_wide` 42 shocked, 2 of 3, so the 42 shocked cell has 3
     gate worlds where v3 had 4), reserves 4 of 12; sealed 37 of 44 (short: `ws_loaded` 12 shocked 1,
     `ws_loaded` 42 calm 1, `ws_wide` 42 calm 2, `ws_wide` 42 shocked 3), reserves 0 of 12. Ten reserves were
     promoted to gates.
   - **Ruling.**
     1. The selection stands as locked; the draft registry v4 is built from it.
     2. **No widening now.** D2 draws no world. The sealed cells are not played in this change; their widening
        is sized with them when a development report passes. The one short development cell is decided when
        step 4 is ordered, before the screen (a world added after it would need the roster's rows on it). The
        superviser prices that widening meanwhile, with no code: whether `--mode widen` reads a re-selection
        lock, how many candidates the cell's stream is expected to take at its new keep share, and the vCPU-h
        under the staged reading.
     3. **The preview reads the headroom the screen will demand.** The selection's members are capped; the
        roster's uncapped members are not; 9 of the 27 kept development worlds sit within 0.03 of the line. The
        preview (3.1, 3.2) reports per family and size the median over the development gate worlds of the best
        fill among its members, against the registry's saturation ceiling (0.95), and the worlds at or above
        it. Pre-stated: a family and size whose median reaches 0.95 would stop the screen without frozen files
        (exit 3); step 4 is then not ordered as designed and the question comes to the director first.
   - **D7 after the re-selection:** `dev-ws_loaded-42-shocked-00` dropped at the line (0.885), so the overlap
     with the rebuild's validation set is the four `dev-ws_loaded-12-shocked` worlds; the report's with /
     without split applies to the 12 shocked cell alone.
   - **Recorded by the superviser** (91324dcd): the three checks on the dataset passed (verify, recompute
     MATCH, one episode replayed exactly); the conversion intermediates of both pulls were deleted under the
     director's rule (5.4 GB). The first run's partial Parquet copy (`run/rejudge/events/dataset`, 1.3 GB,
     superseded by the resume's complete dataset) is kept: Parquet tables are the user's to delete.
   - **Cost:** step 2 billed 8.272 (6.584 + 1.688; 2.1's own stop was 7.79, the superviser's extension under
     rebuild ruling 36 was 9.35); G2 9.570 of 110. The departure (the tail finished on the VM by
     `prescreen --mode rejudge-finish`, 93ab7c46, after DuckDB's 400 MB cap failed the manifest on a 284 MB
     file) goes into the RESULT with a DIAGNOSTICS entry.

2. **The preview's form (3.1 read, `notes/3.1.md`); recording is priced at recorded seconds; the widening's
   price is noted** (2026-12-09).
   - **Measured by the superviser:** a recorded gate play costs 2.17 / 2.01 times the unrecorded one at 12
     producers and 1.74 times at 42, rows equal. EXP-0166's seconds were play-only, which is EXP-0180's overrun.
     D8's preview as designed is 2,900 plays, estimate 31.0: it does not fit.
   - **Checked by the director:** the overlap episodes are the first three (registry positions 0 to 2) of each
     of the four `dev-ws_loaded-12-shocked` worlds, and those four worlds are the whole 12 shocked gate cell.
     "Shocked worlds at their first three episodes" would make that cell the very 12 world-episodes `s6` was
     selected on (EXP-0179's V-12 shocked rows).
   - **Ruling, the preview plays:**
     - members: the candidate, U4, the **seven** most frequent baseline-setting members at 12 and the **five**
       at 42 (coverage of v3's baseline-setters 0.75 / 0.95 at 12 calm / shocked, 1.00 / 1.00 at 42; three at
       12 cover 0.38 of the calm cell, three at 42 cover 0.75 of the calm cell where the candidate is weakest);
     - one replicate (replicate 0) for stochastic members; calm worlds at every episode; shocked worlds at
       three episodes: **positions 3 to 5 at 12** (free of the overlap), the first three at 42 (no overlap
       world is left there);
     - recorded: every 12-producer play, and at 42 **the candidate's plays only**. The members' plays at 42
       are unrecorded on the measured cost (1.74 times on the largest block); a member's episode on a world
       the candidate loses is replayed recorded if the diagnosis needs it. The record names this.
     - Allowance for step 3: estimate at most 7.0, stop 1.5 times the estimate (D8's "at most 8" was set on
       play-only seconds). A price above 7.0 comes back to the director.
   - **How the preview is read.** Two biases oppose, so its ratio is not a clean bound: fewer members lower its
     hindsight baseline, single replicates of stochastic members raise it. The preview therefore reports each
     cell's ratio twice: against the best of all its members, and against the best of its deterministic members
     only; with the coverage per cell. D8's pre-stated line is read on the first; a cell that passes on one
     and fails on the other is named, and the director records which he follows and why. The headroom
     pre-check of ruling 1 is reported from the preview's own rows, U4 included.
   - **The screen is priced again before it is ordered:** D8's 47.19 / 70.78 is play-only. The superviser
     prices step 4 at recorded seconds in two forms (every 12-producer play recorded; stochastic members
     recorded on replicate 0 only), from the preview's measured seconds.
   - **The widening of `ws_wide` 42 shocked** needs a code task (`rejudge-widen`), a ledger of about 1.3 and a
     run of estimate 2.3 to 5.4 for one world of 23 (keep chance about 0.06 a candidate). Ruling 1 stands: it
     is decided when step 4 is ordered, no code before. The director's lean is not to widen the development
     set unless the preview shows the 42 shocked cell decides; the code is needed for the sealed cells anyway
     if a development report passes.

3. **U4 corrected to its source** (2026-12-09). D3 as first written named `k5_rf5x_nocap` ×
   `makeable_weighted_whole` in U4; that member is in neither U11 nor H36 (roster v3 pruned `k5_rf5x` × MWW,
   which never set a baseline). The director's slip: the sizing note's section 10.2 defines U4 as the rebuild's
   three R members and `k5_rf5x_nocap` × `random`. U4 = `k5_rf5x_nocap` × `makeable_split`, × `mww_keyed`,
   × `random`, and `k5_rf5x` × `mww_keyed`. U11, the draft's 47 members and the preview's price are unchanged.

4. **3.3: the preview read (EXP-0181); the screen is not ordered now; the labeller's level on the gate worlds is
   measured first** (2026-12-14).
   - **Checked by the director from the rows** (`experiments/EXP-0181-gate-v4-preview/artifacts/rep12|rep42/
     episodes.csv`; scratch `/srv/research/scratch/preview_ruling4.py`): both ratios re-derived per world-episode
     equal the reading: A (best of all preview members) 1.055 / 1.094 at 12 calm / shocked, 1.021 / 1.049 at 42;
     B (deterministic members only) 1.054 / 1.075 at 42. Neutrality equal, no contract failure, both recomputes
     MATCH, both datasets verify (the superviser's checks, markers seen).
   - **D8's line is not met:** 12 shocked 1.094 against 1.10 (three of four worlds below; the cell's positions
     3 to 5 agree with validation's positions 0 to 2, 1.092 against R alone, so this is the stack's level, not
     noise), 42 shocked 1.049 against 1.07. **Against the gate's own margins** (1.05 calm, 1.10 shocked, no losing
     world) the candidate would fail three cells of four: 12 shocked; 42 calm (1.021, three losing worlds of
     eight: `ws_loaded-42-calm-03` 0.985, `ws_wide-42-calm-00` 0.949, `ws_wide-42-calm-02` 0.991); 42 shocked.
     Guards hold everywhere. The headroom pre-check does not stop a screen (medians 0.885 to 0.910, no world at
     0.95).
   - **Ratio A or B at 42 (the superviser's question): A is the reading, B an upper bound.** `k5_rf5x` ×
     `random` set 52 of 64 gate baselines at 42 on replicate means in EXP-0154 and sets 19 of 33 here, so the
     best member at 42 is a stochastic one in truth; one replicate is an unbiased draw of its mean, and A's only
     upward lean is the maximum over a few stochastic members. Even on B the candidate is under the gate's
     margins at 42 (1.054 with one losing world; 1.075 against 1.10). The 42 shocked cell is a learning gap,
     not a baseline artefact.
   - **How much room the margins ask for** (the ratio a stack delivering every ordered unit would reach, per
     cell): 1.096 at 12 calm (lowest world 1.063), 1.168 at 12 shocked (lowest 1.100), 1.116 at 42 calm (lowest
     1.079), 1.168 at 42 shocked. The margins take 52% / 60% / 43% / 60% of that room; `s6` takes 57% / 56% /
     18% / 29%. Under the new rules and with U4 the hindsight baseline fills 0.85 to 0.93 of demand.
   - **Where `s6` loses at 42, from the recorded events** (`lost_by_reason.sql`; the director's
     `/srv/research/scratch/pv181/raw_tier_bids_by_kind.sql`, to be committed with the diagnostic):
     - every lost consumer unit is a decline by a supplier without stock (the learned accept head, 975,396
       declined bids; 12 accepted bids expired in the whole dataset); nothing is lost to blind acceptance;
     - in `ws_wide` the shortage starts at the raw tier: 18 to 41% of the intermediate tier's input bids are
       outbid there (2 to 8% in `ws_loaded`), investment bids clear at 91 to 99%; the intermediate tier then
       declines 9 to 31% of the final tier's input orders (1 to 3% in `ws_loaded`);
     - `ws_loaded-42-calm-03` is the other shape: its inputs arrive (97%), and the final tier still declines 14%
       of consumer units.
     The members' plays at 42 are unrecorded (ruling 2), so the events do not yet say whether a hand-written
     member or the labeller keeps the raw tier clear on those worlds.
   - **Ruling.**
     1. **Step 4 is not ordered.** A screen (estimate 38.6 to 45.5, stop 57.9 to 68.2) would freeze a set for a
        report expected to fail in three cells, and any later world rule voids it, as v3's 44,032 rows were
        voided. The prices of EXP-0181's record stand for the day it is ordered.
     2. **No learning round is ordered either, before the cause is known** (the root-cause rule). Competing
        explanations demand different moves: the student is short of its labeller (a DAgger round at 42 driven
        by `s6`), or the labeller itself does not reach the margins on these worlds (no imitation round can
        pass; the method beyond the teacher, or the margins, is then the user's question).
     3. **The discriminating run (D4's reference rows moved ahead of the screen, play only, no fit):** on the
        preview's own world-episodes, so every row pairs with EXP-0181's rows and baseline:
        - the labeller as EXP-0179 played it (the stage-B planner with level buying), recorded: the 12 shocked
          cell's 12 world-episodes, and at 42 the first played episode of each of the 11 worlds;
        - recorded replays at 42 of `k5_rf5x` × `random` replicate 0 and `k5_rf5x_nocap` × `mww_keyed` on
          those 11 episodes, each equal to its preview row (neutrality), so the raw tier can be compared.
        Allowance from G2: estimate at most 5.0, stop 1.5 times it; a ccx23 or ccx33 by the size.
     4. **Pre-stated reading**, per cell, the labeller's ratio to EXP-0181's baseline A on the same
        world-episodes:
        - `teacher_clears` (at or above the gate's margin, no losing world): the gap is imitation. The events
          then name the head: per tier the student against the labeller on levels, raw-tier bids outbid by
          kind, upgrades applied at the raw tier, declines. A round D at 42 is ordered on what they name.
        - `teacher_short`: the labeller is below the margin, or loses a world a member wins. Imitation of this
          labeller cannot pass that cell. The numbers go to the user: improving beyond the teacher (learning
          from outcomes), a stronger planner, or what the margins should ask under the new rules.
        The 42 calm losing worlds are read apart: labeller against the member that set the baseline.
     5. **The widening** of `ws_wide` 42 shocked stays undecided with step 4.

5. **3.5: the labeller clears (EXP-0182); at 42 the events name the orderer's spread over like suppliers; a
   play-only routing check comes before any round D** (2026-12-14).
   - **Checked by the director from the rows** (`experiments/EXP-0182-gate-v4-labeller/artifacts/rows.jsonl`
     against EXP-0181's baseline A per world-episode): the labeller reads 1.130 at 12 shocked, 1.093 at 42 calm,
     1.135 at 42 shocked (lowest world 1.071 / 1.069 / 1.113), `s6` 1.094 / 1.021 / 1.048 on the same episodes.
     `teacher_clears` in all three cells: the gap is imitation, as ruling 4 pre-stated. The labeller delivers
     96 to 99% of consumer demand at 42. At 42 each cell rests on one episode a world.
   - **What differs at 42, from the recorded events** (the student's plays of EXP-0181 against the labeller's
     and the members' of EXP-0182 on the same 11 episodes; scratch `/srv/research/scratch/pv182/`:
     `tier_compare.py`, `util.py`, `overload.py`):
     - **not capacity:** working capacity is 0.88 to 1.02 of the labeller's per tier, and both stacks use 16 to
       20% of it (the members 48 to 68% at the raw and intermediate tiers);
     - **not investments:** applied restorations, upgrades and inventory expansions are within 5% of the
       labeller's per tier, but restorations at the raw tier of `ws_wide` (−12%);
     - **not blind acceptance** (ruling 4), **not the inventory limit** (stock is 0.20 to 0.58 of it);
     - **the spread of orders over like suppliers.** `ws_wide`, raw tier: 48% of supplier-cycles receive no
       bid (labeller 14%), 52% of the asked capacity units land on overloaded supplier-cycles (labeller 2%),
       31.5% of asked units are outbid (labeller 0.1%), with asked over capacity at 0.23 in total.
       `ws_loaded-42-calm-03`, final tier: 33% of supplier-cycles idle (labeller 16%), 9.8% overloaded (4.7%),
       and the tier asks 0.91 of consumer demand where the labeller asks 1.00. In the other `ws_loaded` worlds
       the spread equals the labeller's.
     - **12 shocked shows no concentration** (idle 0 to 2% at every tier): its gap (1.094 against 1.130) has
       another cause, not named by these queries.
   - **Why no DAgger round is ordered yet.** The head the events name is the orderer. Its labels among like
     producers are the planner's arbitrary choice (rebuild ruling 73, DIAGNOSTICS 67): a centrally planned
     assignment spreads by construction, and an orderer that sees one buyer learns a mean score, which an
     argmax decode turns into the same supplier for every buyer. More imitation of those labels need not teach
     the spread. EXP-0177 read `not_routing` on `s5`; the final tier's level, its limit then, is fixed in `s6`,
     so the swap is read again.
   - **Ruling: one play-only check (task 3.6), no fit**, on EXP-0182's 11 episodes at 42 and its 12
     world-episodes at 12 shocked, `s6`'s producer net unchanged, events recorded on every play:
     - `o:sampled`: `s6`'s orderer scores with a keyed sampled-whole decode in place of its present decode;
     - `o:mwwk:inputs`: `mww_keyed` for the producers' ordering agents, `s6`'s orderer for the consumers';
     - `o:mwwk`: `mww_keyed` for every ordering agent.
     The implementer states `s6`'s present decode before the freeze; if it already samples, `o:sampled` is
     replaced by the argmax decode and the question comes back. Allowance from G2: estimate at most 3.0, stop
     1.5 times it.
   - **Pre-stated reading**, per 42 cell against baseline A, beside the labeller on the same episodes:
     - `decode`: `o:sampled` reaches the gate's margin with no losing world. The stack with that decode is the
       candidate `s7`, no fit; the preview's 42 cells and 12 shocked cell are read again on it before anything
       else.
     - `orderer`: `o:sampled` does not, and an `mww_keyed` arm closes at least half of `s6`'s gap to the
       labeller in both 42 cells. The learned orderer is the head: round D relabels routing with a keyed spread
       and is ordered by the director on that. A hand-written orderer is never the candidate's (the user:
       hand-written stacks are baselines and teachers only).
     - `not_routing`: no arm closes half. The concentration is a symptom; round D at 42 is driven by `s6` on
       the producer's heads, as ruling 4 pre-stated.
     - 12 shocked is reported for every arm (no regression; whether a routing arm moves it). Its own cause is
       read from the events after, if the cell is still short.
     The spread measures (idle and overloaded supplier-cycles, asked units on overloaded ones, units outbid,
     per tier and family) are reported for every arm from a query committed under `eval/events/analyses/`.
   - **Cost so far:** EXP-0182 4.343 (estimate 3.97); G2 20.219 of 110. One fault after play (the real-run guard
     applied to `--mode recompute` on the worker), fixed in 8401c16a, recompute MATCH on the VM.

6. **Ruling 5 corrected on the decode; a fourth arm separates its two effects** (2026-12-14).
   - **The fact (the superviser, from the code and the events):** `s6`'s orderer does not send an order to the
     argmax. `rb_student_v2.order()` writes one logit per eligible producer and `allocate_suborders` splits
     each order over the eligible producers in proportion to softmax(logits), by largest remainder, with no
     draw. At 42 `s6` splits 86.6% of consumer orders (4.8 suppliers an order; labeller 22.6%, 1.3) and 56.5% of
     input orders (2.6; labeller 30.3%, 1.4).
   - **The director's slip:** ruling 5 named an argmax decode. The mechanism is restated: every buyer splits in
     the same proportions, so the high-score suppliers take large shares from every buyer at once and the
     low-score ones little or nothing. The events of ruling 5 (idle and overloaded supplier-cycles) stand.
   - **Consequence for 3.6:** `o:sampled` changes two things at once (split to whole, deterministic to drawn).
     A fourth arm is added, **`o:argmax_whole`**: the same scores, each order whole to the highest score, no
     draw. It is reported and never decides a label; it says whether wholeness alone moves the cells. The
     labels and the allowance of ruling 5 are unchanged (estimate about 1.8 with the arm).

7. **12 shocked: the student's shortfall against the labeller is at the start of the episode, not around the
   shocks** (2026-12-14; read from the events for the answer to GitHub issue 1).
   - **The read** (scratch `/srv/research/scratch/pv182/shock_gap.py`; consumer units by the cycle their order
     resolved, `s6` of EXP-0181 against the labeller of EXP-0182 on the same 12 world-episodes; shock windows =
     each shock's cycles and the five after, from EXP-0181's `resilience.csv`):
     - shock windows hold 20% of the cycles and **13% of the gap** (2.8 units a cycle inside, 4.8 outside);
     - **47% of the gap falls in cycles 0 to 14 and 72% in cycles 0 to 29**;
     - against its own shock-free twin `s6` recovers from all 36 shocks (24 capacity hits: no dip; 12 outages:
       mean dip 5.7% of the window's units, recovery within a cycle).
   - **Reading:** the 12 shocked gap (1.094 against 1.130) is a slow start, not resilience. At 42 the same
     direction shows in capacity (0.85 to 0.97 of the labeller's at cycle 24, level with it from cycle 49).
     What in the start is slow is not named yet: the candidates are the warm-up of the follow rule's average
     of routed units and the accumulator's start; the events of the first 30 cycles (asks, stock and
     investments per tier, student against labeller) are read with 3.7.
   - **Recorded for the user's question on readiness:** no reward or selection term credits recovery; the
     twin-paired dip was never a training signal; the answer with its pointers is in the issue.

8. **3.7: EXP-0183 reads `not_routing`; the gap to the labeller is the start of the episode at both sizes; the
   round D ruling 5 pre-stated is not ordered as worded, because the final tier's teacher itself buys nothing in
   the first cycle; a play-only start check on the rebuild's validation worlds comes first** (2026-12-19; the
   user lifted the pause of 2026-12-14).
   - **Checked by the director from the rows** (`experiments/EXP-0183-gate-v4-routing/artifacts/rows.jsonl`
     against EXP-0181's baseline A per world-episode; scratch `/srv/research/scratch/pv183/verify.py`): 92 rows,
     23 world-episodes an arm; 12 shocked / 42 calm / 42 shocked: `o:sampled` 0.733 / 0.799 / 0.783,
     `o:mwwk:inputs` 0.795 / 0.969 / 0.957, `o:mwwk` 0.724 / 0.803 / 0.775, `o:argmax_whole` 0.338 / 0.363 /
     0.320; `s6` 1.094 / 1.021 / 1.048, the labeller 1.130 / 1.093 / 1.135. Equal to the record. `not_routing`
     stands: no arm closes any part of the gap.
   - **Where the gap sits, from the recorded events** (consumer units by the cycle their order was placed, `s6`
     of EXP-0181 against the labeller of EXP-0182 on the same world-episodes; scratch
     `/srv/research/scratch/pv183/percycle.py`):

     | cell | share of the gap in orders placed in cycles 1 to 15 | fill of orders placed in cycles 1 to 5 / 6 to 15 / 16 to 30 / 31 on, `s6` | the labeller |
     |---|---:|---|---|
     | 12 shocked | 0.66 | 0.27 / 0.89 / 0.99 / 0.99 | 0.49 / 0.96 / 1.00 / 1.00 |
     | 42 calm | 0.84 | 0.17 / 0.71 / 0.97 / 0.99 | 0.59 / 0.98 / 1.00 / 1.00 |
     | 42 shocked | 0.87 | 0.06 / 0.60 / 0.98 / 0.99 | 0.56 / 0.98 / 1.00 / 1.00 |

     With the labeller's units in the first 15 cycles and its own after, `s6` would read 0.990 / 0.987 / 0.989 of
     the labeller (about 1.12 / 1.08 / 1.12 against baseline A; the margins are 1.10 / 1.05 / 1.10). The
     recorded member `k5_rf5x` x `random` starts slower than `s6` (0.11 / 0.47 / 0.84 at 42 calm). The same
     holds on the rebuild's validation worlds (EXP-0179's dataset, `v_blocks.py`): orders placed in cycles 1 to
     15 hold 0.98 / 0.81 of `s6`'s lost units at 12 calm / shocked and 0.89 / 0.79 at 42. One world keeps a
     steady loss: `ws_wide-42-calm-00`, fill 0.95 from cycle 16 on (ruling 5's raw-tier outbidding).
   - **What is slow, per tier and cycle** (`/srv/research/scratch/pv183/startup.py`; units over the cycle's
     consumer demand):
     - **the final tier places no input order in cycle 1** in every cell; the labeller's buys 0.43 (12) to 0.52
       (42) of a cycle's demand. `s6`'s final-tier level is taught from the rule `follow:1` (rebuild ruling 81):
       three cycles of the producer's average of routed units, which is zero at the first producing turn. The
       label is zero there by construction;
     - **the fund in cycles 2 and 3, the same for both stacks:** under `spend_receipts` the final and the
       intermediate tier hold 0.03 of the fund each and the raw tier 0.93, because only the raw tier sold in
       cycle 1. A tier's budget returns with its first receipts, so a purchase missed in cycle 1 (when each tier
       held a third) delays the tier's stock, its first accepted consumer orders and its budget together;
     - **at 42 the intermediate tier's input bids are outbid at the raw tier during the start:** 0.53 to 0.68 of
       a cycle's demand in cycles 1 to 6 in `ws_loaded` (the labeller 0.13 to 0.28), about 1.0 a cycle through
       cycle 15 in `ws_wide` (the labeller 0.27 falling to 0); the raw tier then delivers 0.17 to 0.47 of a
       cycle's demand in cycles 1 to 6 in `ws_wide` against the labeller's 0.46 to 1.18. EXP-0183's
       `o:mwwk:inputs` fills more of the orders placed in cycles 6 to 15 than `s6` (0.82 against 0.71 at 42
       calm, 0.75 against 0.60 shocked) and less after (0.89 against 0.99).
     These are differences seen beside the labeller, not yet a shown cause.
   - **Ruling.**
     1. **Round D as ruling 5 worded it is not ordered.** A round driven by `s6` relabels the states `s6`
        reaches with the present teachers. At the final tier the teacher is the rule, and its value in cycle 1 is
        zero: no round with it teaches the first purchase. The start needs a change on the teacher's side, and
        its form is chosen by play before any fit, as rebuild ruling 80 did.
     2. **The start check is the rebuild's** (rebuild ruling 84; tranche RB-2), on its validation worlds at 12
        and 42, where `s6` and the labeller have rows. The gate's development worlds are not used to choose the
        form: the three preview cells are read again once, on the stack the check and its fit produce.
     3. **Steps 4 and 5 stay as ruling 4 left them:** no screen, no report, no widening.
     4. **For the user, not blocking** (the emulation and what the gate measures are his): every stack starts
        from empty stock and no receipts, and the 15 cycles of the start decide the gate's margins: from cycle 16
        on `s6` fills 0.97 to 0.99 of demand at 42, the labeller 1.00, the best recorded member 0.84 to 0.99. The
        fund rule of ADR-0076 gives the two buying tiers 0.03 of the fund each in cycles 2 and 3.
   - **To be committed with the check** (the implementer; events-first rule): the two queries as
     `eval/events/analyses/fill_by_placement.sql` and `startup_by_tier.sql`, named in the check's record and in
     a DIAGNOSTICS entry.

9. **What the gate's worlds measure: the start from empty stock; the question goes to the user** (2026-12-19;
   after rebuild rulings 84 to 86, EXP-0184 `start_neither` and EXP-0185 `fit_neither`).
   - **Read from the events** (`fill_by_placement.sql` over EXP-0181 and EXP-0182 on the preview's
     world-episodes; fill of consumer orders by the cycle they were placed, cycles 1 to 5 / 6 to 15 / 16 to 30 /
     31 on; the share of the stack's lost units placed in cycles 1 to 30):

     | cell | the labeller | `s6` | the member that most often sets the hindsight baseline |
     |---|---|---|---|
     | 12 calm | not played | 0.40 / 0.94 / 1.00 / 1.00 (0.98) | `k5_rf5x_nocap` x `makeable_split`: 0.13 / 0.53 / 0.94 / 1.00 (1.00) |
     | 12 shocked | 0.49 / 0.96 / 1.00 / 1.00 (0.97) | 0.27 / 0.89 / 0.99 / 0.99 (0.84) | the same: 0.10 / 0.44 / 0.87 / 0.98 (0.89) |
     | 42 calm | 0.59 / 0.97 / 1.00 / 1.00 (0.99) | 0.17 / 0.71 / 0.97 / 0.99 (0.93) | `k5_rf5x` x `random`: 0.11 / 0.47 / 0.84 / 0.98 (0.91) |
     | 42 shocked | 0.56 / 0.98 / 1.00 / 1.00 (0.95) | 0.07 / 0.60 / 0.97 / 0.99 (0.91) | the same: 0.09 / 0.43 / 0.82 / 0.99 (0.93) |

     The capped members keep losing after the start (0.88 to 0.90 from cycle 31 on at 12 calm, 0.68 to 0.74
     shocked); the uncapped ones and `k5_rf5x` x `random` at 42 do not, and they set the baseline.
   - **What it means.** Under the world rules of new world sets (stock free, no replenish cap, the receipts
     fund) the hard families are filled from about cycle 31 on by every strong stack. The pre-screen kept them
     by the capped selection members' fill; the roster's best members lose their units in the start. The gate's
     unit margins (1.05 calm, 1.10 shocked) are therefore read on how fast a stack fills the chain from empty
     stock and no receipts. The fund rule adds to it: in cycles 2 and 3 the two buying tiers hold 0.03 of the
     fund each.
   - **Ruling.** This is what the gate measures and what the worlds contain: the user's. It is put to him with
     the table: the start as part of the task; the gate read after a warm-up with the start reported apart;
     or worlds that begin with stock. Steps 4 and 5 and task 3.8 wait for his answer; nothing is launched.

10. **The user's decision: the gate reads the state after the start (D9); the v4 draft registry has no room
    there and is not screened; a probe of the world space comes first (D10)** (2026-12-19).
    - **Asked with ruling 9's table** (the ask tool; offered: the state after the start with the start reported
      apart, recommended; the start as part of the task; worlds that begin with stock; both as separate
      clauses). **Answer: "Режим после разгона".**
    - **Checked on what is recorded before anything is built:**
      - EXP-0180's dataset, the 89 hard-family candidates, three capped selection members: the best member's
        fill of the orders placed after cycle 30 has a median of 0.999; 17 worlds are under 0.93 (twelve
        `ws_loaded` at 12, five `ws_loaded` at 42), none in `ws_wide`;
      - EXP-0181 / EXP-0182, the preview's 23 world-episodes with the uncapped members: the best member fills
        0.99 to 1.00 after cycle 30 on 21 of them (`ws_loaded-12-shocked-01` 0.90, `ws_loaded-42-calm-r0`
        0.95); `s6` 0.94 to 1.00, under the best member on `ws_wide` at 42 (0.943 on `ws_wide-42-calm-00`, 0.98
        to 0.99 on the other five): its one loss after the start is the raw-tier outbidding of ruling 5.
    - **Rulings.**
      1. D9 and D10 are added; steps 4 and 5 of D8 and tasks 3.8, 4.x, 5.x are superseded (kept in the file,
         marked). The preview, the labeller read and the routing check stand as records of the whole-episode
         measure.
      2. The rebuild's start work is closed (rebuild ruling 86): under D9 the start is reported, not chased.
         `s6` stays the candidate; its loss on `ws_wide` is read again on worlds that have room.
      3. The superviser builds D9, prices the probe and runs it (tasks 6.1 to 6.3); the reading and any choice of
         families come back to the director, and the choice of what the gate's worlds contain goes to the user.

11. **6.2's note read: the probe's sample, its two lines and its price are accepted, with three additions**
    (2026-12-19).
    - **Accepted as the superviser wrote it:** `eval/world_space.sample_worlds` (ADR-0057's ranges unchanged,
      atlas name `gate-v4-probe`, no drop by ρ, which is reported as a coordinate); the sample's `shocks` column
      tells calm (0.93) from shocked (0.88), the shock levers reported; 256 worlds, one episode, six plays a
      world (U4, `k5_rf5x` x `random`, `s6`), events on every play, seeds reserved as `gate_v4_probe`; estimate
      about 10, stop 15, a timing step of eight worlds at the lever extremes first on the same worker. If the
      timing passes the priced factor the sample is cut to 192; under 192 it comes back to the director.
    - **Added:**
      1. **`in_band` is split by whether the best member is still rising.** Its fill of the orders placed in
         cycles 31 to 50, 51 to 75 and 76 to 100 is reported; `in_band_rising` when the last block is above the
         first by more than 0.05, else `in_band_flat`. A world that is short because its capacity is still
         growing at cycle 100 is a longer start, and the user is shown the two kinds apart.
      2. **`s6` is reported, never deciding a class.** The classes rest on the five members. A failure of an
         `s6` play leaves that world's `s6` cell empty and the probe valid; every `s6` play reports the bids past
         the accept slots (64 / 48 / 48 at 12), and a world where any pass is flagged, its `s6` cell not read
         (the sample's consumer multiplier reaches 8).
      3. **The table by lever also gives the deaths** (the best member dead, every member dead), so that a
         lever range where nothing survives is seen as such and not as room.

12. **6.3: EXP-0186 reads `no_room_12` by the pre-stated line, and the room that exists sits in one corner: heavy
    load on thin capacity; there the candidate is ahead of the hand-written stacks; what the gate's worlds
    contain goes to the user** (2026-12-19).
    - **Checked by the director from the rows** (`experiments/EXP-0186-gate-v4-probe/artifacts/rows.jsonl`,
      1,536 rows, the after-W cells): the classes re-derive on all 256 worlds: 231 `saturated`, 16 `in_band`
      (9 rising, 7 flat), 7 `thin`, 2 `low`, no death; in band 0.0625 against the line 0.10; no single lever
      reaches 0.25. `no_room_12` stands as pre-stated. 2.568 vCPU-h; G2 26.704 of 110.
    - **What the single levers hide.** In the top third of the load (k_c x m_q above 9.1) and the bottom third of the
      capacity scale (0.5 or less) 16 of 29 worlds are not saturated (10 in band, 4 thin, 2 low); in the other
      eight ninths of the sample 9 of 227. The room after the start is one corner of the world space: demand far
      above the capacity installed at reset.
    - **`s6` there** (reported; one episode a world; outside the worlds it was taught on): on the 16 unsaturated
      corner worlds it fills 0.73 to 1.00 of the orders placed after cycle 30 where the best hand-written member
      fills 0.42 to 0.95, ahead on 11 of the 14 read (by 1.03 to 1.75 times), with 1.1 to 1.8 times the member's
      working capacity at the end. On the saturated worlds it sits at a median 0.967 of the best member. The
      slot flags are small (1 to 18 bids past the slots an episode on 19 worlds).
    - **Cautions.** Five members stood for the roster; a hand-written member without the upgrade refusal
      (EXP-0161's) was not played and may be the strongest in this corner, and the roster holds the strongest.
      Seven of the ten in-band corner worlds are still rising at cycle 100: their capacity is still being built.
      The labeller was not played, so how much of the room is attainable is not yet measured.
    - **Ruling.** By D10 the choice of what the gate's worlds contain is the user's, and it is put to him with
      this table: the corner as the gate's hard family (the director's recommendation: a dense probe of the
      corner at 12 and 42 with the roster's strongest members, the member without the upgrade refusal, the
      accept slots raised and the labeller on eight worlds, then a selection by the keep rule after W), the
      same without the worlds still rising, or the roadmap's next world content. The probe's seeds move to a
      leaf module with the next code task.

13. **The user's decision on the worlds: the corner whole (D11); the corner read is ordered** (2026-12-19).
    - **Asked with ruling 12's table** (offered: the corner whole, recommended; the corner without the worlds
      still rising; the roadmap's next world content). **Answer: "Угол целиком".**
    - **Rulings.**
      1. D11 is added: the family `ws_heavy`, the corner read at 12 and 42 with the member without the upgrade
         refusal, the labeller on eight worlds and the accept slots set from a timing play; tasks 7.1 to 7.3.
      2. The old hard families (`ws_loaded`, `ws_wide`) are filled after the start and leave the v4 draft's
         gate; whether they stay as guard worlds (no regression) is decided with the selection.
      3. `s6` stays the candidate and is not fitted meanwhile. Its lead in the corner is one episode a world on
         worlds outside its training; the corner read says whether it holds.

14. **A word corrected: the corner is cut on the load, not on the tightness ρ** (2026-12-19; the superviser's
    finding). D11 and ruling 12 as first written said "ρ above 9.1". The probe's `load` is the consumer
    multiplier times the quantity multiplier (k_c x m_q); the tightness ρ is a measured coordinate and is above
    9.1 on 3 of the 256 worlds (0.68 to 23.3 inside the corner). The director's slip; the counts (29 corner
    worlds, 16 not saturated) were taken on the load and stand. `ws_heavy` is defined on the levers: load above
    9.1, capacity scale 0.25 to 0.5; ρ is reported per world.
    - **Accepted from the superviser's note:** k_c and m_q log-uniform over [1.1375, 8] with the load filter
      (about half of the draws pass), the other levers as in the atlas; the member without the upgrade refusal is
      `k5_rf3x_nocap` (EXP-0161's, checked against its record); accept slots 256 / 96 / 96 at 12 (ADR-0075's
      rule on a largest list of 75), **2,048 / 128 / 96 at 42** (amended the same day: short local `s6` plays on
      four heavy 42-producer worlds reached 390 bids a cycle and were still rising, so 1,024 would risk the
      half-slot stop after the worker had started), with a stop in the timing step if `s6`'s lists pass half
      their slots; events on every play at both sizes; estimate about 11.1, stop about 16.7.

15. **`ws_heavy`'s demand: calm worlds keep the sample's patterns, shocked worlds are `drift` under `shocks-i`**
    (2026-12-19; the superviser's question before the freeze).
    - **The question.** Read literally, "as in every gate set" fixes the pattern by regime: `cyclic` on calm
      worlds, `drift` with `shocks-i` on shocked ones (the profile's check requires `drift`). EXP-0186's corner
      drew all the pattern kinds; on those two it holds five worlds.
    - **Ruling.** The user chose the corner as probed. **Calm worlds draw the demand pattern from the sampler,
      every kind, as EXP-0186 did**; they have no shocks, so no profile rule is touched. **Shocked worlds are
      `drift` under `shocks-i`**, as in every gate set: the resilience read and the twin stay as they are, and
      no rule for `shocks-i` on other patterns is written now. The read reports the calm cells by pattern kind.
      If the registry refuses a calm world whose pattern is not `cyclic`, that comes back to the director before
      any selection; the corner read plays through the probe's path and is not affected.

16. **7.3: EXP-0187 reads `family_thin` and `no_refusal_stays_out`; the load floor is raised once and the family
    goes to selection; the candidate is ahead wherever the family leaves room** (2026-12-19).
    - **Checked by the director from the rows** (`experiments/EXP-0187-gate-v4-heavy/artifacts/rows.jsonl`, 1,024
      play rows and 10 labeller rows): the classes re-derive on all 128 worlds. In band: 12 calm 8 of 48, 12
      shocked 7 of 48, 42 calm 4 of 16, 42 shocked 6 of 16 (0.167 / 0.146 / 0.250 / 0.375 against the line of a
      third); 90 saturated, 6 thin, 7 low, no death. 4.922 vCPU-h; G2 32.830 of 110.
    - **Where the room is inside the corner.** The lowest third of the load holds none of it at 12 (0 of 33,
      load under 13.8) and 1 of 11 at 42. Above 13.6 the in-band shares are 0.24 / 0.21 at 12 and 0.33 / 0.50 at
      42. At 12 the room sits on worlds with two producers a product (`sparse_f2`: 12 in band and 4 low of 23
      above the floor; `sparse_f4` and `dense` 3 of 40). The tightness ρ of the in-band worlds runs 2.0 to 15.5.
    - **The roster.** `k5_rf3x_nocap` sets the baseline on none of the 25 in-band worlds: it stays out.
      `k5_rf5x_nocap` x `makeable_split` sets it on 18 of them, `k5_rf5x` x `random` on 6.
    - **The candidate and the labeller** (reported): `s6` is ahead of the best member on all 15 in-band worlds at
      12 (median 1.25 times, 1.14 to 1.86) and on 9 of 10 at 42 (median 1.13, 0.97 to 1.46), with about 1.5
      times the working capacity; 0.995 at the median on saturated worlds. The labeller on its eight in-band worlds
      at 12 reads 1.15 to 1.93 times the best member, and `s6` is within 0.08 of it on each (on the two timing
      worlds beside them, one `low`: 2.83 against `s6`'s 2.72): the room is attainable and the candidate takes
      nearly all of it.
    - **Rulings.**
      1. **The one narrowing D11 allows: the load floor rises from 9.1 to 13.6.** Nothing else is narrowed: the
         choice stays drawn, and the keep rule finds the worlds. The third was a proxy for the stream's cost; at
         the measured keep rates the pre-screen is cheap at 12 and affordable at 42, so the family stands.
      2. **D12 is added**: the registry admits `ws_heavy`, keep rule `r11`, the guards stay `sparse_wide`, the
         accept slots of the set; tasks 8.1 to 8.3.
      3. The `low` worlds (the best member under 0.50, `s6` 1.7 to 2.9 times it) stay out by the keep rule's
         floor: a baseline that fills under half is not a measure of a candidate.
      4. `s6` is still not fitted; the development report on the frozen set decides.

17. **8.3: the pre-screen of `ws_heavy` (EXP-0188) stands; the v4 draft is built from its lock; the screen of
    roster v4 is priced and ordered next** (2026-12-19).
    - **Checked by the director from the rows** (`experiments/EXP-0188-gate-v4-prescreen/artifacts/episodes.csv`,
      1,671 plays on 299 candidates; `selection.json`): the keep decision re-derived per candidate under `r11`
      (the members in order, the fill after W, the staged stop at the line) and taken in draw order gives the
      lock's 88 worlds in all eight cells, with equal best fills. 72 gates and 16 reserves; no cell short.
      7.728 vCPU-h; G2 41.750 of 110.
    - **What the kept worlds are.** Best member's fill after W: medians 0.77 to 0.84 a development cell (0.61 to
      0.93). At 12, 36 of the 44 kept worlds are still rising (capacity still being built at cycle 100), as the
      user's choice of the whole corner admits; they are reported apart in every table. Every choice level and
      six of the seven demand patterns appear among the development gates; ρ runs 2.0 to 16.0, 69 of 88 above
      the old families' cap. Keep rates 0.22 to 0.53.
    - **Rulings.**
      1. **The draft registry v4 is built from the lock and committed**: the 88 `ws_heavy` worlds with v3's
         `sparse_wide` guard worlds and reserves, W = 30, the set's accept slots (the implementer's check build
         hashed `2ad8a36a…`; the committed draft's hash is recorded with it). The draft `dca6058b…` of D2 is
         retired.
      2. **The screen of roster v4** (D3: H36 and U11, two waves by size, W2 = wave-1 winners, H36 and U4; the
         argmax after W, D9) is priced by the superviser from EXP-0187's and EXP-0188's seconds in two forms
         (every 12-producer play recorded; stochastic members recorded on replicate 0 only) and comes to the
         director with the price before the launch. The rising flag at 42 comes from three block cells in the
         row (fill of the orders placed in cycles 31 to 50, 51 to 75, 76 to 100), added to the warm-up observer,
         so that no 42-producer play is recorded for it.
      3. **The reserve line of G2 is raised from 10 to 16** (7.306 used; the screen's ledgers and the
         unconditional `full` before the freeze are ahead). G2 stays 110.
      4. After the screen: the `full` suite, the director's freeze of set v4, the development report of `s6`
         with the labeller's reference rows (D4). Sealed worlds are not played in this tranche.

18. **The screen of roster v4 is ordered: a ccx53, stochastic members recorded on replicate 0, W2 by D3's rule;
    tranche G2 is raised to 170** (2026-12-19).
    - **The superviser's price** (roster v4, 47 members, stochastic at five replicates, two waves by size, on the
      draft's development gate and guard worlds: 64 + 64 `ws_heavy` and 64 + 64 `sparse_wide` world-episodes;
      calibrated on EXP-0187 and EXP-0188): a ccx33 37.6 to 42.9 billed in 4.6 to 5.3 hours; a ccx53 44.1 to 51.3
      in 1.3 to 1.5 hours; recording stochastic members on replicate 0 only saves about 2.
    - **Rulings.**
      1. **Launch**, after 9.1's review and ledger.
      2. **Recording: stochastic members on replicate 0 only**; every deterministic member's 12-producer play
         is recorded. The members that set the baseline on `ws_heavy` are the deterministic `k5_rf5x_nocap` x
         `makeable_split` and `k5_rf5x` x `random`, whose replicate 0 is recorded.
      3. **A ccx53.** It costs 6 to 8 more and returns the frozen files about 3.5 hours sooner; the report and
         the freeze wait on them (the user's standing preference for the larger machine). If no ccx53 can be
         created, a ccx33 with the same plan.
      4. **W2 as D3 has it** (wave-1 winners, H36 and U4); the stop is 1.5 times the measured estimate, lowered
         after the timing step. **A stop above 40 is the director's to allow, and it is allowed:** the screen
         freezes the set every later report reads, and a cut roster would leave the hindsight baseline open to
         question.
      5. **Tranche G2 is raised from 110 to 170.** The change grew by the user's two decisions of the day (the
         measure after the start, the family `ws_heavy`): two probes, the corner read and a pre-screen were not
         in D8's plan (17.8 billed). 41.750 is used; the screen at its stop (about 74), the `full` suite, the
         development report and the labeller's reference rows fit inside 170. Sealed worlds stay outside.

19. **EXP-0189 stopped at its line before wave 1 (estimate 75.2 against 55); the screen is relaunched on a ccx53
    with the 42-producer reserves out of the estimate and the line at 65** (2026-12-20).
    - **What the timing step measured** (376 plays, nothing frozen or recorded; 4.613 vCPU-h, G2 47.763 of 170):
      47.05 CPU-hours for the plan, of which `ws_heavy` at 42 is 28.7 (17.2 s a play against 3.07 at 12; the
      guards 5.2 and 0.98). On a ccx53 the fixed part (setup, the 1,200 s tail, serial conversion) bills 18.7,
      the two reserves priced per 42-producer cell about 10.9 CPU-hours, and the margin of 1.2 about 10.6.
      Ruling 18's price had a 60 s tail and no priced reserves.
    - **Rulings.**
      1. **A ccx53, the reserves at 42 reported and not priced** (they play only on demand; the stop's 1.5 and
         the re-size before wave 2, which counts wave 1's measured reserve plays, cover them): estimate 62.1,
         stop about 93, about two hours. The line before wave 1 and at the re-size is **65**.
      2. **Not the ccx33** (48.1, about six hours): 14 vCPU-h buy four hours on the step every later step waits
         on. **Not a smaller plan:** replicates and W2 are the roster's contract and D3's rule.
      3. G2 at the stop: 47.8 + 93 + the ledger is about 142 of 170; the `full` suite, the report and the
         labeller's rows are re-priced after the screen, and the tranche is the director's to raise again.

20. **9.2 read: the screen of roster v4 (EXP-0189) stands; set v4 is frozen on a green `full`; the development
    report of `s6` is ordered** (2026-12-20).
    - **Checked by the director from the rows** (`experiments/EXP-0189-gate-v4-screen/artifacts/screen/
      episodes.csv`, 17,152 rows, 47 subjects, 48 worlds; scratch `/srv/research/scratch/pv183/screen_check.py`):
      the hindsight baseline after W re-derived per world-episode gives the headroom medians of the record, 0.883
      at 12 and 0.861 at 42 on the `ws_heavy` gate worlds (the ceiling is 0.95), and 1.000 on every `sparse_wide`
      guard world. No replacement, bar death or exclusion; one member pruned; roster v4 has 46 members.
      Attempt 2 cost 48.577, the step 53.190; G2 96.571 of 170.
    - **Who sets the baseline on `ws_heavy`:** the uncapped `k5_rf5x_nocap` with `even_split`, `makeable_split`
      and `even_split_rotating` (49 of 64 world-episodes at 12, 40 of 64 at 42), then `k5_rf5x` with
      `shock_reactive`, `even_split` and `random`. The full roster's baseline is higher than the corner read's
      seven members gave (best fill 0.86 to 0.88 against 0.77 to 0.84 in the pre-screen).
    - **The room the margins ask for, on the gate cells** (the ratio a stack filling every order after W would
      reach): 1.196 at 12 calm (the least world 1.037), 1.206 at 12 shocked (1.068), 1.242 at 42 calm (1.073),
      1.145 at 42 shocked (1.108). The margins (1.05 / 1.10) take 26% / 49% / 21% / 69% of it.
    - **The superviser's two points.**
      1. The `unattainable` flag on the pooled 42 shocked cell is the attainability table's, which pools gate
         and guard worlds; the guards are filled (ceiling 1.000). The verdict's unit clauses read the gate worlds
         only (`gate.py`, the regime group excludes the guard status), where the cell reads 1.145. Not a reason
         to hold the freeze; the table is to report gate cells apart in the next code that touches it.
      2. On the gate worlds 0 to 1 of 46 members would pass both paired guards as a stand-in. The guards are
         read against the member that sets the baseline, which on `ws_heavy` is the one that built the most
         capacity; a candidate with more working capacity and a better worst-served consumer passes them, and
         the corner read had `s6` at about 1.5 times the best member's capacity. They stay as ADR-0072 and
         ADR-0077 set them; the report shows whether they bind.
    - **The freeze (the director's decision, reported to the user):** on a green unconditional `full`, the
      screen's candidate files are set v4: `worlds_v4.json` (sha256 `92d38ff1…`, 192 entries: 72 `ws_heavy`
      gates and 16 reserves, v3's `sparse_wide` guards and reserves), `roster_v4.json` (`eabfcbae…`, 46
      members), `side_effect_params_v4.json` (`a2cf4a5d…`: paired margins 0.95 / 0.95 on working capacity, Z
      0.95, G 0.98, W 30), all screened on the draft `2ad8a36a…`. They are packaged beside v3 and never a
      default. A red `full` comes back to the director first.
    - **Ordered after the packaging (9.4):** the development report of `s6` (subject `rebuilt`) on set v4,
      every 12-producer play recorded and the candidate's at 42, a ccx53; then the labeller's reference rows by
      D4's cut. The superviser prices both from a timing step; a report estimate above 65 or reference rows
      above 15 come back to the director. **G2 is raised to 240**: the report plays the frozen roster again
      (the harness has no path that reads a screen's rows into a report, and building one costs more than the
      plays), about the screen's price.
    - **In force (2026-12-20):** the unconditional `full` passed, 216 of 216 test files green with no selection
      miss (1.285 vCPU-h on the reserve); set v4 is packaged at bd3423f2 as `eval/registry/worlds_v4.json`,
      `roster_v4.json` and `side_effect_params_v4.json`, byte-equal to the screen's candidate files (the
      director checked the three hashes), never a default.

21. **EXP-0190 stopped at the report line before any report play (estimate 70.7 against 65); the report is
    relaunched on a ccx43** (2026-12-20).
    - **Measured by the timing step** (4.231 vCPU-h; G2 103.949 of 240): 37.3 CPU-hours for 16,288 plays, 8,352
      recorded; `ws_heavy` at 42 is 20.7 of them. On a ccx53 the fixed part bills 26 (a reserved tail of 1,800 s,
      serial conversion, setup) and the margin 7.5.
    - **Ruling: a ccx43 with no code change** (estimate 57.7, stop 86.6, about 3.6 hours; the line stays 65, the
      tail as reserved). The ccx53 would need the line raised or the tail cut to an unmeasured 600 s, a
      constant, a ledger and a re-freeze, for about an hour and a half less; a cut recompute would cost the
      run. G2 at the stop is about 190 of 240.

22. **The labeller's reference rows (9.4c): the line is 25, on a ccx33, and the play may run beside the report**
    (2026-12-20).
    - **The price after the review's fix:** the 42-producer plays run in rounds, each priced at the slowest
      labeller play seen (EXP-0182: 126 to 2,670 s, a spread of 21 times); 11 plays at 42 come to about 20 to 23
      on a ccx33 in two rounds, about 15 to 16 on a ccx23 in three.
    - **Ruling.** The line is raised from 15 to 25 and the machine is a ccx33 (an hour sooner for about six
      more). D4's "after the report" binds the merge, not the play: the rows are played on their own worker as
      soon as their ledger is green, beside the report's worker if a second one can be created, and merged into
      the report (`--mode reference`) once it is complete. A price above 25 comes back to the director.


23. **EXP-0190 reads REJECT, and the record names one cause for all four failing clauses: `s6` keeps a thin
    stock that follows demand, and loses the orders of a product whose demand rises; the next step is a
    play-only check of that cause, under the rebuild** (2026-12-20).
    - **Read by the director from the rows** (`experiments/EXP-0190-gate-v4-report/artifacts/report/episodes.csv`,
      every cell re-derived equal to the record; valid, 16,288 rows, recompute MATCH, no candidate death in 256
      episodes). Units after the warm-up over the hindsight baseline, equal-weight mean of world ratios:

      | cell | `s6` | margin | lowest world | labeller (EXP-0191) |
      |---|---:|---:|---:|---:|
      | `ws_heavy` 12 calm | 1.125 | 1.05 | 0.936 | 1.172 |
      | `ws_heavy` 12 shocked | 1.155 | 1.10 | 1.001 | 1.170 |
      | `ws_heavy` 42 calm | 1.178 | 1.05 | 0.969 | 1.219 |
      | `ws_heavy` 42 shocked | 1.098 | 1.10 | 1.023 | 1.145 |
      | `sparse_wide` 12 calm (guard) | 0.998 | G 0.98 | 0.983 | not played |
      | `sparse_wide` 12 shocked (guard) | 0.959 | G 0.98 | 0.942 | not played |
      | `sparse_wide` 42 calm (guard) | 0.998 | G 0.98 | 0.993 | not played |
      | `sparse_wide` 42 shocked (guard) | 0.953 | G 0.98 | 0.943 | not played |

      Failing: `shocked_margin` (42, by 0.002), `no_losing_world` (`dev-ws_heavy-12-calm-01` 0.936,
      `dev-ws_heavy-42-calm-01` 0.969, `dev-ws_heavy-12-shocked-02` 0.999), `no_regression` and
      `worst_fill_ratio` on both shocked guard cells (worst fill 0.933 / 0.880 against 0.95). Orders in full
      1.28 to 1.36 and run-down 1.000 on the gate cells.
    - **Not the shocks.** On the shocked guard worlds `s6`'s shock-free twin fills the same after the warm-up
      (12: 0.964 against 0.959 with shocks; 42: 0.960 against 0.953). What the shocked worlds have and the calm
      ones lack is demand drift; the twin keeps it. The superviser's candidate cause (shock recovery) is
      refuted by the twins.
    - **From the events** (dataset `/srv/research/event-data/EXP-0190-gate-v4-report/run2/rp/report/events/dataset`;
      the director's scratch `/srv/research/scratch/pv183/r190_{lost,other,rise,match,tier,cap}.py`, orders
      placed after cycle 30, 12 producers unless named):
      - **The reason.** On the shocked guard worlds 83% of `s6`'s lost consumer units (94% in the twins; 91%
        and 96% at 42) end `rejected:declined`: the accept turn's stock-net rule refuses a sub-order whose
        inputs the supplier does not hold. The member that sets the baseline there declines nothing and loses
        0.0 to 0.2%.
      - **Where.** `s6`'s fill by how the product's demand of the cycle stands against its mean over the five
        cycles before: more than twice 0.919, 1.25 to 2 times 0.951, level or falling 0.984 (the member 0.999
        in each). The same slope on `ws_heavy`: 0.849 / 0.947 / 0.975 calm, 0.887 / 0.942 / 0.976 shocked. On
        the calm guard worlds (cyclic demand) 0.995 and 1.000.
      - **The stock.** The final tier's input stock at the start of a cycle makes 1.6 times the units routed
        in it for `s6` and 5.0 times for the member (calm guard worlds 1.7 and 4.3). Per composite producer
        `s6` holds 5 (final) and 3 to 4 (intermediate) units, the member 11 and 11 to 12; neither is near its
        inventory limit, and both use about a tenth of their capacity. Of the units `s6` declines, 73% meet a
        whole tier short of that product's inputs, 27% stock held by another supplier.
      - **The catch-up fails too.** The final tier's input orders: 6.4% unfilled, all declined by the
        intermediate tier (the member 0.5%); the intermediate tier's own orders from the raw tier 0.3%. An
        order lives two cycles and a bought input is usable the cycle after delivery, so stock bought after
        the rise arrives too late.
      - **The losing gate worlds.** `s6` is ahead from cycle 31 and flat; the members build stock and catch
        up. `dev-ws_heavy-12-calm-01`, fill by placement block 31–50 / 51–75 / 76–100: `s6` 0.85 / 0.84 / 0.84,
        the best member 0.82 / 0.88 / 0.98; stock per composite producer at the end 79 and 70 against 168 and
        156, inventory limit 225 and 110 against 1,738 and 1,711; the intermediate tier declines 26% of the
        final tier's input units in the last block. `dev-ws_heavy-42-calm-01`: 0.91 / 0.91 / 0.90 against 0.79
        / 0.98 / 1.00. The two worlds behind the 42 shocked margin (`-00` 1.057, `-03` 1.023) have the same
        shape.
    - **Reading.** One cause is named for the four clauses: the level heads hold what recent demand took (the
      final tier follows three times its averaged routed units; the intermediate tier was taught by a plan that
      knows its window), and nothing is held against a rise. Where capacity is idle the hand-written members
      hold two to three times the stock and fill everything; where capacity is thin they reach it late. This is
      a trace, not yet an ablation, and two traces of this kind were refuted by play (rebuild rulings 84, 85):
      **the cause is tested by a play-only check before any fit** (rebuild ruling 87, EXP-0192, tranche RB-2).
    - **The gate holds as frozen.** The guard did what it is for: it caught a stack that beats the hand-written
      members where the load is heavy and trails them where the load is light and demand drifts. No margin, no
      world and no measure changes; nothing here is the user's decision. `s6` stays the candidate and is not
      promoted; no sealed world is played.
    - **Housekeeping (the superviser, task 9.5):** the six scratch queries are ported to
      `eval/events/analyses/` (lost units by reason and placement block; fill by demand rise; stock against
      routed units after the warm-up, an extension of `stock_order_match.sql`'s rule to a cycle range; stock,
      capacity and inventory limit by tier and cycle; input orders by buyer tier), named in EXP-0190's
      `RESULT.md` and in a new DIAGNOSTICS entry (a thin, demand-following stock loses the orders of a product
      whose demand rises; the check = these queries; branches = rebuild ruling 87's reading). Tasks 9.1 to 9.4
      are ticked. Then the `gate-harness` spec is synced and this change is archived; the check and what
      follows run under `rebuild-learned-stack`. G2 closes at 163.037 of 240.
    - **Scope of the member's numbers (2026-12-20, on the superviser's port, 52f100a9).** The three numbers of
      the hand-written member above (stock for 5.0 / 4.3 cycles of routed units, 11 and 11 to 12 units per
      composite producer, input orders 0.5% unfilled) are `entity_planner_buyahead_k4/blend_0.5`'s on the
      12-producer guard worlds (every recorded episode; orders and bids of cycles 31 to 100; stock at cycles 30,
      65 and 99). That member fills 1.000 there and ties with the one that sets the baseline. The ported queries
      read the baseline-setting `shock_reactive` member and give 6.14 / 5.07, 13 and 15 to 16, and 0.2%; the
      record keeps those, labelled with their arm. Every `s6` number is equal. The reading stands: the member
      holds three to four times `s6`'s stock under either arm. The "26%" of `dev-ws_heavy-12-calm-01` is the
      share of all input units ordered in cycles 66 to 100 that end declined (25.7%, both buyer tiers together;
      the declines come from the intermediate tier), not a share of the final tier's orders alone.
