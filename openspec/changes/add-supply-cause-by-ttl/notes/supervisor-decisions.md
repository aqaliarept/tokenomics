# Supervisor decisions: add-supply-cause-by-ttl

## 2026-11-29: three details of the chain timing recorder (task 1.2)
The chain timing tables are reported only and never decide a reading (design.md D1, D4), so none of these three
details can change a reading. I settled them myself.

1. **The input order a (b2) unit is timed against.** The table reports both. The *latest* live input order comes
   first, because it is the observer's own link rule, so the table agrees with the (b2) class. The *earliest*
   live order follows (`ordered_first`, `arrival_first`). RESULT.md says a re-order wins the latest link.
2. **"Held" includes pending claims that hold no capacity** under the learned turn heads. `bid_outcomes` cannot
   tell a claim from a reservation, so they are not split. RESULT.md states this caveat for `f40_v15`.
3. **The denominator of the never-funded and never-accepted shares.** Both are reported. Never-accepted is shown
   over all placed input orders and over funded orders. Orders still open at the episode's end count only in
   the placed total.

## 2026-11-29: notes for the 2.1 write-up and the run
- **RESULT.md finding (director):** add one sentence. Funding lag is always 0 or never: a producer order is funded
  in its first cycle or it expires. That rules out funding delay as a slow step and leaves only "never funded".
- **Watchdog, a standing rule:** the 2.1 command and run notes carry a detached watchdog on the research VM. It
  pulls the out dir and destroys the worker when the run's exit marker appears, independent of any agent's turn.
