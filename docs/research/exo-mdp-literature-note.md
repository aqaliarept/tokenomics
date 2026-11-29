# Literature note: learning in a production network with exogenous inputs

Date: 2026-11-29. Author: director thread. Status: a reading note, not a plan. It proposes nothing to run.

**Why it was written.** After EXP-0133 to EXP-0139 the score-function policy gradient gives no usable signal toward
more deliveries, and the capacity slack read (add-capacity-slack-read) is measuring whether slack exists at all.
The user asked for a narrow, pragmatic search: are there methods for this class of problem that avoid the
estimator we are stuck on?

**How it was made.** One search agent, 26 searches and page fetches, sources opened by the agent. The director
did not re-open them. The numbers below are as the agent reported them from those pages. Items the agent knew
only from search snippets are listed at the end.

## The one-paragraph answer

Our simulator is an MDP with exogenous inputs: demand and shocks are drawn before the episode and do not depend
on actions. In this problem class the literature agrees with what we measured: model-free policy gradient
rarely beats a strong heuristic. The reported wins come from three other sources: value targets from a
hindsight planner, pathwise gradients through a differentiable simulator, and rolling-horizon planning. Only
the first fits a discrete simulator like ours without rebuilding it.

## What was found

| Method | Needs | Discrete decisions | Verdict for us |
|---|---|---|---|
| Hindsight Learning (Sinclair et al., ICML 2023) | known transitions, exogenous traces, a hindsight planner for a full trace (integer program, LP relaxation or heuristic) | native: the target is Q†(s, a) = reward + planner value from the next state | **partly; best structural fit** |
| Differentiable discrete-event simulation (Che, Dong, Namkoong, 2024) | an autodiff port of the simulator; exact forward pass, surrogate backward pass | straight-through (softmin Jacobian for argmin); biased | partly; a large build, bias through a price-sorted atomic auction unknown |
| Inventory networks by pathwise gradient (Alvo, Russo, Kanoria, Lee, arXiv 2306.11246; Madeka et al., 2022) | a differentiable simulator, fixed traces | avoided: continuous quantities, rounding at test time | partly; only the continuous input-purchase head, on a relaxed twin |
| Input-dependent baselines (Mao et al., ICLR 2019) | same-input rollouts | n/a | no: our same-seed leave-one-out baseline already is this |
| Imitating hindsight-optimal actions | a hindsight planner | n/a | no: collapses to a demand-agnostic policy; matches our weak teacher (EXP-0053) |

Reported results that matter for the choice:
- **Hindsight Learning**, 80-machine allocation, machines saved against BestFit: hindsight MAC +4.33, hindsight
  Q-distillation +3.71, the oracle +4.96, PPO −0.50, policy gradient with a hindsight baseline −0.06. Known
  weakness: "hindsight bias" from a clairvoyant planner can be large. Single agent.
- **Che et al.**: 50–1000× better sample efficiency than REINFORCE is claimed; smoothing the forward pass failed,
  only the surrogate backward pass worked.
- **Alvo et al.**: gaps ≤ 0.54% where optima are known, up to 56 locations with a GNN, one central policy,
  serial systems without assembly. Code is public.
- **gym-invmgmt** (Barati, Hu, 2026; 5- and 9-node networks with capacity and a lost-sales mode), as a share of
  the perfect-information oracle: a rolling stochastic program 95%, PPO 75%, the best heuristic 72%. Planning
  closes the gap there, not policy gradient.
- **Kotecha, del Rio Chanona (2024)**: MAPPO with a graph critic and (s, S) actors on 6–24 agents is on par with
  a tuned static (s, S). No win.

Policy structure for input buying:
- With lost sales and a lead time the optimal order has no simple form. The **projected inventory level** rule
  (order up to U against the stock expected at arrival; van Jaarsveld, Arts) is within 0.6% on average, against
  3.5% for base-stock.
- In capacitated assembly the best level for one component depends on what is outstanding in the capacitated
  line (Meijer, van Jaarsveld, de Kok): about 17% over fixed levels.
- No closed-form fill-rate bound was found for capacitated assembly with lost sales or deadlines. The practical
  bound is the perfect-information program.

## What this means against our own results

1. **Our negative results are the norm for this problem class.** EXP-0133 (forks are noise), EXP-0132 (a state
   control variate does not help) and EXP-0138 (no units gradient) agree with the published comparisons. More
   variants of the score-function estimator are unlikely to pay.
2. **The structured input-buying rule is not new for us.** The projected-inventory rule is close to the bar's
   buy-ahead buffer (k cycles of own recent use), and ES over a buffer, extra buying and an expansion trigger
   already ended at `plateau` (EXP-0090 to EXP-0097). The untried part is the pathwise gradient, which needs an
   autodiff twin of the simulator.
3. **Hindsight Learning needs one thing we do not have: a hindsight planner with free decisions.** The slack
   bounds of add-capacity-slack-read hold the realised production fixed, so they are not that planner. The
   atlas's input-output program (B_lp) is not either: it leaves out lead time, deadlines, the fund and
   degradation, and it equals scheduled demand on 601 of 648 world-episodes. A planner that says everything is
   deliverable gives the same value for both actions of a gate, so no signal. The planner must carry the
   constraints that actually bind.
4. **That planner is also the ceiling we lack.** A perfect-information program with timing (inputs usable from
   the next cycle, a three-cycle deadline, per-cycle capacity, degradation and restoration, the fund) would give
   the first informative upper bound on deliveries per world. Today we know the learned stack fills 60–64% and
   do not know what a clairvoyant coordinator could fill.
5. **A cheap check exists before any training.** EXP-0133 recorded the effect of single gate decisions under
   the played policy. If the planner's advantage Q†(s, 1) − Q†(s, 0) does not agree in sign with those effects
   beyond chance, hindsight bias dominates and the method is closed for the gates without spending on training.
6. **Correction to what the director told the user before the search.** The claim "if the slack read says
   `capacity`, method 1 loses its point" was too strong. It holds for routing and input buying. The gates decide
   restoration and expansion, which is capacity itself, so a hindsight planner could still carry a signal for
   them under a `capacity` reading.

## What it does not change

- The order of work. The slack read comes first: it says whether the loss sits in coordination or capacity, and
  its program tooling is the base a planner would be built on.
- The rule that a new strategy needs a diagnosed cause (`/srv/research/tokenomics/CLAUDE.md`). Nothing here is
  a proposal; a planner-and-ceiling read would be proposed only after EXP for add-capacity-slack-read is in.
- Cost realism: at 42 producers one slack program has about 286k variables and takes minutes. A free-decision
  planner is larger, and Hindsight Learning needs solves per labelled decision, so it is a 12-producer method
  first. M6's RL trained at 12 and carried to 42 (EXP-0137).

## Sources (opened by the search agent)

- Sinclair et al., "Hindsight Learning for MDPs with Exogenous Inputs", ICML 2023:
  https://proceedings.mlr.press/v202/sinclair23a.html , https://arxiv.org/abs/2207.06272
- Alvo, Russo, Kanoria, Lee, "Deep Reinforcement Learning for Inventory Networks: Toward Reliable Policy
  Optimization": https://arxiv.org/abs/2306.11246
- Madeka et al., "Deep Inventory Management": https://arxiv.org/abs/2210.03137
- Maggiar et al., "Structure-Informed Deep Reinforcement Learning for Inventory Management":
  https://arxiv.org/abs/2507.22040
- Che, Dong, Namkoong, "Differentiable Discrete Event Simulation for Queuing Network Control":
  https://arxiv.org/html/2409.03740
- Mao et al., "Variance Reduction for Reinforcement Learning in Input-Driven Environments", ICLR 2019:
  https://arxiv.org/abs/1807.02264
- van Jaarsveld, Arts, projected inventory level policies for lost sales: https://arxiv.org/abs/2101.07519
- Meijer, van Jaarsveld, de Kok, capacitated assembly: https://arxiv.org/abs/2105.08991
- Reiman, Wan, Wang, assemble-to-order lower bound: https://arxiv.org/abs/1809.08271
- Kotecha, del Rio Chanona, GNN + MARL for inventory control: https://arxiv.org/html/2410.18631v2
- Barati, Hu, gym-invmgmt: https://arxiv.org/html/2605.11355

## Not verified

- Known from search snippets only: Clark–Scarf 1960, Rosling 1989, Parker–Kapuscinski 2004, van Dijck et al.
  2024, Huh et al. 2016, the Goldberg / Xin primary papers, Brown–Smith–Sun information relaxation, Wan et al.
  (arXiv 2409.14557), MABIM.
- Journal venues of the arXiv papers; public code for Sinclair, Madeka, Che and Kotecha.
- The earlier title of the Alvo et al. paper (the director recalled "hindsight differentiable policy
  optimization"; the current title differs and has a fourth author).
- Every number above: reported by the search agent from the opened pages, not re-checked by the director.

## Addendum (2026-11-29): planning on graphs for Leontief systems

**Why.** The user recalled a body of work around Leontief input-output matrices that solves the planning
problem on graphs. A second narrow search (one agent, 22 searches and fetches, 4 failed) looked for it and for
what is usable for a hindsight planner. Marks: *opened* = the agent read the page; *snippet* = seen only in
search results. The director re-opened nothing.

### What exists

| Family | What it solves | Fits our planner? |
|---|---|---|
| Leontief substitution flows on directed hypergraphs (Jeroslow, Martin, Rardin, Wang, 1992, *snippet*; Kimura, Makino, arXiv 2306.03368, *opened*) | assembly is a hyperarc; strongly polynomial combinatorial algorithms when gain-free | **no**: the class has no capacity rows or fund limit, and those are our binding constraints (the agent's derivation from the definition) |
| Capacitated flows on hypergraphs (Cambini, Gallo, Scutellà, 1997, *snippet*; Beckenbach, ZIB 17-36, *opened*) | min-cost flow with capacities; a hypergraph network simplex | **partly**: the right class once time-expanded, but no public code and no evidence it beats a modern LP solver |
| Generalized network flow with gains, ε-relaxation / auction (Tseng, Bertsekas, 2000, *opened*) | capacities and gains, node prices and local pushes | **no**: arcs have one tail, so no assembly |
| Convex flows over hypergraphs (Diamandis, Angeris, Edelman, arXiv 2404.00765, *opened abstract*) | the dual decomposes over hyperedges; open-source Julia | **partly**: the only public hypergraph-flow solver found; no production or time-expanded case shown |
| Economy-wide planning from an input-output table (Samothrakis, PLOS ONE 2021, *opened*; Cockshott's Harmony, *snippet*; Dapprich, Review of Political Economy 2023, *opened abstract*) | Samothrakis solves (I − A)x = d by sparse solvers, 55k goods in under 20 s; Dapprich adds an LP with "opportunity cost valuations" and consumer feedback on small economies | **no**: no time, and Samothrakis has no capacity; Harmony is a heuristic and gives no bound |
| Graph networks that solve or warm-start LPs (PDHG-Net, ICML 2024; basis prediction; predicted multipliers; all *snippet*) | a message-passing network reproduces the PDHG iteration | **no** as a replacement: gains are at warm-start level |

### What this means for us

1. **The formalism is right and gives no speed.** Our planner is a capacitated flow on a time-expanded
   hypergraph (a lag is an arc to the next cycle, an assembly is a hyperarc). The fast combinatorial algorithms
   exist only for the class without capacities. Building a hypergraph network simplex is not worth it.
2. **Keep the linear program and stop cold-starting it** (the agent's recommendation; solver behaviour from its
   memory, unchecked): a persistent HiGHS model with bounds changed in place and a warm-started dual simplex;
   for a decision at cycle t solve only cycles t..T; drop crossover when only the bound is needed.
3. **The dual prices are the useful object.** One solve of a free-decision planner gives a shadow price for
   every unit of capacity (per producer, type and cycle), of stock and of the fund. These are Kantorovich's
   valuations for our economy. They price a small change of any decision without a second solve, which would cut
   the labelling cost of Hindsight Learning from two solves per labelled decision to one solve per episode.
   Caveats: first-order only, not unique when the program is degenerate, and clairvoyant like every hindsight
   target.
4. **No decentralised algorithm was found that could serve as a step-by-step teacher.** Auction and
   ε-relaxation need single-tail arcs. Dual decomposition and PDHG handle hypergraphs but need far more
   iterations than a message-passing agent has rounds (the iteration count is the agent's estimate, unsourced).
   The alternative is to imitate the fixed point: agents predict the planner's dual prices for their own
   capacity and stock. That is a supervised, deterministic target, unlike a return.
5. **A link to the project's own idea.** Tokens here are a demand signal and the cut-off price signals
   tightness. The planner's dual prices are the quantities those signals approximate, so comparing the two per
   producer and cycle would say how informative today's token signal is. Dapprich's simulation is the closest
   published design (LP valuations plus consumer feedback); its update rule is behind a paywall.

### Effect on the candidate next step (still not a proposal)

A planner-and-ceiling read at 12 producers would report three things from one program per episode: the
perfect-information ceiling, the dual prices, and the sign agreement of dual-based advantages with EXP-0133's
recorded gate effects. The traces saved by add-capacity-slack-read keep what a planner needs as inputs, so the
slack read's episodes could be reused without replaying them.

### Sources added

- Kimura, Makino, combinatorial algorithm for Leontief substitution flows: https://arxiv.org/abs/2306.03368
- Jeroslow, Martin, Rardin, Wang, 1992: https://link.springer.com/article/10.1007/BF01581090 (snippet only)
- Cambini, Gallo, Scutellà, "Flows on hypergraphs", 1997: https://ddd.uab.cat/record/118 (snippet only)
- Beckenbach, "A Hypergraph Network Simplex Algorithm":
  https://opus4.kobv.de/opus4-zib/frontdoor/index/index/year/2017/docId/6453
- Tseng, Bertsekas, ε-relaxation for generalized flow: https://www.mit.edu/~dimitrib/Tseng_Ber_erelax_2000.pdf
- Diamandis, Angeris, Edelman, "Convex Network Flows": https://arxiv.org/abs/2404.00765
- Samothrakis, PLOS ONE 2021: https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0257399
- Dapprich, 2023: https://ideas.repec.org/a/taf/revpoe/v35y2023i4p1136-1156.html
- Fernández Salguero, planner vs market on input-output networks: https://arxiv.org/abs/2606.19214
- PDHG-Net: https://arxiv.org/abs/2406.01908 (snippet only)

### Not verified in this addendum

Härdin (nothing found); "Calculation, Complexity and Planning" and Harmony's original source (not opened);
Veinott and Gallo–Longo–Pallottino–Nguyen (not searched); dynamic input-output models with capacity and
decomposition by time (not searched); HiGHS warm-start behaviour and the Convex Network Flows package details
(from the agent's memory).

## Addendum 2 (2026-11-29): Kimura and Makino, the work the user had in mind

The user identified the work as Kimura's. A fetch agent read the full text of arXiv 2306.03368 (HTML); the
director did not re-open it. The reference list came back condensed, so cited titles are unchecked.

**The paper.** Kei Kimura, Kazuhisa Makino, "A Combinatorial Certifying Algorithm for Linear Programming
Problems with Gainfree Leontief Substitution Systems", arXiv 2306.03368, 2023. No venue stated.
- **Class:** A x = b, x ≥ 0, where "each column contains at most one positive entry" and b ≥ 0. Each column is
  a hyperarc: one product out, several inputs in. *Gainfree*: no directed cycle of the hypergraph has gain
  above one.
- **Result:** a combinatorial O(m³n) algorithm (m constraints, n variables) that returns an optimal primal-dual
  pair or a certificate of infeasibility or unboundedness. It builds on Jeroslow, Martin, Rardin and Wang.
- **Not in the paper:** upper bounds on variables, capacity or several scarce resources, any use as a
  subroutine, production planning as an application. Integer feasibility of general gainfree systems is
  NP-complete (its Theorems 4.1 and 4.3).

**How it maps to our planner (the director's derivation, not a claim of the paper).**
- An activity "producer j makes product x in cycle t" has one output and several inputs, so it is a Leontief
  column. Carrying stock to the next cycle is one too. Inputs are usable only from the next cycle, so the
  time-expanded hypergraph has no cycle at all and is gainfree.
- A capacity row breaks the class: many activities consume one limited resource, which needs an upper bound or
  a slack and gives those columns a second positive entry. This is the classical condition of a single
  non-produced factor. Our binding constraints are exactly these rows, one per producer, type and cycle, plus
  the fund.
- **With capacity prices fixed, what is left is in the class.** Charge each activity the price of the capacity
  it uses. The rest is a Leontief substitution problem: for every demanded unit, the cheapest production tree
  (who assembles it, in which cycle, from inputs made by whom and when). On an acyclic time-expanded hypergraph
  that is one backward pass, far cheaper than the full program.

**What follows.**
1. The whole difficulty of our planning problem sits in the capacity prices. Once they are right, each product
   has one best way to be made and no trade-off is left. This is the same object as the dual prices of the
   previous addendum, reached from the other side.
2. Any non-negative price vector gives a valid upper bound on deliveries (the Lagrangian bound): value of the
   cheapest trees plus the priced capacity. A ceiling can therefore be computed without the large program,
   and it tightens as the prices improve.
3. A shape for a learned policy: agents estimate the price of their own capacity, and routing and input buying
   follow as cheapest trees over the neighbours' prices. Tokens and cut-off prices were meant to play this
   role; the planner's prices would say how far they are from it.

**Limits.** Finding the optimal prices by iteration may not beat a modern LP solver on the monolithic program,
so this is no reason to replace it. Whole, indivisible orders stay a relaxation (the integer problem is hard).
Points 1 to 3 are derived here and untested.
