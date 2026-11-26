# Offline, offline-to-online and value-based RL for improving an already trained multi-agent policy

Provenance tags, because depth of reading varied. Untagged = read in full-text HTML. **[abstract]** = only the arXiv abstract page was read. **[search summary]** = only a search-engine summary was read, so treat as weaker and verify before quoting. Project facts come from the assignment brief, `/srv/research/tokenomics/CLAUDE.md`, the git log, and `/srv/research/tokenomics/docs/research/critic-free-team-learning.md` (the "prior note"), whose findings are not repeated here.

## Overall objective: could off-policy, offline-to-online or value-decomposition methods extract improvement at this budget?

### Takeaway
Probably not as a main route. No published result covers a cooperative, shared-reward team of 10+ heterogeneous agents with hybrid and permutation actions, starting from a strong policy. The published gains mostly start from weak initial scores and use about 1M or more joint transitions, while the recorded data here is roughly 10^4-10^5 team-level transitions. The one variant that fits the action space at low cost is an in-sample critic (IQL-style advantage reweighting), which is worth at most a small, bounded offline probe.

### Cited Findings
- On 35 of 47 offline MARL datasets, simple baselines matched or beat the reported state of the art, and many claimed improvements were not statistically significant — [Formanek et al. 2024](https://arxiv.org/html/2406.09068v1).
- Behaviour cloning is "challenging to beat" on good-quality datasets — [Formanek et al. 2024](https://arxiv.org/html/2406.09068v1). On OG-MARL's SMAC 8m Good dataset, BC scored 16.7 against 4.6 for QMIX — [OG-MARL](https://arxiv.org/html/2302.00521v2).
- Data scale in the benchmarks:
  - OG-MARL's datasheet says about 1M transitions per dataset, while its table lists about 100k-200k "sequences" for most datasets. The text I read does not reconcile the two — [OG-MARL](https://arxiv.org/html/2302.00521v2).
  - CORL trains 1M offline steps, then 1M online transitions — [CORL](https://ar5iv.labs.arxiv.org/html/2210.07105).
  - OVMSE uses 1,908-5,000 offline episodes on its self-collected task and 1-3M online steps — [OVMSE](https://arxiv.org/html/2410.19450v2).
- As the BC dataset and BC accuracy grow, the gains from RL fine-tuning shrink. About 90% of the best policy's performance was reached with under half the demonstrations — [PIRLNav](https://arxiv.org/abs/2301.07302) [abstract].
- The project's recent commits record that the RL track was closed by user decision, and that the gradient check from F40 found a flatter start than from EXP-0100 (`n80` 384 vs 96) — git log, commits `98d351a`, `da5c677`.
- Project critics have already failed once: EXP-0009 had negative held-out R² and EXP-0003 stalled — [prior note](/srv/research/tokenomics/docs/research/critic-free-team-learning.md).

### Inferences
- **Team-level data is the binding quantity, not decision turns.** Hundreds of episodes × 100 cycles is 10^4-10^5 team-reward transitions (300 episodes = 30,000 cycles). Parameter sharing multiplies the policy's input samples but not the reward signal, since there is one shared reward per cycle. "Hundreds of thousands of decision turns" therefore overstates the data relative to benchmark "transitions" (one joint step each) by roughly the turns-per-cycle count, about 24-126× depending on producers and turns per cycle (my arithmetic, 12-42 producers × 2-3 turns).
- **Is the data requirement satisfiable?**
  - The offline volume is about 1-2 orders of magnitude below the 1M-transition benchmarks, so it is not satisfied in joint-transition terms.
  - Online, 40 vCPU-h at the prior note's 5 s per 12-producer episode gives about 28,800 episodes, or 2.9M cycles, before any gradient cost. At the unmeasured 17.5 s for 42 producers it gives about 8,200 episodes, or 0.8M cycles. So a 1-3M-step online budget (Cal-QL, OVMSE) is only barely reachable at 12 producers, and only at an update-to-data ratio near 1.
  - RLPD-style UTD 20 with 10 critics would multiply gradient work by about 200× per environment step on a CPU GNN. That is outside this budget (arithmetic from RLPD's defaults, not measured here).
- **Quality of the data probably works against the method.** If the recordings come mainly from near-champion policies (I did not verify this against the artifacts), that is the "good dataset" regime where BC is hardest to beat, and action diversity comes only from sampling noise and the PPO phases.
- **Any reopening needs a named cause under the project's root-cause rule.** The diagnosed cause on record is a weak on-policy gradient signal at the F40 start (DIAGNOSTICS 39, per commit `da5c677`). A critic would address that only if bootstrapping reduces variance enough, and the project's earlier critics did not fit.

### Gaps
- I found no paper fine-tuning a BC+PPO team policy with an off-policy critic at 10+ heterogeneous agents, nor one combining shared reward, hybrid actions and permutations.
- No source gives a sample complexity for improving an already near-converged policy by a few percent. Benchmarks report score gains from weak starts.

## IQL, AWAC, TD3+BC, CQL, Cal-QL, PEX and fine-tuning: evidence, sample needs, failure modes

### Takeaway
Cal-QL and IQL-family methods have the best single-agent fine-tuning records, but on tasks that start at low or middling scores. Strong starts can get worse: in CORL, ReBRAC fell from 68.5 to 31.5 on one task. The closest "BC then RL" analogue, PIRLNav, needed 300M RL steps and an explicit critic-only warmup phase.

### Cited Findings
- **Cal-QL.** It limits CQL's conservatism with a behaviour-value reference, described as a one-line change.
  - Offline → fine-tuned averages across its tasks: CQL 42→71, IQL 50→69, AWAC 16→20, Cal-QL 44→90.
  - Average regret: CQL 0.41, IQL 0.38, AWAC 0.82, Cal-QL 0.22.
  - Budgets: AntMaze 1M offline and 1M online; Kitchen 500K and 1.25M; Adroit 20K and 300K-1M.
  - The standard UTD is 1. Unlearning is shown through a visible early dip and through Q-values jumping at the start of fine-tuning. Cal-QL's "bounding rate" is near zero on diverse data and higher on narrow data — [Cal-QL](https://arxiv.org/html/2303.05479v4).
- **CORL independent replication** (1M offline, 1M online, 4 seeds):
  - AntMaze averages: AWAC 18.12→16.46, CQL 48.38→95.58, IQL 56.29→78.50, Cal-QL 53.04→97.33, ReBRAC 79.99→78.87.
  - Adroit-cloned averages: AWAC 22.84→21.76, CQL -0.72→0.22, IQL 21.69→44.99, Cal-QL -0.76→-0.79, ReBRAC 20.33→93.03.
  - Drops from a good start: AWAC umaze-diverse 56.00→0.00, ReBRAC umaze-v2 98.00→74.75, ReBRAC large-play 68.5→31.5. AWAC's performance "either stay the same or even drop" — [CORL](https://ar5iv.labs.arxiv.org/html/2210.07105).
  - Cal-QL's strong result does not carry over to Adroit-cloned in this replication (-0.76→-0.79), although Cal-QL's own paper reports on binary Adroit variants with different data, so the two are not a like-for-like contradiction — [CORL](https://ar5iv.labs.arxiv.org/html/2210.07105); [Cal-QL](https://arxiv.org/html/2303.05479v4).
- **IQL.** It never evaluates out-of-dataset actions. It fits an upper-expectile value function and extracts the policy by advantage-weighted BC — [IQL](https://arxiv.org/abs/2110.06169) [abstract].
- **TD3+BC.** It adds a BC term to an online algorithm's policy update and normalizes the data, matching the state of the art at less than half the runtime — [Fujimoto & Gu 2021](https://arxiv.org/abs/2106.06860) [abstract]. I read no fine-tuning numbers for it.
- **PEX.** It keeps the offline policy intact in a policy set, adds a second policy, and combines them adaptively. The abstract gives no numbers — [PEX](https://arxiv.org/abs/2302.00935) [abstract]. In one later paper's Adroit table, PEX scored 0 (0) on relocate-binary-v0, against 11.67 (4.4) for Cal-QL at 250K steps and 23 (12.9) for IQL, mean and standard error over 5 seeds — [Offline Retraining for Online RL](https://arxiv.org/html/2310.08558).
- **WSRL.** Continued training on offline data mainly prevents a sudden value divergence at the start of fine-tuning. A few warmup rollouts recalibrate the Q-function, so the offline data can be dropped, reaching better final performance than methods that retain it — [WSRL](https://arxiv.org/abs/2412.07762) [abstract].
- **RLPD.** No offline pretraining; 50/50 online and offline batches, UTD 20, 10 critics, LayerNorm (removing it caused critic divergence). It claims 2.5× improvement over existing approaches, with AntMaze capped at 300k steps — [RLPD](https://arxiv.org/html/2302.02948).
- **PIRLNav, the closest "BC actor plus new critic" analogue.**
  - The critic starts from scratch, so the actor is frozen for about 8M critic-only steps, then the actor learning rate warms up from 0 between 8M and 12M steps.
  - Naive fine-tuning with a random critic caused an early drop, unquantified.
  - On 20k demonstrations, BC reached 52.0% success, the critic-learning-only ablation 56.7%, and the full method 61.9%, using 300M RL steps — [PIRLNav](https://arxiv.org/html/2301.07302).
- **Uni-O4** uses one on-policy objective across offline and online phases, aiming for no extra conservatism — [Uni-O4](https://arxiv.org/abs/2311.03351) [abstract].

### Inferences
- **Which methods fit these actions.**
  - IQL or AWAC-style extraction needs only the log-probability of the recorded action and an advantage estimate at that action, and the Plackett-Luce, Bernoulli and continuous heads can all supply a log-probability. This is the one family that avoids searching over actions.
  - TD3+BC differentiates through Q with respect to a deterministic action, which does not apply to sampled Bernoulli gates or permutations.
  - CQL and Cal-QL need sampled out-of-distribution actions for the regularizer. That is possible by sampling from the policy, but it requires the critic to score permutations it has never seen.
- **Expected failure in this project, assuming narrow near-champion recordings.** Such data leaves little room for an expectile to find better in-dataset actions. A Q-function fitted on that data then either adds nothing, or injects noise that lowers a strong start (the ReBRAC and AWAC pattern above).
- **PIRLNav's warmup is the one directly transferable practice** if any critic is tried: freeze the actor, fit the critic to a plateau, then ramp the actor learning rate from zero. Its 300M RL steps are about 2 orders of magnitude above this budget. The analogy is limited because PIRLNav's RL there improves a weak BC start (52%).

### Gaps
- I did not read full PEX, TD3+BC, or AWAC fine-tuning numbers beyond those above.
- A search summary says IQL's performance drops significantly on Hopper and Walker2d Medium-Expert after fine-tuning with the cause unclear, possibly from ENOTO (arXiv 2306.06871). I could not open that PDF's text to confirm it, so it is not used as a finding.
- No initial-drop magnitude is given numerically by PIRLNav or WSRL in what I read. Cal-QL shows it as a curve.
- No source reports how much improvement these methods give from an already near-optimal start, and D4RL normalized scores do not translate to "a few percent".

## Offline and off-policy MARL: OMAR, MADT, ICQ, OMIGA, CFCQL and their critiques

### Takeaway
The headline methods are mostly validated on SMAC and MAMuJoCo with small teams, under inconsistent protocols. The strongest critique, Formanek et al., found that simple baselines match or beat them on about 75% of datasets. Offline-to-online MARL evidence is thin and limited to small teams.

### Cited Findings
- **OMAR** finds conservative offline RL degrades as agents increase and combines policy gradients with zeroth-order search — [OMAR](https://arxiv.org/abs/2111.11188) [abstract].
- **ICQ** restricts value estimation to dataset state-action pairs and claims extrapolation error insensitive to agent number, on SMAC — [ICQ](https://arxiv.org/abs/2106.03400) [abstract].
- **MADT** pre-trains a transformer offline and fine-tunes online on SMAC, claiming better online sample efficiency and few-shot and zero-shot results. The abstract gives no numbers — [MADT](https://arxiv.org/abs/2112.02845) [abstract].
- **OMIGA** turns a global value regularizer into local implicit ones with in-sample learning, on MAMuJoCo and SMAC — [OMIGA](https://arxiv.org/abs/2307.11620) [abstract].
- **CFCQL** adds counterfactual per-agent conservative terms, with bounds said not to depend on agent number — [CFCQL](https://arxiv.org/abs/2309.12696v1) [search summary].
- **Formanek et al. 2024** reviewed MAICQ, OMAR, MADT, CFCQL and OMIGA, and found:
  - most used 5 seeds against the 10 the authors cite as standard;
  - no SMACv1 scenario was common to all five;
  - "MACQL" named different algorithms across papers;
  - OMIGA gave MAMuJoCo agents global observations, and OMAR used custom MPE code;
  - budgets were generally uncontrolled, and some datasets were unavailable or broken.
  - Its proposed baselines are BC and IQL+CQL (discrete), and IDDPG+BC and MADDPG+CQL (continuous). The largest team in its own experiments is 8 agents (inferred from the scenario names) — [Formanek et al. 2024](https://arxiv.org/html/2406.09068v1).
- **OG-MARL** includes larger scenarios: SMAC 27m_vs_30m (27 agents), CityLearn (17), Pistonball (15). BC often beats vanilla QMIX, and ITD3 scored -578 on 2-HalfCheetah Good against 6846 for BC — [OG-MARL](https://arxiv.org/html/2302.00521v2).
- **OVMSE**, the main offline-to-online MARL paper I found:
  - SMAC only, at most 8 allied units (3s5z, by task name), 6 seeds.
  - Final median win rate, OVMSE vs MACal-QL vs QMIX from scratch: 6h_vs_8z medium-replay 0.713 / 0.116 / 0.320; 3s5z medium 0.867 / 0.130 / 0.534. Switch CQL beat OVMSE on 5m_vs_6m medium-replay (0.715 vs 0.693).
  - Unlearning is judged qualitatively from value-estimate curves. The growth of the problem with agent count is argued, not tested.
  - Hyperparameters are tuned per task and dataset, and the CQL loss is removed on some tasks — [OVMSE](https://arxiv.org/html/2410.19450v2).
- **Selective reincarnation** finds that reusing only some agents' prior training can beat both full reincarnation and tabula rasa, but the choice of agents matters and a poor choice is considerably worse — [Formanek et al. 2023](https://arxiv.org/abs/2304.00977) [abstract].

### Inferences
- MACal-QL's poor numbers in OVMSE (0.04-0.37) are consistent with naive MA ports failing, but they come from the authors' own baselines, so the Formanek naming critique applies to them too.
- For a 12-42 producer economy there is no direct evidence. The largest team I found in an offline MARL dataset is 27 agents (a homogeneous SMAC scenario, by name), and Formanek's own runs reach 8.
- For this project's narrow, high-quality recordings, the most useful control is the Formanek one: BC itself, in-sample Q-learning, and a clear significance test over seeds.

### Gaps
- Agent counts in OMAR, ICQ and OMIGA were not read from their full texts.
- I found no published critique of Formanek et al. in these results.
- I found no offline-to-online MARL study with more than about 10 heterogeneous agents, or with shared reward at that scale.

## Value decomposition with variable agent counts and hybrid or combinatorial actions

### Takeaway
VDN and QMIX work on many cooperative benchmarks but need a local discrete Q-maximization that hybrid and permutation actions do not offer, and they failed completely on sparse tasks in one benchmark. Graph and transformer variants solve variable team size, not the action structure.

### Cited Findings
- In the EPyMARL benchmark, VDN and QMIX match the best algorithm in most tasks but "do not exhibit any learning" on RWARE (Tiny 4p: 0.80 / 0.30 vs IPPO 31.82 and MAPPO 49.42), attributed to needing dense rewards. VDN's additive assumption is "mostly violated" in MPE. Off-policy budgets were 2-4M steps against 20-40M for on-policy — [Papoudakis et al.](https://ar5iv.labs.arxiv.org/html/2006.07869).
- QMIX presents factored mixing as scaling well in agent number, restricted by monotonicity (positive mixing weights) — [QMIX](https://arxiv.org/html/1803.11485) [search summary].
- TransfQMix uses transformers over entity graphs in both agents and mixer, so the same parameters control larger or smaller teams, tested on Spread and SMAC — [TransfQMix](https://arxiv.org/abs/2301.05334v1) [search summary].
- SMAC can be won non-trivially by open-loop policies conditioned only on the timestep, and algorithms face much greater difficulty on the procedurally generated SMACv2 — [SMACv2](https://arxiv.org/abs/2212.07489) [abstract].

### Inferences
- QMIX, VDN and QPLEX-style decentralized greedy execution needs argmax over each agent's local Q. With a Plackett-Luce permutation over funding requests and claims plus accept bits, the local action space is factorial, so per-agent argmax would itself need one of the sequential approaches in the next section.
- The project's delayed reward (investments pay back cycles later) and the coupling through shared capacity both violate the additive or monotonic structure in the way RWARE and MPE did, though this is by analogy and not measured.
- Decomposition addresses joint-action size but not the shared-credit signal problem at this scale, and adds another learned quantity that must generalize across topologies.

### Gaps
- I did not read full texts for QTRAN or QPLEX, and I found no measurement of how they perform with continuous or permutation local actions.
- One search for QMIX at about 100 agents found no specific agent-count limit or shared-reward failure study.
- No evidence was found on hybrid-action value decomposition in shared-reward teams of 10+ agents. Work on multi-agent hybrid actions (e.g. MAPQN or MAHDDPG-type methods) was not opened.

## Q-learning and critics for hybrid, permutation and ordering actions

### Takeaway
Sequential or autoregressive decomposition (SDQN, Q-Transformer, BraVE) is the established way to make Q-learning tractable on large structured actions, but no paper applies it to Plackett-Luce-style orderings with a recurrent reading of accept bits. Plackett-Luce itself appears on the policy-gradient side, not in Q-learning.

### Cited Findings
- SDQN discretizes each action dimension and predicts them one at a time, approximating the max over actions — [Metz et al. 2017](https://arxiv.org/abs/1705.05035) [abstract].
- Q-Transformer represents each action dimension's Q-value as a separate token, trained offline with TD backups, and reports beating prior offline RL and imitation on real-robot manipulation — [Q-Transformer](https://arxiv.org/abs/2309.10150) [abstract].
- BraVE arranges combinatorial actions as a tree so only a linear number of candidates is evaluated, with a behaviour-regularized TD loss. Claims: up to 4M discrete actions and up to 20× returns over baselines. These are the authors' numbers and I did not check them in the full paper — [BraVE](https://arxiv.org/html/2410.21151v3) [search summary].
- Wolpertinger embeds actions in a continuous space with nearest-neighbour lookup, tested up to 1M actions — [Dulac-Arnold et al.](https://arxiv.org/abs/1512.07679) [abstract].
- MAT uses the advantage decomposition theorem to turn joint policy search into sequential decisions, trained on-policy, not offline — [MAT](https://arxiv.org/abs/2205.14953) [abstract]. PMAT adds Plackett-Luce sampling of agent decision order, using a transformer actor-critic rather than Q-learning — [PMAT](https://arxiv.org/pdf/2502.16496) [search summary].
- HyAR learns a latent space for hybrid discrete-continuous actions, using an embedding table and conditional VAE, and claims larger gains in high-dimensional action spaces — [HyAR](https://arxiv.org/abs/2109.05490) [abstract].
- SlateQ decomposes slate LTV into item LTVs under user-choice assumptions and was validated in live YouTube experiments — [SlateQ](https://arxiv.org/abs/1905.12767) [abstract].
- Sinkhorn Policy Gradient uses an actor and a Q-critic for permutations — [Emami & Ranka](https://arxiv.org/pdf/1805.07010) [search summary].
- Plackett-Luce control variates support black-box permutation gradients, tested on causal structure learning — [Gadetsky et al.](https://arxiv.org/abs/1911.10036) [abstract].
- The standard Plackett-Luce policy is described as too slow for large action sets — [Fast Slate Policy Optimization](https://ar5iv.labs.arxiv.org/html/2308.01566) [search summary].

### Inferences
- A sequential Q over the recorded visiting order (Q(s, a_1..a_k) for one item at a time) matches the policy's own structure, and the accept bits would be natural per-position tokens. It would be a new architecture, untested on this setting, and needs a counterfactual ordering the data rarely contains, because the policy's data covers mostly near-greedy orderings.
- SlateQ's kind of decomposition depends on assumptions about how items interact. In this economy the auction outcome depends on the whole ordering and on shared capacity, so such item-value additivity is unlikely to hold (reasoned, not tested).
- An in-sample critic avoids all of this search. It still must encode the realized permutation in its input, for instance by running over items in recorded order, which is the cheapest route.

### Gaps
- No paper was found on Q-learning with a Plackett-Luce behaviour distribution, or on a critic for a recurrent pass that reads accept bits in a learned item order.
- One search for a pointer-network critic in offline RL or Q-learning found only policy or decoder uses of pointer networks, and scheduling Q-learning on hand-built states.
- No evidence was found on offline Q-learning for permutations with a BC prior, or on data requirements for that.

## Learned dynamics or Fitted Q Evaluation for screening policy changes

### Takeaway
On this project, the simulator is itself the best evaluator: exact, deterministic and about 5 seconds per 12-producer episode. Off-policy estimates are not accurate enough to detect few-percent differences, and they are worst when the candidate differs from the data.

### Cited Findings
- DOPE compared FQE, model-based methods, IS, DR, DICE and VPM. On RL Unplugged, median rank correlation was: autoregressive model 0.90, FQE (L2) 0.70, feed-forward model 0.64, DR 0.55, VPM 0.01, DICE -0.11, IS -0.17. Normalized Regret@5 ranged from 0.04 (autoregressive model) to 0.54 (IS) — [Fu et al. 2021](https://ar5iv.labs.arxiv.org/html/2103.16596).
- Rank correlation averages 0.69 on RL Unplugged against 0.25 on D4RL. The paper states "no evaluated algorithm attains near-oracle performance under any metric" and "no tested method is reliably robust to the effects of dataset variation". The RL Unplugged result may be helped by evaluation policies resembling the data-generating ones — [Fu et al. 2021](https://ar5iv.labs.arxiv.org/html/2103.16596).
- Theory and empirical work on offline value estimation find "substantial error amplification" even with pre-trained representations, and stability only under "extremely mild distribution shift", with exponential amplification in horizon in the lower bounds — [Wang et al. 2021](https://arxiv.org/abs/2103.04947) [abstract].
- Autoregressive dynamics models beat feed-forward models on held-out likelihood and on OPE on RL Unplugged — [Zhang et al. 2021](https://arxiv.org/abs/2104.13877) [abstract].

### Inferences
- A paired 100-episode read at 5 s per episode costs about 0.14 vCPU-h at 12 producers (arithmetic), and the prior note's same-seed replay removes between-world variance exactly. FQE must train a new critic per candidate, so it is unlikely to be cheaper, and its estimates have a larger error than the difference to detect.
- A learned dynamics model buys nothing here, since it would only approximate a Python simulator that is already cheap. The DOPE numbers concern settings where the true environment cannot be run for evaluation.
- FQE might still serve as a critic diagnostic: checking whether a critic can predict held-back returns on recorded data at all, which is a cheap test before building any critic-based learner. Explained variance is a weak signal for that (the prior note's VinePPO point), so ranking of held-back actions would be needed too.

### Gaps
- No OPE benchmark was found for shared-reward multi-agent teams, permutation actions, or detection of few-percent policy changes.
- FQE's training cost for a GNN critic at this data size is unmeasured. It could be read from a single offline fit if the critic diagnostic above is run.
