# Centralised critics for variable-size, variable-topology cooperative MARL, and how well they transfer

**Bottom line (inference from the findings below).** A graph-structured centralised critic is buildable, but this budget does not support one as a general cross-world value function. The published work almost never measures whether a critic's *values* hold on held-out worlds. In the two train-on-one-size, test-on-others comparisons I know of (a wireless GNN study here, and PC3D from the prior note), the critic-based variant lost to the critic-light one at larger or unseen sizes. The defensible use here is narrower: a per-iteration, world-local control variate, used without bootstrapping (λ = 1), which cannot bias the gradient however badly it fits. It can reduce noise only. It cannot create signal if the trained start is genuinely flat.

**Evidence tags.** `[GAME]` = SMAC, MPE, GRF, Hanabi and similar. `[NET]` = networked, resource-allocation or supply-type systems, closest to this project. `[SINGLE]` = single-agent RL. `[LLM]` = LLM post-training. `[THEORY]` = analysis or toy examples. `[PROJECT]` = this repository's records.

**Provenance.** Most numbers were extracted from the paper's text by a page-reading tool, not read by me from the tables. Items marked *(snippet)* come from a search result only, and the paper was not opened. Budget conversions marked *arithmetic* are mine. They take the whole budget as 40 vCPU-h spent only on rollouts, at the stated 10-40 s per 100-cycle episode: **3,600-14,400 episodes, or 0.36-1.44M joint cycles, or about 19-132M agent decisions at 54-92 agents**. Items already covered in [critic-free-team-learning.md](/srv/research/tokenomics/docs/research/critic-free-team-learning.md) (IDAAC, Procgen, MAT, UPDeT, PC3D, PopArt, C3) are not repeated unless a new number was added.

## What do MAPPO and its GNN, set and attention-critic variants report about learning with few samples?

### Takeaway
None of the sources shows a critic working at this project's data scale, and on-policy critic results typically use millions to billions of environment steps. The closest networked study (GNN-MAPPO on supply chains, 6-24 agents) does report gains over MAPPO and IPPO, but it does not report its sample budget in the text I could read, and a plain centralised critic lost to IPPO there.

### Cited Findings
- `[GAME]` MAPPO budgets: SMAC 10M steps (40M on 3s5z vs 3s6z, which had not converged by 10M), GRF 25-50M, Hanabi up to 10B. Parallel envs: 8 (SMAC), 50 (GRF), 128 (MPE), 1000 (Hanabi) — [Yu et al. 2022](https://ar5iv.labs.arxiv.org/html/2103.01955)
- `[GAME]` MAPPO critic details: concatenated-observation critic input "performs poorly, especially on maps with many agents"; agent-specific or feature-pruned state is strong. Medians (FP / AS / IPPO): 3s5z vs 3s6z 84.4 / 63.3 / 82.8; 6h vs 8z 88.3 / 85.9 / 84.4. One mini-batch was best on 22 of 23 maps; 15 epochs for easy tasks, 5-10 for hard ones. Value normalization "never hurts" and was critical on MPE Spread. The paper's benchmarks are fully cooperative and mostly homogeneous; heterogeneous agents are left to future work — [Yu et al. 2022](https://ar5iv.labs.arxiv.org/html/2103.01955)
- `[GAME]` Hanabi 5-player: MAPPO 23.04 vs IPPO 20.75, and MAPPO's lead over IPPO grows with player count, so a critic can help as team size grows in that setting — [Yu et al. 2022](https://ar5iv.labs.arxiv.org/html/2103.01955)
- `[GAME]` SMAC is a weak test of generalisation: an open-loop, timestep-only policy reaches non-trivial win rates on many scenarios — [SMACv2, Ellis et al.](https://arxiv.org/abs/2212.07489)
- `[GAME]` PIC (permutation-invariant GNN critic): 3 to 200 agents, about 15-50% better than an MLP critic, 60,000 episodes of 25-50 steps (1.5-3M steps, *arithmetic*), replay buffer of 1M, off-policy. Separate models trained for each agent count — [Liu et al. 2019](https://ar5iv.labs.arxiv.org/html/1911.00025)
- `[GAME]` MAAC (attention critic): +17% / +98% / +208% over MADDPG++SAC at 4 / 8 / 12 agents on Treasure Collection (normalised by reward range). Total sample budget not reported; off-policy with a 1M replay buffer — [Iqbal & Sha 2019](https://ar5iv.labs.arxiv.org/html/1810.02912)
- `[GAME]` Mean-field critic: tested at N = 100, 500, 1000 on Gaussian Squeeze and 64 vs 64 on Battle (2,000 rounds of self-play). Each population size is trained separately. The "independent of N" property is a design claim, not a tested result — [Yang et al. 2018](https://ar5iv.labs.arxiv.org/html/1802.05438)
- `[GAME]` InforMARL (GNN actor and critic, fixed-size mean-pooled critic input): total steps not given in the fetched text; 128 envs, buffer 25, 5 seeds. In a 3-agent ablation, the pooled and concatenated critics had similar sample complexity — [Nayak et al. 2023](https://ar5iv.labs.arxiv.org/html/2211.02127)
- `[NET]` Supply-chain inventory (P-GCN-MAPPO, critic input is a single mean-pooled GCN vector, reducing critic input from N×W to 1×W), 6 / 12 / 18 / 24 agents, 60 iterations to convergence; steps per iteration not stated in the fetched text. It beat G-MAPPO, MAPPO and IPPO in all four cases. **IPPO consistently beat plain MAPPO, and the gap widened with agent count.** The authors note that pooling loses local spatial detail. Evaluation was 20 episodes of 50 steps — [Kotecha & del Rio Chanona 2024](https://ar5iv.labs.arxiv.org/html/2410.18631)
- `[NET]` Wireless estimation (GNN MAPPO/IPPO): 3,000 episodes × 1,024 steps ≈ 3.07M steps on 10-node graphs — [Chen et al. 2024](https://ar5iv.labs.arxiv.org/html/2404.03227)
- `[NET]` STACCA (graph-transformer critic for networked systems): adding GAT layers and then global attention improved training over an MLP critic, shown only in curves. Sample counts are not reported; the critic is O(N²) — [STACCA 2025](https://arxiv.org/html/2511.13103v2)

### Inferences
- *Arithmetic:* the MAPPO SMAC budget is about 7-28× this project's whole 0.36-1.44M cycle budget. The nearest networked budget, 3.07M steps at 10 nodes, is about 2-9× more joint states. Counted in agent decisions, the project is comparable (about 19-132M vs 30.7M). What a centralised critic learns from is the joint state, so the joint-state count is the binding figure, and same-seed siblings make those states more correlated.
- The positive `[NET]` result is for a graph-structured critic against a flat one, inside a fixed set of network instances. It does not show that a critic helps with few samples or across worlds.
- MAPPO's strong results mostly use homogeneous teams and few agents. Evidence on heterogeneous agent roles with 54-92 agents is absent.

### Gaps
- No source gives sample-complexity numbers for a graph critic with fewer than about 1M joint states. Kotecha's timestep budget and per-case results are in appendices and figures I could not extract.
- BenchMARL and Papoudakis et al. were reachable only as abstracts, so I report no critic-specific findings from them.

## What is the direct evidence that a value function trained on some graph sizes or topologies generalises to others?

### Takeaway
Direct evidence is almost non-existent. Nearly all "transfer" results test the *actor*, and I found no study that measures a critic's value accuracy on held-out topologies in MARL. Where a critic-based method was trained at one size and tested at others, it lost to the critic-light alternative at larger or unseen N (the wireless study below; PC3D's RWARE result in the prior note: fixed-width MAPPO critic 2.77 vs IPPO 6.17, set critic 5.67). These compare final policies, so they do not isolate critic value error. The transfer concern is therefore not refuted, and it is also not directly demonstrated. It is largely unmeasured.

### Cited Findings
- `[NET]` **Closest negative result.** Models trained on 10-node graphs and tested on 10-50 nodes: graphical MAPPO's critic is "not built on graph filters, so transferability doesn't hold," and graphical IPPO beats graphical MAPPO beyond about M = 45 (Watts-Strogatz) and M = 40 (stochastic block models). Numbers are plotted only. A footnote that experiments "fail for M ≥ 12" is hard to reconcile with the M = 50 tests and is unexplained — [Chen et al. 2024](https://ar5iv.labs.arxiv.org/html/2404.03227)
- `[NET]` STACCA trained on one 50-node BA graph and transferred the *actor* zero-shot to 100 and 1,000 nodes (4 unseen topologies). It states that the critic is "only used during training" and gives no held-out critic result. At 1,000 nodes the actor eradicated infection on 3 of 4 graphs and left 10-15% infected on BA m=2 — [STACCA 2025](https://arxiv.org/html/2511.13103v2)
- `[NET]` Supply-chain GNN-MAPPO: no unseen sizes or topologies tested; only a demand shift (trained at λd = 5, evaluated 3-7) — [Kotecha & del Rio Chanona 2024](https://ar5iv.labs.arxiv.org/html/2410.18631)
- `[NET]` Supervised GNN metamodel of supply chains predicts node- and network-level performance across differing shapes and sizes, including networks more than 20× larger than training. This is a supervised surrogate, not an RL critic — [GNN metamodel 2026](https://arxiv.org/html/2607.16769) *(snippet)*
- `[NET]` Railway hierarchical GNN: agents trained on 52 nodes performed comparably to a standard CTDE agent trained directly on a 349-node network; dependence on agent IDs blocks transfer in the baselines. Policy result — [Railway MARL 2026](https://arxiv.org/pdf/2609.30150) *(snippet)*
- `[NET]` Handover GNN: generalisation of a centralised GNN actor across topology changes is limited by its non-equivariant readout MLP. Critic not graph-structured — [Dual-graph MARL](https://arxiv.org/pdf/2603.24634) *(snippet)*
- `[GAME]` InforMARL actor transfer (train n, test m), reward per agent: n=3 → m=15 fell from 63.21 to 53.19, with success 99-100% and collisions per agent rising with density. Actor result only — [Nayak et al. 2023](https://ar5iv.labs.arxiv.org/html/2211.02127)
- `[GAME]` PIC, MAAC and mean-field critics: no transfer across agent counts tested — [PIC](https://ar5iv.labs.arxiv.org/html/1911.00025); [MAAC](https://ar5iv.labs.arxiv.org/html/1810.02912); [Mean field](https://ar5iv.labs.arxiv.org/html/1802.05438)
- `[GAME]` Self-clustering hierarchical MARL: zero-shot success above 60% scaling from 27 to 216 agents, with a drop as the team grows. Not a critic result — [Extensible Cooperation Graph 2024](https://arxiv.org/pdf/2403.18056) *(snippet)*
- `[PROJECT]` EXP-0009: held-out R² negative for every model, including ridge, on V(global_state) → units-to-go with 6 training economies; an earlier R² of 0.70 had been in-sample. The entry does not describe a graph critic or world-normalised targets — [HISTORY §4](/srv/research/tokenomics/experiments/HISTORY.md)

### Inferences
- The project's EXP-0009 failure is real but narrow: 6 economies, flat global state, and a value target over a teacher rollout's tail. It does not rule out a graph critic or per-world normalised targets. It does rule out assuming that transfer comes for free.
- A size-agnostic architecture removes the *dimension* problem (parameter count independent of N). None of the sources shows it removes the *value-scale and meaning* problem, which is the mechanism IDAAC names in the prior note. Units-to-go depends on remaining cycles, size and bottleneck structure.
- Global pooling is the suspect step for 12 vs 42: Kotecha's authors note pooling loses local detail. I found no size-sweep test of this for critic targets.

### Gaps
- I found no paper reporting held-out value accuracy (R² or explained variance) for a MARL critic across graph sizes or topologies. A world-conditioned MARL critic test was not found either. This reflects the searches run, not proof that none exist.
- No negative result specific to a GNN critic in an economy or supply-chain domain was found.

## How much data does a critic need before it reduces policy-gradient variance rather than adding bias?

### Takeaway
No source gives a threshold. The best evidence says that learned baselines deliver only a fraction of an ideal baseline's variance reduction at low batch sizes, that the multi-agent variance share a critic can touch is limited to one term, and that bias from a poor critic comes through bootstrapping rather than through the baseline itself.

### Cited Findings
- `[SINGLE]` On MuJoCo, about 2K state-action pairs per iteration gives gradient estimates that "poorly correlate" with the true gradient (true gradient approximated with about 10M pairs). Quality declines as training progresses. The learned value function fits its training target with low error but is "off by about 50%" from the true value, and the gain over a zero baseline looks small at about 2K samples. Without a baseline, reward is almost an order of magnitude worse. — [Ilyas et al. 2020](https://ar5iv.labs.arxiv.org/html/1811.02553)
- `[SINGLE]` Only the action-related variance term depends on the baseline. With discounted returns, trajectory-sampling variance dominates it. Learned approximators reached variance similar to a state-only baseline, well above an oracle, and earlier claimed gains were traced to poorly fit value functions and implementation bias. Value-function approximation error contributes more variance than the action-dependent term — [Tucker et al. 2018](https://ar5iv.labs.arxiv.org/html/1802.10031)
- `[THEORY]` `[GAME]` MAPG variance splits into state, other agents' actions and own action; **the baseline affects only the own-action term**. The CTDE-minus-DT excess variance bound grows linearly in n (≤ (n−1)(εB)²/(1−γ²)). Std of gradient norm, MAPPO with vs without the optimal baseline: 3s vs 5z 2.20 vs 6.67; 5m vs 6m 1.50 vs 2.17; 6h vs 8z 2.33 vs 2.54; 27m vs 30m 11.55 vs 19.62; 6-agent HalfCheetah 30.64 vs 33.65; 3-agent Hopper 79.67 vs 82.45; 2-agent Swimmer 66.72 vs 73.54; 2-agent Walker 372.03 vs 405.66 — [Kuba et al. 2021](https://ar5iv.labs.arxiv.org/html/2108.08612)
- `[THEORY]` A centralised history critic is unbiased with accurate critics, but its sample gradient variance is at least as large as a decentralised critic's. State-based critics can be biased when different histories share a state distribution but have different values, which is common when agents must gather information — [Lyu et al. 2024](https://ar5iv.labs.arxiv.org/html/2408.14597). The same authors report in their earlier work that centralised critics often make policy learning less stable — [Lyu et al. 2021](https://arxiv.org/pdf/2102.04402) *(snippet)*
- `[SINGLE]` GAE: γ < 1 introduces bias regardless of value accuracy; **λ < 1 introduces bias only when the value function is inaccurate**. Best λ was roughly 0.9-0.99 — [Schulman et al. 2016](https://ar5iv.labs.arxiv.org/html/1506.02438)
- `[SINGLE]` On-policy implementation study (250,000 agents, 5 continuous control tasks): do not share policy and value layers (separate was better on 4 of 5); λ = 0.9 worked well across tasks; value normalisation is crucial on HalfCheetah and Humanoid but significantly hurt Walker2d, so it should be checked per task; wider value nets have no downside; the data per iteration "significantly" affects performance — [Andrychowicz et al. 2021](https://ar5iv.labs.arxiv.org/html/2006.05990)
- `[PROJECT]` The F40 start reads `absent` on the pre-registered test: |∇J|² CI [2.2e1, 2.0e5], n80 384, versus EXP-0100's start CI [4.9e4, 5.8e5], n80 96. The record notes that the CIs overlap and n80 is what separates them — [DIAGNOSTICS 39](/srv/research/tokenomics/docs/DIAGNOSTICS.md)

### Inferences
- *Arithmetic on Kuba's table:* std-of-gradient-norm reductions are 67%, 41%, 31%, 9%, 9%, 8%, 8%, 3% (median 9%). These use an optimal baseline on a Q-critic in games, and gradient-norm std is not the same as estimator variance.
- *Reasoning, not a sourced result:* a critic lowers noise but does not change the true gradient. Split-half power roughly scales as variance / |∇J|², so returning from n80 = 384 to 96 needs about 4× lower variance, or about 50% lower std. Only one of Kuba's eight cases reached that. I did not read `m6_diag_start`, so the exact scaling of its statistic is unverified. If the F40 start is truly flat, the critic cannot fix that part.
- A learned V(s) and the sibling mean compete for the same term. Neither removes noise from other agents' actions (Kuba's decomposition). The concrete addition a critic offers over the sibling mean is conditioning on the realised state and enabling λ < 1 to shrink the long-horizon term, which is the term Tucker finds dominant. That second benefit is exactly the one that carries bias risk.

### Gaps
- No study gives a sample threshold at which a critic switches from harmful to helpful, and no direct critic versus same-seed sibling-baseline comparison exists in MARL that I could find.
- Kuba's and Lyu's benchmark step budgets are in appendices I did not retrieve.

## Does a world-specific, per-iteration, or control-variate-only critic avoid the transfer problem?

### Takeaway
Conceptually yes: CTDE only needs the critic on training worlds, and a baseline-only critic with Monte Carlo returns is unbiased whatever its quality. In practice, a per-world or per-iteration deep critic would have very little data here. The most relevant design is a cheap per-iteration linear probe on features already computed, which has only LLM-domain evidence.

### Cited Findings
- `[SINGLE]` The original GAE critic is refit every iteration on the current batch only, after the policy update, with a KL trust region on the value change. Batches were 50,000 timesteps (3D biped) and 200,000 (quadruped, standing) — [Schulman et al. 2016](https://ar5iv.labs.arxiv.org/html/1506.02438)
- `[NET]` STACCA keeps the critic for training only and transfers only the actor — [STACCA 2025](https://arxiv.org/html/2511.13103v2)
- `[LLM]` **POISE** (closest design): a linear regressor over features already produced in the forward pass, trained online on a sliding buffer of recent trajectories. Each rollout's baseline is predicted from a second independent rollout, and the target is leave-one-out, so the baseline does not depend on the sample being updated. It adds "negligible cost" (a PPO critic roughly doubles memory and optimisation cost). Benchmark average: POISE (m=2) 58.10 vs RLOO (m=2) 56.42 on Qwen3-4B and 49.92 vs 48.32 on OLMo-3-7B. In a math ablation: POISE 50.1, without cross-rollout 40.7, token-level PPO critic 49.3. Probe accuracy MAE 0.126, Pearson r 0.838. Variance shown only in a figure — [POISE 2026](https://arxiv.org/html/2605.07579)
- `[LLM]` Critic-free alternatives in the same niche: per-prompt shrinkage estimates of mean reward as a control variate — [Shrinkage baselines](https://arxiv.org/pdf/2511.03710v2) *(snippet)*; minimum-variance closed-form baseline from per-trajectory gradient norms — [VCPO](https://arxiv.org/pdf/2602.17616) *(snippet)*
- `[THEORY]` In networked MARL, the Q-function's dependence on distant agents decays exponentially with graph distance at a rate tied to the discount factor, so a κ-hop truncated Q gives an O(ρ^κ) approximation. Exponential decay is not guaranteed in the average-reward setting without further conditions; follow-up work extends this to stochastic networks. These statements come from one search summary covering several Qu / Wierman papers, and I did not open them to match each claim to a specific paper — [Qu et al., arXiv 2006.06626](https://arxiv.org/pdf/2006.06626.pdf) *(snippet)*; [arXiv 2006.06555](https://pdf.arxiv.org/pdf/2006.06555) *(snippet)*

### Inferences
- *Bias-free option (reasoning from GAE's statement):* using V only as a baseline with λ = 1 on per-cycle return-to-go cannot bias the gradient whatever the critic's quality, including on an unseen world. The risk is only added variance if the fit is poor (Tucker). This removes the transfer concern as a *correctness* problem and leaves it as a *usefulness* question, measured by variance reduction, not by held-out R². Any λ < 1 reintroduces bias exposure.
- *Arithmetic on per-world data:* 3,600-14,400 episodes over about 30 topologies is 120-480 episodes per world for the whole of training, or 12,000-48,000 cycles, below even GAE's smallest 50,000-step single-iteration batch. A step in locomotion and an economy cycle are not equivalent, so this is only an order-of-magnitude comparison.
- *Arithmetic on per-iteration data:* one 50,000-step batch would be 500 episodes here, about 1.4-5.6 vCPU-h per iteration.
- A world-specific critic does not remove the transfer problem if training uses fresh world-seeds each iteration, as the prior note's plan does. The critic then has to generalise across unseen seeds even if not across topologies. A per-iteration refit on current rollouts avoids this, but at the cost of the tiny-batch regime above.
- Most promising cheap test (a design inference, not evidence of benefit): fit a linear or ridge probe per iteration on the GNN embeddings already computed, with the leave-one-out sibling return as the target, used only as a λ = 1 control variate. It needs no critic training budget or transfer. Its only evidence is POISE, in one-step LLM settings, so a 100-cycle economy may behave differently.
- The truncated κ-hop result offers a local critic that sidesteps pooling, but the economy's global investment fund and multi-tier production chains may violate the decay assumptions. That is untested here.

### Gaps
- No MARL study of per-iteration or control-variate-only critics was found, and no study on a variable-topology system. POISE's window size and batch size are not stated in the part I read.
- I found no direct evidence on critics fit only on the last K iterations in multi-agent settings.

## Is a critic warm-started from imitation or recorded rollouts effective for improving a pre-trained policy?

### Takeaway
Yes, in single-agent settings. The failure of pairing a trained actor with a random critic is documented, and the fix (freeze the actor, train the critic on its rollouts, then ramp the actor in slowly) has quantified support. I found no MARL evidence. The published phase lengths are affordable here only at the low end.

### Cited Findings
- `[SINGLE]` **PIRLNav** (BC → DD-PPO fine-tuning, ObjectNav). Fine-tuning with a randomly initialised critic gives "a rapid drop in performance", then recovers. Fix: freeze the actor and shared RNN, roll out the frozen BC policy with sampled actions, train the critic "until its loss plateaus" (8M steps sufficed), initialise its final layer near zero; from 8M to 12M steps decay critic LR 2.5×10⁻⁴ → 1.5×10⁻⁵ and warm up actor LR 0 → 1.5×10⁻⁵. BC 500M steps, RL 300M steps — [Ramrakhya et al. 2023](https://ar5iv.labs.arxiv.org/html/2301.07302)
- `[SINGLE]` PIRLNav ablation (HM3D val, 20k demos, BC baseline 52.0% success, 20.6 SPL). Success / SPL: no critic phase 53.6 / 28.6; + critic learning 56.7 / 27.7; + critic decay 59.4 / 26.9; + actor warmup 58.2 / 26.7; all three 61.9 / 27.9. VPT-style fine-tuning 59.7 / 28.6. SPL is highest without the critic phase, so the metrics disagree slightly — [Ramrakhya et al. 2023](https://ar5iv.labs.arxiv.org/html/2301.07302)
- `[SINGLE]` PORL (policy-only pre-training, no offline Q): a random critic can leave the pre-trained policy "forgotten." Fix: a frozen-policy pre-sample stage with ε = 0.1, 16 critic updates per environment step, a 10-network Q-ensemble with LayerNorm. Pre-sample 20k steps (5k for Adroit); in an ablation, 0 steps fails on challenging tasks and 5k is "still insufficient." Magnitude of the dip is not reported. Off-policy — [PORL 2025](https://arxiv.org/html/2505.16856)
- `[SINGLE]` Continuing BC online after offline data is discarded is reported to cause actor collapse through a feedback loop that erases the prior, and weakening the BC penalty does not prevent it; the proposed fix freezes the prior and updates only the critic — [Freeze, Don't Clone 2026](https://arxiv.org/html/2610.36247) *(snippet)*
- `[SINGLE]` Warm-up by mixing a small batch of on-policy rollouts into an offline buffer before online adaptation keeps Q-estimates defined on the states the policy visits — [FORCE 2026](https://arxiv.org/pdf/2606.26006) *(snippet)*

### Inferences
- *Arithmetic:* PIRLNav's critic phase is about 2.7% of its 300M RL steps, and its 8M steps are 6-22× the whole project cycle budget (visual navigation is a much harder input space). PORL's 20k and 5k pre-sample steps would be 200 and 50 episodes here, or 0.56-2.2 and 0.14-0.56 vCPU-h. Together these bracket a critic warm-up at a few vCPU-h, spending on the order of 200 frozen-actor episodes, but neither is a multi-agent graph critic.
- The frozen-actor phase needs on-policy rollouts from the imitation policy, which is the same kind of data the project already collects for its power checks. Whether recorded rollouts hold the full joint state needed is unchecked (see Gaps).
- Any critic added to the current method must follow the same sequence: freeze first, then a small actor ramp. Keeping the existing KL anchor during the ramp is consistent with the PIRLNav and PORL logic but is not tested by either.
- PORL's high update-to-data critic training is an off-policy tool. On-policy MARL results warn against over-training (MAPPO's epoch and mini-batch findings), so high-UTD critic-only training on frozen rollouts is safer than high-UTD joint training, by reasoning only.

### Gaps
- I found no study of BC warm-start → critic → fine-tune for MARL, for GNN policies, or in networked systems.
- `[PROJECT]` A search of `experiments/HISTORY.md` and `docs/DIAGNOSTICS.md` for "critic audit", "explained variance" and "CentralCritic" found no recorded result of the prior note's D0.5 critic audit (one DIAGNOSTICS line mentions "cost from D0.5" in a different context). Other experiment directories were not searched.
- I did not verify whether stored artifacts (for example EXP-0127 or EXP-0129 local data) hold the per-cycle global state a critic warm-up would need.
- The Lacuna page's claim that warming up the critic on pretrained-actor rollouts prevents collapse is a secondary summary and was not used. No primary source for it was checked.
