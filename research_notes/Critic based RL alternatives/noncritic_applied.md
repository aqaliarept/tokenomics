# Non-critic and model-based alternatives, and applied MARL in supply-chain and allocation problems, as comparators for improving a trained team policy

Scope note. These notes do not repeat `/srv/research/tokenomics/docs/research/critic-free-team-learning.md` (GRPO/RLOO/POMO family, vine forks, difference rewards, basic OpenAI-ES and Deep GA costs, centralized-critic transfer). Budget arithmetic uses that note's estimate of about 5 s per 12-producer episode and an assumed, unmeasured 17.5 s at 42 producers. On those estimates 40 vCPU-h is about 28,800 episodes at 12 producers or about 8,200 at 42 (arithmetic, not measured).

Evidence levels. Figures from fetched paper text are stated plainly. Items seen only in a search snippet or abstract are marked "(snippet)" or "(abstract only)".

## Population-based training and evolution strategies at about 100k parameters

### Takeaway
Nothing retrieved shows full-parameter ES or PBT beating policy gradients at about 100k parameters within tens of vCPU-hours; the published runs are two to three orders of magnitude larger. The credible uses at this budget are ES restricted to a low-dimensional guided subspace (a few hundred directions or fewer) and small-population PBT over hyperparameters of the existing learner.

### Cited Findings
- Guided ES keeps a low-dimensional "guiding subspace" built from the recent history of surrogate gradients and runs finite-difference random search preferentially inside it, without ever forming a full n × n covariance matrix. It assumes surrogate gradient information is available but the true gradient is not, and reports improvement over both standard ES and over directly following the surrogate gradient, on example problems (snippet) — [Maheswaranathan et al., Guided ES](https://arxiv.org/pdf/1806.10230v3)
- Self-Guided ES builds that subspace from its own historical estimated gradients and adapts the subspace's sampling weight, so it needs no external surrogate (snippet) — [Liu et al., IJCAI 2020](https://www.ijcai.org/proceedings/2020/205)
- Using a differentiable simulator's gradient as the Guided-ES surrogate for robot policies, the authors report Vanilla-ES and CMA-ES were "highly dependent on initial network initialization", to the point of non-convergence within budget, while Guided-ES with the simulator gradient was not (snippet) — [Kurenkov et al. 2021](https://ar5iv.labs.arxiv.org/html/2110.00438)
- PB2 is aimed at finding good configurations with small populations, with a probabilistic exploration step and theoretical guarantees, and is developed for continuous hyperparameters (snippet) — [PB2 follow-up, arXiv 2106.15883](https://arxiv.org/pdf/2106.15883v1.pdf)
- Ray's PB2-PPO example runs a population of 4, each trial using 1 + 4 CPUs (snippet) — [Ray RLlib + Tune docs](https://docs.ray.io/en/latest/tune/examples/pbt_ppo_example.html)
- Isaac Lab's PBT documentation recommends 6 or more workers to see a benefit (snippet) — [Isaac Lab PBT docs](https://isaac-sim.github.io/IsaacLab/v3.0.0-beta/_sources/source/features/population_based_training.rst)
- One PBT system study reports population 20 costing about 3× population 5 and near-linear scaling (snippet; attribution to this paper not confirmed by opening it) — [A Generalized Framework for PBT](https://arxiv.org/pdf/1902.01894)
- FIRE-PBT estimates the cost of training a single OpenAI Gym agent in its setup at about 3.2 TPUv2-core-days and 3.2k CPU-days (snippet) — [Faster Improvement Rate PBT](https://arxiv.org/pdf/2109.13800)
- Sigaud's survey places existing evolution-plus-deep-RL combinations in one generic framework (snippet; no sample-cost figures retrieved) — [Combining Evolution and Deep RL: A Survey](https://awesomepapers.io/reinforcement-learning/papers/sigaud2022combining)
- Project record: M5 ES residuals reached +2-4% at 12 producers and then plateaued, with noise and hard thresholds rather than optimizer capacity identified as the constraint; the earlier note's nearest published analogue is a shared 70k-parameter policy for 50 UAVs at roughly 10⁴ thread-hours — [critic-free-team-learning.md](/srv/research/tokenomics/docs/research/critic-free-team-learning.md)

### Inferences
- Budget gap: the 50-UAV ES run at about 10⁴ thread-hours is roughly 250× a 40 vCPU-h budget. At 12 producers 28,800 episodes is about 0.29 episodes per parameter for a 100k-parameter policy, so an isotropic full-space estimate has almost no information per direction. A 100-dimensional subspace gives about 288 episodes per dimension over the whole budget, which is workable.
- Guided ES fits this project unusually well because a surrogate gradient already exists: the same-seed sibling policy gradient. That gradient is now about 4× harder to detect from the trained start (project commit da5c677, EXP-0130: n80 384 against 96). A subspace spanned by recent PG directions plus a head-only or last-layer basis would use ES only to check candidate steps on whole-episode paired fitness. This combination is untested at this scale.
- CMA-ES is viable only on a very small subspace such as a low-dimensional head. Its use on the full network is ruled out by the covariance size, as the existing note already records.
- PBT does not add a new improvement signal. It selects among parallel learners and mutates hyperparameters. It helps if the plateau is partly a learning-rate, KL-anchor or discount mis-setting. It does not help if the limit is per-sample signal. With population 4-6 its cost is a 4-6× multiplier on the learner, so on 40 vCPU-h each member gets about 7-10 vCPU-h, too little for 12 producers and 42 together on the existing iteration sizes.
- The project's diagnosed ES failure was fitness noise and hard thresholds. Guided or subspace ES changes dimensionality, not per-episode noise, so the noise-control conditions (common random numbers, paired per-world fitness, smooth penalties) still apply.

### Gaps
- I retrieved no head-to-head of ES against policy gradients at about 100k parameters for fine-tuning a pretrained policy. The Guided-ES search returned nothing on fine-tuning a pretrained policy.
- CEM-RL's sample-efficiency numbers were not retrieved; only the survey index entry was found.
- No PB2 or PBT sample-count comparison against plain PPO on a fixed budget was found. PB2's own experimental numbers were not opened.

## Model-based and differentiable approaches

### Takeaway
Pathwise gradients through a differentiable simulator have, with DCL's search labels, the strongest applied results in this review (HDPO in inventory networks), but they depend on near-continuous dynamics with exogenous randomness. A discrete auction with atomic acceptance is the regime where these gradients are documented to mislead. World-model MARL evidence is at 2-7-agent scale with GPU training and targets expensive environments, which is a poor match for a cheap, known, deterministic simulator here.

### Cited Findings

#### Pathwise gradients in inventory (HDPO)
- HDPO optimizes a deterministic neural policy by gradient descent through a differentiable simulator on historical scenarios, avoiding REINFORCE-style score estimators. It requires a known system function, observed scenarios and almost-everywhere differentiable costs — [Alvo & Russo, v2](https://arxiv.org/html/2306.11246v2)
- Reported optimality gaps: single store backlogged 0.03% average; serial network 0.35% average, 0.69% max; warehouse with many stores at most 0.15% average, 0.47% max — [Alvo & Russo, v2](https://arxiv.org/html/2306.11246v2)
- Against strong comparators on six Zipkin instances, HDPO's worst run was under 0.25%, against 0.43-1.63% for the CBS heuristic and 3.0-6.7% for the best A3C runs. The A3C numbers are cited from Gijsbrechts et al., not re-run, and needed about 250 hyperparameter combinations per instance. HDPO did not run REINFORCE or PPO head to head — [Alvo & Russo, v2](https://arxiv.org/html/2306.11246v2); [v3](https://arxiv.org/html/2306.11246v3)
- Data and compute: 32,768 scenarios per split unless noted; 670-4,824 gradient steps (48-498 s) to a 1% dev gap on Table 3 settings; NVIDIA A40; about 10 minutes for single-location, under 80 minutes for up to 10 stores — [Alvo & Russo, v2](https://arxiv.org/html/2306.11246v2)
- Discrete allocations were handled by training as if actions were continuous and rounding at test time, changing cost by under 1% on average. Feasibility used differentiable maps (proportional allocation with min and max, softmax variants). No extra smoothing of piecewise-linear costs is described — [Alvo & Russo, v2](https://arxiv.org/html/2306.11246v2)
- Fixed-shipment-cost discontinuities are excluded by design, as are (s,S)-style fixed-cost structures — [v2](https://arxiv.org/html/2306.11246v2); [v3](https://arxiv.org/html/2306.11246v3)
- Size scaling in v3: vanilla network gap grows from under 1% at 3 stores to over 8% at 50 stores (128 scenarios), while a separate-weights GNN stays flat and a shared-weight GNN improves as stores are added. At 50 stores a GNN on 128 scenarios matched or beat a vanilla network on 8,192 scenarios, up to a 64× data reduction — [Alvo & Russo, v3](https://arxiv.org/html/2306.11246v3)
- A 2026 follow-up says pathwise gradients typically have lower variance under delayed costs and allow a deterministic training policy, and extends HDPO to hard feasibility constraints via differentiable projection (snippet) — [Hard Constraints, Smooth Gradients](https://arxiv.org/pdf/2608.02343)

#### Where gradients through discontinuities fail
- First-order estimators can be hurt by stiffness and discontinuities. "Empirical bias" is a finite-sample first-order estimate that looks low-variance yet is far from the true gradient. Smoothing a discontinuity is asymptotically unbiased but its stiffness still gives high empirical bias (snippet). The paper proposes an alpha-order blend of zeroth- and first-order gradients — [Suh et al., ICML 2022](https://arxiv.org/pdf/2202.00817)
- A 2026 follow-up reconfirms the effect on Ball-with-Wall, Momentum-Transfer, Pushing and Friction tasks, but finds it less dominant on MuJoCo-style tasks. A per-step inverse-variance blend stabilized variance without explicit discontinuity detection (snippet) — [Does "Do Differentiable Simulators..." Give Better Gradients?](https://arxiv.org/html/2604.18161v1)
- A "Hybrid Policy Optimization" mixed pathwise and score-function estimator is described as a remedy for discrete actions or non-smooth dynamics (snippet from an author index page only; original not opened) — [CatalyzeX author page](https://catalyzex.com/author/Matias%20Alvo)

#### SHAC and differentiable simulation in control
- SHAC reports over 17× reduction in training time against the best established RL algorithm on muscle-actuated locomotion, using a parallel GPU-based differentiable simulator. It is an actor-critic: the critic is a smooth surrogate of the noisy reward landscape, and truncation limits exploding or vanishing gradients (snippet) — [Xu et al., ICLR 2022](https://ar5iv.labs.arxiv.org/html/2204.07137)

#### Relaxed supply-chain and agent-based simulators
- Sim-to-Dec trains a policy against a pre-trained, frozen generative simulator, using Gumbel-Softmax so the whole decision loop is differentiable (snippet) — [arXiv 2507.07355](https://arxiv.org/pdf/2507.07355)
- A 2025 workshop paper builds a differentiable agent-based supply-chain model in JAX, noting that relaxing discrete randomness and control flow allows end-to-end optimization (snippet) — [arXiv 2511.05231](https://arxiv.org/html/2511.05231v1)
- A July 2026 paper trains GNN metamodels of supply-chain simulators. Its abstract lists gradient-based optimization as a direction it "opens" and reports no demonstrated policy optimization; dataset size and accuracy were not visible on the abstract page — [Lone & Karanjkar, arXiv 2607.16769](https://arxiv.org/abs/2607.16769)

#### Differentiable economics
- RegretNet represents an auction as a neural network and trades revenue against empirically estimated ex-post regret, learned over sampled valuation profiles (snippet) — [Dütting et al.](https://arxiv.org/pdf/1706.03459)
- Follow-ups note residual regret and propose strategyproof-by-construction architectures; permutation-equivariance reportedly lowers ex-post regret and narrows the generalization gap (snippet) — [arXiv 2210.05579](https://arxiv.org/pdf/2210.05579v1.pdf); [arXiv 2202.02872](https://arxiv.org/pdf/2202.02872v1.pdf)

#### World models for MARL
- MARIE (decentralized transformer dynamics with centralized aggregation, TMLR 2025) on SMAC low-data budgets of 100K/200K/400K env steps, 4 seeds. Win rates: 3s_vs_5z 78.4% against MAMBA 13.4% and MAPPO 0.0; corridor 71.0% against 26.5% and 0.4%; 2c_vs_64zg 25.9% against 9.8% and 7.8%; 8m 88.0% against 65.0% and 70.3% — [Zhang et al.](https://arxiv.org/html/2406.15836v2)
- Ablation covers 2-7 agents. Training used one RTX 3090, with imagination horizon reduced as agent count grows. Model size is 55.35 MB against MAPPO's 0.24 MB. The authors note only 4 seeds and that a larger parameter count may explain part of the gain — [Zhang et al.](https://arxiv.org/html/2406.15836v2)
- MATWM reports both MARIE and MAMBA trailing its method on SMAC at very small budgets (snippet) — [arXiv 2506.18537](https://arxiv.org/pdf/2506.18537)
- Project record: a learned value function, the EXP-0043 scenario rollout surrogate and related learned targets did not carry through (value function closed negative; surrogate cancelled before running) — [HISTORY.md](/srv/research/tokenomics/experiments/HISTORY.md)

### Inferences
- World models buy sample efficiency where real environment steps are the bottleneck. Here the simulator is known, deterministic and costs about 5 s per episode, while MARIE-class training needs a GPU and a 200× larger model than MAPPO. The reported gains are at low budgets against model-free methods that have barely started learning, which says little about a policy already at its plateau. They are not a good fit at 54-92 agents.
- A full differentiable rewrite is feasible only in part. Sub-components that are near-continuous with exogenous inputs (capacity degradation, inventory flows, fund distribution as a proportional split) fit HDPO's assumptions. The auction, with price sort, atomic bundle acceptance on integer capacities and TTL rejection, plus system death, is discontinuous by construction, which is the "stiff smoothing, high empirical bias" regime.
- Three feasible designs, in increasing cost:
  1. A hybrid estimator using pathwise gradients on smooth sub-steps and score-function gradients on discrete events, following the alpha-order or mixed-estimator idea. This is the only form that keeps the discontinuity correct.
  2. A torch-native smoothed twin of `domain/` (soft sort, soft acceptance) used only to generate a candidate gradient direction that real-simulator paired rollouts then accept or reject. This pairs naturally with Guided ES. The architecture rule keeps `domain/` pure, so it would have to be a separate replica with an equivalence test against `domain/`. That is an engineering cost nobody here has estimated.
  3. A learned GNN surrogate. Project history is discouraging, and the literature offers no demonstrated policy-optimization use.
- RegretNet-style work designs the mechanism itself and enforces incentive properties by training. This project's auction rule is fixed and agents are cooperative, so only the relaxation techniques are transferable, not the regret objective.
- SHAC is not critic-free: its critic is load-bearing. Taking it would reintroduce the critic issue while also requiring a differentiable simulator.

### Gaps
- No retrieved work differentiates through an auction with atomic bundle acceptance and integer capacity, or fits a surrogate to one.
- No MARL world-model result above about 7 agents was retrieved in fetched text. MARIE's maximum agent count in the full paper was not verified.
- Sim-to-Dec, the JAX agent-based model and the GNN metamodel are known here from snippets or abstracts only; their accuracy and sample counts are unverified.
- The MARIE "3.2× sample-efficiency" figure on one aggregator site could not be confirmed in the primary paper and should not be used.

## Search-based policy improvement

### Takeaway
Rollout and expert-iteration results in OR are strong and critic-free. Deep Controlled Learning reaches 0.2% or better gaps in three approximate-policy-iteration rounds, using common-random-number rollouts and sequential halving. Whether search labels can improve an already strong learned team cheaply is not shown anywhere retrieved. The project's own evidence is mixed: online search gains are real but its labels resisted imitation in one arc.

### Cited Findings
- Deep Controlled Learning (EJOR 2025). For each sampled state it rolls out every feasible action, takes the lowest-cost action as a classification label, and trains an MLP (256/128/128/128) policy with no critic or value function. Settings: H = 40 rollout horizon, M = 1000 scenarios per action (per-state budget B = M·|A|), N = 5000 states per iteration, n = 3 policy iterations, starting from base-stock — [Temizöz et al.](https://ar5iv.labs.arxiv.org/html/2011.15122)
- DCL uses Sequential Halving across ⌈log₂|A|⌉ rounds, discards the worse half each round, and keeps running totals across rounds. Common random numbers are applied to all competing actions. Without SH and CRN (DCL0) gaps rise to 1.3% (lost sales), 0.9% (perishable) and 0.8% (random lead times); matching DCL's accuracy without them would need over 100× the scenario volume — [Temizöz et al.](https://ar5iv.labs.arxiv.org/html/2011.15122)
- DCL performance: lost-sales small instances at most about 0.09% gap against A3C at 3-6% and best heuristics at 0.1-1.9%; perishable 0.03% average on 81 small instances, at most about 0.2% on any single one. On three large lost-sales instances the larger-sample DCL-20000 variant was needed to beat capped base-stock. The heuristic comparators are the strong state of the art for those problems — [Temizöz et al.](https://ar5iv.labs.arxiv.org/html/2011.15122)
- Despite tuning, PPO did not clearly beat the best heuristics, so the authors dropped it as a benchmark. The abstract also states no DRL method had consistently beaten capped base-stock in lost sales — [Temizöz et al.](https://ar5iv.labs.arxiv.org/html/2011.15122); [arXiv abstract](https://arxiv.org/abs/2011.15122)
- DCL compute: C++20 on 128 hardware threads, no accelerators, about 100-300 s per instance with about 15-40 s of that for network training. The paper gives no total simulation count — [Temizöz et al.](https://ar5iv.labs.arxiv.org/html/2011.15122)
- Multiagent rollout optimizes one agent at a time, cutting per-step cost from O(C^m) to O(Cm), and keeps the cost-improvement property over the base policy. For one PI variant it proves convergence to an agent-by-agent optimum — [Bertsekas 2021](https://www.mit.edu/~dimitrib/Multiagent_Sinica_2020.pdf); [Bhattacharya et al., CoRL 2020](https://arxiv.org/abs/2011.04222)
- Results on multi-robot repair (32-node graph, partially observed, states up to about 10^37): against a greedy base policy, 1-at-a-time rollout costs 1925/992/799 with base 3277/5347/4667 at 4/8/10 robots (about 41%/81%/83% better). All-at-once rollout at 4 robots gave 1879 and was infeasible at 8 and 10. MADDPG at 4 robots cost 5520, worse than the base policy; POMCP improved on base but was worse than multiagent rollout and failed to scale. The base policy is a weak greedy heuristic — [Bhattacharya et al.](https://ar5iv.labs.arxiv.org/html/2011.04222)
- That paper's approximate PI used 500,000 samples per iteration and a 256/64 network, with cost improving over several iterations (figure only). No rollout counts or wall-clock are reported — [Bhattacharya et al.](https://ar5iv.labs.arxiv.org/html/2011.04222)
- For combinatorial optimization under uncertainty, a January 2026 study finds policies imitated from stochastic experts consistently beat those from deterministic or full-information experts, and interactive (DAgger-style) learning improves quality with fewer expert demonstrations (snippet) — [arXiv 2601.05383](https://arxiv.org/abs/2601.05383v1)
- An AAMAS 2023 paper uses data aggregation to train a network that either guides lower-latency MCTS or acts standalone (snippet) — [Formally-Sharp DAgger for MCTS](https://www.southampton.ac.uk/~eg/AAMAS2023/pdfs/p1354.pdf)
- gym-invmgmt, under stationary demand, reports DAgger-B at about 95% of Oracle profit against (s,S) at 86% and PPO-Transformer at about 74%, and imitation learning uses no critic. Which expert the DAgger arms imitate was not confirmed — [Barati & Hu 2026](https://arxiv.org/html/2605.11355)
- Project record, for scale: EXP-0042 confidence-bounded online rollout (K = 4/8/16 sampled common futures, ambiguous routes only) gave +15.3% average over a fixed `blend_0.5` floor at depth 2 and +27.2% at depth 3, at about 16k-33k rollouts per episode, and is judged not deployable as a decision-time policy — [HISTORY.md](/srv/research/tokenomics/experiments/HISTORY.md)
- Project record, for the limit: on open atlas worlds the depth-2 search teacher "closes only 0.1-3.3% of their room" and beat the bar beyond noise on 2 of 4. In EXP-0039 to 0041 a graph network imitating the routing teacher failed because "the label's action ranking is not stable under future demand" — [HISTORY.md](/srv/research/tokenomics/experiments/HISTORY.md)

### Inferences
- DCL is the closest published recipe to what this project can do: critic-free, deterministic-scenario CRN rollouts, classification labels, a few API rounds and no gradient signal problem. It directly attacks the "gradient 4× harder to detect" constraint because it replaces a noisy gradient with a per-state action comparison at much higher signal per simulation.
- Cost is the barrier. DCL's reported budgets imply about 4×10⁹ simulated periods per iteration at an illustrative |A| = 20 (5000 × 1000 × 20 × 40; arithmetic, assuming B is fully spent). That throughput is about 2×10⁴ times the project's 12-producer rate of about 20 cycles per second (rough estimate). Direct porting is impossible. A scaled-down version needs far fewer labeled states (hundreds per iteration), short horizons, and label selection at only the ambiguous or high-stakes decisions, as EXP-0042 already does.
- Illustrative label cost: at 16k-33k rollouts per episode, assuming a rollout of depth 2 means about 2 cycles at about 0.05 s per cycle and ignoring deepcopy, one labeled episode costs about 0.5-1 vCPU-h, so about 40-80 labeled 12-producer episodes per 40 vCPU-h. The depth-to-cycles mapping is unverified and deepcopy cost is excluded, so treat this as a floor on cost.
- The project's AEC adapter acts sequentially, which is the structure multiagent rollout's one-at-a-time step needs. Producer-then-orderer ordering is therefore natural, and cost is linear in agents rather than exponential, though at 54-92 agents it remains expensive and should be restricted to a subset of agents or decision types.
- The transferable caution is the EXP-0039 to 0041 finding: search labels help only if the ranking is stable under the demand and shock uncertainty the student can observe, and the stable-label test must come before training (a project rule already). The 2026 finding on stochastic versus full-information experts points the same way: use posterior-sampled scenarios from the same information state for the label, not a clairvoyant fork.
- Bertsekas-style rollout results against weak greedy bases do not transfer to a strong learned base. Rollout on a strong base tends to return smaller gains, and the project's teacher already shows this pattern on open worlds (0.1-3.3% room closure).

### Gaps
- No retrieved study takes an already-strong learned multi-agent policy and improves it with search labels at modest compute. DCL starts from a heuristic base policy and is single-agent.
- Bhattacharya et al. give no rollout counts or wall-clock, and no per-iteration approximate-PI numbers outside figures.
- A direct treatment of "expert iteration" for combinatorial problems was not found in this search; the Kool/POMO/GAZ line is already in the prior note.
- No retrieved result quantifies label quality against rollout depth for delayed-effect decisions like investments.

## Applied MARL for supply chains, production networks, allocation and markets

### Takeaway
The best-documented wins are often not critic-based MARL. Pathwise gradients and search labels dominate the strongest OR comparisons, while critic-based MARL often loses to or only matches heuristics in multi-echelon settings. Hybrids and residual policies built on a heuristic beat pure MARL in benchmarks, and transfer across network sizes is rarely tested, with weak results when it is.

### Cited Findings

#### Inventory and supply chain
- MABIM benchmark (IPPO and QTRAN only; MAPPO appears only in related-work citations). Mean profit at 200/500/1000/2000 SKUs: IPPO 9.83k/11.21k/8.2k/1.96k; QTRAN 9.07k/11.11k/9.44k/8.32k; hindsight (s,S) 8.81k/10.13k/8.85k/7.97k; static (s,S) 8.18k/9.09k/7.92k/6.69k; base-stock static 6.29k/6.93k/5.64k/4.48k — [Yang et al.](https://arxiv.org/html/2306.07542v1)
- MABIM compute: one A100, 5,020,000 "epochs" (as reported), about 11.5-31 h for IPPO and 12.8-52 h for QTRAN, 3-44 GB memory; IPPO lists a critic coefficient (appears to use a critic), QTRAN is a value-factorization method — [Yang et al.](https://arxiv.org/html/2306.07542v1)
- MABIM multi-echelon and stress results: at 3 echelons IPPO 4.25k against static base-stock 8.45k, while the hybrid IPPO+BS reached 10.14k and QTRAN+BS 9.18k. In competition at lowest capacity IPPO was -1.9k against hindsight (s,S) 4.55k. Authors: MARL handles a single warehouse well but struggles with upstream and downstream interaction. Transfer across network sizes is not tested — [Yang et al.](https://arxiv.org/html/2306.07542v1)
- An AAMAS 2026 extended abstract shows a table where Base-Stock beats MAPPO in every shown column. The column meanings were not visible (snippet, may be a different setup; use with caution) — [AAMAS 2026 paper](https://ifaamas.org/Proceedings/aamas2026/pdfs/UJUM3065.pdf)
- CD-PPO (shared-capacity SKU agents, 5-1,000 SKUs). Uses decentralized per-agent value networks with parameter sharing and context simulated from a joint simulator; centralized critics are described as intractable at 50+ agents and MAPPO is run only at 5 SKUs. CD-PPO beat base-stock in only 2 of 6 Table 1 settings (for example N50C500 311 against 688), although the text claims it beats base-stock, and base-stock values differ between the main table and the appendix. No transfer test across sizes — [Ding et al.](https://ar5iv.labs.arxiv.org/html/2212.07684)
- HAPPO in decentralized multi-echelon inventory (Production and Operations Management 2025) reports lower cost than single-agent DRL and heuristics, and finds information sharing and action coordination in training essential, the former more so. Lower cost also needs each actor's objective to combine own and system cost. Numbers not retrieved (abstract only) — [Liu et al., SUFE summary](https://academicnewsletter.sufe.edu.cn/info/376536)
- gym-invmgmt (2026, extends the OR-Gym line; centralized control, not MARL, in the headline results). Core-grid aggregate: blind heuristics 56-61% of Oracle, PPO-Transformer about 75%, Residual RL about 73%, SAC about 40%, informed stochastic programming about 95% but about 7.7 s per episode against about 0.23 s for PPO-Transformer. Rankings depend on topology, demand regime and information access; the paper reports no training sample counts and no multi-seed training confidence intervals — [Barati & Hu 2026](https://arxiv.org/html/2605.11355)
- gym-invmgmt zero-shot size test: a GCN policy trained on a 9-node topology kept 41-84% of Newsvendor's profit on four unseen graphs, but with service-level failure because the fixed-size action head could not route material reliably to new retail edges — [Barati & Hu 2026](https://arxiv.org/html/2605.11355)
- A cited study found PPO often outperformed by an echelon-stock heuristic in network inventory (Kaynov et al., as cited), and DCL's authors excluded PPO after tuning — [Alvo & Russo v2](https://arxiv.org/html/2306.11246v2); [Temizöz et al.](https://ar5iv.labs.arxiv.org/html/2011.15122)
- Iterative MARL (IMARL) is reported to consistently beat a benchmark heuristic across a complexity grid, but the source is a third-party review page (snippet, weak) — [The Moonlight review](https://www.themoonlight.io/review/iterative-multi-agent-reinforcement-learning-a-novel-approach-toward-real-world-multi-echelon-inventory-optimization)
- Global-critic hybrids in pharmaceutical and agri-food supply chains are domain-specific A3C/DPPO variants (snippet) — [arXiv 2606.06201](https://arxiv.org/pdf/2606.06201); [arXiv 2507.16670](https://arxiv.org/pdf/2507.16670)

#### Cluster scheduling and markets
- Decima trains a GNN scheduling policy with REINFORCE and an input-dependent baseline computed over episodes sharing the same job arrival sequence; the text mentions no critic. Training iterations took about 5 s. Curriculum: episodes terminate early and episode length grows as policy improves — [Mao et al., SIGCOMM 2019](https://ar5iv.labs.arxiv.org/html/1810.01963)
- Decima beat the optimally tuned weighted-fair heuristic by about 21% in average job completion time on batched TPC-H, about 29% at roughly 85% load under continuous arrivals, up to 2× faster in high-load periods, and 32% against Graphene* on an Alibaba trace. Unseen-workload transfer gave +10%, or +16% with interarrival time as a feature. Training on one cluster size and testing on another is not reported — [Mao et al.](https://ar5iv.labs.arxiv.org/html/1810.01963)
- AI Economist (PPO in RLlib, 4 agents with shared weights, separate planner network, 60 parallel environments, 200-step update horizon, 1,000-step episodes). Phase two runs 400 million samples. Reported +16% on equality × productivity against the Saez framework, the next-best model, using two-phase training, annealing the maximum tax rate up to 100% by 54 million samples, and planner entropy regularization described as necessary — [Zheng et al.](https://ar5iv.labs.arxiv.org/html/2004.13332)
- AI Economist's value network is not described in the retrieved excerpt. In MTurk human-subject tests the policy performed competitively with Saez rather than clearly better on equality-productivity — [Zheng et al.](https://ar5iv.labs.arxiv.org/html/2004.13332); [Zheng et al. abstract](https://arxiv.org/abs/2004.13332v1)

#### Baselines used in the studies above
- Strong comparisons: optimally tuned weighted-fair scheduling (Decima), capped base-stock and myopic-2 (DCL), hindsight-tuned (s,S) as a skyline (MABIM), and Saez adapted (AI Economist) — [Mao et al.](https://ar5iv.labs.arxiv.org/html/1810.01963); [Temizöz et al.](https://ar5iv.labs.arxiv.org/html/2011.15122); [Yang et al.](https://arxiv.org/html/2306.07542v1); [Zheng et al.](https://ar5iv.labs.arxiv.org/html/2004.13332)
- Weak comparisons: the multi-robot rollout's greedy base policy; CD-PPO's headline claim against base-stock is not supported by its own Table 1; MARIE compares against MAPPO at budgets where MAPPO has barely begun to learn — [Bhattacharya et al.](https://ar5iv.labs.arxiv.org/html/2011.04222); [Ding et al.](https://ar5iv.labs.arxiv.org/html/2212.07684); [Zhang et al.](https://arxiv.org/html/2406.15836v2)

### Inferences

#### Which families actually work
- Pathwise gradients (HDPO) and search-label policy iteration (DCL) have the strongest gaps against strong heuristics, on single-agent or weight-shared problems. Both are critic-free. Their domains have exogenous, cheap, deterministic scenarios and few discrete rules.
- Critic-based MARL (IPPO, MAPPO, QTRAN, CD-PPO) ranges from good on single-echelon or large-capacity settings to losing on multi-echelon ones. Decentralized, weight-shared value functions scale better than centralized ones. Hybrids with a fixed heuristic downstream beat pure MARL in MABIM, which argues for residual or partial-policy designs.
- Decima is the closest applied precedent for what this project already does: a same-input (same-seed) baseline, a GNN and no critic, beating tuned heuristics by double digits. It also shows the same-seed REINFORCE-style signal can work when the per-decision consequences are visible, though at unknown total training cost.

#### Transfer across sizes
- Cross-size results are rare. HDPO's GNN is the only strong positive (3-50 stores, flat or improving gaps), on near-separable store structure. MABIM, CD-PPO, AI Economist and Decima do not test size transfer. gym-invmgmt's zero-shot GCN loses reliability in routing, which is a relevant warning for the project's routing role, where the action structure changes across sizes.

#### Data scale of published applied runs against the project's budget
- AI Economist used 400M phase-two samples with only 4 agents, and MABIM used 11-52 GPU hours per single run. These are far larger than the project's total budget in comparable units. The project's 28,800-episode, 40 vCPU-h budget is closest to CD-PPO's sample-efficient regime, but CD-PPO relies on a decoupled local simulator that gives it cheap samples.

#### Ranking at tens of vCPU-hours, for improving the current trained policy
Judgement, in priority order. Each option needs the project's root-cause rule applied to the measured weakening of the gradient signal first.
1. **Search-label policy iteration (DCL-style) on selected high-uncertainty decisions.** CRN rollouts with Sequential Halving over a small candidate set, a posterior-sampled future rather than clairvoyance, about 2-3 iterations on a few hundred to a few thousand labeled decisions, with a label-stability test before training. It has the highest signal per simulation, no critic, and the budget is workable only if labels are heavily subsampled. EXP-0042 has the machinery. The depth-2 teacher's weakness on open worlds is the main risk, so a depth-3 or investment-specific test should come first.
2. **Guided or subspace ES over recent PG directions or a small head**, as a verifier and a fallback when per-step gradients are too noisy. About 100-200 directions fit the budget, and it needs paired per-world fitness and smooth penalties to avoid repeating the M5 plateau.
3. **Small-population PB2 or PBT on the existing learner's hyperparameters**, only if diagnostics indicate the plateau is partly a learning-rate, KL or discount problem. Population 4-6 multiplies cost directly.
4. **Hybrid pathwise on smooth sub-steps only** (capacity, flows, fund split) with a torch replica, used to propose directions verified by paired real rollouts. This is plausible but the largest engineering cost, and it is unproven for auction-coupled economies.
5. **Learned world models or a full surrogate**: lowest priority, because the simulator is already cheap and known, the agent counts are beyond demonstrated scale, and the project's learned-target arcs have closed negative.

Critic comparators: the evidence retrieved does not show critic-based MARL outperforming these in the closest domains at this budget, though no study compares them directly at this budget. Decima's input-dependent baseline suggests that a well-posed baseline can do without a critic. The HAPPO result suggests that objective design and information sharing during training also matter (each actor's objective combining own and system cost). A decentralized weight-shared value function remains the fair critic comparator if one is run.

### Gaps
- No primary paper describing a method under the name "G2L" was found despite a targeted search. The closest matches are global-critic architectures in supply-chain papers. The name may be an abbreviation not used in the papers' titles.
- MAPPO applied to logistics was not retrieved in fetched text. RWARE evidence sits in the prior note.
- HAPPO and IMARL numbers were not retrieved (abstract and third-party review only). OR-Gym's original results were not opened; only gym-invmgmt, which extends that line, was.
- Decima's total training iterations and compute, and gym-invmgmt's training sample counts, are not reported in the retrieved text.
- AI Economist's phase-one sample count and value-function design were not visible in the retrieved excerpt.
- No retrieved applied study uses a cooperative multi-agent team of 50-100 agents with a shared team reward on a stateful economy, and none reports transfer from 12 to 42 agents in a production-network setting.
