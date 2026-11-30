# Neural-Surrogate Training and Noisy Transport Optimization at 10 V/m

**Report date:** 30 November 2026  
**Objective:** minimize the mean final motional excitation, summed over three modes, for junction transport under a 10 V/m stochastic stray field.

## Executive summary

The optimization progressed through six distinct generations:

1. A historical cross-entropy-method (CEM) search produced a best 20-seed objective of **1.65423 quanta**.
2. A mean-transformer screen plus common-seed racing found a new basin at **0.192984 quanta** on the search panel and **0.186115 quanta** on 64 fresh seeds. This was an 89.2% fresh-seed reduction from the historical design, but diagnostic analysis showed that the neural network itself ranked the coldest candidates poorly; seed racing made the decisive selection.
3. A five-transformer ensemble with cold-tail, reliability-weighted, incumbent-relative training corrected the ranking failure. Its aggregate selected-candidate Spearman correlation improved from **-0.195 to +0.509**, but four rounds did not beat the 0.192984 incumbent. The remaining bottleneck was proposal quality, not global ranking.
4. A paired multiscale trust-region workflow generated genuinely close candidates, added a local Gaussian-process correction, reserved unbiased controls, and used a 152-to-24-to-8 successive race. Two rounds found **0.098990 quanta** on the 20 search seeds. On 64 entirely fresh seeds, the final design averaged **0.105713 quanta**, compared with **0.207265** for the previous incumbent. It won on 62 of 64 seeds and reduced the fresh mean by **49.0%**, with a bootstrap 95% interval of **42.9-54.0%**.
5. A matched four-way refinement ablation compared the established workflow, automatic trust-region adaptation, a seed-conditioned paired-delta ensemble, and both changes together. The established workflow retained the best fresh arithmetic mean, **0.097040 versus 0.108063** for the incumbent on seeds 212-275, but the paired 95% interval included zero. The seed-delta design had the best fresh median and q90 but not the best mean. Automatic scale expansion and the combined workflow did not generalize.
6. A second matched ablation replaced deterministic uncertainty ranking in the 24 exploration slots with correlated posterior draws from the local Matérn GP. This **localized Thompson** workflow found a 20-seed search value of **0.078390 quanta**. On fresh seeds 340-403 it averaged **0.076907 quanta**, versus **0.098212** for the incoming incumbent and **0.088793** for the otherwise identical deterministic-exploration baseline. The reduction from the incumbent was **21.69%**, with bootstrap 95% interval **15.96-27.70%**, and it won on 57 of 64 seeds. Continuing multi-field replay during late 10 V/m fine-tuning did not help.
7. A quality-diverse, ten-basin discovery run then tested whether a strong basin could be found without inserting the established design or the historical CEM-derived rows. Six discovery rounds reduced the best search objective from 2.780745 to **0.390086 quanta**. A shared 24-seed handoff measured that region at 0.457111. Fixed-covariance local refinement reached **0.210444** on 64 fresh seeds, still worse than the established design at 0.081226. This showed that automatic discovery could recover the general cold region but not its sharp optimum.
8. An adaptive local-CEM refinement was tested fairly from the same three discovered branches. It retained four local elite centers, learned a regularized full covariance, and contracted the trust region after failed rounds. The three fresh means were **0.171991, 0.248658, and 0.551911 quanta**, versus 0.080357 for the established design. The best challenger improved over the earlier 0.210444 result on a separate fresh panel, and contraction directly produced the best branch-0 candidate after a stalled round, but it still did not reproduce the established optimum.

The established best result was not obtained by simply making the neural network larger. The current production workflow preserves the successful statistical components while adding an automatic discovery and localization path:

- a structured transformer ensemble for global ranking;
- losses aligned with cold-tail optimization;
- a local GP on log improvement relative to the incumbent;
- multiscale proposals concentrated near the incumbent;
- localized Thompson draws for a minority exploration arm;
- common-random-number, paired successive racing;
- mandatory fresh-seed confirmation.

The complete fresh validation starts from the original 2,001-row archive, performs six rounds of ten-basin discovery, ranks surviving regions on a shared handoff panel, refines the best three regions independently with adaptive local CEM, and compares all three winners with the established design on 64 untouched seeds. Jobs 324416-324422 completed on 30 November. Discovery reached a search incumbent of 0.549646 quanta. On seeds 1800-1863 the best refined branch averaged 0.243602 quanta, against 0.075516 for the established design. Section 6.9 gives the stage-by-stage result. The established design remains the confirmed result.

The final evidence also shows what should not be added to production by default: automatic expansion after any nominal improvement, wholesale replacement of the mean ensemble by the seed-delta model, and continual lower-field replay after the 10 V/m ranker is already mature.

## 1. Physical and statistical problem

### 1.1 Objective

For a design vector \(x\), a field realization or seed \(s\), and three motional modes, the simulator returns final quanta \(n_{s,m}(x)\). The optimization target is the arithmetic mean total heating

\[
J(x)=\mathbb{E}_s\left[\sum_{m=1}^{3} n_{s,m}(x)\right].
\]

All reported search objectives use a common panel of seeds 0-19. Independent confirmation uses seed panels that do not overlap the search seeds.

### 1.2 Simulation settings

| Setting | Value |
|---|---:|
| Stray-field standard deviation | 10 V/m |
| Transport speed | 7.5 m/s |
| Voltage update interval | 100 ns |
| Heating treatment | accumulated quanta added at the end |
| Search seeds | 0-19 |
| Independent confirmation panels | 84-147, 148-211, 212-275, 340-403, 596-659, 660-723; complete workflow reserves 1800-1863 |

The stray field is a smooth, path-frame random Fourier series with at most two cycles over the trajectory. It is windowed by \(\sin^2(\pi\tau)\), so the field and its slope vanish at both endpoints. Every design evaluated in a race stage uses the same seed panel. This common-random-number construction makes design differences less noisy than comparisons based on independent fields.

### 1.3 Design representation

The joint design contains 20 continuous parameters:

- junction geometry controls;
- the junction crossing coordinate;
- seven path-height controls;
- four free waveform gates.

Projection and admissibility checks enforce transport caps, ordered geometry, a non-folding control polygon, and a monotone waveform.

## 2. Data evolution

The archive grew through active optimization. A row can have no valid seeds, a partial race panel, or all 20 search seeds.

| Archive | Rows | Complete 20-seed rows | Partial rows | Best search mean |
|---|---:|---:|---:|---:|
| Historical CEM | 2,161 | 1,963 | 0 | 1.654230 |
| Mean ranker + racing | 2,609 | 2,027 | 384 at 5 seeds | 0.192984 |
| Ensemble hybrid | 3,057 | 2,091 | 768 at 5 seeds | 0.192984 |
| Multiscale trust pilot | 3,361 | 2,107 | 768 at 5, 256 at 4, 32 at 8 seeds | **0.098990** |
| Refinement baseline | 3,665 | 2,123 | prior partial rows plus 256 at 4 and 32 at 8 seeds | **0.086910** |
| Adaptive trust | 3,665 | 2,123 | same race-panel counts | 0.091180 |
| Seed delta | 3,665 | 2,123 | same race-panel counts | 0.091824 |
| Combined | 3,665 | 2,123 | same race-panel counts | 0.091180 |
| Localized Thompson | 3,665 | 2,123 | same race-panel counts | **0.078390** |
| Multi-field replay | 3,665 | 2,123 | same race-panel counts | 0.086910 |
| Localized Thompson + replay | 3,665 | 2,123 | same race-panel counts | 0.079287 |
| Independent ten-basin discovery | 2,960 | 1,899 | 863 partial | 0.390086 |
| Adaptive local CEM, branch 0 | 2,626 | 1,852 | 576 partial | **0.149794** |
| Adaptive local CEM, branch 1 | 2,624 | 1,850 | 576 partial | 0.248936 |
| Adaptive local CEM, branch 2 | 2,615 | 1,841 | 576 partial | 0.438546 |
| Fresh complete discovery | 2,960 | 1,899 | 863 partial | 0.549646; confirmation in Section 6.9 |

There are 198 historical rows with no valid seed panel. They remain recorded for auditability but are not training targets.

## 3. Surrogate models

### 3.1 Structured transformer encoder

The main encoder is a compact pre-normalized transformer, not a large language-model-style network. It is not a separate alternative to the mean ranker in Section 3.3: the final mean ranker is this encoder followed by the arithmetic-mean/typical-value head and trained with the four-term loss described below. Each member of the five-model ensemble contains its own copy of this encoder.

| Hyperparameter | Value |
|---|---:|
| Embedding dimension | 64 |
| Encoder layers | 2 |
| Attention heads | 4 |
| Feed-forward width | 128 |
| Dropout | 0.1 |

Each scalar design parameter becomes a token with:

- a learned value projection;
- parameter identity;
- position within its structured group;
- a group embedding for junction, trajectory, waveform, or field.

A separate field token contains the field features, and a learned classification token supplies the final shared representation.

Offline comparisons justified keeping this architecture. On one 10 V/m held-out benchmark, the transformer Gaussian-lognormal model obtained Spearman 0.732 and top-10 overlap 0.30, versus 0.626 and 0.20 for the corresponding residual MLP. A later mean-only transformer obtained Spearman 0.710 and top-10 overlap 0.30. However, its predicted-best design had a true value near 464 quanta while the held-out optimum was 2.78. This was the first warning that global rank correlation did not guarantee useful cold-tail extrapolation.

### 3.2 Distribution model: diagnostic only in the final workflow

The probabilistic model predicts:

- the arithmetic mean of each mode;
- a typical or median-like value;
- a unit-mean Gaussian-lognormal ratio distribution describing seed-to-seed variability.

Only complete 20-seed panels train the distributional model after racing begins. This prevents four- or five-seed panels from distorting the inferred noise distribution.

The final optimizer does **not** use this model for candidate ranking, acquisition, race promotion, or incumbent replacement. Those decisions use the dedicated mean-transformer ensemble, the local residual GP, paired simulator results, and—in the ablation only—the seed-delta ensemble. The current search command still fits and saves the distribution model each round for backward-compatible artifacts and diagnostics. It can be disabled in a production-only run without changing the intended acquisition policy and would remove avoidable training overhead.

### 3.3 Mean ranker

The mean ranker shares the structured transformer encoder but uses a simpler arithmetic-mean head. It is trained on complete and partial panels. The final loss combines four terms:

1. **Log arithmetic-mean error** for the three modes.
2. **Log typical-value error** for the three modes.
3. **Cold pairwise ranking loss.** Within each field group, comparisons involving the coldest 30% of designs receive a soft pairwise ordering loss.
4. **Incumbent-relative loss.** The model learns the log improvement of a candidate relative to the current incumbent, not only its absolute value.

For partial panels, the training contribution is weighted by

\[
w_i=\left(\frac{N_{i,\mathrm{valid}}}{N_{\mathrm{panel}}}\right)^1.
\]

Thus a five-of-twenty target has one quarter of the reliability weight of a full panel. The same weights enter the cold-ranking comparisons.

The production mean configuration uses:

- cold quantile 0.30;
- ranking weight 1.0;
- incumbent-reference weight 1.0;
- reliability power 1.0.

### 3.4 Deep ensemble and uncertainty

Five independently trained mean transformers use different initialization, dropout, and replacement-sampled minibatch streams. Their average supplies the exploitation score. Their disagreement supplies an epistemic uncertainty signal.

The ensemble was important for ranking stability and for separating model uncertainty from physical seed variability. Mixture or seed-distribution variance is aleatoric and should not be treated as uncertainty about the surrogate itself.

### 3.5 Local residual Gaussian process

Near a strong incumbent, the final workflow augments the ensemble with a local Matérn GP. The GP is fit to residual log improvement

\[
r(x)=\log_{10}\frac{J(x)}{J(x_*)}
-\log_{10}\frac{\hat J_{\mathrm{NN}}(x)}{\hat J_{\mathrm{NN}}(x_*)},
\]

using up to 256 archived complete designs nearest the incumbent in normalized design space. The corrected mean ranks local candidates, while GP posterior uncertainty is combined with ensemble disagreement for exploration.

This differs from the earlier global Thompson experiment: it operates only near the incumbent and models paired improvement rather than a global absolute residual. In the production refinement policy, the GP posterior is also sampled jointly across each local candidate cloud. Every exploration slot follows one correlated posterior function draw, so the optimizer explores a coherent plausible local landscape instead of independently adding noise to point scores.

## 4. Training procedure

The networks use AdamW with learning rate \(3\times10^{-4}\), weight decay \(10^{-4}\), batch size 128, cosine learning-rate decay, and gradient clipping at 1.0. The split is grouped by design so the same design cannot appear in both training and test sets. The default fractions are 70% training, 15% validation, and 15% test.

### 4.1 Checkpoint lineage: multi-field pretraining followed by 10 V/m specialization

The transformer used by the final optimizer was **not initialized from scratch on the 10 V/m archive**. Its starting mean-ranker checkpoint, `results/surrogate_by_amp_parts/mean_transformer.pt`, was pretrained jointly on design archives at 0.1, 0.2, 0.5, 1, 2, 5, and 10 V/m. This stage learned the shared design representation and field dependence across a much broader dataset.

The subsequent lineage was:

1. multi-field mean-transformer pretraining across seven field amplitudes;
2. four rounds of 10 V/m mean-ranker specialization in `field_cem_improved`;
3. creation of the five-member ensemble by warm-starting every member from that specialized checkpoint, followed by independent 10 V/m training streams in `field_cem_hybrid`;
4. member-by-member warm starts from the hybrid ensemble into the trust pilot and later refinement runs.

The four specialization rounds had already generated data in the new cold basin, but the single ranker had not learned that basin reliably: the 0.192984 winner was predicted near 25.90 quanta and ranked only 57th of 112 attempted candidates. That checkpoint used ranking weight 0.5 and no incumbent-reference term. Ensemble creation cloned its representation, then strengthened cold-tail training with ranking weight 1.0, incumbent-reference weight 1.0, cold quantile 0.30, and partial-panel reliability weighting. The ensemble therefore began from a cold-region-informed representation, but its useful local ranking behavior was learned during the subsequent ensemble training rather than inherited fully formed.

Thus the final five transformers retain multi-field pretraining in their initialization, but their most recent optimization training is dominated by the evolving 10 V/m archive. The later multi-field-replay experiment asks a narrower question: whether continuing to mix lower-field examples into every late-stage 10 V/m update helps. It does **not** compare multi-field pretraining against random initialization. Its failure to improve the final design therefore means continued replay was unnecessary in this mature ranker, not that the original multi-field pretraining was useless.

### 4.2 Round-by-round updates

In the experiments, each search round warm-started from the previous checkpoint. Initial fits requested 40 epochs; later fits used shorter schedules, and validation-based early stopping generally terminated much earlier. The distribution head received an additional frozen-mean shape-training phase.

Late-stage diagnostics showed that refitting on one small new race panel did not consistently improve same-round ordering: representative all-candidate Spearman correlations changed from 0.776 to 0.768 in the trust run, 0.802 to 0.800 in the baseline refinement, and 0.640 to 0.637 in the adaptive run. The local GP was the more responsive round-to-round adapter. This motivates a future update-cadence ablation, but the tested production recipe conservatively retains round-by-round warm starts until a frozen-versus-batched comparison is run.

Two separate tables are maintained after partial racing begins:

- **complete table:** trains the optional diagnostic seed-distribution model;
- **all-valid table:** trains the mean ranker with reliability weighting.

For a streamlined production optimizer, only the all-valid mean-ranker path is required. The complete table remains necessary for deciding which designs are eligible to replace the incumbent, but fitting the distribution network from it is optional.

## Current production workflow and rationale (30 November 2026)

The current workflow is an audit-gated, surrogate-assisted multibasin CEM. It separates broad basin discovery from precise local refinement because the experiments showed that these stages need different exploration geometry. Discovery must preserve separated regions even when their current estimates are mediocre; refinement should instead concentrate simulations and contract around evidence-backed local improvements.

The complete path is

\[
\text{original archive}
\rightarrow \text{ten-basin discovery}
\rightarrow \text{shared handoff panel}
\rightarrow \text{three independent branches}
\rightarrow \text{adaptive local CEM + localized Thompson}
\rightarrow \text{64-seed confirmation}.
\]

The production launcher is `scripts/submit_quality_diversity_workflow.sh`. Its fresh end-to-end validation writes to `outputs/complete_adaptive_cem` and was submitted as jobs 324416-324422.

### Stage 0: uncontaminated starting archive and pretrained ranker

The workflow extracts the 2,001 rows whose origin is `train` from `outputs/cem_10vm/joint.npz`. Historical CEM-enrichment rows and the known established design are not inserted into discovery. This makes the test answer the intended operational question: can the workflow find a strong basin automatically rather than merely preserve a mandatory seed design?

The five-member mean-transformer ensemble is initialized from the seven-field pretrained checkpoint and then specialized on the evolving 10 V/m archive. Multi-field pretraining is retained because it supplies a useful structured representation before the cold 10 V/m region is densely sampled. Continual lower-field replay is omitted because the matched ablation added runtime without improving late local ranking or the final design.

The probabilistic seed-distribution network is still saved for diagnostics, but it does not rank or accept candidates. The primary objective is an arithmetic mean, and the dedicated mean ensemble aligned better with that decision. The seed-conditioned delta network is also omitted from the primary workflow: it exposed robustness information but did not consistently improve fresh arithmetic means.

### Stage 1: six-round quality-diverse discovery

Each discovery round screens 2,000 legal candidates and simulates 160. Ten persistent basins are initialized from 50 gateways selected from the coldest 100 original designs. The ten absolute coldest gateways are retained first; the remaining gateways balance cold rank with normalized distance. This initialization protects both quality and spatial coverage. Pure space-filling proposals were rejected because nearly uniform samples across the full 20-dimensional box spent most of their budget in very hot regions.

The 160 simulations are divided geometrically into:

- 96 basin proposals, combining each basin's elite Gaussian with local incumbent-centered clouds at scales 0.10, 0.20, and 0.40;
- 40 proposals from one wide, full-covariance Gaussian fitted to the gateway support;
- 24 bridge proposals interpolated between different basin centers and then perturbed.

The basin distributions provide CEM-like exploitation: their centers and marginal spreads update from accumulated elites. The wide gateway Gaussian preserves correlations across separated cold regions and allows a basin that is not represented by the current leader to reappear. Bridge proposals test whether good paths lie between discovered regions. Their allocations remain limited because earlier runs showed that local basin proposals produce most improvements; the global and bridge arms are insurance against premature collapse, not the main optimizer.

All ten basins persist through all six rounds. Automatic pruning is disabled because early noisy comparisons previously discarded or failed to recover potentially useful regions. The leading basin receives 30% of the basin-specific budget, while every other basin retains a proposal and promotion floor. This provides controlled exploitation without converting discovery into a single-Gaussian search.

Across all proposal clouds, the hybrid selector reserves:

- 112 candidates for lowest predicted mean;
- 32 for ensemble-disagreement exploration;
- 16 as random controls reserved before model scoring.

NN exploitation receives the majority because it consistently produced the coldest enrichment distribution. Ensemble exploration remains substantial during discovery because the model is still extrapolating across regions. Controls measure enrichment honestly and protect against a misleading surrogate; reserving them before scoring avoids the conditional-control bias found in the early hybrid run.

Simulation uses a 4-to-12-to-20 common-seed race. All 160 designs receive four seeds, 40 survive to twelve cumulative seeds, and 16 survive to all twenty search seeds. This spends little on obviously hot designs while giving close finalists enough paired evidence. Promotion uses the candidate's result relative to the appropriate basin incumbent on the same seeds, so unusually easy or hard field realizations cancel in the comparison.

Search-panel improvements do not automatically become basin incumbents. For every proposal region, the two best apparent challengers are evaluated on twelve new paired seeds. A candidate is eligible only when the upper one-standard-error bound of its paired arithmetic-mean difference is below zero. Auditing two candidates reduces the chance that one noisy search-panel winner blocks a genuinely better runner-up. Separate audit panels are rotated every round.

### Stage 2: shared fresh-seed handoff

After discovery, every audit-eligible regional incumbent is evaluated on the same 24 new seeds. Regions are ranked by this shared arithmetic mean, and the best three advance.

This handoff is necessary because rolling discovery audits use different seed blocks in different rounds. Comparing their audit means directly would confound design quality with panel difficulty. One shared panel produces a fair cross-region ranking. Three branches were chosen as the balance between preserving multimodality and avoiding the dilution that occurred when every region shared a late-stage refinement budget.

Each branch archive contains the original 2,001 designs plus all completed designs from that region. Rejected candidates remain available as training examples, but the eligibility mask prevents them from becoming incumbents or defining the adaptive CEM distribution.

### Stage 3: four-round adaptive local-CEM refinement

Each of the three branches is refined independently for four rounds. A round screens 2,000 candidates and simulates 152. The simulator allocation is 112 NN/GP exploitation candidates, 24 localized-Thompson candidates, and 16 unbiased controls. The search race is 152 designs on four seeds, 24 on eight cumulative seeds, and eight on all twenty seeds. The two best search-panel challengers then receive a fresh twelve-seed paired audit.

The local proposal distribution is now learned rather than fixed:

1. Collect up to 32 complete, audit-eligible elites within six baseline local-standard-deviation units of the incumbent.
2. Retain four quality-diverse elite centers rather than collapsing immediately to one point.
3. Estimate a full covariance in normalized control coordinates with rank weighting.
4. Shrink 25% toward the smooth hand-designed path/waveform correlation so a small elite set cannot create an unstable covariance.
5. Bound covariance eigenvalues before sampling. This allows anisotropic active directions while preventing near-singular collapse or an uncontrolled axis.
6. Draw both a broader adaptive component and tighter mixture components at scales 0.05, 0.10, 0.20, and 0.40.

Multiple centers were added because the earlier single-center refinement could enter the correct general basin yet miss its sharp optimum. A learned covariance follows combinations of controls that improved together, whereas the old fixed correlation only encoded generic smoothness. Shrinkage and eigenvalue limits are essential because only a modest number of audited local elites are available.

The trust multiplier is updated only from audit-eligible incumbent changes. A failed round halves every scale; a successful round multiplies scales by 1.10, subject to a maximum scale of 0.40 and minimum of 0.005. At the initial maximum this success rule effectively holds the region rather than expanding it. The failure rule is the important change: in the refinement-only test, branch 0 stalled, contracted from [0.05, 0.10, 0.20, 0.40] to [0.025, 0.05, 0.10, 0.20], and the next round found its best candidate. This is stricter than the earlier adaptive pilot, which expanded after nominal search-panel improvements that did not generalize.

The mean ensemble supplies the exploitation prior. A local Matérn GP corrects its residual log improvement relative to the incumbent. Thompson exploration samples coherent functions from this local posterior and occupies only 24 of 152 slots. This division follows the empirical evidence: global Thompson sampling was ineffective in 20 dimensions, deterministic exploitation found most final winners, but localized Thompson occasionally found an intermediate stepping stone that opened a better exploitation region.

### Stage 4: blinded final decision

The established design and the three branch winners are evaluated on one common panel of 64 untouched seeds. The primary ranking statistic is the arithmetic mean total quanta, matching the stated objective. Median, q90, standard deviation, maximum, seedwise wins, paired mean differences, and paired bootstrap intervals are reported as robustness diagnostics.

No search value, model prediction, rolling audit, or branch-specific panel is accepted as the final scientific result. A new production design must beat the established design on this common final panel with a paired interval that supports the improvement.

### Seed separation and reproducibility

The complete validation uses search seeds 0-19 and four non-overlapping fresh ranges:

| Decision stage | Seeds | Purpose |
|---|---:|---|
| Discovery audits | 1600-1671 | six independent 12-seed incumbent gates |
| Cross-region handoff | 1680-1703 | one shared 24-seed regional ranking |
| Refinement audits | 1720-1767 | four independent 12-seed gates, shared across branches |
| Final confirmation | 1800-1863 | blinded 64-seed comparison |

Using the same refinement-audit block across branches makes their acceptance evidence comparable, while separating that block from discovery, handoff, and confirmation prevents adaptive reuse. New optimizer random seeds are used for the complete run. The output root is unique, and the launcher refuses to overwrite an existing workflow.

### Design-choice summary

| Choice | Reason retained in production |
|---|---|
| Multi-field-pretrained transformer | Learns structured design features before the scarce cold 10 V/m data are available. |
| Five-member mean ensemble | Improves cold-region ranking and provides epistemic disagreement without confusing it with physical seed variability. |
| Cold 30% ranking and incumbent-relative losses | Global regression is dominated by hot designs; optimization needs local ordering around the incumbent. |
| Ten persistent discovery basins | Preserves widely separated candidate regions and avoids irreversible early collapse. |
| Quality-diverse gateways | Focuses global exploration on plausible cold support while retaining spatial separation. |
| Wide gateway Gaussian and bridges | Provide limited cross-region recovery without wasting a large budget on uniform global samples. |
| NN-majority hybrid allocation | Exploitation had the highest hit rate; exploration and controls remain safeguards rather than the main policy. |
| Common-seed successive racing | Allocates simulator cost adaptively and reduces comparison noise through pairing. |
| Fresh paired incumbent audits | Prevents fixed-search-seed winners and partial-panel luck from steering later rounds. |
| Shared 24-seed handoff | Makes region ranking independent of which rolling audit panel happened to evaluate each region. |
| Three independent refinement branches | Preserves several credible modes while concentrating enough budget for local resolution. |
| Four-center adaptive local CEM | Avoids premature single-point collapse and learns correlated directions from successful local designs. |
| Covariance shrinkage and spectral bounds | Stabilize full-covariance learning from a small, selected local sample. |
| Failure-triggered trust contraction | Directly addresses the observed inability of repeated fixed-scale rounds to improve a sharp optimum. |
| Local GP and minority Thompson arm | Adds responsive Bayesian exploration only where distance is meaningful and data are locally dense. |
| Unbiased controls | Quantifies whether model selection actually enriches the candidate batch. |
| Final 64 untouched seeds | Separates optimization from evaluation and measures both mean performance and tail risk. |
| No continual multi-field replay or primary seed-delta ranker | Both added complexity without improving the tested fresh arithmetic-mean objective. |

## 5. Evolution of the optimization workflow

### 5.1 Historical CEM baseline

The historical archive's best complete design was index 2119 with a search mean of 1.654230 quanta. On fresh seeds 84-147 it averaged 1.720338, with q90 3.518197.

This established a valid starting point but did not use uncertainty-aware screening or partial-panel racing.

### 5.2 Early NN versus Thompson pilot

A small 16-attempt comparison tested deterministic NN ranking against one initial Thompson round followed by NN ranking. Starting from a 2.780745 incumbent, neither policy found an improvement. For optimizer seed 1, the NN finalist was materially better than the Thompson finalist; for optimizer seed 0 they converged to the same poor finalist. The pilot showed no evidence that global Thompson sampling was superior.

The main reasons were:

- too few attempts;
- a weak starting proposal distribution;
- a GP residual model that was too global;
- absolute rather than incumbent-relative targets.

### 5.3 Mean transformer with five-to-twenty-seed racing

The first major improved workflow screened 2,000 designs per round and simulated 112:

\[
112\times5 + 16\times15 = 800
\]

trajectories per round. Every design received five common seeds; 16 candidates were promoted to all 20. Partial panels trained the mean model, while only complete panels could replace the incumbent.

Four rounds evaluated 448 candidate designs and used 3,200 trajectories. The run found index 2539 at **0.192984** search quanta. On fresh seeds 84-147 it averaged **0.186115**, reduced the historical mean by 89.18%, and beat the historical design on all 64 seeds. The paired mean difference was -1.534223 with bootstrap interval [-1.798559, -1.289810].

This was a large optimization success, but it was not primarily a neural-prediction success. The winning design was predicted at 25.90 quanta, ranked only 57th of the 112 selected candidates, and ranked 11th among the 16 promoted candidates. Across the four rounds, aggregate predicted-versus-measured Spearman correlation was -0.195; among complete finalists it was -0.283. Five-seed racing rescued the final winner.

### 5.4 Five-transformer hybrid workflow

The next workflow added:

- five mean-transformer members;
- cold-tail ranking loss;
- incumbent-relative training;
- reliability weighting;
- 80 exploitation, 16 uncertainty, and 16 random-control selections per round.

It retained the same 112-design and 800-trajectory round budget. Ranking improved strongly:

| Metric | Mean-racing workflow | Ensemble hybrid |
|---|---:|---:|
| Aggregate Spearman, all attempted designs | -0.195 | **+0.509** |
| Aggregate Spearman, complete finalists | -0.283 | **+0.403** |

The exploit arm had median 11.13 quanta, versus 46.54 for the conditional random controls. Designs below 2 quanta occurred in 14.4% of exploit attempts versus 4.7% of controls.

Nevertheless, none of 448 new candidates beat the 0.192984 incumbent. The best new complete design was 0.237797. The run demonstrated that ranking had improved, but also showed that ranking alone could not compensate for poor local candidate generation.

Important diagnostic findings were:

- the single local scale 0.4 did not generate any selected design within normalized distance 0.1 of the incumbent;
- the local cloud median was 7.46 quanta, much better than the broad elite median of 28.19, but still far from the incumbent;
- uncertainty selection was better than random but not better than exploitation;
- absolute predictions remained strongly overconfident;
- the controls were selected after exploit and uncertainty points, making them a conditional rather than fully unbiased baseline.

### 5.5 Paired multiscale trust-region workflow

The final pilot addressed the proposal and promotion bottlenecks.

#### Proposal generation

Each round generated 2,000 candidates:

- 75% from incumbent-centered correlated local clouds;
- 25% from the broader elite CEM distribution.

The local scales were 0.05, 0.10, 0.20, and 0.40. Scale-dependent novelty thresholds allowed fine proposals instead of rejecting them under the earlier fixed 0.03 distance rule. The dry run produced selected candidates as close as normalized distance 0.016 from the incumbent.

#### Candidate allocation

The 152 simulated designs were divided into:

- 112 exploitation candidates;
- 24 local uncertainty/Thompson-style candidates;
- 16 random controls.

Controls were reserved before score-based selection, making them an unbiased sample of each legal proposal cloud.

#### Paired successive racing

The per-round budget remained exactly 800 trajectories:

\[
152\times4 + 24\times(8-4) + 8\times(20-8) = 800.
\]

Promotion used the mean paired log difference from the incumbent on identical seeds. The archive therefore contains, per round:

- 128 designs stopped at four seeds;
- 16 designs stopped at eight seeds;
- 8 complete twenty-seed finalists.

#### Results by round

| Round | Winning scale | Policy | Predicted | 20-seed measured | Rank correlation, all | Rank correlation, finalists |
|---|---:|---|---:|---:|---:|---:|
| 1 | 0.10 | exploit | 0.194980 | 0.122957 | 0.819 | 0.857 |
| 2 | 0.05 | exploit | 0.109740 | **0.098990** | 0.768 | 0.881 |

The final winner was only normalized distance 0.053 from the original 0.192984 incumbent. This validates the hypothesis that fine local resolution, not a larger global proposal step, was missing.

The broad elite cloud became inefficient after a strong incumbent was available. Its best complete results were 0.339 in round 1 and 2.299 in round 2, while the fine local clouds produced every competitive finalist.

### 5.6 Seed-conditioned and adaptive-trust ablation

The next experiment started every variant from the 0.098990 incumbent and used the same optimizer seed, two rounds, and 800 trajectories per round. All variants retained the local residual GP and the 152-to-24-to-8 race, isolating the new model and proposal changes as cleanly as possible.

| Variant | Ranker | Proposal scales and local fraction |
|---|---|---|
| Current baseline | five mean transformers + local GP | fixed 0.05, 0.10, 0.20, 0.40; 75% local |
| Adaptive trust | five mean transformers + local GP | 0.03, 0.05, 0.08, 0.12; 90% local; expand/shrink |
| Seed delta | five paired seed-delta transformers + local GP | baseline fixed scales; 75% local |
| Combined | paired seed-delta ensemble + local GP | adaptive fine scales; 90% local |

The seed-delta network reconstructs the 15 Fourier and three amplitude draws associated with each stored seed. A shared design encoder compares candidate and incumbent, and the head predicts the seedwise target

\[
\Delta_s=\log_{10}J_s(x)-\log_{10}J_s(x_*).
\]

All 20 seed responses are predicted together after encoding each design once. The ensemble mean supplies the arithmetic-mean acquisition score and member disagreement supplies epistemic uncertainty.

The adaptive rule expanded every scale by 1.25 after any complete-panel improvement and multiplied scales by 0.70 after a failed round. Both adaptive variants registered nominal improvements in each round, so their scales expanded from [0.03, 0.05, 0.08, 0.12] to [0.0375, 0.0625, 0.10, 0.15]. The fresh confirmation later showed that this success rule was too permissive.

### 5.7 Localized Thompson and multi-field-replay ablation

The next matched experiment retained the fixed multiscale trust region, local residual GP, five-member mean ensemble, proposal budget, and 152-to-24-to-8 race. It crossed two independent changes:

- **localized Thompson:** the 24 exploration slots minimized correlated draws from the local GP posterior rather than a deterministic uncertainty score;
- **continued multi-field replay:** late mean-ranker updates mixed the lower-field archives with the 10 V/m archive while reserving half of each epoch for 10 V/m.

This produced four comparable workflows: the existing deterministic baseline, localized Thompson alone, replay alone, and both changes together. Localized Thompson found a useful stepping-stone candidate in round 1: the exploration arm measured **0.092435**, narrowly better than the exploitation arm's 0.092710, and became the next incumbent. Exploitation around that new center then found **0.078390** in round 2. In the combined run, a Thompson exploration candidate directly produced the final **0.079287** design.

Replay alone selected exactly the same final design as the no-replay baseline. Its all-candidate rank correlations were 0.828 and 0.781, versus 0.838 and 0.800 for the baseline. This does not invalidate the original multi-field pretraining; it shows that repeatedly injecting lower-field data after extensive 10 V/m specialization did not improve this already mature local ranker.

#### Proposal-cloud interpretation

The implementation never fitted a learned Gaussian-mixture model. The historical CEM elite proposal was one diagonal multivariate Gaussian centered on the best 16 complete designs. A correlated local proposal was one full-covariance multivariate Gaussian centered on the incumbent. The final multiscale pool combines one elite Gaussian with four local Gaussians at scales 0.05, 0.10, 0.20, and 0.40. Thus the aggregate candidate pool is *mixture-like*—five manually allocated Gaussian components—but it is not an estimated GMM with learned component weights, centers, or covariances. Projection, clipping, admissibility rejection, and novelty filtering further mean the accepted clouds are truncated and transformed rather than exact unconstrained Gaussians.

## 6. Final results

### 6.1 Search-panel progression

| Stage | Search mean quanta | Relative reduction from previous accepted incumbent |
|---|---:|---:|
| Historical CEM | 1.654230 | - |
| Mean ranker + racing | 0.192984 | 88.3% |
| Ensemble hybrid | 0.192984 | 0% |
| Trust pilot, round 1 | 0.122957 | 36.3% |
| Trust pilot, round 2 | 0.098990 | 19.5% |
| Localized Thompson, round 1 | 0.092435 | 6.6% |
| Localized Thompson, round 2 | **0.078390** | 15.2% |

Relative to the historical search design, the best search objective is 95.3% lower.

### 6.2 Trust-pilot fresh-seed confirmation

The trust-pilot paired confirmation used seeds 148-211, which overlap neither the 0-19 search panel nor the earlier 84-147 confirmation panel.

| Metric on 64 fresh seeds | Previous incumbent | Final trust design |
|---|---:|---:|
| Mean | 0.207265 | **0.105713** |
| Median | 0.160368 | **0.085566** |
| q90 | 0.364208 | **0.163613** |
| Maximum | 1.211561 | **0.391577** |

Additional paired statistics:

- final design won on **62 of 64** seeds;
- paired mean difference: **-0.101552 quanta**;
- paired bootstrap 95% interval: **[-0.134585, -0.074923]**;
- relative mean reduction: **48.996%**;
- bootstrap 95% interval for relative reduction: **[42.892%, 54.014%]**.

The search estimate of 0.098990 was slightly optimistic relative to the fresh mean of 0.105713, but the discrepancy was small compared with the achieved improvement.

### 6.3 Refinement-ablation search results

Every variant found at least one complete design below the starting 20-seed incumbent, but the established workflow produced the lowest complete search objective.

| Workflow | Best complete search mean | Search reduction from 0.098990 | Complete new designs below incumbent |
|---|---:|---:|---:|
| Current baseline | **0.086910** | **12.20%** | 5 |
| Adaptive trust | 0.091180 | 7.89% | 5 |
| Seed delta | 0.091824 | 7.24% | 4 |
| Combined | 0.091180 | 7.89% | 5 |

The baseline all-candidate rank correlations were 0.838 and 0.800 in rounds 1 and 2. Seed delta obtained 0.849 and 0.760, so it did not produce a consistent ranking improvement. The adaptive and combined runs selected the same final design. In every variant, the winning complete candidate came from exploitation at the smallest available local scale.

### 6.4 Refinement-ablation fresh confirmation

The independent comparison used common fresh seeds 212-275. The table distinguishes the stated arithmetic-mean objective from robustness summaries.

| Workflow | Fresh mean | Median | q90 | Maximum | Seeds won vs incumbent |
|---|---:|---:|---:|---:|---:|
| Starting incumbent | 0.108063 | 0.082476 | 0.128707 | 0.859369 | - |
| Current baseline | **0.097040** | 0.079489 | 0.134584 | **0.562660** | 31/64 |
| Adaptive trust | 0.109790 | 0.087813 | 0.144211 | 0.700517 | 21/64 |
| Seed delta | 0.101683 | **0.074192** | **0.114763** | 0.729310 | **39/64** |
| Combined | 0.109790 | 0.087813 | 0.144211 | 0.700517 | 21/64 |

The baseline point estimate reduced the fresh mean by 10.20%, but its relative bootstrap 95% interval was [-7.01%, 27.28%]. Seed delta reduced the fresh mean by 5.90%, with interval [-1.45%, 11.12%]. Adaptive and combined were 1.60% worse at the point estimate. Every interval included zero, so none of the refinement candidates is a statistically secure replacement for the incumbent.

The objectives expose a real tradeoff. The baseline was best for the arithmetic mean and maximum because it reduced a few severe events, despite winning on only 31 seeds. Seed delta won on 39 seeds and was best at the median and q90, but a few larger events kept its arithmetic mean above the baseline. If the scientific objective changes from expected heating to typical or upper-quantile performance, seed delta becomes more attractive; under the stated arithmetic-mean objective, the baseline remains preferred.

### 6.5 Localized-Thompson and replay confirmation

The final matched confirmation used seeds 340-403. These seeds were not used for search, ranker fitting, local-GP fitting, or candidate promotion.

| Workflow | Fresh mean | Median | q90 | Maximum | Seeds won vs incumbent |
|---|---:|---:|---:|---:|---:|
| Incoming incumbent | 0.098212 | 0.080762 | 0.139215 | 0.428710 | - |
| Deterministic baseline | 0.088793 | 0.076785 | 0.114877 | 0.404427 | 37/64 |
| **Localized Thompson** | **0.076907** | 0.068343 | **0.092293** | 0.415058 | 57/64 |
| Multi-field replay | 0.088793 | 0.076785 | 0.114877 | 0.404427 | 37/64 |
| Thompson + replay | 0.080263 | **0.067127** | 0.104405 | **0.366883** | **59/64** |

Localized Thompson reduced the fresh mean by **21.69%** relative to the incumbent, with bootstrap 95% interval **[15.96%, 27.70%]**. It also beat the deterministic baseline by **0.011887 quanta** on average and won their paired comparison on 50 of 64 seeds; the paired 95% interval for the mean difference was **[-0.016047, -0.007949]**. The combined workflow's fresh mean was 0.003356 above localized Thompson alone, but that difference was not significant. Under the stated arithmetic-mean objective, localized Thompson alone is therefore the preferred workflow; under a robustness objective, the combined design's lower median and maximum are worth retaining as a secondary candidate.

### 6.6 Final design figures

![Final optimized design](../outputs/ablation_local_thompson/best_design.png)

![Final optimized transport path](../outputs/ablation_local_thompson/best_path.png)

### 6.7 Independent multibasin discovery and fixed-refinement confirmation

The first complete automatic-discovery test excluded historical CEM-derived rows and the established design. Six rounds moved the best search incumbent from 2.780745 to 0.390086. On the shared 24-seed handoff panel, that region measured 0.457111 and ranked first. Fixed-covariance local refinement then produced three challengers.

| Design | Fresh mean | q90 | Paired mean disadvantage vs established |
|---|---:|---:|---:|
| Established | **0.081226** | **0.108561** | - |
| Best fixed-refinement challenger | 0.210444 | 0.378280 | +0.129218 |
| Challenger 1 | 0.869247 | 1.577831 | +0.788021 |
| Challenger 2 | 0.599097 | 1.456829 | +0.517871 |

The best challenger's paired 95% interval for the mean disadvantage was [0.089997, 0.173900]. The run therefore established automatic basin recovery, not replacement of the established design.

### 6.8 Adaptive local-CEM refinement confirmation

The adaptive-CEM comparison reused exactly the same three handoff branches to isolate refinement. It doubled the refinement horizon to four rounds, fitted a four-center regularized covariance from audit-eligible local elites, and contracted scales after a failed round.

| Design | Fresh mean | Median | q90 | Maximum |
|---|---:|---:|---:|---:|
| Established | **0.080357** | **0.068692** | **0.112521** | **0.339951** |
| Adaptive branch 0 | 0.171991 | 0.127535 | 0.299506 | 0.683285 |
| Adaptive branch 1 | 0.248658 | 0.145487 | 0.428427 | 1.582941 |
| Adaptive branch 2 | 0.551911 | 0.300512 | 1.401274 | 3.382771 |

The best adaptive challenger improved over the earlier 0.210444 point estimate and had lower q90 and maximum, although the two workflow confirmations used different fresh panels and are not a paired comparison. Against the established design on its own common panel, branch 0 was worse by 0.091634 quanta with paired 95% interval [0.064939, 0.121825] and won only 2 of 64 seeds.

### 6.9 Fresh complete-workflow validation

Jobs 324416-324422 are an independent end-to-end replicate. They use new optimizer seeds and disjoint audit, handoff, refinement, and confirmation panels. The archive begins with the 2,001 original `train` rows. Historical CEM enrichment and the established design are excluded. Every stage finished on 30 November. The blinded comparison uses seeds 1800-1863 and is stored in `outputs/complete_adaptive_cem/confirmation/summary.json`.

#### Discovery

Six rounds, job 324416, ran for 2h32m11s. Each round screened 2,000 candidates and simulated 160 with a 4-to-12-to-20 race. The search incumbent moved as follows and then stayed at the round-3 value:

| Discovery round | Best search mean (quanta) |
|---|---:|
| 1 | 2.780745 |
| 2 | 1.269920 |
| 3-6 | **0.549646** |

The saved incumbent comes from basin 0. Later rounds did not replace it. This search value is higher than the 0.390086 incumbent of the earlier ten-basin run in Section 6.7.

#### Shared handoff

Job 324417 re-evaluated the audit-eligible regional incumbents on one shared panel of 24 seeds, 1680-1703, in 6m22s. Ranking by that panel, rather than by the search mean, changed which region led. Basin 3 had a worse search mean than basin 0 and a better handoff mean. The best three regions became the refinement branches:

| Branch | Region | Search mean | Handoff mean | Handoff q90 |
|---|---|---:|---:|---:|
| 0 | basin 3 | 0.659656 | **0.552710** | 0.906396 |
| 1 | basin 0 | **0.549646** | 0.633437 | 0.790946 |
| 2 | basin 9 | 1.976560 | 1.254378 | 2.520983 |

#### Adaptive refinement

Each branch ran four CEM rounds because `--iterations 4` was reached. A round without an audit-eligible improvement shrank the trust multiplier and continued. The search-panel incumbent after each round was:

| Round | Branch 0 | Branch 1 | Branch 2 |
|---|---:|---:|---:|
| 1 | 0.273730 | 0.370758 | 1.065710 |
| 2 | 0.273730 | 0.370758 | 0.551666 |
| 3 | 0.273730 | **0.369573** | 0.551666 |
| 4 | **0.212516** | 0.369573 | **0.347992** |

Branch 0 made its only late gain on round 4, after the trust multiplier had contracted from 1 to 0.25. Branch 1 changed by 0.001185 on round 3 and was unchanged on round 4. Branch 2 improved on rounds 2 and 4. Wall times were 1h24m55s, 1h26m36s, and 1h22m57s. All three finalists remain above the 0.192984 incumbent from which trust-pilot round 1 in Section 6.1 made its 36.3% step.

#### Fresh confirmation

Job 324422 compared the established design with the three eligible branch winners on 64 shared seeds. It finished in 4m14s.

| Design | Fresh mean | Median | q90 | Maximum | Seeds won vs established | Paired disadvantage | 95% interval |
|---|---:|---:|---:|---:|---:|---:|---|
| Established | **0.075516** | **0.069234** | **0.098478** | **0.172145** | - | - | - |
| Branch 0 | 0.243602 | 0.137218 | 0.540239 | 1.502937 | 4/64 | +0.168086 | [0.110497, 0.236689] |
| Branch 1 | 0.401153 | 0.266849 | 0.887632 | 1.653884 | 1/64 | +0.325637 | [0.242340, 0.421817] |
| Branch 2 | 0.313719 | 0.183003 | 0.649152 | 1.602462 | 0/64 | +0.238203 | [0.169277, 0.317494] |

Branch 0 is the best automatic challenger on the fresh mean, the median, q90, and the maximum. Its paired 95% interval lies entirely above zero, so the disadvantage relative to the established design is resolved on this panel. The search means 0.212516, 0.369573, and 0.347992 became fresh means 0.243602, 0.401153, and 0.313719. Branch 2 is the only case in which the fresh panel was kinder than the search panel.

This replicate does not recover the Section 6.1 improvement. Trust-pilot round 1 started at 0.192984, already inside the sharp basin, and reached 0.122957 in one local step. The best handoff incumbent available here was 0.552710. Four rounds of adaptive local CEM moved branch 0 from that neighborhood to a fresh mean of 0.243602, still 0.168086 quanta above the established design. The same conclusion as Section 6.8 holds on a fully independent discovery: automatic search finds a cold region, and local refinement improves it, while the sharp optimum remains with the established design.

## 7. What worked

### 7.1 Common random numbers and racing

The most consistently useful idea was to evaluate candidates on shared noise seeds and allocate additional seeds only to promising designs. The first major winner was found despite an incorrect NN ranking because the simulator, not the surrogate, made the final decision.

### 7.2 Separating mean ranking from distribution modeling

The optimization target is an arithmetic mean. A dedicated mean model was more appropriate for ranking than forcing the full probabilistic head to serve both ranking and seed-distribution calibration. Keeping the distribution model on complete panels protected its statistical interpretation.

### 7.3 Cold-tail and incumbent-relative training

Global regression was dominated by the enormous range of hot designs. Explicitly training for cold pairwise ordering and relative improvement changed the live ranking from negative to positive.

### 7.4 Deep-ensemble disagreement

Independent models supplied a legitimate epistemic signal and improved ranking stability. The ensemble was especially valuable as an input to the local residual model, although pure uncertainty selection was not the best exploitation strategy.

### 7.5 Multiscale local proposals

This was the decisive proposal improvement. The first trust winner came from scale 0.10 and the final winner from scale 0.05. A fixed 0.4 local scale could not resolve this basin.

### 7.6 Local GP correction

The trust-pilot winner was predicted at 0.109740 and measured at 0.098990. This is far better local calibration than the earlier winner predicted at 25.90 and measured at 0.193. Restricting the GP to the local trust region and modeling log improvement made the Bayesian component useful.

### 7.7 Paired promotion against the incumbent

Ranking candidates by their paired seedwise difference from the incumbent reduced the influence of difficult or easy seed panels. It also aligned the race directly with the decision being made: whether a design should replace the incumbent.

### 7.8 Independent confirmation

Fresh, paired seeds were essential. Search-panel improvements were never accepted as the final scientific result without a non-overlapping 64-seed comparison.

### 7.9 Fixed multiscale refinement remained competitive

The fixed-scale ensemble-plus-GP workflow produced the best search and fresh arithmetic means in the adaptive-trust/seed-delta ablation. It remained well calibrated locally: its round-2 winner was predicted at 0.08548 and measured at 0.08691 on the complete search panel. The later Thompson test retained this fixed proposal geometry.

### 7.10 Seed conditioning exposed robustness information

The paired seed-delta model did not improve the primary mean objective, but its selected design had the best fresh median, q90, and seedwise win count. Reconstructing the noise draw therefore carried useful information that is hidden by a seed-averaged target. This supports using the model as a robustness score or tie-breaker while more diverse seed-conditioned training data are collected.

### 7.11 Localized Thompson exploration

Localized Thompson sampling was useful because it changed *where* the minority exploration budget looked without replacing the mean ensemble's exploitation ranking. A coherent GP posterior draw found a round-1 stepping stone that deterministic exploitation narrowly missed; the next round then exploited around the improved center. This is the successful Bayesian-optimization role in the final workflow: local, incumbent-relative, correlated exploration inside a well-defined trust region.

### 7.12 Persistent multibasin discovery and shared handoff

The ten-basin run found a 0.390086 search candidate without inserting the established design and retained a 0.457111 mean on a shared 24-seed handoff panel. This is much worse than the established optimum, but it demonstrated genuine automatic recovery of a useful cold region. Keeping all basins alive prevented early model error from becoming irreversible. The shared handoff was equally important: it separated cross-region comparison from the rotating audit panels used during discovery.

### 7.13 Learned local covariance and contraction after failure

Adaptive local CEM improved every one of the three fixed discovery branches. Branch 0 stalled at 0.193746, causing its scales to halve; the contracted next round found 0.149794 on the search panel and 0.171991 on 64 fresh seeds. Branch 1 improved from 1.304979 to 0.248936 on the search panel, including one Thompson-selected stepping stone, while branch 2 improved monotonically from 1.527751 to 0.438546. Most accepted steps still came from NN/GP exploitation, showing that learned proposal geometry complemented rather than replaced the ranker.

## 8. What did not work, or was insufficient

### 8.1 Absolute transformer prediction in the cold tail

The original mean transformer had respectable held-out Spearman correlation but failed badly near the optimum. Global validation metrics concealed this extrapolation error. The network was useful as a coarse filter, but its absolute outputs were not initially trustworthy.

### 8.2 Global Thompson sampling

The early Thompson pilot did not outperform deterministic NN selection and did not beat its starting incumbent. A global GP in the full 20-dimensional space was too diffuse. Thompson-style exploration became useful only after localization and incumbent-relative residual modeling.

### 8.3 A single local scale

Scale 0.4 was still too large near a 0.2-quanta incumbent. It generated better candidates than the broad cloud but missed the narrow fine-scale improvements eventually found at scales 0.10 and 0.05.

### 8.4 Equal broad/local simulation allocation near convergence

The 50/50 split was reasonable while finding a new basin, and the 0.193 winner originally came from the broad elite cloud. After that basin was established, the broad cloud became inefficient. The trust pilot's 75% local allocation was better, and the round-2 results suggest an even larger local fraction may be justified near the final incumbent.

### 8.5 Pure uncertainty selection

Uncertainty-selected candidates were generally better than random candidates but did not beat exploitation. Exploration should remain a minority of the budget. The exploit arm found both trust-region winners.

### 8.6 Conditional controls

In the first ensemble hybrid run, random controls were chosen after exploit and uncertainty points were removed. This was useful operationally but overstated enrichment. Reserving controls before scoring fixed the evaluation design.

### 8.7 More global rounds without changing proposals

Four hybrid rounds improved prediction diagnostics but not the incumbent. Once proposal quality became the bottleneck, retraining the same model and repeating the same cloud could not create the missing fine-scale designs.

### 8.8 Automatic expansion after any nominal success

The adaptive rule expanded after both rounds because the 20-seed incumbent improved. Nevertheless, its fresh mean was slightly worse than the starting incumbent. At this resolution, a small complete-panel improvement is not strong enough evidence to expand the region. Adaptation should require repeated success or a paired confidence threshold, and should otherwise hold or shrink.

### 8.9 Seed delta as a drop-in primary ranker

Seed delta did not consistently improve rank correlation and did not beat the established workflow on the arithmetic mean. Only 20 distinct noise-feature vectors occur in the search archive, so the model can learn the fixed panel without learning a response that transfers broadly to new fields. It should not replace the mean ensemble until trained on more diverse seeds.

### 8.10 Combining two individually plausible changes

The combined workflow selected exactly the same final design as adaptive trust and inherited its fresh result. There was no additive benefit. Proposal geometry dominated the model change in the fine-scale adaptive clouds.

### 8.11 Four-seed screening near the noise floor

The adaptive clouds produced many apparently sub-incumbent four-seed designs, but few survived complete promotion and the selected improvement did not transfer. As candidate differences shrink, the first race stage becomes too noisy. More seeds should be assigned before aggressive promotion.

### 8.12 Continual multi-field replay during local refinement

Multi-field replay alone reproduced the deterministic baseline design exactly, slightly reduced live rank correlations, and added training time. Combined with Thompson sampling, it produced a good design but did not significantly beat Thompson alone. The useful transfer occurred during the original seven-field pretraining; continual lower-field mixing is not justified once the 10 V/m ranker and local GP are specialized in the cold basin.

### 8.13 A mandatory hybrid-only stage

The historical hybrid phase was diagnostically valuable: it proved that the ensemble fixed ranking while proposals remained the bottleneck. It is not a required production phase. For a new run, create the ensemble at the start of 10 V/m specialization, use broad-plus-local basin discovery, and switch directly to multiscale trust-region refinement with local-GP Thompson exploration after a credible basin is found.

### 8.14 Neural fine-tuning after every small local batch

Warm-started round-by-round fine-tuning did not consistently improve ranking correlation on the newly sampled candidates. Small race panels are highly correlated and contribute little independent information. Updating the local GP each round is cheap and responsive; the neural ensemble should be fine-tuned less frequently on accumulated data or when diagnostics show genuine drift.

### 8.15 Uniform global space filling

Uniform or Latin-hypercube proposals across the full legal box were too far from the sparse cold support. They provided geometric coverage but almost no competitive transport designs. The production discovery therefore uses a wide Gaussian fitted to quality-diverse cold gateways, which remains broad while respecting correlations already observed in plausible designs.

### 8.16 Automatic basin recovery is still incomplete

The multibasin workflow located a strong region and adaptive CEM improved it, but the best adaptive challenger averaged 0.171991 on fresh seeds versus 0.080357 for the established design. Its q90 was 0.299506 versus 0.112521. The remaining problem is not simply noise in the final comparison: the paired 95% interval for its mean disadvantage was [0.064939, 0.121825]. Automatic discovery currently finds the correct general neighborhood more reliably than it resolves the exceptionally sharp optimum within that neighborhood.

## 9. Computational performance

All principal searches ran on 16 CPU tasks with 96 GB allocated memory.

| Job | Rounds | Trajectories | Runtime | Outcome |
|---|---:|---:|---:|---|
| Mean ranker + racing, job 25141 | 4 | 3,200 | 57m29s | 1.654 to 0.193 |
| Ensemble hybrid, job 50768 | 4 | 3,200 | 1h05m34s | ranking improved; incumbent unchanged |
| Trust pilot, job 53742 | 2 | 1,600 | 38m43s | 0.193 to 0.099 |
| Fresh confirmation, job 54789 | 64 seeds x 2 designs | 128 | 2m11s | confirmed 49.0% reduction |
| Refinement baseline, job 80371 | 2 | 1,600 | 38m58s | search mean 0.08691 |
| Adaptive trust, job 80372 | 2 | 1,600 | 38m57s | search improved; fresh mean did not |
| Seed delta, job 80373 | 2 | 1,600 | 40m39s | best fresh median and q90 |
| Combined, job 80374 | 2 | 1,600 | 40m33s | no benefit over adaptive |
| Ablation confirmation, job 105656 | 64 seeds x 5 labels | 320 requested | 4m45s | no refinement significant at 95% |
| Localized Thompson, job 123006 | 2 | 1,600 | 38m40s | search mean 0.07839 |
| Multi-field replay, job 123008 | 2 | 1,600 | 45m36s | identical design to baseline |
| Thompson + replay, job 123011 | 2 | 1,600 | 44m55s | search mean 0.07929 |
| Final confirmation, job 123016 | 64 seeds x 5 labels | 320 requested | 4m10s | Thompson confirmed at 0.07691 |
| Ten-basin discovery, job 257675 | 6 | 6 x 160 candidates with racing | 2h35m58s | automatically found 0.39009 basin incumbent |
| Shared handoff, job 257677 | 24 seeds x accepted regions | region comparison | 6m18s | leading region measured 0.45711 |
| Fixed local refinements, jobs 257679-257681 | 2 each | 3 independent branches | 2h03m24s total | best final fresh mean 0.21044 |
| Adaptive local CEM, jobs 287255/287273/287275 | 4 each | 3 independent branches | 4h14m16s total | best final fresh mean 0.17199 |
| Adaptive-CEM confirmation, job 287278 | 64 seeds x 4 labels | 256 requested | 4m31s | established design remained best at 0.08036 |
| Fresh complete discovery, job 324416 | 6 | 6 x 160 candidates with racing | 2h32m11s | search incumbent 0.549646 |
| Fresh complete handoff, job 324417 | 24 seeds x accepted regions | region comparison | 6m22s | leading region measured 0.552710 |
| Fresh complete refinements, jobs 324419-324421 | 4 each | 3 independent branches | 4h14m28s total | best search mean 0.212516 |
| Fresh complete confirmation, job 324422 | 64 seeds x 4 labels | 256 requested | 4m14s | established design remained best at 0.075516 |

Vectorizing all 20 seed responses after one design encoding kept seed-delta overhead small: its jobs were only about two minutes slower than the corresponding mean-ensemble jobs. Simulation remains the dominant cost. Duplicate finalists were evaluated only once in confirmation.

## 10. Limitations

1. The adaptive/seed-delta ablation isolates those two changes, but local GP correction and three-stage racing remain bundled in every arm.
2. Each refinement ablation used one optimizer seed. Repetition is necessary to quantify optimizer-to-optimizer variability and the probability of improvement at this late stage.
3. The search objective uses 20 fixed seeds. Both refinement point improvements lost strength on the 64-seed panel, demonstrating residual selection bias.
4. The seed-delta model has only 20 distinct Fourier/amplitude feature vectors repeated across archived designs. This is enough to model the search panel but not enough to establish transfer to arbitrary fresh noise realizations.
5. Validation splits are design-grouped but not held out by optimization round or seed family. Round- and seed-held-out evaluation would better measure on-policy distribution shift.
6. The arithmetic mean is sensitive to rare severe events. Sixty-four fresh seeds still leave wide intervals near a 0.1-quanta incumbent.
7. The physical conclusions are conditional on the simulator, 10 V/m noise model, 7.5 m/s speed, 100 ns voltage update, and end-of-transport heating treatment.
8. The localized-Thompson comparison used one optimizer seed and one 64-seed confirmation panel. Its paired fresh improvement is statistically clear for that run, but optimizer-to-optimizer repeatability has not yet been measured.
9. The adaptive-CEM comparison reused branches selected by the earlier discovery run. It isolates refinement quality but is not a complete independent discovery-to-confirmation replicate.
10. The earlier fixed-covariance and adaptive-CEM confirmations used different 64-seed panels. Their point estimates are informative but are not a paired algorithm comparison.
11. Full-covariance CEM fitting uses a small, audit-selected elite set and therefore requires shrinkage and eigenvalue limits. Repeated saturation at a spectral limit should be treated as an active-subspace diagnostic, not proof that the bound is optimal.
12. The 30 November end-to-end replicate in Section 6.9 uses one optimizer seed and one 64-seed panel. Its paired disadvantage for the best automatic branch is resolved on that panel, but it does not by itself measure how often independent discovery reaches the sharp basin.

## 11. Implemented production workflow

The recommendation is now implemented rather than hypothetical. Operationally:

1. Extract only original `train` rows; do not seed discovery with historical CEM winners.
2. Run six rounds with ten persistent basins, 50 quality-diverse gateways, a 25% wide-gateway arm, a 15% bridge arm, and no basin pruning.
3. Use a 160-to-40-to-16 race on 4, 12, and 20 seeds, followed by twelve fresh audit seeds for the two best apparent improvements per region.
4. Re-rank all accepted regions on one shared 24-seed handoff panel and keep the best three.
5. Refine each branch independently for four rounds with the four-center adaptive local CEM, covariance shrinkage, failure-triggered scale contraction, ensemble-plus-GP exploitation, and a minority localized-Thompson arm.
6. Use a 152-to-24-to-8 race on 4, 8, and 20 seeds, followed by a fresh twelve-seed audit of the top two challengers.
7. Compare the established design and all three winners on 64 untouched common seeds.

The simulator and paired fresh panels remain the decision authority. NN magnitude is never sufficient for incumbent replacement. The primary objective remains the arithmetic mean; tail statistics are reported and may motivate retaining a secondary robustness design, but they do not silently change the optimization target.

The full rationale and exact allocations are given in **Current production workflow and rationale (30 November 2026)** above. The executable specification is `scripts/submit_quality_diversity_workflow.sh`.

## 12. Recommended next experiments

1. **Interpret the completed end-to-end replicate:** Section 6.9 places the best automatic branch 0.168086 quanta above the established design on seeds 1800-1863. The next comparison is why that independent discovery stopped at a 0.552710 handoff incumbent while the earlier discovered branches, refined with the same adaptive CEM, reached a fresh mean of 0.171991.
2. **Optimizer repeatability:** repeat the complete workflow for additional proposal/training random seeds. One successful chain does not estimate the probability of discovering the narrow established basin.
3. **Matched proposal ablation:** from identical discovered branches, compare fixed correlation, learned covariance, and learned covariance plus multiple centers on the same final seed panel. The current before/after confirmations used different fresh panels.
4. **Promotion reliability:** compare the 152-to-24-to-8 race with a 128-to-28-to-8 race on 4, 12, and 20 cumulative seeds. The latter spends more paired evidence on close decisions at the same trajectory budget.
5. **Active-subspace diagnostic:** use symmetric paired perturbations around the established and automatically found winners to estimate basin curvature and identify whether the covariance repeatedly saturates along a small set of control combinations.
6. **Robust multi-objective scoring:** use seed delta only to break near-ties by predicted q90 or probability of beating the incumbent, retaining arithmetic mean as the primary objective.
7. **Seed diversity:** collect a modest local training panel on additional noise seeds so seed-held-out validation measures genuine transfer rather than memorization of seeds 0-19.
8. **Neural update cadence:** compare a frozen ensemble with every-round and accumulated-batch fine-tuning while holding proposals, GP updates, and seed panels fixed.
9. **Parameterization check:** if repeated contracted rounds stop improving, change or expand the path/waveform basis rather than increasing neural-network size.

## 13. Reproducibility and artifacts

- Final design figure: `outputs/ablation_local_thompson/best_design.png`
- Final path figure: `outputs/ablation_local_thompson/best_path.png`
- Final localized-Thompson archive: `outputs/ablation_local_thompson/joint.npz`
- Localized-Thompson per-attempt audit: `outputs/ablation_local_thompson/attempts.csv`
- Localized-Thompson round enrichment: `outputs/ablation_local_thompson/enrichment_1.json` and `enrichment_2.json`
- Final fresh confirmation summary: `outputs/ablation_local_ts_multifield_confirmation/summary.json`
- Final fresh per-seed data: `outputs/ablation_local_ts_multifield_confirmation/confirmation.npz`
- Historical trust archive: `outputs/field_cem_trust_pilot/joint.npz`
- Historical trust confirmation: `outputs/field_cem_trust_pilot/confirmation_fresh_148_211/summary.json`
- Refinement baseline archive: `outputs/ablation_trust_baseline/joint.npz`
- Adaptive-trust archive: `outputs/ablation_adaptive_trust/joint.npz`
- Seed-delta archive: `outputs/ablation_seed_delta/joint.npz`
- Combined archive: `outputs/ablation_seed_delta_adaptive/joint.npz`
- Ablation fresh summary: `outputs/ablation_delta_trust_confirmation/summary.json`
- Ablation fresh per-seed data: `outputs/ablation_delta_trust_confirmation/confirmation.npz`
- Multi-field replay archive: `outputs/ablation_multifield_replay/joint.npz`
- Thompson plus replay archive: `outputs/ablation_local_ts_multifield/joint.npz`
- Independent ten-basin discovery archive: `outputs/gateway_gaussian/discovery/joint.npz`
- Discovery handoff summary: `outputs/gateway_gaussian/handoff/summary.json`
- Fixed-refinement confirmation: `outputs/gateway_gaussian/confirmation/summary.json`
- Adaptive local-CEM archives: `outputs/adaptive_local_cem/refine_0/joint.npz`, `refine_1/joint.npz`, and `refine_2/joint.npz`
- Adaptive local-CEM confirmation: `outputs/adaptive_local_cem/confirmation/summary.json`
- Fresh complete workflow root: `outputs/complete_adaptive_cem`
- Fresh complete confirmation: `outputs/complete_adaptive_cem/confirmation/summary.json`
- Training and workflow implementation:
  - `ion_npe/surrogate/model.py`
  - `ion_npe/surrogate/factorized.py`
  - `ion_npe/surrogate/train.py`
  - `ion_npe/surrogate/acquisition.py`
  - `ion_npe/surrogate/delta.py`
  - `ion_npe/surrogate/search.py`
  - `scripts/submit_delta_trust_ablation.sh`
  - `scripts/confirm_delta_trust_ablation.sbatch`
  - `scripts/submit_local_ts_multifield.sh`
  - `scripts/confirm_local_ts_multifield.sbatch`
  - `scripts/submit_multibasin_discovery.sh`
  - `scripts/submit_adaptive_local_cem.sh`
  - `scripts/submit_quality_diversity_workflow.sh`
  - `scripts/handoff_quality_diversity.sbatch`
  - `scripts/prepare_quality_diversity.sbatch`
  - `scripts/confirm_quality_diversity.sbatch`

The implementation was checked with the earlier focused and surrounding regression suite plus seed-delta, acquisition, exact noise-reconstruction, localized-Thompson, replay, multibasin, shared-handoff, rolling-audit, and adaptive local-CEM tests. The complete repository suite passed **113 tests with one skip** after the local-CEM implementation. A real-archive dry run fitted four eligible centers, learned a bounded anisotropic covariance, and generated admissible candidates at every production scale. The integrated complete-workflow scripts passed shell syntax and focused handoff/branch/refinement tests.

## Conclusion

The project moved from a 1.72-quanta fresh baseline to an established **0.0769-quanta** localized-Thompson design. The most important lesson is that surrogate optimization under heavy stochastic noise is a workflow problem, not only an architecture problem. The transformer supplied useful representation and broad ranking, but the largest confirmed gains required proposals at the correct spatial scale, cold-tail and incumbent-relative objectives, paired common-seed decisions, and simulator-controlled promotion.

The later discovery experiments clarified the remaining challenge. A quality-diverse multibasin search can automatically find the general cold region without preserving the established design, and adaptive local CEM improves localization within every tested branch. It has not yet reproduced the exceptionally sharp established optimum. Global Thompson sampling and uniform global proposals remain poor uses of budget; localized correlated Thompson draws are useful as a minority arm after credible localization. The current production workflow therefore combines persistent multibasin discovery, a shared fresh-seed handoff, three independent adaptive-CEM refinements, local GP/Thompson exploration, and a final blinded common panel. The 30 November fresh validation in Section 6.9 finished that chain: the best automatic branch averaged 0.243602 quanta on seeds 1800-1863, against 0.075516 for the established design. The next scientific bottlenecks are automatic recovery of narrow basins, optimizer-to-optimizer repeatability, and promotion reliability near the noise floor—not a larger neural architecture.
