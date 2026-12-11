---
layout: post
title: "How Far Off Is AGI? Human Benchmarks and Recursive Self-Improvement"
date: 2026-12-04 00:00:00+08:00
description: "How frontier models compare with people, what Anthropic's research acceleration data show, and what experiment memory contributes to recursive self-improvement."
tags: [AGI, RSI, AI-Evaluation]
categories: research
thumbnail: assets/img/rsi/forecast.svg
---

If past trends hold, frontier AI models could reach the top human reference in the chart below around 2029. The exponential fit reaches it in November 2028, and the linear fit in June 2029. That reference comes from just two games. To estimate when AGI might arrive, we need to know when the same system can reliably perform at human level across fields such as science and engineering. The timeline also depends on how much AI can speed up its own development and whether it can use what it learns from one experiment to choose a better one next.

{% include figure.liquid path="assets/img/rsi/forecast.svg" alt="ECI-H frontier snapshots and two extrapolations. The exponential curve reaches the two-game reference around November 2028 and the linear curve around June 2029." caption="Figure 1. The curves are anchored at the October 2026 frontier snapshot. The dates apply to a 245.7-point reference fitted from two games." loading="eager" %}

[中文原文 on Zhihu][zhihu]

## 1. Superhuman at a task, general across tasks

A chess engine can beat a world champion. That match settles a specific comparison on a chessboard. It tells us little about whether the same system could learn to work in a different domain. In [Levels of AGI][deepmind], Google DeepMind gives each system two dimensions: _how well it performs_ and _how broadly that performance holds_. Its competent, expert, and virtuoso thresholds refer to the 50th, 90th, and 99th percentiles among skilled adults on the tasks in question. An aggregate score above one expert-group estimate does not by itself assign a system to the general expert tier.

Tim Urban used a similar distinction between narrow and general AI in [The Road to Superintelligence][urban]. The distinction still helps interpret recent results. In 2025, an experimental version of Gemini Deep Think solved five of the six International Mathematical Olympiad problems and scored 35 out of 42, reaching the gold-medal threshold. This is a direct comparison on an unusually well-defined mathematical task. An open research problem also requires deciding which questions to pursue, recognizing an unproductive line of attack, and checking that a result matters outside the immediate problem. [DeepMind's evaluation][imo] · [Official scores][imo-scores]

For a demanding standard of general intelligence, I would look for one system to approach leading practitioners across unfamiliar work in mathematics, research, and engineering under comparable conditions. A competition can establish that comparison within its rules. For open-ended work, we also need to account for the tools, time, and human intervention that went into the result.

## 2. Where frontier models sit against human references

GPAI Policy Lab's ECI-H fits model and human results on a common scale. In the October release, GPT-6 Astra (xhigh) scored 182.45, above the domain-expert group estimate of 152.5. The expert group pools records from different specialists on tasks in their respective domains. Estimating a model's percentile among people would require a human score distribution on the same tasks. [October model results][models] · [Human group estimates][groups]

{% include figure.liquid path="assets/img/rsi/models-and-humans.svg" alt="Scatter plot of representative model configurations with four human reference groups in the October 2026 ECI-H release." caption="Figure 2. Model points use release dates. Diamonds at right show the same release’s estimates for four human groups." %}

The top group is especially sensitive to its inputs. The estimate of 245.7 draws on two records, one for _Earthborne Rangers_ and one for _Slay the Spire_ and its sequel. Its fitted interval is 222.9–276.4. The November release revised the dataset and calibration and reports 217.6 for the group with the same name. A forecast needs model history and human references drawn from the same release. Direct comparisons with leading people in other domains have to be built task by task. METR's [optimization contests][optimization] are one example of this approach. [Human input data][human-data] · [November human estimates][groups-nov]

Benchmarks can also reverse the ordering of models. In the snapshots used in the Chinese article, Fable 5.2 led GPT-6.2 Astra and Opus 5.5 on Epoch's overall ECI. On Terminal-Bench 4.1, the Claude Code configurations with Opus 5.5 and Fable 5.2 both completed 65.8% of tasks. Codex with GPT-6.2 Astra completed 62.1%, with each system using its respective maximum reasoning setting. In my own editing work, I sometimes had to prompt GPT-6.2 again before it made the changes it had outlined. Time to a usable result and the number of times a person has to intervene are part of the performance I care about. [Epoch ECI methodology][epoch] · [Terminal-Bench results][terminal]

## 3. What accelerated at Anthropic?

METR tracked the performance of public and internal Anthropic model snapshots using AECI, then examined interviews and internal records for evidence about what drove the change. Its piecewise fit put the break on October 7, 2025. The fitted annual gain rose from about 15 to 29 AECI points, a ratio of roughly 1.9 (95% confidence interval 1.5–2.8). The ratio compares speeds before and after the break. An exponential fit describes the same interval with a smoothly increasing slope. [METR's assessment][metr]

{% include figure.liquid path="assets/img/rsi/aeci-trends.svg" alt="Public and internal Anthropic model snapshots with a piecewise trend, the earlier slope projected forward, and an exponential fit." caption="Figure 3. Points were digitized from METR’s source figure. The hollow markers are snapshots below the frontier. The report gives Model 4’s score as 178.6." %}

On the 16 frontier points read from that plot, a piecewise fit with the break fixed has a root-mean-square error of about 1.2 points. The exponential fit comes to about 1.5, and a single line to about 2.9. Both flexible models describe the observed period reasonably well. A longer record would help distinguish a lasting step up in pace from continuing acceleration.

Interviews give examples of ideas researchers could finally test because implementation got cheaper. Researchers also attributed part of the improvement to hiring and other changes in the organization. METR made a judgment about the contribution of AI from several kinds of evidence, some redacted. The trajectory alone gives the size of the observed change in pace. It cannot identify its cause. [METR's attribution discussion][metr]

{% include figure.liquid path="assets/img/rsi/researcher-uplift.svg" alt="Anthropic employee self-reports on a logarithmic scale with exponential and superexponential trend lines." caption="Figure 4. Approximately digitized from METR. The survey and Slack polls used different elicitation methods. The chart shows perceived speed-up." %}

The earliest targeted survey suggested a speed-up of about 1.2× and the last Slack poll about 12×. Even within the Slack series, adding the final point changes the fitted doubling time from roughly 4.9 to 3.8 months. Those responses say something about how researchers experienced the change. To estimate the effect on the organization, we also need to measure the experiments and model improvements those hours produced. [METR's survey notes][metr]

## 4. Recursive improvement depends on the next experiment

OpenAI interviewed researchers about where important ideas in two model development cycles came from. Much of what respondents described began with a person and was implemented with model assistance. Some newer pretraining cases went further: Codex supplied a key insight in one, and a modification it suggested helped make a human proposal work in another. An interview about successful ideas illustrates the division of labor. The value of a system as an independent experiment selector also depends on rejected suggestions and failed runs. [OpenAI's research interviews][openai]

The Riemann hypothesis case gives a concrete example of that division of labor outside AI development. Levent Alpöge described steering the proof and receiving a key construction from Claude. The formal proof has been independently checked in Lean. Assessing autonomous research would require evidence of what the system does when its current direction stalls, including how it decides which alternative to try. [Alpöge's account][alpoge] · [Independent verification][verification]

In 1965, I. J. Good described the possibility that an intelligent machine could design a better machine. Urban later presented that idea to a general audience as a research cycle. The practical version can begin with a much smaller unit of change. Karpathy's [autoresearch loop][autoresearch] gives an agent five minutes of training time per attempt and a fixed validation metric. The agent edits the training code, runs the experiment, and retains successful changes. The model that chooses the edits keeps its weights. The training code and record of experiments can change from one round to the next. [Good's essay][good] · [Urban's account][urban]

I see a parallel in the news recommender I have worked on. Ranking stories by past feedback and reserving space to explore unfamiliar topics are each narrow abilities. An experiment loop can combine them. If recommendations get worse, a system can propose explanations, choose a test that distinguishes them, and use the result to decide its next move. Aaron Saenz's analogy of narrow AI systems as amino acids, and P. W. Anderson's argument in _More Is Different_, help explain why the organization of the parts matters. [Saenz's essay][saenz] · [Anderson's paper][anderson]

Yu and colleagues tested a version of this idea in _Self-Improvement Memory Enables Continual Recursive Self-Improvement_. The system modifies the code that connects a fixed model to its tools and execution environment. An evaluator runs the current setup, a proposer suggests changes, and a selector screens and tests candidates. The system carries forward the selected code and can keep a memory of why an edit was proposed, what it was expected to do, and what actually happened. [Yu et al.][crsi]

{% include figure.liquid path="assets/img/rsi/crsi-loop.svg" alt="CRSI workflow showing the evaluator, proposer, selector, experiment memory, and the retained harness." caption="Figure 5. Flow diagram from Yu et al., figure 1, under CC BY 4.0. The retained harness and the experiment memory both feed later rounds." %}

The authors took ten independently evolved starting harnesses to a new programming benchmark. In each pair, both sides used the same model, starting code, and budget, and ran ten more rounds. One side inherited and could update its self-improvement memory. The other continued with the starting code alone. On held-out tasks, memory helped nine of the ten pairs, with an average gain of **2.36 percentage points** (95% confidence interval 1.05–3.68). In one case, the system reused the rationale behind an earlier completion check and adapted it to distinguish feasible solutions from optimal ones. The result measures performance after ten rounds. Time to reach the same performance is a separate outcome. [Paired experimental data][crsi-table]

{% include figure.liquid path="assets/img/rsi/crsi-paired-results.svg" alt="Differences in held-out success rates for ten pairs of CRSI runs, nine positive and one negative." caption="Figure 6. Difference after ten rounds, with memory minus without. Redrawn from table 3 of the CRSI paper." %}

## 5. From higher scores to faster research

The dates in Figure 1 come from two fits through the October 2026 ECI-H endpoint. The recent linear fit uses six frontier snapshots from April 2024 to October 2026 and adds about 23.5 points a year. The exponential fit uses 14 snapshots beginning in April 2020. Changing only the top-game reference from 222.9 to 276.4 moves the linear date from roughly July 2028 to October 2030 and the exponential date from March 2028 to September 2029. Those ranges capture variation in the reference alone. [Frontier snapshots][timeline] · [Human estimates][groups]

Polymarket also hosts contracts on when OpenAI or Anthropic will publicly announce recursive self-improvement. Those prices concern a particular announcement under a set of settlement rules. In the head-to-head contract, a same-day announcement or no qualifying announcement by expiry can settle both sides at 50¢. That outcome matters when interpreting a price near 50¢ as a forecast of which lab will get there first. [Deadline contract][market-deadline] · [Head-to-head rules][market-race]

In 2015, Urban cited a survey in which the median respondent assigned a 50% probability to human-level machine intelligence by 2040. Its definition concerned typical human performance across most professions. His [intelligence-scale illustration][urban] makes a different point: if the curve is already steep when it reaches the human range, crossing that range would take relatively little time. Extending our fitted curves shows how strongly this depends on the shape we assume. [Müller and Bostrom's survey][survey]

<figure id="howard-growth">
  <a href="https://waitbutwhy.com/wp-content/uploads/2015/01/Howard-Graph.png"><img src="https://waitbutwhy.com/wp-content/uploads/2015/01/Howard-Graph.png" class="img-fluid" width="1448" height="889" loading="lazy" alt="Jeremy Howard’s sketch of a steepening machine learning capability curve crossing the human reference."></a>
  <figcaption class="caption">Jeremy Howard’s <a href="https://www.ted.com/talks/jeremy_howard_the_wonderful_and_terrifying_implications_of_computers_that_can_learn">2014 TEDx talk</a>, as reproduced in <a href="https://waitbutwhy.com/2015/01/artificial-intelligence-revolution-2.html">Tim Urban’s 2015 article</a>.</figcaption>
</figure>

Jeremy Howard’s sketch illustrates how quickly AI might go from human-level general intelligence (AGI) to superintelligence (ASI). The date around 2029 in Figure 1 refers only to when the extrapolated ECI-H score reaches the reference derived from two games.

{% include figure.liquid path="assets/img/rsi/long-range.svg" alt="Linear and exponential scenario lines diverging through 2045, with observed ECI-H data ending in October 2026." caption="Figure 7. The two present-day fits diverge when carried far beyond the data. Their right-hand endpoints illustrate the assumptions and are outside the scale’s tested range." %}

A system can have a research advantage even if each individual instance performs at a human level. Given sufficient compute and access to experiments, copies can test hypotheses in parallel. Once one instance verifies an improvement, others can reuse the result along with the conditions under which it worked. The advantage becomes recursive if what the system learns improves how it conducts its next round of research.

For now, the best evidence is narrower. Some AI systems already match or exceed strong humans on particular tasks. A fixed model can also use past experiments to improve the way it operates and carry some of that gain to new tasks. Broad human-level competence requires evidence across domains. Sustained research acceleration requires evidence that successive rounds reach comparable advances faster.

### A note on the scales

ECI, ECI-H, and AECI use different benchmark mixtures and model configurations. ECI-H includes human scores in its fit. AECI uses public and internal Anthropic evaluations. Compare model scores and slopes within an index and release. Treat a score as the performance of the evaluated configuration, including its tools or harness where applicable. [Epoch methodology][epoch] · [ECI-H data][models] · [AECI methods][metr]

_AI assisted with source checking, figure production, and English editing._

[zhihu]: https://zhuanlan.zhihu.com/p/2112221347292111773
[deepmind]: https://arxiv.org/html/2311.02462v2#S4.T1
[imo]: https://deepmind.google/blog/advanced-version-of-gemini-with-deep-think-officially-achieves-gold-medal-standard-at-the-international-mathematical-olympiad/
[imo-scores]: https://www.imo-official.org/results/individual/year/2025/
[models]: https://github.com/GPAI-Lab/Multiaxis_ECI/blob/main/5_outputs/data20261019/canonical_humanmerge/all_models_eci.csv
[groups]: https://github.com/GPAI-Lab/Multiaxis_ECI/blob/main/5_outputs/data20261019/canonical_humanmerge/human_groups_eci.csv
[timeline]: https://github.com/GPAI-Lab/Multiaxis_ECI/blob/main/5_outputs/data20261019/canonical_humanmerge/timeline_eci.csv
[groups-nov]: https://github.com/GPAI-Lab/Multiaxis_ECI/blob/main/5_outputs/data20261118/canonical_humanmerge/human_groups_eci.csv
[human-data]: https://github.com/GPAI-Lab/Multiaxis_ECI/blob/main/0_input/human_baselines.csv
[optimization]: https://metr.org/blog/2026-11-20-q4-2026-capability-update/
[epoch]: https://epoch.ai/publications/eci-bayesian-methodology
[terminal]: https://www.tbench.ai/?efforts=all&version=4.1
[metr]: https://metr.org/blog/2026-11-05-anthropic-ai-rd-acceleration-assessment/
[openai]: https://openai.com/index/research-acceleration-jagged-frontier/#where-big-ideas-come-from
[alpoge]: https://alpo.ge/remark.pdf
[verification]: https://math.mit.edu/~drew/grh/
[good]: https://doi.org/10.1016/S0065-2458(08)60418-0
[autoresearch]: https://github.com/karpathy/autoresearch/blob/master/program.md#the-experiment-loop
[urban]: https://waitbutwhy.com/2015/01/artificial-intelligence-revolution-1.html
[saenz]: https://singularityhub.com/2010/08/10/we-live-in-a-jungle-of-artificial-intelligence-that-will-spawn-sentience/
[anderson]: https://doi.org/10.1126/science.177.4047.393
[crsi]: https://arxiv.org/html/2611.18856v2
[crsi-table]: https://arxiv.org/html/2611.18856v2#S4.T3
[market-deadline]: https://polymarket.com/event/openai-or-anthropic-announces-recursive-self-improvement-by
[market-race]: https://polymarket.com/event/openai-vs-anthropic-first-to-announce-recursive-self-improvement
[survey]: https://nickbostrom.com/papers/survey.pdf
