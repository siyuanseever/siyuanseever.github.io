---
layout: post
chart:
  vega_lite: true
  eci: true
title: "The Mathematics of the Epoch Capabilities Index (Part 1): Bayesian Modeling"
description: "How the ECI estimates model capability from benchmark scores, with a Beta likelihood derivation and a reproducible grid calculation."
date: 2026-12-09 00:00:00+08:00
tags: [AI-Evaluation, Bayesian-Modeling]
categories: research
lang: en
thumbnail: assets/img/eci-math/leaderboard-en.svg
_styles: >
  .eci-article details { margin: 1em 0; padding: .55em .8em; border: 1px solid var(--global-divider-color); border-radius: .4em; }
  .eci-article summary { cursor: pointer; font-weight: 600; }
  .eci-article details[open] summary { margin-bottom: .65em; }
  .eci-article img { display: block; max-width: 100%; height: auto; margin: 1em auto .35em; }
  .eci-article table { display: block; overflow-x: auto; }
  .eci-article mjx-container[display="true"] { overflow-x: auto; overflow-y: hidden; }
---

[中文原文](/blog/2026/mathematics-of-eci/)

<div class="eci-article" lang="en" markdown="1">

## 1. How do we measure model capability?

Evaluating a language model usually starts with a concrete task. Give it a math problem, ask it to fix some code, or have it read a passage and answer questions about it. A benchmark collects these performances into a score. A leaderboard has to work with scores from many benchmarks. The benchmarks differ in difficulty, and the models have not all taken the same tests. Epoch's Capabilities Index, or ECI, uses a statistical model to put those results on a common scale while estimating model capability and benchmark difficulty together. [Epoch's overview of the model](https://epoch.ai/publications/eci-bayesian-methodology#how-the-eci-turns-benchmark-scores-into-capability-estimates)

{% include eci-chart.liquid name="leaderboard" image="/assets/img/eci-math/leaderboard-en.svg" alt="Seven models from the December 8, 2026 ECI snapshot, with 90% credible intervals and diamond markers for the two anchors." %}

_Figure 1. Seven models from the December 8, 2026 Epoch AI snapshot. Dots show posterior means, and horizontal lines show 90% credible intervals. Diamonds mark the fixed scores of Claude 3.5 Sonnet and GPT-5._ [Epoch leaderboard](https://epoch.ai/eci) · [Same-snapshot replication](#leaderboard-reproduction) · [Figure data](/assets/data/eci-math/leaderboard-reproduction-2026-12-08.csv)

### Comparing models that took different tests

Start with three models and two benchmarks. The scores are illustrative. Each column is ordered by score within a benchmark, and the dashed line connects model B's two results.

![Benchmark A: model A scores 70% and B scores 55%, and C has no result. Benchmark B: model B scores 90% and C scores 80%, and A has no result. Model B connects the two benchmarks.](/assets/img/eci-math/benchmark-bridge-en.svg)

Model C's 80% looks better than A's 70%, but those scores come from different tests. Within the first test, A outscored B. Within the second, B outscored C. B took both, so it provides a bridge. Under ECI's assumption of a shared capability for each model, the four scores give evidence for the ordering A, B, C. Observed scores vary, so the fit still has to weigh that evidence alongside the other results.

In the fit, B has one capability value across both cells, while each benchmark has its own difficulty and slope. Missing scores contribute no term to the likelihood. If B's score on the second benchmark is also missing, A and B can still be compared, but the observed scores provide no bridge to C. [Epoch's ECI documentation](https://epoch.ai/data/eci-documentation)

Once the scores are connected, several capability values remain plausible for each model. The leaderboard summarizes that uncertainty with a point and an interval. A small example shows how the Bayesian update works.

## 2. Deriving the Beta function from randomly placed points

Draw a dividing point $$P$$ uniformly on $$[0,1]$$. Draw some red and blue points independently from the same distribution. Keep a trial if every red point falls to the left of $$P$$ and every blue point falls to its right. Before filtering, equal-length intervals are equally likely to contain $$P$$. What happens to its distribution after filtering?

![Four red points fall left of the random divider, and one blue point falls to its right. The two segments have lengths p and 1 minus p.](/assets/img/eci-math/beta-point-trial-en.svg)

_One accepted trial with four red points and one blue point. Each trial redraws all six coordinates. Only the divider positions from accepted trials enter the resulting distribution._

### Fix the divider and find the acceptance probability

For positive integers $$a$$ and $$b$$, draw $$a-1$$ red points and $$b-1$$ blue points. Call acceptance the event $$E$$. When the divider is at $$p$$, the left segment has length $$p$$ and the right segment has length $$1-p$$. A red point falls on the correct side with probability $$p$$, and a blue point does so with probability $$1-p$$. Independence lets us multiply those probabilities.

$$
\Pr(E\mid P=p)
=\underbrace{p\cdots p}_{a-1\ \text{ red points}},
 \underbrace{(1-p)\cdots(1-p)}_{b-1\ \text{ blue points}}
=p^{a-1}(1-p)^{b-1}.
$$

With one red and one blue point, acceptance has probability $$1/4$$ at $$p=1/2$$ and $$9/100$$ at $$p=1/10$$. Near either endpoint, one color has little room.

### Randomize the divider and define the Beta function

Return to drawing $$P$$ uniformly. The overall acceptance probability averages the conditional probability over possible divider positions. Since $$f_P(p)=1$$ on $$[0,1]$$, we get

$$
\Pr(E)=\int_0^1 \Pr(E\mid P=p)f_P(p)\,\mathrm dp
=\int_0^1 p^{a-1}(1-p)^{b-1}\,\mathrm dp.
$$

This integral defines the **Beta function** $$B(a,b)$$. For positive integers, it is the overall acceptance probability in this experiment. For one red and one blue point, $$B(2,2)=\int_0^1(p-p^2)\,\mathrm dp=1/2-1/3=1/6$$. The integral converges for any positive real $$a$$ and $$b$$.

### Condition on acceptance and get a Beta distribution

The prior density is $$f_P(p)=1$$. The observed event is acceptance, and the likelihood is its probability at the specified divider position. Bayes' rule reweights the prior by this likelihood and divides by the overall acceptance probability.

$$
f_{P\mid E}(p)
=\frac{\Pr(E\mid P=p)f_P(p)}{\Pr(E)}
=\frac{p^{a-1}(1-p)^{b-1}}{B(a,b)},\qquad 0<p<1.
$$

The resulting density defines $$\mathrm{Beta}(a,b)$$. **$$B(a,b)$$ is the overall acceptance probability. The fraction is the density of divider positions after acceptance.** Integrate that density over an interval to find the probability that the accepted divider lies in it.

![Two accepted and two rejected trials above a histogram of accepted divider positions and the Beta(5,2) density.](/assets/img/eci-math/beta-update-en.svg)

_Figure 2. The top panel shows two accepted and two rejected trials. The bottom includes only accepted divider positions. The histogram has unit area. The line is the theoretical $$\mathrm{Beta}(5,2)$$ density. All six coordinates in each trial are independent uniform draws._

<details markdown="1">
<summary>Derivation · Count the accepted orderings</summary>

Label the $$a-1$$ red points, the $$b-1$$ blue points, and the divider individually. There are $$a+b-1$$ independent uniform draws in total. The order of their labels from left to right determines acceptance.

- **Ties have probability zero.** The independent draws have continuous distributions, so their coordinates determine a unique order almost surely.
- **Every label order is equally likely.** Relabeling the points leaves their joint distribution unchanged. This property is called exchangeability. Independent draws from color-specific parts of the interval, for example, would generally lose this symmetry.

There are $$(a+b-1)!$$ orderings. For acceptance, the first $$a-1$$ slots must contain the red labels and the last $$b-1$$ the blue labels. The divider has one fixed slot. The red and blue labels can each be permuted within their own group.

$$
B(a,b)=\Pr(E)
=\frac{\underbrace{(a-1)!}_{\text{orders of red points}}\cdot 1\cdot\underbrace{(b-1)!}_{\text{orders of blue points}}}{(a+b-1)!},
\qquad a,b\text{ positive integers}.
$$

With one red and one blue point, only red–divider–blue passes, out of $$3!=6$$ orders. Thus $$B(2,2)=1/6$$. With four reds and one blue, $$4!\cdot 1!=24$$ of the $$6!=720$$ orders pass, so $$B(5,2)=1/30\approx3.33\%$$. Figure 2 kept $$1{,}984$$ of $$60{,}000$$ trials, or about $$3.31\%$$.

Integration groups trials by the divider's position. Counting groups them by the order of the labels. Both compute the same event probability. The integral extends the definition beyond integer point counts.

</details>

If we observe another batch of points relative to the same divider, the current posterior becomes the next prior.

<details markdown="1">
<summary>Derivation · When a Beta prior updates to a Beta posterior</summary>

Suppose $$n$$ trials are independent given their common success probability $$p$$, and $$k$$ succeed. Take a $$\mathrm{Beta}(a,b)$$ prior for $$p$$. For fixed $$n$$ and $$k$$, the binomial coefficient is constant in $$p$$, so we can set it aside when deriving the shape of the posterior.

$$
f(p\mid k,n)
\propto \underbrace{p^{a-1}(1-p)^{b-1}}_{\text{prior}}
         \underbrace{p^k(1-p)^{n-k}}_{\text{likelihood}}.
$$

Multiplying the factors adds the powers of $$p$$ and $$1-p$$.

$$
f(p\mid k,n)\propto p^{a+k-1}(1-p)^{b+n-k-1}.
$$

Divide by the integral to get the normalized density.

$$
f(p\mid k,n)=\frac{p^{a+k-1}(1-p)^{b+n-k-1}}{B(a+k,b+n-k)},
\qquad p\mid k,n\sim\mathrm{Beta}(a+k,b+n-k).
$$

</details>

**More than two outcomes.** Three possible outcomes give three probabilities that sum to one. Their possible values fill a triangle, and the Dirichlet distribution places probability mass over that triangle. Starting with a $$\mathrm{Dirichlet}(1,1,1)$$ prior, counts of $$4,1,0$$ give a $$\mathrm{Dirichlet}(5,2,1)$$ posterior. With two outcomes, one probability determines the other, and its marginal distribution is Beta. [Stan on the Beta–Dirichlet relationship](https://mc-stan.org/docs/2_39/stan-users-guide/reparameterization.html)

The example gave a Beta distribution for the divider after filtering. In ECI, a Beta distribution describes how an observed benchmark score varies given capability and difficulty.

## 3. Modeling a single benchmark score

### From capability and difficulty to an expected score

The example with missing scores shows why one model shares a capability parameter across benchmarks. Now consider a single score. A model whose capability equals the benchmark's difficulty has an expected normalized score of 50%. Benchmarks with the same midpoint can still respond differently to an increase in capability, so each benchmark also has a slope.

Let $$C_m$$ be model capability, $$D_b$$ benchmark difficulty, and $$\alpha_b>0$$ the slope. The expected score $$\mu_{mb}$$ is between zero and one, while its log-odds can range over the real line.

> **Modeling assumption 1. Each model has one capability value.** The log-odds of the expected score on a benchmark are proportional to the gap $$C_m-D_b$$.

$$
\log\frac{\mu_{mb}}{1-\mu_{mb}}=\alpha_b(C_m-D_b).
$$

<details markdown="1">
<summary>Derivation · From log-odds to the sigmoid</summary>

Write $$z=\alpha_b(C_m-D_b)$$. Exponentiating gives $$\mu/(1-\mu)=e^z$$. Rearranging yields $$\mu(1+e^z)=e^z$$, or $$\mu=1/(1+e^{-z})$$. For $$z=\log 3$$, the odds are $$3:1$$ and the expected score is $$3/4$$.

</details>

The sigmoid converts the scaled capability gap to the expected score.

$$
\mu_{mb}=\frac{1}{1+\exp[-\alpha_b(C_m-D_b)]}.
$$

{% include eci-chart.liquid name="irt" image="/assets/img/eci-math/irt-en.svg" alt="Two IRT curves with different slopes and the same benchmark difficulty." %}

_Figure 3. In Epoch's example, both curves predict 50% at an ECI of 145.4. At 150, WeirdML is at about 59.1% and ARC-AGI at about 72.4%._ [Source parameters](https://epoch.ai/data/eci-documentation/methodology)

### Using a Beta distribution to model score variation

#### Why use a Beta distribution?

Two tests can have the same expected score of 50% and very different spreads around it. To fit the observed results, we need a density that describes the probability of landing near a score such as 40% or 60%.

Epoch previously minimized squared errors. A prediction of 50% followed by 55% incurs the same penalty as 90% followed by 95%. A probabilistic model can give these two deviations different weights. [Epoch on the Beta likelihood](https://epoch.ai/publications/eci-bayesian-methodology#the-beta-likelihood)

> **Modeling assumption 2. Conditional on the model and benchmark parameters, the score is Beta distributed.** The IRT prediction is the mean of that distribution.

A normalized benchmark score is bounded between zero and one. A normal model with fixed variance can assign probability outside those bounds. With Epoch's Beta parameterization, each benchmark has a noise parameter measured at an expected score of 50%. The spread shrinks as the expected score approaches either endpoint. [Methodology](https://epoch.ai/data/eci-documentation/methodology)

#### What Beta distributions look like

The divider example gave one way to derive the density. On a benchmark score axis, the same family describes where results concentrate and how far they typically stray from the mean. $$\mathrm{Beta}(1,1)$$ is uniform. $$\mathrm{Beta}(2,2)$$ has the same mean of $$1/2$$, but puts more probability near the center.

![Beta densities showing changes in concentration at a fixed mean and changes in mean at a fixed concentration.](/assets/img/eci-math/beta-shapes-en.svg)

_Figure 4. Left: the mean stays at 0.5 as the sum of the shape parameters changes. Right: the sum is fixed at 7, and exchanging the parameters reflects the density about the midpoint._

Counting gave us the integer formula for $$B(a,b)$$. We can also obtain it by integration by parts and use the Gamma function for real-valued shape parameters.

<details markdown="1">
<summary>Derivation · The Beta normalizing constant by integration by parts</summary>

Write $$m=a-1$$, $$n=b-1$$, and $$I_{m,n}=\int_0^1x^m(1-x)^n\,\mathrm dx$$. Then $$B(a,b)=I_{a-1,b-1}$$. Both exponents exceed $$-1$$, so the endpoints are integrable. For $$m>0$$, take $$u=x^m$$ and $$\mathrm dv=(1-x)^n\,\mathrm dx$$.

$$
\mathrm du=mx^{m-1}\,\mathrm dx,\qquad
v=-\frac{(1-x)^{n+1}}{n+1}.
$$

First integrate over $$[\varepsilon,1-\varepsilon]$$ and let $$\varepsilon$$ go to zero. The boundary term vanishes since $$m>0$$ and $$n+1>0$$.

$$
I_{m,n}
=\left[-\frac{x^m(1-x)^{n+1}}{n+1}\right]_0^1
+\frac{m}{n+1}\int_0^1 x^{m-1}(1-x)^{n+1}\,\mathrm dx
=\frac{m}{n+1}I_{m-1,n+1}.
$$

For nonnegative integers $$m,n$$, each iteration moves one power from $$x$$ to $$1-x$$. After $$m$$ iterations the coefficient is $$m!/[(n+1)\cdots(n+m)]$$, and the remaining integral is $$I_{0,m+n}=1/(m+n+1)$$.

$$
I_{m,n}=\frac{m!\,n!}{(m+n+1)!}.
$$

For $$B(2,2)$$, one step gives $$\tfrac12 I_{0,2}=\tfrac12\cdot\tfrac13=\tfrac16$$.

</details>

<details markdown="1">
<summary>Derivation · The Gamma function and the Beta integral</summary>

The Gamma function extends the factorial recurrence to positive real arguments. For $$z>0$$, define

$$
\Gamma(z)=\int_0^\infty t^{z-1}e^{-t}\,\mathrm dt.
$$

We have $$\Gamma(1)=1$$. Integration by parts gives the recurrence, with the boundary term tending to zero at both endpoints.

$$
\Gamma(z+1)
=\big[-t^ze^{-t}\big]_0^\infty
+z\int_0^\infty t^{z-1}e^{-t}\,\mathrm dt
=z\Gamma(z).
$$

Hence $$\Gamma(n)=(n-1)!$$ for positive integers, and the defining integral also works for values such as $$1/2$$ and $$2.7$$. Now multiply the integrals for $$\Gamma(a)$$ and $$\Gamma(b)$$.

$$
\Gamma(a)\Gamma(b)
=\int_0^\infty\!\int_0^\infty
u^{a-1}v^{b-1}e^{-(u+v)}\,\mathrm dv\,\mathrm du.
$$

The exponential depends only on the total $$r=u+v$$. Let $$x=u/(u+v)$$ be the share of that total in $$u$$. Then $$u=rx$$, $$v=r(1-x)$$, and the positive quadrant becomes $$r>0$$, $$0<x<1$$. The absolute Jacobian is

$$
\left|\frac{\partial(u,v)}{\partial(r,x)}\right|
=\big|x(-r)-r(1-x)\big|=r.
$$

Substituting contributes one extra power of $$r$$. The integrand is nonnegative, and the factors in $$r$$ and $$x$$ integrate separately.

$$
\Gamma(a)\Gamma(b)
=\left(\int_0^\infty r^{a+b-1}e^{-r}\,\mathrm dr\right)
\left(\int_0^1 x^{a-1}(1-x)^{b-1}\,\mathrm dx\right)
=\Gamma(a+b)B(a,b).
$$

Divide by $$\Gamma(a+b)$$ to obtain

$$
B(a,b)=\frac{\Gamma(a)\Gamma(b)}{\Gamma(a+b)},\qquad a,b>0.
$$

For example, $$B(2,2)=1!^2/3!=1/6$$. [NIST on Gamma](https://dlmf.nist.gov/5.2.E1) · [NIST on the Beta integral](https://dlmf.nist.gov/5.12.E1)

</details>

<details markdown="1">
<summary>Derivation · The Beta mean and variance</summary>

Let $$Y\sim\mathrm{Beta}(a,b)$$ with density $$f_Y$$. Its mean is the first raw moment $$\mathbb E[Y]$$. The variance is the second central moment. Expanding the square gives $$\mathbb E[Y^2]-\mathbb E[Y]^2$$, so we also need the second raw moment.

Multiplying $$f_Y(y)$$ by $$y^k$$ raises the exponent of $$y$$ in the numerator. The normalizing constant of the original density remains $$B(a,b)$$.

$$
\mathbb E[Y^k]=\int_0^1 y^k f_Y(y)\,\mathrm dy
=\frac{1}{B(a,b)}\int_0^1 y^{a+k-1}(1-y)^{b-1}\,\mathrm dy
=\frac{B(a+k,b)}{B(a,b)},\qquad k=1,2.
$$

The integration-by-parts recurrence gives $$B(a+1,b)=(a/b)B(a,b+1)$$. Also, multiplying the integrand of $$B(a,b)$$ by $$x+(1-x)=1$$ and separating the terms gives $$B(a,b)=B(a+1,b)+B(a,b+1)$$. Substituting the first identity into the second gives

$$
B(a,b)
=\left(1+\frac{b}{a}\right)B(a+1,b)
=\frac{a+b}{a}B(a+1,b)
\quad\Longrightarrow\quad
\frac{B(a+1,b)}{B(a,b)}=\frac{a}{a+b}.
$$

Use this ratio directly for the mean and twice in succession for the second raw moment.

$$
\mathbb E[Y]=\frac{B(a+1,b)}{B(a,b)}=\frac{a}{a+b},
\qquad
\mathbb E[Y^2]=
\frac{B(a+2,b)}{B(a+1,b)}
\frac{B(a+1,b)}{B(a,b)}
=\frac{a(a+1)}{(a+b)(a+b+1)}.
$$

Subtract the squared mean. Over a common denominator, the numerator simplifies to $$a(a+1)(a+b)-a^2(a+b+1)=ab$$.

</details>

The Beta mean and variance are therefore

$$
\mathbb E[Y]=\frac{a}{a+b},
\qquad
\operatorname{Var}(Y)=\frac{ab}{(a+b)^2(a+b+1)}.
$$

#### Use the expected score to set the ratio of the shapes

IRT already gives the expected score $$\mu_{mb}$$. Equating it to the Beta mean gives $$a/(a+b)=\mu_{mb}$$. For instance, $$\mu_{mb}=0.75$$ requires $$a:b=3:1$$, and both $$(3,1)$$ and $$(18,6)$$ satisfy it. To specify the two shapes separately, set $$\kappa=a+b$$.

$$
a=\mu_{mb}\kappa,\qquad b=(1-\mu_{mb})\kappa.
$$

$$\kappa$$ is called the concentration. Increasing it while holding $$\mu_{mb}$$ fixed concentrates the scores without moving the mean.

#### Use the midpoint variance to set the concentration

Substitute the shape parameters into the Beta variance. The factors of $$\kappa^2$$ cancel.

$$
\operatorname{Var}(Y_{mb})
=\frac{(\mu_{mb}\kappa)((1-\mu_{mb})\kappa)}{\kappa^2(\kappa+1)}
=\frac{\mu_{mb}(1-\mu_{mb})}{\kappa+1}.
$$

> **Modeling assumption 3. Models on the same benchmark share a concentration $$\kappa_b$$.** Each benchmark has one noise parameter $$\sigma_b$$, the standard deviation at an expected score of 50%. The same variance formula gives the spread elsewhere.

The fixed-concentration variance is largest at $$\mu_{mb}=1/2$$. Substituting that value gives the concentration in terms of the midpoint variance.

$$
\sigma_b^2=\frac{1}{4(\kappa_b+1)}
\quad\Longrightarrow\quad
\kappa_b=\frac{1}{4\sigma_b^2}-1.
$$

When $$\sigma_b=0.10$$, the concentration is 24. At an expected score of 0.50 the shapes are $$(12,12)$$. At 0.75 they are $$(18,6)$$ and the standard deviation is about 0.087.

{% include eci-chart.liquid name="beta" image="/assets/img/eci-math/beta-en.svg" alt="Two Beta densities with concentration 24 and different means." %}

_Figure 5. The means stay fixed at 0.50 and 0.75, marked by dashed lines. Concentration starts at 24. Move the slider to compare how spread out each distribution is._

#### The resulting score model

Combining IRT with the Beta likelihood gives the model for one observed cell.

$$
Y_{mb}\mid\theta\sim
\mathrm{Beta}\!\left(\mu_{mb}\kappa_b,(1-\mu_{mb})\kappa_b\right),
\qquad
\kappa_b=\frac{1}{4\sigma_b^2}-1.
$$

The Beta density is defined on $$(0,1)$$. Epoch clips normalized scores to $$[0.001,0.999]$$ before fitting. The official fit requires at least four normalized scores between 0.1 and 0.9 for a model to qualify. Once a model qualifies, its scores near the endpoints are included too. The six-score exercise in Section 5 keeps only two scores per model to illustrate the calculation. [Epoch methodology](https://epoch.ai/data/eci-documentation/methodology)

### Priors and hierarchical modeling

The **prior** gives each possible parameter setting its weight before observing scores. The **likelihood** describes how well that setting accounts for the scores. Their product, normalized over the parameter space, is the posterior.

#### Benchmark parameters and shared hyperparameters

Within a benchmark, **location** is expressed by capability $$C_m$$ and difficulty $$D_b$$. The slope $$\alpha_b$$ measures **discrimination**, or how strongly an increase in capability separates scores. The noise parameter $$\sigma_b$$ measures **score variation** at the midpoint.

Across benchmarks, we can also estimate a typical noise level and how much slopes and noise differ from one benchmark to another. Epoch uses the untruncated median $$\sigma_{\mathrm{median}}$$ for typical noise and the log-scale standard deviations $$\tau_\alpha$$ and $$\tau_\sigma$$ for benchmark-to-benchmark variation. These shared quantities are **hyperparameters**, and their prior distributions are **hyperpriors**.

> **Modeling assumption 4. Slopes and noise are modeled hierarchically across benchmarks.** Each benchmark has its own values. All benchmark results together inform the shared distributions for these parameters.

A benchmark with few observations has limited information about its noise. Results on other benchmarks can improve the estimate of the common noise distribution, which in turn informs the individual estimate. This is called **partial pooling**.

<details markdown="1">
<summary>Derivation · How benchmarks share a prior</summary>

For noise, let $$\eta=(\sigma_{\mathrm{median}},\tau_\sigma)$$. Conditional on the same $$\eta$$, benchmark noise parameters are drawn independently from the same distribution. The joint prior is

$$
p(\sigma_1,\ldots,\sigma_K,\eta)
=p(\eta)\prod_{b=1}^{K}p(\sigma_b\mid\eta).
$$

Fitting updates both levels with the entire score table. To summarize an individual benchmark's noise, we also average over posterior uncertainty in $$\eta$$.

</details>

#### Why use a lognormal?

A positive random variable is lognormal when its logarithm is normal. For log-scale mean $$u$$ and standard deviation $$s$$,

$$
X\sim\mathrm{LogNormal}(u,s)
\quad\Longleftrightarrow\quad
\log X\sim\mathcal N(u,s^2).
$$

Slopes, noise, and these hyperparameters are positive. Multiplicative differences are natural here. Relative to 1, the numbers $$1/2$$ and 2 are equally far from zero on the log scale. On the original scale, a lognormal is right-skewed, with median $$e^u$$ and mean $$e^{u+s^2/2}$$. Epoch also truncates benchmark noise at $$0<\sigma_b<0.5$$ to keep the Beta concentration positive. [NIST on the lognormal distribution](https://www.itl.nist.gov/div898/handbook/eda/section3/eda3669.htm)

#### Epoch's priors

| Quantity                         | Parameter                                       | Prior or constraint                                                                          |
| -------------------------------- | ----------------------------------------------- | -------------------------------------------------------------------------------------------- |
| Position on the capability scale | Model capability $$C_m$$                        | $$\mathrm{Uniform}(-50,50)$$                                                                 |
| Benchmark midpoint               | Difficulty $$D_b$$                              | Values lie in $$[-50,50]$$, with a uniform prior on the section $$\sum_bD_b=0$$              |
| Separation of expected scores    | Slope $$\alpha_b$$                              | Conditional marginal $$\mathrm{LogNormal}(0,\tau_\alpha)$$. The slopes have geometric mean 1 |
| Score variation at the midpoint  | Noise $$\sigma_b$$                              | $$\mathrm{LogNormal}(\ln\sigma_{\mathrm{median}},\tau_\sigma)$$, truncated to $$(0,0.5)$$    |
| Typical benchmark noise          | Untruncated median $$\sigma_{\mathrm{median}}$$ | $$\mathrm{LogNormal}(\ln 0.1,0.5)$$                                                          |
| Variation in discrimination      | Log-slope standard deviation $$\tau_\alpha$$    | $$\mathrm{LogNormal}(\ln 0.5,0.5)$$                                                          |
| Variation in noise               | Log-noise standard deviation $$\tau_\sigma$$    | $$\mathrm{LogNormal}(\ln 0.5,0.5)$$                                                          |

These priors use the internal capability scale. The zero-sum constraint on difficulties fixes its origin, and the geometric mean of the slopes fixes its unit. The slope row describes a marginal conditional on $$\tau_\alpha$$. The joint prior retains the geometric-mean constraint. [Epoch's prior specification](https://epoch.ai/data/eci-documentation/methodology#priors)

<details markdown="1">
<summary>Derivation · Lognormal density, mean, and variance</summary>

Set $$Y=\log X\sim\mathcal N(u,s^2)$$. Since the logarithm is increasing, $$F_X(x)=\Phi((\log x-u)/s)$$ for $$x>0$$. Differentiating brings in the factor $$1/x$$.

$$
f_X(x)=\frac{1}{xs\sqrt{2\pi}}\exp\!\left[-\frac{(\log x-u)^2}{2s^2}\right].
$$

To compute moments, write $$Z=(Y-u)/s$$ and $$X^k=e^{ku+ksZ}$$. Multiply by the standard normal density and complete the square in the exponent.

$$
ksz-\frac{z^2}{2}=-\frac{(z-ks)^2}{2}+\frac{k^2s^2}{2}.
$$

The shifted normal density still integrates to one, so $$\mathbb E[X^k]=e^{ku+k^2s^2/2}$$. Evaluate at $$k=1,2$$ and subtract the square of the mean.

$$
\mathbb E[X]=e^{u+s^2/2},\qquad
\operatorname{Var}(X)=\big(e^{s^2}-1\big)e^{2u+s^2}.
$$

</details>

<details markdown="1">
<summary>Derivation · Transforming the lognormal median and quantiles</summary>

The standard normal median is zero, so the monotonic exponential gives $$M=e^u$$. For other quantiles, take the standard normal quantile first and then return to the original scale.

$$
Q_X(q)=\exp\!\big(u+s\Phi^{-1}(q)\big),
$$

Here $$\Phi^{-1}(q)$$ is the standard normal quantile at probability $$q$$. For $$M=0.1$$ and $$s=0.5$$, the central 68.3% lies within one log-scale standard deviation. On the original scale, multiply or divide $$M$$ by $$e^{0.5}\approx1.65$$ to get $$[0.061,0.165]$$. The central 90% leaves 5% in each tail and uses standard normal endpoints $$\pm1.645$$. The corresponding factor is $$e^{1.645\times0.5}\approx2.28$$, giving $$[0.044,0.228]$$. These are intervals for the untruncated distribution.

</details>

![Flat priors for raw capability and difficulty alongside conditional and hierarchical priors.](/assets/img/eci-math/priors-en.svg)

_Figure 6. The conditional slope and noise curves fix the hyperparameters at their hyperprior medians. Dots indicate medians on the original scale, with the untruncated median shown for noise. Panels use their own density scales and show only the displayed part of each tail._

<details markdown="1">
<summary>Derivation · Why fix the origin and the unit?</summary>

Adding the same constant to every $$C_m$$ and $$D_b$$ keeps their differences fixed. Multiplying them by $$s>0$$ and dividing all slopes by $$s$$ keeps $$\alpha_b(C_m-D_b)$$ fixed as well. The predicted scores alone cannot distinguish these parameterizations.

</details>

## 4. Turning benchmark scores into ECI

### From one density to the joint posterior

In the opening example, B has one capability shared across both benchmarks, so a candidate parameter setting has to explain both scores. Let $$\theta$$ collect the capabilities, difficulties, slopes, noise, and hyperparameters. At the observed score $$y_{mb}$$, the Beta density given $$\theta$$ is the likelihood contribution from that cell.

> **Modeling assumption 5. The observed cells are conditionally independent given $$\theta$$.** This lets us multiply their densities for the joint likelihood.

Let $$\mathcal O$$ denote the observed cells. A missing WeirdML score, for instance, contributes no factor. Bayes' rule reweights the prior with the resulting joint likelihood.

$$
L(\theta;y)=\prod_{(m,b)\in\mathcal O} f_{\mathrm{Beta}}(y_{mb}\mid\theta),
\qquad
p(\theta\mid y)=
\frac{L(\theta;y)p(\theta)}
{\int L(u;y)p(u)\,\mathrm du}.
$$

With the scores fixed, $$L(\theta;y)$$ describes how well a candidate accounts for them. Each term is a density evaluated at the observed score. To find a score's probability over an interval, integrate the density over that interval. The denominator in Bayes' rule integrates over possible parameter settings. A finite grid replaces this integral with a sum.

<details markdown="1">
<summary>Derivation · The log-density of one score</summary>

For a score $$0<y<1$$ and positive shapes $$a,b$$, take logs of the Beta density.

$$
f(y\mid a,b)=\frac{y^{a-1}(1-y)^{b-1}}{B(a,b)}
\quad\Longrightarrow\quad
\log f(y\mid a,b)=(a-1)\log y+(b-1)\log(1-y)-\log B(a,b).
$$

The Beta–Gamma identity gives the normalization term on the log scale.

$$
\log B(a,b)=\log\Gamma(a)+\log\Gamma(b)-\log\Gamma(a+b).
$$

For $$y=0.8$$ and $$a=b=2$$, $$B(2,2)=1/6$$, $$f(y)=0.96$$, and $$\log f(y)\approx-0.040822$$. The joint log-likelihood adds the log-densities across observed cells.

$$
\log L(\theta;y)
=\sum_{(m,b)\in\mathcal O}\log f_{\mathrm{Beta}}(y_{mb}\mid\theta).
$$

</details>

### Estimating the joint posterior

For the teaching exercise, restrict $$\theta$$ to a finite grid $$\{\theta_1,\ldots,\theta_N\}$$. If candidate $$j$$ has prior probability $$\pi_j$$, multiply it by the likelihood and divide by the sum of all such weights.

$$
w_j=L(\theta_j;y)\,\pi_j,
\qquad
P(\theta=\theta_j\mid y)=\frac{w_j}{\sum_{k=1}^{N}w_k}.
$$

For each candidate, keep the target model's capability and both anchor capabilities together. The next section maps each such triple onto the published scale before combining the resulting scores.

The divider example updated a position after observing acceptance. Here a continuous benchmark result updates an entire parameter setting through its Beta density.

{% include eci-chart.liquid name="likelihood" image="/assets/img/eci-math/likelihood-en.svg" alt="An observed score of 0.80 evaluated under two Beta densities. The heights are 0.96 and 1.92." %}

_Figure 7. At the initial observed score of 0.80, the two likelihoods are in a 1:2 ratio. Move the slider to compare the two likelihoods at other observed scores._

The orange curve is $$\mathrm{Beta}(3,1)$$. It has mean $$3/4$$ and density $$f(y)=3y^2$$, which increases all the way toward the right endpoint. The orange dot is the likelihood at the observed score, $$f(0.80)=1.92$$.

<details markdown="1">
<summary>Derivation · Compute a two-candidate posterior by hand</summary>

Let two possible settings have equal prior probabilities $$1/2$$. They specify $$\mathrm{Beta}(2,2)$$ and $$\mathrm{Beta}(3,1)$$ densities for $$Y$$. At $$y=0.8$$ the densities are $$6(0.8)(0.2)=0.96$$ and $$3(0.8)^2=1.92$$.

$$
P(\theta=\theta_j\mid Y=0.8)
=\frac{f_j(0.8)\,P(\theta=\theta_j)}
{f_1(0.8)\,P(\theta=\theta_1)+f_2(0.8)\,P(\theta=\theta_2)}.
$$

The unnormalized weights are $$0.48$$ and $$0.96$$. Divide by $$1.44$$ to get $$1/3$$ and $$2/3$$. The candidates are discrete even though the observation is continuous. Acceptance in Section 2 had a probability as its likelihood, whereas this score supplies a density.

</details>

The full ECI fit uses the NUTS sampler in PyMC to draw from a continuous posterior. Posterior averages and quantiles can then be estimated from the draws. The next article compares random-walk sampling with the grid before turning to NUTS and Epoch's two-stage fit. [Epoch's sampling procedure](https://epoch.ai/data/eci-documentation/methodology#sampling)

### Mapping a raw capability to the leaderboard

The raw scale has an internal origin and unit. Epoch uses two anchors to make its reported scores interpretable. Since raw anchor capabilities vary from one posterior draw to another, the scale is recalibrated for each draw.

> **Calibration convention. Claude 3.5 Sonnet is fixed at 130 and GPT-5 at 150.** First fit the raw model. For each draw, use a linear transformation that maps the draw's raw anchor capabilities $$C_S,C_G$$ to those scores.

<details markdown="1">
<summary>Derivation · A line through two anchors</summary>

Write $$\mathrm{ECI}_m=A+BC_m$$. The anchor equations are $$A+BC_S=130$$ and $$A+BC_G=150$$. Subtracting yields $$B=20/(C_G-C_S)$$, and $$A=130-BC_S$$.

</details>

Let $$g_m(\theta)$$ be the calibrated score for model $$m$$ in a particular setting.

$$
g_m(\theta)=130+20\frac{C_m-C_S}{C_G-C_S}.
$$

**Each parameter setting produces one calibrated score.** The target raw capability and both anchors determine $$s_j=g_m(\theta_j)$$. The Beta density of the observed results helped determine the weight of that setting.

**On a discrete grid, add the weights of candidates with the same score.** If two mutually exclusive settings both yield 145 and carry posterior weights of 2% and 3%, the posterior probability at 145 is 5%.

$$
P(\mathrm{ECI}_m=s\mid y)=\sum_{j:\,s_j=s} P(\theta=\theta_j\mid y).
$$

For a continuous posterior, the probability of a score interval is the posterior mass of the parameter settings that map into it. With samples, calibrate each draw and count the fraction of calibrated scores falling in the interval.

**The leaderboard reports the posterior mean after calibration.** On the grid this is a weighted average. With posterior draws it is an arithmetic average of the calibrated scores. [Epoch on calibration](https://epoch.ai/data/eci-documentation/methodology#priors)

**The 90% equal-tailed interval uses the 5th and 95th percentiles.** Calibrate the draws, sort the resulting scores, and take the relevant quantiles. For a continuous posterior the middle probability is $$0.95-0.05=0.90$$. With a discrete grid, a quantile can land on a point with positive mass, so an interval including both endpoints can contain more than 90%. Figure 9 uses those score quantiles directly. Its endpoints need not be equally far from the mean, and the lognormal multipliers from Section 3 play no role.

**The grid and the official fit check anchor ordering at different stages.** The teaching grid gives prior weight only to $$C_S<C_G$$. The official fit samples the continuous posterior, then checks the anchor order during calibration.

<details markdown="1">
<summary>Supplement · What does the ordering constraint change?</summary>

Equal raw anchor capabilities produce a zero denominator. Reversing the order produces a negative slope and flips the ranking.

For the six-score example, assigning equal prior weight to the original unrestricted grid gives about 0.280% posterior mass to $$C_S\ge C_G$$. This includes 0.258% with equal anchors and 0.022% reversed. These settings have no valid increasing calibration, so their mass is measured on the raw scale.

</details>

### Comparing two models whose intervals overlap

I used the public posterior from December 8, 2026 to compare GPT-6 Astra and Claude Opus 5.5. Their 90% intervals are about $$[166.15,172.09]$$ and $$[165.67,171.48]$$. The intervals overlap substantially. To compare the models, I look at their difference within the same posterior draw.

I extracted 500 paired draws. The two scores in each row use the same calibrated anchors, and changing the anchors can shift both scores together. Rows 1, 2 and 6 show differences in both directions.

| Draw | GPT-6 Astra | Claude Opus 5.5 | Astra − Opus |
| ---- | ----------: | --------------: | -----------: |
| 1    |    168.1012 |        167.6857 |       +0.416 |
| 2    |    167.1577 |        166.6021 |       +0.556 |
| 6    |    171.1136 |        171.2323 |       −0.119 |

Let $$\Delta_j$$ be the difference in row $$j$$. Take the 5th and 95th percentiles of the differences for their credible interval. The probability that Astra leads is estimated by the fraction of positive differences.

$$
\Delta_j=g_{\mathrm{Astra}}(\theta_j)-g_{\mathrm{Opus}}(\theta_j),
\qquad
P(\Delta>0\mid y)\approx
\frac{\#\{j:\Delta_j>0\}}{500}.
$$

Astra is ahead in **368 out of 500 draws**, an estimated posterior probability of **73.6%**. The 90% equal-tailed interval for the difference is about **$$[-0.80,+2.02]$$ points**. Pairing preserves shared shifts in the scores. The interval still admits a lead for Opus. [The 500 paired draws](/assets/data/eci-math/astra-opus-paired-draws-2026-12-08.csv) · [Epoch's analysis of paired differences](https://epoch.ai/publications/eci-bayesian-methodology#how-likely-one-model-is-to-be-more-capable-than-another)

## 5. Reproducing ECI from observed scores

### Six scores for Claude Sonnet 4

Keep the two ECI anchors and estimate the score of a third model, Claude Sonnet 4. All three took GPQA Diamond and WeirdML, which test science question answering and machine-learning tasks, respectively. Sonnet 4 is closer to the 150-point anchor on GPQA and lies nearer the middle on WeirdML. The likelihood combines both observations.

| Model                             | GPQA Diamond (A) | WeirdML (B) |
| --------------------------------- | ---------------: | ----------: |
| Claude 3.5 Sonnet (S, anchor 130) |         0.403339 |    0.309700 |
| GPT-5 (G, anchor 150)             |         0.849642 |    0.607000 |
| Claude Sonnet 4 (X, estimated)    |         0.752609 |    0.461100 |

The table uses Epoch inputs saved on December 8, 2026. For Sonnet 4 on GPQA, the raw score was about 0.791878. Epoch's normalization uses a random baseline of 0.25 and an upper reference of 0.97, giving $$(0.791878-0.25)/(0.97-0.25)\approx0.752609$$. WeirdML uses zero and one. Epoch aggregates by model and benchmark, and Sonnet 4's two cells are from versions with different reasoning budgets. [Epoch's source data](https://epoch.ai/data/benchmark_data.zip)

<details markdown="1">
<summary>Supplement · Grid parameters and candidate values</summary>

A grid setting lists $$(C_S,C_G,C_X,D_B,\alpha_A,\sigma_A,\sigma_B)$$.

| Grid dimension                         | Meaning                      | Values                  |
| -------------------------------------- | ---------------------------- | ----------------------- |
| $$C_S,C_G,C_X$$, each separately       | Raw capabilities             | −2 to 2 in steps of 0.5 |
| $$D_B$$                                | WeirdML difficulty           | −1, −0.5, 0, 0.5, 1     |
| $$\alpha_A$$                           | GPQA slope                   | 0.5, 1, 2               |
| $$\sigma_A,\sigma_B$$, each separately | Midpoint standard deviations | 0.06, 0.10, 0.16        |

The constraints give $$D_A=-D_B$$ and $$\alpha_B=1/\alpha_A$$. For the setting $$(-1,1,0.5,0.5,1,0.06,0.16)$$, the difficulties are −0.5 for GPQA and 0.5 for WeirdML. Substituting $$C_X=0.5$$ gives expected scores of about 0.731 and 0.500.

</details>

#### The calculation

1. **List candidate settings.** Enumerate capabilities, difficulties, slopes, and noise from the grid. Keep the 43,740 settings with the low anchor below the high anchor and give them equal prior weights.
2. **Update the weights with six scores.** For each setting, compute the IRT mean and the Beta log-density at the observation in every cell. Add all six log-densities, convert back to weights, and normalize.
3. **Calibrate and summarize.** Map each setting's target capability onto the ECI scale using its own anchors. Combine the weights of settings that produce the same score, then calculate the weighted mean and the 5th and 95th percentiles.

#### How the estimate comes to 143.041

For each of the 43,740 settings, the benchmark parameters affect the likelihood. Once the weight is known, calibration needs just three quantities: $$C_S,C_G,C_X$$.

**Calibrate each setting separately.** For $$(-1,1,0.5)$$, the target is 75% of the way from the low to the high anchor on the raw scale. The anchors are 20 points apart, so the result is 145. If only the high anchor changes to 1.5, the same raw target lies 60% of the way across and maps to 142.

$$
130+20\frac{0.5-(-1)}{1-(-1)}=145,
\qquad
130+20\frac{0.5-(-1)}{1.5-(-1)}=142.
$$

**Combine settings that give the same score.** The first candidate's weight is about 1.50%. Other settings, including ones with different noise parameters, also produce 145. Together they give that score a posterior probability of about 12.25%.

**Compute the mean and interval from the calibrated distribution.** Let $$p_s$$ be the posterior probability of score $$s$$. The 145 point alone contributes approximately $$145\times0.12251=17.764$$ to the weighted sum.

$$
\mathbb E[\mathrm{ECI}_X\mid y]=\sum_s s\,p_s\approx143.041.
$$

The cumulative probability jumps from about 4.36% to 11.35% at 136.667 and from about 85.10% to 97.96% at 150.000. These scores are the first crossings of 5% and 95%, respectively. The full fit uses the same order of operations with its posterior draws: calibrate first, then summarize.

{% include eci-chart.liquid name="score-posterior" image="/assets/img/eci-math/score-posterior-en.svg" alt="Posterior score masses and cumulative probabilities for the six-score Sonnet 4 grid." %}

_Figure 8. The upper panel shows posterior masses. The lower panel accumulates them, with markers at the first crossings of 5% and 95%. The display zooms in to 120–160. The calculation uses all scores._

#### Comparison with the full analysis

| Claude Sonnet 4                           | ECI mean | 90% equal-tailed credible interval |
| ----------------------------------------- | -------: | ---------------------------------: |
| Six scores, exact grid enumeration        |  143.041 |                 [136.667, 150.000] |
| Full reproduction on the same snapshot    |  141.804 |                 [140.234, 143.335] |
| Epoch result included in the same archive |   141.82 |                   [140.25, 143.28] |

The grid mean is 1.237 points above the reproduced full fit, and its interval is about 4.3 times as wide. The fits also differ in coverage, grid resolution, and prior specification. The comparison shows how the small teaching model differs from the full fit. The two anchors are fixed at 130 and 150 in both calculations.

{% include eci-chart.liquid name="intervals" image="/assets/img/eci-math/intervals-en.svg" alt="Sonnet 4 posterior means and credible intervals from the grid and the full fit." %}

_Figure 9. Points show posterior means and segments join the 5th and 95th percentiles. Including both endpoints of the discrete grid interval covers about 93.6% of its posterior mass._

#### Reproducing the seven models in Figure 1 {#leaderboard-reproduction}

The full run jointly fit 266 models on 3,024 scores across 57 benchmarks. The table compares the same December 8 snapshot with our converged two-stage fit. Each cell gives the ECI posterior mean followed by its 90% equal-tailed credible interval.

| Model             |                   Epoch |   Full-data replication |
| ----------------- | ----------------------: | ----------------------: |
| Claude Fable 5.2  | 172.87 [169.46, 176.52] | 172.81 [169.57, 176.44] |
| Gemini 4 Neon     | 171.58 [168.27, 175.32] | 171.54 [168.21, 175.18] |
| GPT-6.2 Astra     | 171.38 [168.13, 174.92] | 171.34 [168.06, 175.00] |
| Kimi K3.1 Pro     | 160.92 [158.72, 163.31] | 160.86 [158.70, 163.25] |
| GPT-5             |         150.00 (anchor) |         150.00 (anchor) |
| Claude Sonnet 4   | 141.82 [140.25, 143.28] | 141.80 [140.23, 143.34] |
| Claude 3.5 Sonnet |         130.00 (anchor) |         130.00 (anchor) |

Among the five estimated models, the largest difference in posterior means is 0.060 ECI points, for Claude Fable 5.2. The two anchors are fixed by calibration. [Replication code and data](https://github.com/siyuanseever/eci-math)

### Adding a benchmark to learn shared hyperparameters

Adding scores from another model mainly helps estimate the parameters of the benchmarks it took. Adding a benchmark gives another set of benchmark parameters from which to learn the common distribution. Here I keep the three models and add SimpleBench. The normalized scores are 0.1300 for Claude 3.5 Sonnet, 0.4804 for GPT-5, and 0.3460 for Claude Sonnet 4.

Each hyperparameter has two grid values, both starting at prior probability 50%. The table gives the updated probabilities using nine scores.

<details markdown="1">
<summary>Derivation · Update the hyperparameters from the full score table</summary>

Write $$h=(\tau_\alpha,\sigma_{\mathrm{median}},\tau_\sigma)$$. Given $$h$$, assign conditional prior weights to the model and benchmark parameters $$\theta$$. Sum the products of the likelihood and normalized conditional prior over $$\theta$$, then multiply by the prior probability of $$h$$.

$$
P(h\mid y)\propto P(h)\sum_{\theta} L(\theta;y)\,P(\theta\mid h).
$$

Normalize the resulting weights over $$h$$. To get the marginal for a particular hyperparameter, add the weights of settings that share its value.

</details>

| Hyperparameter                             | Values     | Posterior probabilities |
| ------------------------------------------ | ---------- | ----------------------- |
| Log-slope dispersion $$\tau_\alpha$$       | 0.35, 0.75 | 74.7%, 25.3%            |
| Typical noise $$\sigma_{\mathrm{median}}$$ | 0.08, 0.13 | 74.3%, 25.7%            |
| Log-noise dispersion $$\tau_\sigma$$       | 0.35, 0.75 | 53.4%, 46.6%            |

The third result stays close to the prior 50–50 split, so these nine scores give little information for distinguishing the two candidate noise dispersions. The first two results also depend on the data and the specified grid. The example shows how benchmarks inform shared parameters and how little updating can occur with sparse data. Full ECI uses continuous priors and a wider set of benchmarks. [Epoch's prior specification](https://epoch.ai/data/eci-documentation/methodology#priors)

The next article uses the six-score grid as a check on Metropolis sampling, then compares two NUTS settings on the full data. [Code, data, and reproduction instructions](https://github.com/siyuanseever/eci-math)

For an example of comparing people and models, my [article on AGI and recursive self-improvement](/blog/2026/from-agi-to-superintelligence-en/) uses ECI-H, which incorporates human results, and discusses the limits of extrapolating progress from that index.

## References

- Ho et al. (2025), [A Rosetta Stone for AI Benchmarks](https://arxiv.org/abs/2512.00193).
- Álvarez and Barry (2026), [Updating the Epoch Capabilities Index methodology to use a Bayesian model](https://epoch.ai/publications/eci-bayesian-methodology).

</div>
