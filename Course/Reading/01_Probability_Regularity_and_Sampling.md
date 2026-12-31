---
title: "Module 01: Probability, Randomness to Regularity & Sampling Methods"
module: "01"
track: "Unit 3 (Lectures 1–2)"
syllabus: "U3.1 Population & sample, sampling methods; U3.3a Foundations for estimation"
notebook: "../Notebooks/NB01_Probability_Regularity_and_Sampling.ipynb"
colab_url: "https://colab.research.google.com/github/sunandopatra/VU_ML/blob/main/Course/Notebooks/NB01_Probability_Regularity_and_Sampling.ipynb"
---

# Module 01: Probability, Randomness to Regularity & Sampling Methods

> *"Hammurabi থেকে Kolmogorov"* — **From Ancient Stone Laws to Modern Axioms**  
> *(Adapted in warm translation from Dr. Patra's `banglaml.in` Probability 1 & 2 tutorials)*

**Hands-On Companion:** [NB01_Probability_Regularity_and_Sampling.ipynb](../Notebooks/NB01_Probability_Regularity_and_Sampling.ipynb) · [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sunandopatra/VU_ML/blob/main/Course/Notebooks/NB01_Probability_Regularity_and_Sampling.ipynb)

---

## 1. From Randomness to Statistical Regularity

A single random outcome is unpredictable — whether due to instrument noise, chaotic dynamics, or intrinsic quantum indeterminacy. Yet when an experiment is repeated many times, a sharp, reproducible pattern emerges. This phenomenon is called **statistical regularity**.

### Example 1: Four-Rule Affine Iterated Function System (IFS)

Start at $(0, 0)$. At every step, pick one of four linear-affine rules uniformly at random ($p_k = 1/4$):

| Rule | $x_{\text{new}}$ | $y_{\text{new}}$ |
|---:|---|---|
| 1 | $0.1 + 0.8x$ | $0.04 + 0.8y$ |
| 2 | $0.25 + 0.5x$ | $0.4 + 0.5y$ |
| 3 | $0.266 + 0.355(x - y)$ | $0.078 + 0.355(x + y)$ |
| 4 | $0.378 + 0.355(x + y)$ | $0.434 - 0.355(x - y)$ |

At $N = 100$ points, the scatter looks disorganized; by $N = 10^5$, a crisp fern-like fractal attractor emerges:

![Four-panel IFS fern showing statistical regularity from N=10^2 to N=10^5](../Assets/fig_01_ifs_leaf_collage.png)

### Example 2: Electron Double-Slit Interference Buildup

In Akira Tonomura's classic single-electron double-slit experiment, each electron arrives as a localized dot at an unpredictable spot on the detector. Only after thousands of electrons accumulate does the crisp wave-interference fringe pattern appear:

![Electron double-slit buildup from single dots to interference fringes](../Assets/source_copies/tonomura_double_slit.png)

---

## 2. From Hammurabi's Stone Laws to Kolmogorov's Axioms

Before probability had tidy formulas, humanity already lived by rules written down for whole societies. Around **1754 BCE**, King **Hammurabi** carved 282 laws onto basalt stone—supposedly blessed by the gods—revealing stark social hierarchies (*"If a superior man should blind the eye of another superior man, they shall blind his eye"*, yet blinding a commoner cost 60 shekels of silver, and causing a fatal miscarriage could sentence the killer's *daughter* to death!).

Following David MacKay's gem *Information Theory, Inference, and Learning Algorithms*, we can turn an English excerpt of Hammurabi's laws (`1,587` characters across `a`–`z` plus space `_`) into a live **probability ensemble** $(x, \mathcal{A}_X, \mathcal{P}_X)$! Counting each symbol gives a clean empirical distribution whose top four entries are space **`_`** (`0.2193`), **`e`** (`0.0989`), **`a`** (`0.0737`), and **`h`** (`0.0649`), with total vowel probability $P(\text{vowel}) = 0.3031$, consonant probability $0.4776$, and space $0.2193$ (compare with the full ~51,039-character Wolfram corpus in `StatPost1.nb`, where $P(\text{vowel}) = 0.297$!).

![Hammurabi excerpt 27-symbol PMF and 27x27 bigram joint probability matrix](../Assets/fig_01_hammurabi_ensemble.png)

### The 17-Year-Old Who Quit History for Math

And who gave probability its ironclad rulebook? **Andrey Kolmogorov**! As a 17-year-old history student analyzing medieval Russian village tax records, he noticed whole-village taxes were integers while individual household shares were fractions—deducing the Tsar taxed villages collectively. When he presented his discovery, his history professor replied: *"You're working in history—one proof isn't enough; bring me at least five!"* Overnight, Kolmogorov switched to mathematics, where **one airtight proof suffices**. In 1933, he rescued probability (which his friends had joked was the *"Theory of Misfortune"*) with **Kolmogorov's Axioms** on a sample space $S$:
1. $P(A) \ge 0$ for every event $A \subset S$.
2. $P(S) = 1$.
3. For mutually exclusive (**disjoint**) events $A \cap B = \varnothing$, $P(A \cup B) = P(A) + P(B)$.

![Venn diagram illustrating Kolmogorov probability relations](../Assets/source_copies/kolmogorov_venn.png)

From these follow $P(\bar{A}) = 1 - P(A)$, $0 \le P(A) \le 1$, $P(\varnothing) = 0$, and the general addition rule $P(A \cup B) = P(A) + P(B) - P(A \cap B)$.

### Joint & Marginal Ensembles (and Why English Letters Aren't Independent!)

Look at the right panel above: plotting every consecutive character pair $(x_1, x_2)$ produces a $27\times 27$ **joint probability matrix** $P(x_1, x_2)$. Summing across row $x_1$ recovers the **marginal probability** $P(x_1) = \sum_{x_2} P(x_1, x_2)$, while fixing a row and dividing by its sum gives the **conditional distribution** $P(x_2 \mid x_1)$.

Check the famous English pair **`th`**: in our Hammurabi excerpt, $P(x_1=\text{'t'}, x_2=\text{'h'}) = 0.0240$, whereas naive independence predicts only $P(\text{'t'})P(\text{'h'}) = 0.0036$—a **`6.73×` dependence boost** ($P(\text{'h'} \mid \text{'t'}) = 0.4368$)!

### Interpretations of Probability

Two complementary interpretations govern scientific inference:

- **Frequentist**: For repeatable experiments, probability is the limiting relative frequency of outcome $A$:
  $$P(A) = \lim_{N \to \infty} \frac{N_A}{N}.$$
- **Bayesian**: For fixed but imperfectly known hypotheses (e.g., the mass of an electron or whether a new particle exists), probability expresses a *degree of belief* updated by evidence.

---

## 3. From 1776 to Bayes' Theorem (and Hogwarts Owls!)

Jump **3,500 years forward** from Babylon to Philadelphia, **July 4, 1776**: Thomas Jefferson's Declaration of Independence swaps divine hierarchy for *"self-evident"* equality—a shift historian Yuval Noah Harari (*Sapiens*) calls two competing *"imagined realities."* Yet run the exact same letter-pair math on the Declaration excerpt (`1,040` characters, Exercise 1.5 in `NB01`) and **`th`** jumps by nearly the exact same factor (**`6.56×`**, $P(\text{'h'} \mid \text{'t'}) = 0.3725$)!

When $P(B) \ne 0$, the conditional probability of $A$ given $B$ is $P(A \mid B) = P(A \cap B)/P(B)$. That gives the **Product Rule** $P(A \cap B) = P(A \mid B)P(B)$ and, for a partition $\{B_i\}$, the **Sum Rule** (Law of Total Probability) $P(A) = \sum_i P(A \mid B_i)P(B_i)$—leading straight to **Bayes' Theorem**:

$$P(H \mid D) = \frac{P(D \mid H)\, P(H)}{P(D)},$$

where $P(H)$ is the **prior**, $P(D \mid H)$ is the **likelihood**, and $P(H \mid D)$ is the **posterior**.

> [!WARNING]
> **Never confuse *disjoint* with *independent*!**  
> Two positive-probability events that cannot happen together ($A \cap B = \varnothing$, like a single character being *both* a vowel and a consonant) have $P(A \cap B) = 0 \ne P(A)P(B)$. They are **maximally dependent**—knowing $A$ happened guarantees $B$ did *not*!

### Two Worked Examples of the Base-Rate Fallacy

1. **Physics Rare-Event Trigger (`NB01`):** Suppose a rare-signal detector has prior signal fraction $P(S) = 0.002$, signal trigger efficiency $P(T \mid S) = 0.98$, and background false-trigger rate $P(T \mid B) = 0.02$. Then:
   $$P(T) = 0.98(0.002) + 0.02(0.998) = 0.02192, \qquad P(S \mid T) = \frac{0.00196}{0.02192} \approx 0.0894 \;\; (8.94\%).$$
   Even a **98%-efficient** trigger with only **2% false alarms** produces **~91% background** when the true signal is rare! Requiring a second independent trigger (Exercise 1.2) raises the posterior dramatically.
2. **A Playful Twin — The Hogwarts Owl Letter (`banglaml.in`, Probability – 2):** Suppose only $0.1\%$ of people are born wizards ($P(M) = 0.001$), and owl post is $99\%$ accurate ($P(L \mid M) = 0.99$, false-delivery rate $P(L \mid \bar{M}) = 0.01$). An owl drops an acceptance letter on your windowsill! Should you pack your trunk? Bayes says:
   $$P(M \mid L) = \frac{0.99 \times 0.001}{0.99 \times 0.001 + 0.01 \times 0.999} \approx 0.0902 \;\; (\mathbf{9.02\%})!$$
   Tiny priors pack a giant punch—whether you're hunting dark matter or boarding the Hogwarts Express!

---

## 4. Pseudo-Random Numbers & Uniform Convergence

Digital computers generate deterministic **pseudo-random numbers (PRNGs)** controlled by a seed. For $U(0, 1)$, the theoretical mean is $\mu = 0.5$ and standard deviation is $\sigma = 1/\sqrt{12} \approx 0.28868$. By $N = 9{,}910$, our seeded `NB01` run yields $\hat{\mu} = 0.49952$ and $\hat{\sigma} = 0.28781$:

![Uniform distribution density histogram and convergence of sample mean and std dev](../Assets/fig_01_uniform_convergence.png)

---

## 5. Population, Sample & Sampling Methods (Syllabus U3.1)

A **population** is the complete collection of units of interest (size $M$); a **sample** is a tractable subset (size $n \ll M$) measured to infer population parameters. How you draw the sample determines both **bias** and **variance**.

In `NB01`, we simulate $M = 5{,}000$ calorimeter readout channels across **5 layers** (mean gains $0.80, 0.90, 1.00, 1.15, 1.35$; true population mean $\mu = 1.03911$) and draw $1{,}000$ repeated samples of size $n = 100$:

| Sampling Method | Mean Estimate | Bias | Std. Error | RMSE | Key Property |
|---|---:|---:|---:|---:|---|
| **Simple Random (SRS)** | $1.03965$ | $+0.00053$ | $0.02259$ | $0.02258$ | Unbiased baseline; ignores layer structure |
| **Stratified** (20/layer) | $1.03858$ | $-0.00053$ | $0.01206$ | $0.01207$ | **3.50× lower variance** than SRS! |
| **Systematic** (every 50th) | $1.03904$ | $-0.00008$ | $0.01138$ | $0.01137$ | Great unless period matches hidden periodicity |
| **Cluster** (1 block of 100) | $1.03870$ | $-0.00041$ | $0.19582$ | $0.19572$ | Unbiased, but huge variance (intra-cluster corr.) |
| **Convenience** (front 100) | $0.80540$ | **$-0.23372$** | $\approx 0$ | $0.23372$ | Precisely wrong — severe selection bias! |

![Histogram comparison of sampling designs on the 5-layer calorimeter population](../Assets/fig_01_sampling_methods_comparison.png)

> [!IMPORTANT]
> **Precision is not accuracy.** Convenience sampling gives almost zero variance around the *wrong* answer. In research, unrepresentative sampling cannot be rescued by collecting a bigger biased sample!

---

## 6. Central Limit Theorem (CLT) & Standard Error

Even for a strongly skewed parent distribution such as $\mathrm{Exponential}(\text{scale}=2)$, the sampling distribution of the sample mean $\bar{X}_n$ converges to a Gaussian $\mathcal{N}(\mu, \sigma^2/n)$ as $n$ increases:

![Central Limit Theorem convergence for Exponential parent at n=2, 10, 50](../Assets/fig_01_clt_and_se.png)

For a Gaussian parent of standard deviation $\sigma$:

$$\mathrm{SE}(\bar{X}) = \frac{\sigma}{\sqrt{n}}, \qquad \mathrm{SE}(\tilde{X}) \approx \sqrt{\frac{\pi}{2}}\,\frac{\sigma}{\sqrt{n}} \approx 1.2533\,\frac{\sigma}{\sqrt{n}}.$$

The sample mean is therefore statistically **more efficient** than the median for clean Gaussian data — though Module 02 shows why the median wins when extreme outliers contaminate your measurements.

---

## 7. Curated Visual & Video Resources

- **3Blue1Brown** — [*Bayes theorem, the geometry of changing beliefs*](https://www.youtube.com/watch?v=HZGCoVF3YvM)
- **3Blue1Brown** — [*But what is the Central Limit Theorem?*](https://www.youtube.com/watch?v=zeJD6dqJ5lo)
- **StatQuest (Josh Starmer)** — [*Bayes' Theorem, Clearly Explained*](https://www.youtube.com/watch?v=9wCnvr7Xw4E) and [*Sampling & CLT*](https://www.youtube.com/watch?v=YAlJCEDH2uY)
- **Textbooks**: G. Cowan, *Statistical Data Analysis*, Ch. 1–2; J.R. Taylor, *An Introduction to Error Analysis*, Ch. 4–5.

> **Next Module:** [Module 02 — Distributions, Descriptive Statistics, Covariance & Time-Series](02_Distributions_Descriptive_Stats_and_TimeSeries.md)
