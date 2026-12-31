---
title: "Module 02: Samples, Shapes & Honest Summaries"
module: "02"
track: "Unit 3 (L3–L4)"
syllabus: "U3.1, U3.3a"
notebook: "../Notebooks/NB02_Samples_Shapes_and_Honest_Summaries.ipynb"
colab_url: "https://colab.research.google.com/github/sunandopatra/VU_ML/blob/main/Course/Notebooks/NB02_Samples_Shapes_and_Honest_Summaries.ipynb"
---

# Module 02: Samples, Shapes & Honest Summaries

*Unit 3 (Lectures 3–4): PRNG, Sampling Bias, CLT, Rutherford (1910), Maxwell–Boltzmann & Bessel (N-1)*  
**Hands-On Companion:** [NB02_Samples_Shapes_and_Honest_Summaries.ipynb](../Notebooks/NB02_Samples_Shapes_and_Honest_Summaries.ipynb) · [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sunandopatra/VU_ML/blob/main/Course/Notebooks/NB02_Samples_Shapes_and_Honest_Summaries.ipynb)

> **Auto-exported textbook snapshot:** This chapter is generated directly from the live Colab notebook so every equation, story, figure, and exercise stays 100% synchronized. Click **Open in Colab** above to run every simulation yourself!

---

**Callback from Module 01:** Remember Tonomura's single electrons and our 4-map fractal fern? Once enough independent events pile up, chaos settles into a crisp, predictable *distribution*. Now it is time to learn how physicists **actually collect** samples, **recognize famous shapes**, and **summarize them without getting ambushed**!

Here is our five-stop journey:
1. **Taming randomness in Python** — reproducible seeds & Uniform convergence.
2. **Sampling honestly** — why a huge biased sample is *worse* than a small honest one.
3. **The Central Limit Theorem** — why the bell curve stalks every lab (and when it breaks!).
4. **Histograms & real Physics shapes** — **Rutherford & Geiger (1910)** + a sneak peek at **CERN's 2012 Higgs spectrum**.
5. **Honest summaries & Bessel's $N - 1$** — **Maxwell–Boltzmann** molecular speeds, an outlier ambush, and bootstrap error bars.

---
## Part 1 — Taming Randomness in Python (PRNG & Uniform Convergence)

Computers are stubbornly deterministic, so they imitate chance with **pseudo-random number generators (PRNGs)**. Giving a fixed integer seed to `np.random.default_rng(1234)` lets any examiner or collaborator reproduce your exact synthetic experiment bit for bit.

For a continuous uniform distribution $X \sim U(0, 2)$, the true mean and standard deviation are:

$$\mu = \frac{a+b}{2} = 1.0, \qquad \sigma = \frac{b-a}{\sqrt{12}} = \frac{2}{\sqrt{12}} \approx 0.5774.$$

Watch how fast our running average settles down — and how the wobble shrinks like $1/\sqrt{N}$!

```python
rng_u = np.random.default_rng(1234)
big_u = rng_u.uniform(0.0, 2.0, size=100_000)
N_grid = np.unique(np.geomspace(10, 100_000, 140).astype(int))
mu_conv = np.array([big_u[:n].mean() for n in N_grid])
sig_conv = np.array([big_u[:n].std(ddof=1) for n in N_grid])
print(f"At N=100,000: mean = {mu_conv[-1]:.5f} (true 1.00000), std = {sig_conv[-1]:.5f} (true {2/np.sqrt(12):.5f})")
```

![Running mean and standard deviation converging for Uniform(0,2) with sigma/sqrt(N) funnel](../Assets/fig_02_uniform_convergence.png)

**Pause & Look!**
To cut your random uncertainty in **half**, you must collect **4× more data**. To shrink it by **10×**, you need **100× more data**! That stubborn $\sigma/\sqrt{N}$ wall is the price every experimentalist pays for precision.

---
## Part 2 — Population vs. Sample: Five Ways to Measure a Detector

Imagine a 5-layer calorimeter with **5,000 readout channels** (1,000 per layer). Each layer drifted to a slightly different gain: `[0.80, 0.90, 1.00, 1.15, 1.35]`. You only have time to calibrate **100 channels** ($n = 100$). Let's build this population first.

```python
pop_rng = np.random.default_rng(2026)
layer_means = np.array([0.80, 0.90, 1.00, 1.15, 1.35])
layer_ids = np.repeat(np.arange(5), 1000)
gains = pop_rng.normal(loc=layer_means[layer_ids], scale=0.12)
true_pop = gains.mean()
print(f"Population size = {len(gains):,} | True mean gain = {true_pop:.4f}")
```

Now repeat 1,000 sampling campaigns using five designs: **Simple Random**, **Stratified** (20 per layer), **Systematic** (every 50th channel), **Cluster** (1 random block of 100 contiguous channels), and **Convenience** (only the first 100 easy-to-reach front-layer channels!).

![Comparison of five sampling strategies on a 5-layer calorimeter](../Assets/fig_02_sampling_methods.png)

**Pause & Look!**
Look at that red Convenience spike — tiny error bar, completely **wrong answer** (bias $\approx -0.234$)! Making $N$ bigger never cures bias; it just shrinks the error bar around the wrong number. Meanwhile, **Stratified sampling** cut the estimator *variance* by **3.5×** compared to Simple Random simply by guaranteeing every layer got a fair seat!

---
## Part 3 — The Central Limit Theorem (and Its One Big Trap!)

Why do Gaussians (bell curves) pop up *everywhere* in physics labs? Because the **Central Limit Theorem (CLT)** promises that if you average $n$ i.i.d. draws from *any* distribution with finite mean $\mu$ and finite variance $\sigma^2$, the sample mean marches toward:

$$\bar{X}_n \xrightarrow{d} \mathcal{N}\!\left(\mu,\, \frac{\sigma^2}{n}\right).$$

Let's watch a heavily lopsided `Exponential(1)` distribution melt into a symmetric bell curve as $n$ jumps from `2` to `30` — and then test a wild **Cauchy** (Lorentzian / Breit–Wigner!) distribution whose tails are so heavy that its variance is **infinite**!

![CLT convergence for Exponential(1) averages vs Cauchy failure](../Assets/fig_02_clt_and_cauchy.png)

**Pause & Look!**
Exponential(1) turns beautifully bell-shaped by $n = 30$. Yet averaging **100** Cauchy draws stays just as spiky and wild as a single draw! *Why?* One gigantic outlier wipes out the average of the other 99. Always ask: *"does my distribution have a finite variance?"* before leaning blindly on the CLT.

---
## Part 4 — Histograms, PDFs & Two Famous Physics Datasets

A **density histogram** (`density=True`) scales bar heights so the **total area equals 1** — letting you lay a theoretical probability density function (PDF) or probability mass function (PMF) straight on top of real data!

### 4.1 Rutherford & Geiger (1910): Counting Alpha Particles
In 1910, Ernest Rutherford and Hans Geiger sat in a dark Manchester lab counting scintillations from polonium inside **2,608 windows** of **7.5 seconds** each. The exact rule governing rare, independent counts per unit time is the **Poisson PMF**:

$$P(k;\,\lambda) = \frac{\lambda^k e^{-\lambda}}{k!}, \qquad \mathbb{E}[k] = \mathrm{Var}(k) = \lambda.$$

Let's load their exact published table — and on the right-hand panel, let's take a **sneak peek** at our 30-bin diphoton invariant-mass spectrum (`100–160 GeV`, `2 GeV` bins) modeled on ATLAS's famous **July 4, 2012 Higgs search**!

```python
r_k = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14])
r_cnt = np.array([57, 203, 383, 525, 532, 408, 273, 139, 45, 27, 10, 4, 0, 1, 1])
n_win = r_cnt.sum()
lam_hat = np.sum(r_k * r_cnt) / n_win
print(f"Rutherford & Geiger (1910): {n_win:,} windows | mean = {lam_hat:.4f} alphas / 7.5 s")

higgs_m = np.array([101.0, 103.0, 105.0, 107.0, 109.0, 111.0, 113.0, 115.0, 117.0, 119.0, 121.0, 123.0, 125.0, 127.0, 129.0, 131.0, 133.0, 135.0, 137.0, 139.0, 141.0, 143.0, 145.0, 147.0, 149.0, 151.0, 153.0, 155.0, 157.0, 159.0])
higgs_c = np.array([3996, 3765, 3549, 3383, 3144, 2886, 2618, 2516, 2278, 2170, 1993, 1984, 1984, 1771, 1480, 1418, 1391, 1269, 1131, 1050, 1026, 906, 898, 863, 745, 748, 706, 622, 601, 557])
print(f"Diphoton preview: {len(higgs_m)} bins (100–160 GeV), total events = {higgs_c.sum():,}")
```

![Rutherford & Geiger (1910) Poisson overlay alongside CERN 2012-calibrated diphoton preview](../Assets/fig_02_rutherford_and_higgs_preview.png)

**Pause & Look!**
1. Look how uncannily the red Poisson curve kisses Rutherford's 1910 bars — **we will test whether that fit is *statistically* perfect in Module 05!**
2. Look at the shaded orange band near `125 GeV` on the right! See that tiny bump riding on the falling slope? Hold onto your curiosity — we will fit it in **Module 04** and put it on trial for discovery in **Module 05**!

*(Honest physicist's note: the 30-bin diphoton counts used across Modules 02, 04, and 05 are a cleanly calibrated Poisson-binned teaching slice — `seed=20120704` — modeled on ATLAS, Phys. Lett. B 716 (2012) 1–29, Fig. 4. The real LHC discovery paper combines 10+ event categories with an unbinned profile likelihood.)*

---
## Part 5 — Honest Summaries, Outliers & Bessel's $(N - 1)$ Correction

### 5.1 Skewed Physics: Maxwell–Boltzmann Molecular Speeds
When a distribution is symmetric (like a pure Gaussian), the **mean**, **median**, and **mode** sit on the exact same spot. Real physics distributions are rarely so polite! Consider nitrogen molecules ($\mathrm{N}_2$) bouncing around your classroom at $T = 300\text{ K}$ with the **Maxwell–Boltzmann speed PDF**:

$$f(v) = 4\pi \left(\frac{m}{2\pi k_B T}\right)^{3/2} v^2 \exp\!\left(-\frac{m v^2}{2 k_B T}\right), \qquad a = \sqrt{\frac{k_B T}{m}}.$$

Its exact right-skewed shape pushes the three "centers" apart: **$v_{\text{mode}} = \sqrt{2}\,a < v_{\text{median}} < v_{\text{mean}} = \sqrt{8/\pi}\,a$**! Notice Rutherford's Poisson counts also lean slightly right (mode `4` vs mean `3.87`).

```python
mb_a = 298.3972   # sqrt(k_B * 300 K / m_N2) in m/s
mb = stats.maxwell(scale=mb_a)
print(f"N2 at 300 K | Mode   = {np.sqrt(2)*mb_a:6.1f} m/s (most probable speed)")
print(f"N2 at 300 K | Median = {mb.median():6.1f} m/s (50% slower, 50% faster)")
print(f"N2 at 300 K | Mean   = {mb.mean():6.1f} m/s (pulled right by fast tail!)")
```

### 5.2 The Outlier Ambush & Why We Divide Variance by $N - 1$
Suppose 40 careful pendulum runs give $g \approx 9.81\text{ m/s}^2$, and **two cosmic-ray timing glitches** sneak in (`13.5` and `14.2`). Which summary survives?

```python
rng_o = np.random.default_rng(42)
lab_clean = rng_o.normal(loc=9.81, scale=0.12, size=40)
lab_dirty = lab_clean.copy()
lab_dirty[[5, 29]] = [13.5, 14.2]
print(f"Clean -> mean = {lab_clean.mean():.3f} | median = {np.median(lab_clean):.3f}")
print(f"Dirty -> mean = {lab_dirty.mean():.3f} | median = {np.median(lab_dirty):.3f}  (barely moved!)")
```

**Pause & Look!**
Two bad points dragged the **mean** by **+0.205 m/s²**, while the **median** barely twitched (**+0.009 m/s²**)!

Finally, look at **sample variance** and **standard error of the mean**:

$$s^2 = \frac{1}{N - 1} \sum_{i=1}^{N} (x_i - \bar{x})^2, \qquad \mathrm{SE}(\bar{x}) = \frac{s}{\sqrt{N}}.$$

Why **`N - 1`** (`ddof=1` in NumPy!) instead of `N`? Because $\bar{x}$ sits slightly *closer* to its own sample than the true $\mu$ does, stealing 1 degree of freedom. Let's prove it on 5,000 tiny samples of size $n = 6$ from $\mathcal{N}(0, 2^2)$ (true $\sigma^2 = 4$).

![Maxwell-Boltzmann speed PDF showing mode < median < mean alongside Bessel N-1 Monte Carlo proof](../Assets/fig_02_maxwell_boltzmann_and_bessel.png)

**Pause & Look!**
Naive division by $N$ gave **3.330** (systematically too small by $(n-1)/n = 5/6$!), whereas Bessel's `ddof=1` landed straight on **3.996** (true `4.000`). **Quick Bootstrap bonus:** for a clean Gaussian sample, what is the uncertainty on the median versus the mean? Resampling with replacement tells us instantly!

```python
rng_bt = np.random.default_rng(2026)
g_samp = rng_bt.normal(5.0, 1.0, size=100)
idx = rng_bt.integers(0, 100, size=(2000, 100))
bt_mean_se = g_samp[idx].mean(axis=1).std(ddof=1)
bt_med_se = np.median(g_samp[idx], axis=1).std(ddof=1)
print(f"Bootstrap SE(mean)   = {bt_mean_se:.4f} (theory: 1/sqrt(100) = 0.1000)")
print(f"Bootstrap SE(median) = {bt_med_se:.4f} (theory: ~1.253/sqrt(100) = 0.1253)")
```

**Pause & Look!**
On a spotless Gaussian, the median is about `1.25×` noisier than the mean (`0.1536` vs `0.1027`) — the exact price you pay for its superpower against outliers!

---
## Looking Ahead to Module 03
Every tool today quietly assumed your measurements were **independent** — that today's coin flip forgot yesterday's. **What happens when Nature has a *memory* in time — like Earth's breathing atmosphere — or when two variables dance together across the universe?** That brings us straight to **Mauna Loa $\mathrm{CO}_2$** and **Edwin Hubble's 1929 galaxies**!

---
## Hands-On Exercises (Try in Colab!)

> ### Exercise 2.1 — Double the Layers, Watch Bias vs. Variance
> In our 5-layer calorimeter (`gains`), try **Convenience** sampling with a *bigger* sample (`n = 500`, `gains[:500]`). Does increasing $N$ by `5×` shrink the **bias** or only the random scatter?

> ### Exercise 2.2 — Check the Exact Rutherford Variance-to-Mean Ratio
> For an ideal Poisson process, $\mathrm{Var}(k) = \mathbb{E}[k] = \lambda$ (so the **Fano factor** $\mathrm{Var}/\mathrm{Mean} = 1$). Compute the exact weighted mean, sample variance (`ddof=1`), and Fano factor of Rutherford & Geiger's 1910 counts!

> ### Exercise 2.3 — Heat Up Nitrogen Gas!
> Double the temperature of our $\mathrm{N}_2$ gas from $T = 300\text{ K}$ to $T = 600\text{ K}$. Since scale $a \propto \sqrt{T}$, check that `v_mode`, `v_median`, and `v_mean` each increase by exactly $\sqrt{2} \approx 1.414$!

> ### Exercise 2.4 — Bootstrap a 68% CI for the Sample Mean
> Using `bt_means` (2,000 bootstrap resamples of `g_samp`), find the 16th and 84th percentiles (`np.percentile`) to report the central **68% confidence interval** for the mean.
---

**← Previous:** [01: Chance, Regularity & Updating Belief](01_Chance_Regularity_and_Updating_Belief.md) · **Course Portal:** [README](../README.md) · **Next →:** [03: Signals in Time & Correlated Worlds](03_Signals_in_Time_and_Correlated_Worlds.md)
