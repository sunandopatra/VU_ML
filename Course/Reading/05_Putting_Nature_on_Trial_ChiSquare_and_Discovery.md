---
title: "Module 05: Putting Nature on Trial: Chi-Square & Discovery"
module: "05"
track: "Unit 3 (L8–L9)"
syllabus: "U3.4"
notebook: "../Notebooks/NB05_Putting_Nature_on_Trial_ChiSquare_and_Discovery.ipynb"
colab_url: "https://colab.research.google.com/github/sunandopatra/VU_ML/blob/main/Course/Notebooks/NB05_Putting_Nature_on_Trial_ChiSquare_and_Discovery.ipynb"
---

# Module 05: Putting Nature on Trial: Chi-Square & Discovery

*Unit 3 (Lectures 8–9): Fisher's Tea, Rutherford (1910) GoF, Higgs 5-Sigma & Look-Elsewhere Effect*  
**Hands-On Companion:** [NB05_Putting_Nature_on_Trial_ChiSquare_and_Discovery.ipynb](../Notebooks/NB05_Putting_Nature_on_Trial_ChiSquare_and_Discovery.ipynb) · [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sunandopatra/VU_ML/blob/main/Course/Notebooks/NB05_Putting_Nature_on_Trial_ChiSquare_and_Discovery.ipynb)

> **Auto-exported textbook snapshot:** This chapter is generated directly from the live Colab notebook so every equation, story, figure, and exercise stays 100% synchronized. Click **Open in Colab** above to run every simulation yourself!

---

**Callback from EVERY Unit 3 module:**
- From **Module 01 (Bayes):** We know $P(H \mid E) \neq P(E \mid H)$ — hold that close when we meet $p$-values!
- From **Module 02 (Shapes):** We left **Rutherford & Geiger's (1910)** bars kissing a red Poisson curve without testing them.
- From **Module 03 (Correlation):** We saw **Hubble's 24 galaxies** climb together.
- From **Module 04 (Estimation):** Adding a Gaussian Higgs bump at **`125.1 GeV`** dropped $\chi^2$ from **`57.19`** to **`25.88`**!

Today is **courtroom day**: we put Nature on trial with the **$\chi^2$ test**, watch **Rutherford (1910)** pass with flying colors, and drop the gavel on the **CERN 2012 Higgs discovery** — including why physicists divide $p_{\text{local}}$ by **2** and demand **$5\sigma$** instead of $3\sigma$!

---
## Part 1 — Building the $\chi^2_\nu$ Yardstick

If $Z_1, Z_2, \dots, Z_\nu$ are independent standard normal fluctuations $\mathcal{N}(0, 1)$, then the sum of their squares defines the **chi-square distribution** with $\nu$ degrees of freedom:

$$\chi^2_\nu = \sum_{i=1}^{\nu} Z_i^2, \qquad \mathbb{E}[\chi^2_\nu] = \nu, \qquad \mathrm{Var}(\chi^2_\nu) = 2\nu.$$

When fitting $p$ free parameters to $N$ independent points, $\nu = N - p$, and the **reduced chi-square** $\chi^2 / \nu$ concentrates right around **`1.0`**. *(Watch out for **both** extremes: $\chi^2/\nu \gg 1$ warns the model is wrong or errors are underestimated; $\chi^2/\nu \ll 1$ warns your error bars were padded too big or you overfit!)*

![Empirical Z^2 matching chi2(1), chi2 PDFs across dof, and reduced chi2/nu concentrating at 1](../Assets/fig_05_chi2_and_reduced.png)

---
## Part 2 — Courtroom Logic of $p$-Values: Fisher & The "Lady Tasting Tea"

In the 1920s in Cambridge, biologist **Muriel Bristol** claimed she could tell whether milk or tea had been poured into her cup first. **Ronald Fisher** didn't argue — he handed her **8 randomized cups** (4 milk-first, 4 tea-first) and asked her to pick the 4 milk-first cups!

Even by blind guessing, getting *all 4 right* happens exactly:

$$p = \frac{1}{\binom{8}{4}} = \frac{1}{70} \approx 1.43\%.$$

That is a **$p$-value**: *the probability of seeing a result at least this extreme **assuming the null hypothesis $H_0$ ("pure guessing") is true**.*

**Module 01 Bayes Callback!** Remember the Hogwarts owl? A $p$-value is $P(\text{extreme data} \mid H_0)$ — it is **NOT** $P(H_0 \text{ is true} \mid \text{data})$! And in Python, **always** compute the upper-tail $p$-value with **`stats.chi2.sf(chi2_obs, df=nu)`** (survival function), *never* `chi2.cdf(...)`!

```python
# Compare H1 (constant y = c, nu=5) vs H2 (line y = m*x + c, nu=4) on 6-point data2
d2 = np.array([[1, 0.7, 0.5], [2, 0.9, 0.4], [3, 0.7, 0.4], [4, 1.3, 0.5], [5, 2.5, 0.6], [6, 2.0, 0.5]], dtype=float)
x, y, s = d2[:, 0], d2[:, 1], d2[:, 2]
c1 = np.sum(y / s**2) / np.sum(1 / s**2)
chi2_h1 = np.sum(((y - c1) / s) ** 2)
res_h2 = optimize.minimize(lambda p: np.sum(((p[0]*x + p[1] - y) / s) ** 2), x0=[0.2, 0.5])
print(f"H1 (y=c)    : chi2 = {chi2_h1:.3f}, nu=5, p = {stats.chi2.sf(chi2_h1, 5):.4f}  (constant looks shaky!)")
print(f"H2 (y=mx+c) : chi2 = {res_h2.fun:.3f}, nu=4, p = {stats.chi2.sf(res_h2.fun, 4):.4f}  (straight line fits great!)")
```

![Fisher's exact 8-cup Lady Tasting Tea distribution beside H1 vs H2 fit on data2](../Assets/fig_05_tea_and_h1_h2_pvalues.png)

---
## Part 3 — Pearson's $\chi^2$ Goodness-of-Fit: Die Warm-Up & Rutherford (1910)!

To test whether binned counts $O_i$ match theoretical expectations $E_i$, compute:

$$\chi^2 = \sum_{i=1}^{k} \frac{(O_i - E_i)^2}{E_i}, \qquad \nu = k - 1 - p,$$

where $p$ is the number of parameters estimated from the data (`ddof=p` in `scipy.stats.chisquare`), and we pool sparse tail bins so every expected count stays comfortably $E_i \ge 5$. First, a quick warm-up on **120 throws of a suspect die** — then the verdict on **Rutherford & Geiger (1910)**!

```python
# Warm-up: 120 throws of a suspect six-sided die (expected 20 per face, p=0 fitted)
obs_die = np.array([12, 18, 22, 16, 19, 33])
die_res = stats.chisquare(obs_die, f_exp=np.full(6, 20.0))
print(f"Die GoF (nu=5): chi2 = {die_res.statistic:.3f}, p = {die_res.pvalue:.4f}  (fishy at alpha=0.05!)")

# Landmark Physics Test: Rutherford & Geiger (1910), k >= 10 pooled -> 11 bins, p=1 estimated lambda -> nu = 9
obs_ruth = np.array([57, 203, 383, 525, 532, 408, 273, 139, 45, 27, 16], dtype=float)
lam_r = 3.871549
exp_ruth = 2608 * np.array([stats.poisson.pmf(k, lam_r) for k in range(10)] + [stats.poisson.sf(9, lam_r)])
ruth_res = stats.chisquare(obs_ruth, f_exp=exp_ruth, ddof=1)
print(f"Rutherford GoF (nu=9): chi2 = {ruth_res.statistic:.3f}, p = {ruth_res.pvalue:.4f}, min E_i = {exp_ruth.min():.2f}")
```

![Rutherford & Geiger (1910) observed vs expected Poisson counts and standardized Pearson residuals](../Assets/fig_05_rutherford_gof.png)

**Pause & Look!**
Across **2,608 manual flashes in a dark room**, Rutherford & Geiger get $\chi^2 = 12.87$ for $\nu = 9$ (**$p = 0.168$**), with 10 of 11 residuals politely inside $\pm 2\sigma$ and one mild dip at $k=8$ (totally normal across 11 bins)! **Verdict:** radioactive decay truly is memoryless Poisson randomness.

---
## Part 4 — Contingency Tables, Independence & Cramér's $V$

When two categorical properties are tabulated as an $r \times c$ grid (say, photon *conversion class* vs *detector rapidity zone*), the null hypothesis *"independent"* predicts $E_{ij} = R_i C_j / N$ with $\nu = (r-1)(c-1)$. Because a gigantic sample size $N$ can make even a tiny quirk statistically significant, always pair $p$ with the size-free effect strength **Cramér's $V = \sqrt{\chi^2 / [N(\min(r,c)-1)]} \in [0, 1]$**.

```python
cont = np.array([
    [142, 68, 30],   # Unconverted photons: Barrel / Transition / Endcap
    [ 75, 94, 81],   # Converted photons:   Barrel / Transition / Endcap
])
chi2_c, p_c, dof_c, exp_c = stats.chi2_contingency(cont)
cramers_v = np.sqrt(chi2_c / (cont.sum() * (min(cont.shape) - 1)))
print(f"Independence test: chi2 = {chi2_c:.2f}, dof = {dof_c}, p = {p_c:.2e} | Cramer's V = {cramers_v:.3f}")
print(f"Min expected count = {exp_c.min():.1f} (>= 5 satisfied!)")
```

**Pause & Look!**
Cramér's $V = 0.313$ confirms a *genuinely strong* physical link: photons traveling through the thicker endcap detector material convert into $e^+ e^-$ pairs far more often than barrel photons!

---
## Part 5 — Nested Models ($\Delta\chi^2$) & The CERN 2012 Higgs $5\sigma$ Climax!

When a simple "null" model sits nested inside a richer "signal" model differing by $\Delta p$ parameters, **Wilks' theorem** says the improvement $\Delta\chi^2 = \chi^2_{\text{null}} - \chi^2_{\text{alt}}$ follows $\chi^2_{\Delta p}$ under the null!

First, a 6-line warm-up on **Hubble (1929)** comparing a static universe ($v = c$) against an expanding universe ($v = H_0 r + c$):

```python
hr, hv = np.array([0.032, 0.034, 0.214, 0.263, 0.275, 0.275, 0.45, 0.5, 0.5, 0.63, 0.8, 0.9, 0.9, 0.9, 0.9, 1.0, 1.1, 1.1, 1.4, 1.7, 2.0, 2.0, 2.0, 2.0]), np.array([170, 290, -130, -70, -185, -220, 200, 290, 270, 200, 300, -30, 650, 150, 500, 920, 450, 500, 500, 960, 500, 850, 800, 1090], dtype=float)
p_lin = np.polyfit(hr, hv, 1)
sig_pec = np.std(hv - np.polyval(p_lin, hr), ddof=2)  # typical peculiar velocity scatter
dchi2_hub = np.sum(((hv - hv.mean()) / sig_pec) ** 2) - np.sum(((hv - np.polyval(p_lin, hr)) / sig_pec) ** 2)
print(f"Hubble nested Delta chi2 = {dchi2_hub:.2f}  ->  Z ~ sqrt(Delta chi2) = {np.sqrt(dchi2_hub):.2f} sigma (static universe crushed!)")
```

### 5.1 Grand Finale — Putting the 125 GeV Higgs Bump on Trial!
Now bring back our Module 04 diphoton fits (`100–160 GeV`, 30 bins of `2 GeV`) and compute **how badly the background-only null loses** when we let the Higgs peak appear!

```python
hm = np.array([101.0, 103.0, 105.0, 107.0, 109.0, 111.0, 113.0, 115.0, 117.0, 119.0, 121.0, 123.0, 125.0, 127.0, 129.0, 131.0, 133.0, 135.0, 137.0, 139.0, 141.0, 143.0, 145.0, 147.0, 149.0, 151.0, 153.0, 155.0, 157.0, 159.0], dtype=float)
hc = np.array([3996, 3765, 3549, 3383, 3144, 2886, 2618, 2516, 2278, 2170, 1993, 1984, 1984, 1771, 1480, 1418, 1391, 1269, 1131, 1050, 1026, 906, 898, 863, 745, 748, 706, 622, 601, 557], dtype=float)
herr = np.sqrt(hc)

def bkg_fn(x, A, k): return A * np.exp(-k * (x - 100.0))
def sb_fn(x, A, k, S0, mH): return bkg_fn(x, A, k) + S0 * np.exp(-0.5 * ((x - mH) / 1.7) ** 2)

pb, _ = optimize.curve_fit(bkg_fn, hm, hc, sigma=herr, absolute_sigma=True, p0=[4200.0, 0.035])
ps, _ = optimize.curve_fit(sb_fn, hm, hc, sigma=herr, absolute_sigma=True,
                           p0=[4200.0, 0.035, 220.0, 125.0], bounds=([1000, 0.005, 0, 115], [10000, 0.1, 1000, 135]))
chi2_b = np.sum(((hc - bkg_fn(hm, *pb)) / herr) ** 2)
chi2_s = np.sum(((hc - sb_fn(hm, *ps)) / herr) ** 2)
dchi2_h = chi2_b - chi2_s
z_local = np.sqrt(dchi2_h)
p_local = 0.5 * stats.chi2.sf(dchi2_h, df=1)
print(f"chi2_bkg = {chi2_b:.2f} | chi2_bkg+sig = {chi2_s:.2f} | Delta chi2 = {dchi2_h:.2f}")
print(f"mH_hat = {ps[3]:.2f} GeV | Z_local = {z_local:.2f} sigma | p_local = {p_local:.2e}")
```

![Local p-value scan across 105-155 GeV plunging past the 5-sigma discovery line at 125 GeV](../Assets/fig_05_higgs_discovery_climax.png)

**Pause & Look!**
At $\hat{m}_H = 125.10\text{ GeV}$, the local significance hits **$5.60\sigma$** ($p_{\text{local}} = 1.10e-08$ — roughly **1 in 91,084,997**)! *(Honest note: ATLAS's full July 2012 paper achieved ~4.5$\sigma$ in $\gamma\gamma$ alone and **5.9$\sigma$** combining $\gamma\gamma + ZZ^* + WW^*$!)*

### 5.2 Wait — Two Clever Questions Every Physicist Asks!

1. **Why did we multiply `chi2.sf(dchi2_h, df=1)` by `0.5`?**  
   A regular $\chi^2_1$ tail is **two-sided**: it counts *both* a big **upward bump** ($S > 0$, a new particle!) *and* a big **downward dip** ($S < 0$, which cannot be a resonance!). Because we only call an **excess** ($S > 0$) a discovery, half of the random fluctuations get clipped away:
   $$p_{\text{local}} = \frac{1}{2}\,\mathrm{chi2.sf}(\Delta\chi^2, 1) = \Phi(-Z_{\text{local}}).$$

2. **What is "Local vs. Global" Significance (The Look-Elsewhere Effect)?**  
   Imagine someone buys **1 lottery ticket** and wins — miraculous! Now imagine they quietly buy **30 tickets** across the whole `100–160 GeV` spectrum and celebrate the *one* winning ticket without mentioning the 29 losers. That is the **Look-Elsewhere Effect**! Let's prove it in 8 lines: draw **20,000 pure-noise experiments**, each scanning **30 independent mass windows**, and track the *tallest* fake bump!

```python
rng_lee = np.random.default_rng(2012)
z_max_30 = rng_lee.normal(0.0, 1.0, size=(20_000, 30)).max(axis=1)
print(f"1 window  : P(Z >= 3 sigma) = {100*stats.norm.sf(3.0):.2f}%  (rare!)")
print(f"30 windows: P(max Z >= 3)   = {100*np.mean(z_max_30 >= 3.0):.2f}%  (~23x more common!)")
print(f"30 windows: P(max Z >= 5)   = {100*np.mean(z_max_30 >= 5.0):.5f}%  (THAT is why HEP demands 5 sigma!)")
```

![Distribution of maximum Z across 30 independent background-only mass windows versus a single standard normal](../Assets/fig_05_look_elsewhere_demo.png)

**Pause & Look!**
Across 30 searched mass windows, a "3$\sigma$ fluke" pops up **4.1% of the time** (roughly 1 in 25 empty runs!). Even with the Look-Elsewhere penalty for 30 windows, our 125 GeV Higgs peak ($p_{\text{global}} \approx 1 - (1 - p_{\text{local}})^{30} = 3.29e-07$) still clears the discovery bar with miles to spare.

---
## Bridge to Unit 4 — Welcome to Machine Learning (`Module 06`)!
Stand back and appreciate the arc you just completed:
1. Randomness $\to$ Regularity & Bayes (`01`)
2. Sampling, Shapes & Honest Summaries (`02`)
3. Time-Series Memory & Correlation (`03`)
4. Playing Detective with Parameters (`04`)
5. Putting Nature on Trial (`05`)

Every single step in Unit 3 assumed **we already knew the clean equation** ($v = H_0 r$, Poisson, exponential + Gaussian). **What happens when you hand a physicist a raw 784-pixel image or 100 messy detector features with *no* textbook formula?** You let the data *learn the function* — welcome to **Unit 4 (Machine Learning & AI)** in [Module 06](../Reading/06_AI_ML_in_Science_and_Classical_ML.md)!

---
## Hands-On Exercises (Try in Colab!)

> ### Exercise 5.1 — Reduced $\chi^2/\nu$ Detective
> Three students report fits with $\nu = 20$ degrees of freedom: Student A gets $\chi^2 = 19.2$, Student B gets $\chi^2 = 48.0$, and Student C gets $\chi^2 = 4.1$. Compute the upper-tail `chi2.sf` $p$-value for each and diagnose which student probably **underestimated** errors, **overestimated** errors, or got a **great fit**.

> ### Exercise 5.2 — What If We Forgot to Pool Rutherford's Tail?
> Re-run `stats.chisquare` on Rutherford's **unpooled** 15-bin counts (`k = 0..14`, where `k=12, 13, 14` have tiny expected counts $< 1$). Notice how fragile $\chi^2$ gets when $E_i < 5$!

> ### Exercise 5.3 — Why Huge $N$ Makes Tiny Quirks 'Significant'
> Multiply a nearly independent `2x2` table `[[52, 48], [48, 52]]` by `1`, `10`, and `100`. Print both $p$-value and **Cramér's $V$** — watch $p$ collapse while $V$ stays frozen!

> ### Exercise 5.4 — Look-Elsewhere Sweep ($M = 10, 30, 100$)
> Using `rng = np.random.default_rng(2012)`, estimate the probability of seeing a fake **`>= 3 sigma`** fluctuation somewhere across $M = 10$, $30$, and $100$ independent mass windows (use `10,000` trials each).
---

**← Previous:** [04: Playing Detective — Parameter Estimation](04_Playing_Detective_Parameter_Estimation.md) · **Course Portal:** [README](../README.md) · **Next →:** [06: AI/ML in Science & Classical ML](06_AI_ML_in_Science_and_Classical_ML.md)
