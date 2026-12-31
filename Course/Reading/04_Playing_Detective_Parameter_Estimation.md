---
title: "Module 04: Playing Detective: Parameter Estimation"
module: "04"
track: "Unit 3 (L6–L7)"
syllabus: "U3.3b–d"
notebook: "../Notebooks/NB04_Playing_Detective_Parameter_Estimation.ipynb"
colab_url: "https://colab.research.google.com/github/sunandopatra/VU_ML/blob/main/Course/Notebooks/NB04_Playing_Detective_Parameter_Estimation.ipynb"
---

# Module 04: Playing Detective: Parameter Estimation

*Unit 3 (Lectures 6–7): MLE, OLS Diagnostics, 3-Step CERN Higgs Fit & Constraints*  
**Hands-On Companion:** [NB04_Playing_Detective_Parameter_Estimation.ipynb](../Notebooks/NB04_Playing_Detective_Parameter_Estimation.ipynb) · [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sunandopatra/VU_ML/blob/main/Course/Notebooks/NB04_Playing_Detective_Parameter_Estimation.ipynb)

> **Auto-exported textbook snapshot:** This chapter is generated directly from the live Colab notebook so every equation, story, figure, and exercise stays 100% synchronized. Click **Open in Colab** above to run every simulation yourself!

---

**Callback from Modules 02 & 03:**
Remember the three mysteries we left waiting?
- **Rutherford & Geiger (1910):** What is the *single best* decay rate $\lambda$ and its honest error bar?
- **Edwin Hubble (1929):** We saw $r = 0.79$ — now let's measure the **expansion rate $H_0$** of the universe!
- **CERN 2012 diphoton preview:** That sneaky little bump near `125 GeV` is back — and today we fit it in **three gentle mini-steps**!

Think of parameter estimation as **playing detective**: Nature leaves noisy clues (data), and we hunt for the hidden parameters $\theta$ that make those clues *most believable*.

---
## Part 1 — Maximum Likelihood Estimation (MLE): Flipping the Telescope

- **Probability** fixes the theory $\theta$ and asks: *"How likely is this data?"* → $P(\text{data} \mid \theta)$.
- **Likelihood** fixes the observed data and asks: *"Which parameter $\theta$ makes what we actually saw most probable?"* → $\mathcal{L}(\theta \mid \text{data})$.

Because multiplying thousands of tiny probabilities underflows straight to `0.0` in floating point, physicists **take the log** (turning products into sums) and **multiply by $-2$**:

$$-2\ln\mathcal{L}(\theta) = -2 \sum_{i=1}^{N} \ln P(x_i \mid \theta).$$

Why that exact factor of **`-2`**? Because near the minimum, a **1-unit climb** above the bottom ($-2\Delta\ln\mathcal{L} = 1$) gives your **$68.3\%$ ($\pm 1\sigma$) uncertainty** — matching $\Delta\chi^2 = 1$ automatically!

### 1.1 Rutherford & Geiger (1910) vs. A Single Low Count ($k = 3$)

```python
rk = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14], dtype=float)
rc = np.array([57, 203, 383, 525, 532, 408, 273, 139, 45, 27, 10, 4, 0, 1, 1], dtype=float)

def neg2_ll_pois(lam, k_arr, c_arr):
    return -2.0 * np.sum(c_arr * (k_arr * np.log(lam) - lam))

res = optimize.minimize_scalar(neg2_ll_pois, bounds=(1.0, 8.0), args=(rk, rc), method="bounded")
lam_mle = res.x
lam_se = np.sqrt(lam_mle / rc.sum())
print(f"Rutherford MLE: lambda = {lam_mle:.4f} +/- {lam_se:.4f} alphas / 7.5 s")
```

![Symmetric high-N Rutherford MLE valley compared to asymmetric single low-count k=3 Poisson likelihood](../Assets/fig_04_rutherford_mle_valley.png)

**Pause & Look!**
With $2{,}608$ windows, Rutherford's likelihood valley is a crisp parabola giving $\hat{\lambda} = 3.8715 \pm 0.0385$. With a **single rare count** ($k = 3$), the valley leans sharply right — teaching you why symmetric $\pm\sqrt{N}$ error bars break down for tiny counts!

---
## Part 2 — Gaussian MLE $\to$ Least Squares & Measuring the Universe (Hubble 1929)

When measurements have independent Gaussian errors $y_i \sim \mathcal{N}(f(x_i;\theta), \sigma_i^2)$, plug the Gaussian PDF into $-2\ln\mathcal{L}$:

$$-2\ln\mathcal{L}(\theta) = \underbrace{\sum_{i=1}^{N} \frac{(y_i - f(x_i;\theta))^2}{\sigma_i^2}}_{\chi^2(\theta)} + \text{const}.$$

**That is the entire bridge:** minimizing $\chi^2$ (Least Squares) *is* Maximum Likelihood whenever errors are Gaussian! Let's fit Edwin Hubble's 24 galaxies with Ordinary Least Squares (`statsmodels.api.OLS`) right now.

```python
hubble_names = ['S.M.C.', 'L.M.C.', 'NGC 6822', 'NGC 598 (M33)', 'NGC 221 (M32)', 'NGC 224 (M31)', 'NGC 5457 (M101)', 'NGC 4736 (M94)', 'NGC 5194 (M51)', 'NGC 4449', 'NGC 4214', 'NGC 3031 (M81)', 'NGC 3627 (M66)', 'NGC 4826 (M64)', 'NGC 5236 (M83)', 'NGC 1068 (M77)', 'NGC 5055 (M63)', 'NGC 7331', 'NGC 4258 (M106)', 'NGC 4151', 'NGC 4382 (M85)', 'NGC 4472 (M49)', 'NGC 4486 (M87)', 'NGC 4649 (M60)']
hr = np.array([0.032, 0.034, 0.214, 0.263, 0.275, 0.275, 0.45, 0.5, 0.5, 0.63, 0.8, 0.9, 0.9, 0.9, 0.9, 1.0, 1.1, 1.1, 1.4, 1.7, 2.0, 2.0, 2.0, 2.0], dtype=float)
hv = np.array([170, 290, -130, -70, -185, -220, 200, 290, 270, 200, 300, -30, 650, 150, 500, 920, 450, 500, 500, 960, 500, 850, 800, 1090], dtype=float)

ols_h = sm.OLS(hv, sm.add_constant(hr)).fit()
c_hat, H0_hat = ols_h.params
print(f"H0 = {H0_hat:.2f} +/- {ols_h.bse[1]:.2f} km/s/Mpc | intercept = {c_hat:.2f} km/s | R^2 = {ols_h.rsquared:.4f}")
```

**Pause & Look — The Cepheid Story!**
Our OLS slope is **$454.2 \pm 75.2\text{ km/s/Mpc}$** (right beside Hubble's own hand-drawn ~500 km/s/Mpc!). Wait — today's accepted value is ~**70 km/s/Mpc**! Did Hubble fail Statistics? **No!** His *math* was spotless; his Cepheid variable-star yardstick confused two types of pulsating stars, making galaxies look **7× closer** than they really are. **Systematic calibration errors don't show up inside statistical error bars!**

---
## Part 3 — Residual Forensics: Leverage ($h_{ii}$), Cook's Distance & The High-$R^2$ Lie

Never stop at `params` and `R^2`! Always check:
- **Residuals** $r_i = y_i - \hat{y}_i$: should scatter randomly around zero with no U-shape.
- **Hat diagonal (leverage) $h_{ii}$**: spots galaxies sitting far out on the $x$-axis (like Virgo at `2.0 Mpc`).
- **Cook's distance $D_i$**: combines leverage *and* residual size to flag points that yank the fitted line around!

```python
infl = ols_h.get_influence()
hat_h = infl.hat_matrix_diag
cooks_h = infl.cooks_distance[0]
top = int(np.argmax(cooks_h))
print(f"Most influential galaxy: {hubble_names[top]} (r={hr[top]} Mpc, v={hv[top]:.0f} km/s), Cook's D = {cooks_h[top]:.3f}")
```

![Hubble 1929 OLS fit, residual scatter, and Cook's distance influence check](../Assets/fig_04_hubble_ols_diagnostics.png)

And in 6 lines, watch the **High-$R^2$ Lie** — a straight line fitted to a curved law $y = x^{1.7}$ still boasts $R^2 = 0.9718$!

```python
xc = np.linspace(1.0, 10.0, 30)
yc = xc ** 1.7 + np.random.default_rng(7).normal(0, 0.8, 30)
ols_lie = sm.OLS(yc, sm.add_constant(xc)).fit()
print(f"Straight line through curved y = x^1.7: R^2 = {ols_lie.rsquared:.4f} (still high — plot residuals!)")
```

---
## Part 4 — Weighted NLLS on the CERN 2012 Higgs Spectrum (3 Gentle Mini-Steps!)

Remember our **sneak peek** from Module 02? Let's zoom in and fit the 30-bin diphoton invariant-mass spectrum (`100–160 GeV`, Poisson error bars $\sigma_i = \sqrt{{N_i}}$) calmly in three bite-sized steps.

### Mini-Step 4a — Fit *Background Only* & Look at the Residuals
First pretend there is **no Higgs boson at all** — just a smooth falling exponential QCD background: $B(m) = A\,e^{{-k(m-100)}}$.

```python
hm = np.array([101.0, 103.0, 105.0, 107.0, 109.0, 111.0, 113.0, 115.0, 117.0, 119.0, 121.0, 123.0, 125.0, 127.0, 129.0, 131.0, 133.0, 135.0, 137.0, 139.0, 141.0, 143.0, 145.0, 147.0, 149.0, 151.0, 153.0, 155.0, 157.0, 159.0], dtype=float)
hc = np.array([3996, 3765, 3549, 3383, 3144, 2886, 2618, 2516, 2278, 2170, 1993, 1984, 1984, 1771, 1480, 1418, 1391, 1269, 1131, 1050, 1026, 906, 898, 863, 745, 748, 706, 622, 601, 557], dtype=float)
herr = np.sqrt(hc)

def bkg_fn(x, A, k):
    return A * np.exp(-k * (x - 100.0))

pb_abs, cov_b_abs = optimize.curve_fit(bkg_fn, hm, hc, sigma=herr, absolute_sigma=True, p0=[4200.0, 0.035])
chi2_b = np.sum(((hc - bkg_fn(hm, *pb_abs)) / herr) ** 2)
print(f"Bkg-only: A={pb_abs[0]:.1f}, k={pb_abs[1]:.5f} | chi2/dof = {chi2_b:.2f} / 28 (reduced = {chi2_b/28:.2f})")
```

**Pause & Look!**
A reduced $\chi^2/\nu = 2.04$ is suspiciously high! Now let's move to **Mini-Step 4b** and add a Gaussian Higgs bump right on top:

$$f(m) = A\,e^{-k(m-100)} + S_0\,\exp\!\left(-\frac{(m - m_H)^2}{2\,\sigma_{\text{res}}^2}\right), \qquad \sigma_{\text{res}} = 1.7\text{ GeV}.$$

```python
def sb_fn(x, A, k, S0, mH):
    return bkg_fn(x, A, k) + S0 * np.exp(-0.5 * ((x - mH) / 1.7) ** 2)

ps_abs, cov_s_abs = optimize.curve_fit(
    sb_fn, hm, hc, sigma=herr, absolute_sigma=True,
    p0=[4200.0, 0.035, 220.0, 125.0], bounds=([1000, 0.005, 0, 115], [10000, 0.1, 1000, 135]))
chi2_s = np.sum(((hc - sb_fn(hm, *ps_abs)) / herr) ** 2)
print(f"Bkg+Sig: mH = {ps_abs[3]:.2f} +/- {np.sqrt(cov_s_abs[3,3]):.2f} GeV, S0 = {ps_abs[2]:.1f} +/- {np.sqrt(cov_s_abs[2,2]):.1f}")
print(f"         chi2/dof = {chi2_s:.2f} / 26 (reduced = {chi2_s/26:.3f}!)")
```

![Two-panel CERN 2012-calibrated diphoton spectrum comparing background-only vs signal+background fit and residuals](../Assets/fig_04_higgs_3step_fit.png)

### Mini-Step 4c — The Classic `absolute_sigma=True` vs. `False` Trap!
In SciPy's `curve_fit`, **`absolute_sigma=False` is the silent default!** It ignores the true scale of your error bars `sigma` and multiplies every parameter error by $\sqrt{\chi^2/\nu}$. Compare both settings right here:

```python
_, cov_b_rel = optimize.curve_fit(bkg_fn, hm, hc, sigma=herr, absolute_sigma=False, p0=[4200.0, 0.035])
_, cov_s_rel = optimize.curve_fit(
    sb_fn, hm, hc, sigma=herr, absolute_sigma=False,
    p0=[4200.0, 0.035, 220.0, 125.0], bounds=([1000, 0.005, 0, 115], [10000, 0.1, 1000, 135]))
print(f"Bkg-only SE(A) ratio (False/True) = {np.sqrt(cov_b_rel[0,0]/cov_b_abs[0,0]):.4f} vs sqrt(chi2/28) = {np.sqrt(chi2_b/28):.4f}")
print(f"Bkg+Sig  SE(mH) ratio (False/True) = {np.sqrt(cov_s_rel[3,3]/cov_s_abs[3,3]):.4f} vs sqrt(chi2/26) = {np.sqrt(chi2_s/26):.4f}")
```

**Pause & Look!**
When your error bars $\sigma_i = \sqrt{N_i}$ are *genuinely known*, always pass **`absolute_sigma=True`**! On the bad background-only fit ($\chi^2/28 = 2.04$), forgetting it inflated `SE(A)` by **1.429×**; on the good signal+background fit ($\chi^2/26 = 0.995$), the ratio sits right at **0.998×**. *(Mathematica equivalent: `VarianceEstimatorFunction -> (1&)`.)*

---
## Part 5 — Constrained Parameter Estimation (Physics Guardrails)

Sometimes Physics forbids certain parameter combinations! At a constrained optimum of objective $f(\theta)$ subject to $g(\theta) = 0$, the contour gradient must line up with the constraint normal (**Lagrange multiplier rule**): $\nabla f = \lambda\,\nabla g$.

Let's solve two real physics constraints:
1. **Hubble's Big-Bang Constraint $v(0) = 0$:** Zero distance means zero recession speed! Setting intercept $c = 0$ gives $\hat{H}_0 = \frac{\sum r_i v_i}{\sum r_i^2} = 423.94\text{ km/s/Mpc}$.
2. **3-Channel Decay Branching Fractions:** Raw measurements `[0.51, 0.34, 0.21]` sum to **`1.06`** — violating unitarity ($\sum \mathcal{B}_i = 1, 0 \le \mathcal{B}_i \le 1$)! We solve it both via **exact Lagrange multipliers** and **`scipy.optimize.minimize(..., method="SLSQP")`**.

```python
H0_bb = np.sum(hr * hv) / np.sum(hr ** 2)
bf_m, bf_s = np.array([0.51, 0.34, 0.21]), np.array([0.03, 0.04, 0.025])

# Exact analytical Lagrange solution: B_i = y_i - lambda * sigma_i^2
lam_lag = (bf_m.sum() - 1.0) / np.sum(bf_s ** 2)
bf_lag = bf_m - lam_lag * (bf_s ** 2)

res_bf = optimize.minimize(lambda b: np.sum(((b - bf_m) / bf_s) ** 2), x0=[0.5, 0.3, 0.2],
                           method="SLSQP", bounds=[(0, 1)] * 3,
                           constraints=[{"type": "eq", "fun": lambda b: b.sum() - 1.0}])
print(f"Hubble v(0)=0 : H0 = {H0_bb:.2f} km/s/Mpc")
print(f"SLSQP BF      : {np.round(res_bf.x, 4)} (sum = {res_bf.x.sum():.6f})")
print(f"Lagrange BF   : {np.round(bf_lag, 4)} (max diff = {np.max(np.abs(res_bf.x - bf_lag)):.2e})")
```

![Constrained Hubble v(0)=0 fit alongside 3-channel branching fractions normalized via SLSQP](../Assets/fig_04_constrained_estimation.png)

**Pause & Look!**
Notice which channel moved the *most* when enforcing $\sum \mathcal{B}_i = 1$: **`B_2`**, because it had the **largest uncertainty** (`0.04` vs `0.025`)! Constrained $\chi^2$ automatically leans on the sloppier measurement.

---
## Looking Ahead to Module 05 (Grand Finale!)
Adding the Higgs peak dropped $\chi^2$ from **`57.19`** all the way down to **`25.88`**! **Wait — could pure random noise ever mimic a bump that big?** In **Module 05**, we step into the courtroom with **Ronald Fisher**, **Rutherford (1910)**, and **CERN's July 4, 2012 discovery** to test whether we just found a new particle of Nature!

---
## Hands-On Exercises (Try in Colab!)

> ### Exercise 4.1 — Gaussian MLE With a Known $\sigma$
> Generate 200 draws from $\mathcal{N}(\mu = 5.0, \sigma = 0.8)$ (seed `42`). Minimize $-2\ln\mathcal{L}(\mu)$ with `minimize_scalar` and verify the minimum sits at the sample mean `x.mean()`.

> ### Exercise 4.2 — Drop the Highest-Cook's-Distance Galaxy
> Re-run Hubble's OLS fit after removing the single galaxy with the highest Cook's distance (`top = int(np.argmax(cooks_h))`). By how many `km/s/Mpc` does $\hat{H}_0$ shift?

> ### Exercise 4.3 — Check the Unconstrained vs. Constrained $\chi^2$ Penalty
> Compute the minimum $\chi^2$ of our 3-channel branching-fraction fit (`res_bf.x`) relative to `bf_m` and `bf_s`. With 1 constraint, how does it compare with $\chi^2_1$?

> ### Exercise 4.4 — 4-Channel Unitarity Fit With `SLSQP`
> Extend Part 5 to 4 decay channels measured as `[0.42, 0.28, 0.19, 0.15]` with errors `[0.02, 0.03, 0.02, 0.015]`. Enforce $\sum_{i=1}^4 \mathcal{B}_i = 1$ and $0 \le \mathcal{B}_i \le 1$.
---

**← Previous:** [03: Signals in Time & Correlated Worlds](03_Signals_in_Time_and_Correlated_Worlds.md) · **Course Portal:** [README](../README.md) · **Next →:** [05: Putting Nature on Trial — Chi-Square & Discovery](05_Putting_Nature_on_Trial_ChiSquare_and_Discovery.md)
