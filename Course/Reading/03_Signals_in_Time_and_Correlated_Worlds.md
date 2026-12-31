---
title: "Module 03: Signals in Time & Correlated Worlds"
module: "03"
track: "Unit 3 (L5–L6)"
syllabus: "U3.2"
notebook: "../Notebooks/NB03_Signals_in_Time_and_Correlated_Worlds.ipynb"
colab_url: "https://colab.research.google.com/github/sunandopatra/VU_ML/blob/main/Course/Notebooks/NB03_Signals_in_Time_and_Correlated_Worlds.ipynb"
---

# Module 03: Signals in Time & Correlated Worlds

*Unit 3 (Lectures 5–6): Mauna Loa CO2, Gentle ACF Ramp, Hubble (1929) & 2D Gaussian Contours*  
**Hands-On Companion:** [NB03_Signals_in_Time_and_Correlated_Worlds.ipynb](../Notebooks/NB03_Signals_in_Time_and_Correlated_Worlds.ipynb) · [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sunandopatra/VU_ML/blob/main/Course/Notebooks/NB03_Signals_in_Time_and_Correlated_Worlds.ipynb)

> **Auto-exported textbook snapshot:** This chapter is generated directly from the live Colab notebook so every equation, story, figure, and exercise stays 100% synchronized. Click **Open in Colab** above to run every simulation yourself!

---

**Callback from Module 02:** So far, every coin flip, electron, and alpha particle we studied was **independent** — throwing away the time order changed nothing.

**Now flip the switch:** *What if order in time **is** the whole signal?* Or *what if two completely different quantities move in lockstep across the cosmos?*

We will walk through two iconic datasets today:
1. **The Keeling Curve — Mauna Loa atmospheric $\mathrm{CO}_2$** (`1990–2001`, 144 real monthly readings): watching Earth inhale and exhale every single year on top of an unmistakable climb — and learning **autocorrelation (ACF)** slowly via three simple scatter plots *before* showing any correlogram!
2. **Edwin Hubble's 1929 table of 24 galaxies**: stepping effortlessly from *one series correlated with its past* to *two variables correlated with each other*, spotting the sneaky **$Y = X^2$ trap**, and meeting the **2D Gaussian $\Delta\chi^2 = 2.30$ rule**.

---
## Part 1 — One Unforgettable Time Series: Mauna Loa $\mathrm{CO}_2$

High on Hawaii's Mauna Loa volcano, Charles David Keeling began measuring background atmospheric $\mathrm{CO}_2$ in 1958. Below we load a spotless **12-year monthly slice (`1990–2001`, 144 months, zero missing values)** built right inside `statsmodels.datasets.co2` — so it works 100% offline in Colab! *(For perspective: by 2024, those monthly readings crossed **425 ppm**.)*

```python
raw_co2 = sm.datasets.co2.load_pandas().data["co2"]
try:
    co2_m = raw_co2.resample("ME").mean()
except ValueError:
    co2_m = raw_co2.resample("M").mean()
co2 = co2_m.loc["1990-01":"2001-12"]
t_yr = np.array([d.year + (d.month - 0.5) / 12.0 for d in co2.index])
print(f"Loaded {len(co2)} months | NaNs: {co2.isna().sum()} | {co2.min():.2f} -> {co2.max():.2f} ppm")
```

Notice the **two stories layered inside one wiggly line**:
- A **Trend $T_t$**: the steady upward climb over the decade (`+16.71 ppm` from 1990 to 2001).
- A **Seasonal Cycle $S_t$**: every spring–summer, Northern Hemisphere forests bloom and pull $\mathrm{CO}_2$ *down*; every autumn–winter, leaves decay and push it *back up*!
- A tiny **Residual $R_t$**: weather quirks and El Niño hiccups.

Because the annual wobble stays roughly constant in height (~`6.6 ppm` peak-to-trough), an **additive model** $y_t = T_t + S_t + R_t$ fits cleanly *(if seasonal swings grew proportionally with the level, we'd use a multiplicative model $T_t \cdot S_t \cdot R_t$)*. Let's compute a 12-month centered moving average and run `seasonal_decompose`.

```python
co2_roll12 = co2.rolling(12, center=True).mean()
decomp = seasonal_decompose(co2, model="additive", period=12)
detrended = (co2 - co2_roll12).dropna().values
print(f"Trend climb (1990 -> 2001) : +{co2.values[-12:].mean() - co2.values[:12].mean():.2f} ppm")
print(f"Seasonal peak-to-trough    : {decomp.seasonal.max() - decomp.seasonal.min():.2f} ppm")
```

![Mauna Loa CO2 (1990-2001) decomposed into Trend, Seasonal cycle, and Residual](../Assets/fig_03_mauna_loa_decomposition.png)

**Pause & Look!**
The jagged line splits effortlessly into a laser-straight climate climb, a metronome-regular planetary heartbeat, and tiny leftovers around zero.

---
## Part 2 — Stationarity & A Gentle Walk Into Autocorrelation (ACF)

A **stationary** series keeps roughly constant mean, variance, and lag-dependent memory over time. Raw Mauna Loa $\mathrm{CO}_2$ is obviously *non-stationary* (it marches uphill!). Taking a 12-month seasonal difference followed by a 1-month difference calms both the climb and the breathing cycle — check with the Augmented Dickey–Fuller (`adfuller`) test:

```python
seas_diff = co2.diff(12).diff(1).dropna().values
print(f"Raw CO2 ADF p-value        = {adfuller(co2.values)[1]:.4f}  (non-stationary!)")
print(f"Differenced CO2 ADF p-value = {adfuller(seas_diff)[1]:.4e}  (stationary!)")
```

*(Exact numbers on this slice: raw $p = 0.965$ vs differenced $p = 1.06e-05$.)*

### 2.1 Before Any ACF Formula — Just Draw Three Scatter Plots!
First-timers often blink at an "Autocorrelation Function (ACF)" bar chart and ask *"wait, what IS a lag?"* Forget the jargon for 60 seconds! Take our `detrended` $\mathrm{CO}_2$ wave (Earth's breathing cycle alone) and simply plot **today's value `y(t)`** against:
1. **Last month `y(t - 1)`** (lag 1),
2. **Six months ago `y(t - 6)`** (lag 6 — opposite season!), and
3. **One year ago `y(t - 12)`** (lag 12 — same month last year!).

```python
for lag in [1, 6, 12]:
    r_lag = np.corrcoef(detrended[lag:], detrended[:-lag])[0, 1]
    print(f"Correlation of y(t) with y(t - {lag:2d}) : r = {r_lag:+.3f}")
```

![Lag-1, Lag-6, and Lag-12 scatter plots of detrended CO2 leading directly into the full ACF plot](../Assets/fig_03_lag_scatters_to_acf.png)

**Pause & Look!**
Now the ACF plot on the far right is completely transparent — **every single vertical stem is just the slope/correlation of its scatter plot!**
- **Lag 1 ($r = +0.83$):** If $\mathrm{CO}_2$ is high this month, it is almost certainly high next month.
- **Lag 6 ($r = -0.85$):** Peak summer sits opposite peak winter — an inverted diagonal line!
- **Lag 12 ($r = +0.99$):** One full orbit around the Sun later, Earth returns to the exact same breath — and you see echoes again at **Lag 24** and **Lag 36**!

---
## Part 3 — From Self-Correlation to Two Worlds: Hubble (1929) & The $Y = X^2$ Trap

Here is the bridge: **ACF correlated one variable with its own past.** Now swap *past value* for a **second physical observable** $Y$:

$$\mathrm{Cov}(X, Y) = \frac{1}{N-1} \sum_{i=1}^{N} (x_i - \bar{x})(y_i - \bar{y}), \qquad \rho = \frac{\mathrm{Cov}(X, Y)}{s_X\,s_Y} \in [-1, +1].$$

In 1929, **Edwin Hubble** published distances $r$ (Mpc) and radial velocities $v$ (km/s) for **24 galaxies** (*PNAS* 15, 168, Table 1). Let's load his exact 24 galaxies and compute Pearson's $\rho$ — right beside a classic trick function $Y = X^2$ on $[-2, 2]$!

```python
hubble_names = ['S.M.C.', 'L.M.C.', 'NGC 6822', 'NGC 598 (M33)', 'NGC 221 (M32)', 'NGC 224 (M31)', 'NGC 5457 (M101)', 'NGC 4736 (M94)', 'NGC 5194 (M51)', 'NGC 4449', 'NGC 4214', 'NGC 3031 (M81)', 'NGC 3627 (M66)', 'NGC 4826 (M64)', 'NGC 5236 (M83)', 'NGC 1068 (M77)', 'NGC 5055 (M63)', 'NGC 7331', 'NGC 4258 (M106)', 'NGC 4151', 'NGC 4382 (M85)', 'NGC 4472 (M49)', 'NGC 4486 (M87)', 'NGC 4649 (M60)']
hr = np.array([0.032, 0.034, 0.214, 0.263, 0.275, 0.275, 0.45, 0.5, 0.5, 0.63, 0.8, 0.9, 0.9, 0.9, 0.9, 1.0, 1.1, 1.1, 1.4, 1.7, 2.0, 2.0, 2.0, 2.0], dtype=float)   # distance in Mpc
hv = np.array([170, 290, -130, -70, -185, -220, 200, 290, 270, 200, 300, -30, 650, 150, 500, 920, 450, 500, 500, 960, 500, 850, 800, 1090], dtype=float)   # velocity in km/s
r_hub, p_hub = stats.pearsonr(hr, hv)

rng_x2 = np.random.default_rng(1234)
xx = rng_x2.uniform(-2.0, 2.0, size=400)
yy = xx ** 2
print(f"Hubble (1929, n=24) : r = {r_hub:+.4f}  (p = {p_hub:.2e})")
print(f"Y = X^2 trap (n=400): r = {np.corrcoef(xx, yy)[0, 1]:+.4f}  (completely deterministic, yet r ~ 0!)")
```

![Edwin Hubble 1929 24-galaxy correlation alongside the zero-correlation Y=X^2 trap](../Assets/fig_03_hubble_and_x2_trap.png)

**Pause & Look!**
1. Even in Hubble's tiny, noisy 1929 table, distance and velocity surge together with **$r = 0.790$** ($p = 4.48e-06$)! Notice **Andromeda (M31)** sits below zero (`-220 km/s`) because local gravity inside the Local Group pulls it toward us faster than cosmic expansion pulls it away.
2. On the right, $Y$ is **100% determined** by $X$, yet Pearson $r = -0.027$! Why? Pearson $\rho$ only sees **straight-line** trends — the positive wing cancels the negative wing. **Always plot your data before trusting a single correlation number!**

---
## Part 4 — Bivariate Gaussians & The $\Delta\chi^2 = 2.30$ Surprise

When two correlated parameters $(x_1, x_2)$ follow a 2D Gaussian with covariance matrix $V$, curves of constant probability satisfy:

$$\Delta\chi^2 = (\mathbf{x} - \boldsymbol{\mu})^\top V^{-1} (\mathbf{x} - \boldsymbol{\mu}) = \text{const}.$$

In **1D**, $\Delta\chi^2 = 1.00$ ($\pm 1\sigma$) encloses **68.27%** of the probability. **Guess before running:** in **2D**, does $\Delta\chi^2 = 1.00$ still enclose 68% of the points — or much less?

```python
rng_2d = np.random.default_rng(42)
cov_pos = np.array([[1.0, 0.75], [0.75, 1.0]])
pts = rng_2d.multivariate_normal([0.0, 0.0], cov_pos, size=50_000)
dchi2 = np.sum((pts @ np.linalg.inv(cov_pos)) * pts, axis=1)
print(f"Inside Delta chi2 <= 1.00 : {100*np.mean(dchi2 <= 1.00):.2f}%  (NOT 68%!)")
print(f"Inside Delta chi2 <= 2.30 : {100*np.mean(dchi2 <= 2.30):.2f}%  (exact 2D 1-sigma!)")
```

![Bivariate Gaussian contours for rho = 0, +0.75, -0.75 showing delta chi2 = 1.00, 2.30, 6.18](../Assets/fig_03_binormal_contours_230.png)

**Pause & Look!**
Only **39.1%** of 2D Gaussian points fall inside $\Delta\chi^2 = 1.00$! To capture **68.27%** jointly in two dimensions, the contour must expand to **$\Delta\chi^2 = 2.30$** (`68.01%`), and **95%** needs `6.18`. That is a classic viva favorite — and explains why joint error ellipses on two fitted parameters are always wider than two separate 1D bars.

---
## Looking Ahead to Module 04
Today we saw Hubble's galaxies climb in a straight line — **now let's actually *measure* the expansion rate $H_0$ of the universe!** In **Module 04**, we flip the telescope around and play **Parameter Detective** on **Rutherford (1910)**, **Hubble (1929)**, and **CERN's 2012 Higgs bump**.

---
## Hands-On Exercises (Try in Colab!)

> ### Exercise 3.1 — Which Month Peaks in Mauna Loa $\mathrm{CO}_2$?
> Using `decomp.seasonal`, find the average seasonal offset for each calendar month (`1–12`). Which month is the **highest** and which is the **lowest** — and why does Northern Hemisphere vegetation explain that lag?

> ### Exercise 3.2 — What Does Lag 24 Look Like?
> Compute the correlation of `detrended[24:]` with `detrended[:-24]` (2 full years apart) and compare it with Lag 12 and Lag 18.

> ### Exercise 3.3 — Hubble Correlation Without the Virgo Cluster
> The last 4 galaxies in Hubble's table sit together in the **Virgo Cluster** at `r = 2.0 Mpc`. Drop them (`hr[:-4], hv[:-4]`) and recompute Pearson $r$. Does the expanding-universe correlation survive?

> ### Exercise 3.4 — Verify the 95.45% 2D Contour (`Delta chi2 = 6.18`)
> Using the `dchi2` array of 50,000 draws above, verify the exact fraction inside `6.18` (2D $2\sigma$) and compare with `stats.chi2.cdf(6.18, df=2)`!
---

**← Previous:** [02: Samples, Shapes & Honest Summaries](02_Samples_Shapes_and_Honest_Summaries.md) · **Course Portal:** [README](../README.md) · **Next →:** [04: Playing Detective — Parameter Estimation](04_Playing_Detective_Parameter_Estimation.md)
