---
title: "Module 02: Distributions, Descriptive Statistics, Covariance & Time-Series"
module: "02"
track: "Unit 3 (Lectures 3–4)"
syllabus: "U3.2 Analysis of time series data; U3.3a Estimates for mean, variance, and median"
notebook: "../Notebooks/NB02_Distributions_Descriptive_Stats_and_TimeSeries.ipynb"
colab_url: "https://colab.research.google.com/github/sunandopatra/VU_ML/blob/main/Course/Notebooks/NB02_Distributions_Descriptive_Stats_and_TimeSeries.ipynb"
---

# Module 02: Distributions, Descriptive Statistics, Covariance & Time-Series

**Hands-On Companion:** [NB02_Distributions_Descriptive_Stats_and_TimeSeries.ipynb](../Notebooks/NB02_Distributions_Descriptive_Stats_and_TimeSeries.ipynb) · [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sunandopatra/VU_ML/blob/main/Course/Notebooks/NB02_Distributions_Descriptive_Stats_and_TimeSeries.ipynb)

---

## 1. PDF, CDF & Density-Normalized Histograms

In Module 01 we watched chaos settle into crisp patterns—first in fractals, then in Hammurabi's letters and sampling trials. Now let's give those shapes proper mathematical clothes! For a continuous random variable $x$ with **probability density function (PDF)** $f(x)$, the probability of observing $x \in [x, x+dx]$ is $f(x)\,dx$, normalized by $\int_{-\infty}^{\infty} f(x)\,dx = 1$. The **cumulative distribution function (CDF)** is $F(t) = P(x < t) = \int_{-\infty}^t f(x)\,dx$, which rises monotonically from $0$ to $1$.

When comparing a sample histogram against a theoretical PDF, **never** plot raw counts — normalize the histogram to unit total area (`density=True`). As $n$ increases and bin width $\Delta x$ shrinks, the empirical histogram converges smoothly to $f(x)$:

![Count vs PDF-normalized histograms for N(5,1) at n=100, 1000, 10000](../Assets/fig_02_normal_histograms.png)

---

## 2. Descriptive Statistics on a Skewed Distribution

On a symmetric Gaussian, the mean, median, and mode all coincide. On a skewed physics distribution such as the **Noncentral $F$-ratio** $\mathrm{NCF}(\nu_1 = 6, \nu_2 = 10, \lambda = 5)$, all three separate cleanly ($\text{Mode} < \text{Median} < \text{Mean}$):

| Statistic | Definition | Exact Analytical Value | 10,000-Sample Estimate (`NB02`) |
|---|---|---:|---:|
| **Mean** $\langle x \rangle$ | $\int x f(x)\,dx$ | $2.291667$ | $2.286369$ |
| **Median** $\tilde{x}$ | $F(\tilde{x}) = 0.5$ | $1.797921$ | $1.831664$ |
| **Mode** | $\arg\max_x f(x)$ | $1.132358$ (peak $0.386391$) | — |
| **Variance** $\sigma^2$ | $\langle (x-\mu)^2 \rangle$ | $3.602431$ | $3.251420$ (`ddof=1`) |
| **Std. Dev.** $\sigma$ | $\sqrt{\mathrm{Var}(x)}$ | $1.898007$ | $1.803170$ |
| **Skewness** | $\mu_3 / \sigma^3$ | $3.627951$ | — |
| **Excess Kurtosis** | $\mu_4 / \sigma^4 - 3$ | $45.381623$ | — |
| **FWHM** | Width at $f(x) = f_{\text{mode}}/2$ | $[0.4318,\; 2.5923] \Rightarrow 2.1605$ | — |

> *Note:* Because $\mathrm{NCF}(6, 10, 5)$ has a very heavy right tail (excess kurtosis $> 45$!), a finite 10k sample can still show noticeable sampling variance in $\hat{s}^2$.

![Central tendencies and FWHM on Noncentral F(6, 10, 5)](../Assets/fig_02_ncf_central_fwhm.png)

### Why Sample Variance Divides by $N - 1$ (Bessel's Correction)

Because the sample mean $\bar{x}$ minimizes $\sum (x_i - c)^2$, residuals around $\bar{x}$ are slightly smaller than residuals around the true $\mu$. Dividing by $N$ (`ddof=0`) systematically **underestimates** $\sigma^2$ by the factor $(N-1)/N$. Dividing by $N-1$ (`ddof=1`):

$$s^2 = \frac{1}{N-1}\sum_{i=1}^{N}(x_i - \bar{x})^2$$

yields an **unbiased** estimator $\langle s^2 \rangle = \sigma^2$. Exercise 2.2 proves this numerically with $n = 8$.

---

## 3. 1D & 2D Gaussians, Covariance & $\Delta\chi^2$ Contours

For a 1D Gaussian $\mathcal{N}(\mu, \sigma)$, the symmetric coverage within $\pm n\sigma$ is $\mathrm{erf}(n/\sqrt{2})$:

| $n\sigma$ | Coverage (%) | 1D $\Delta\chi^2$ ($\nu = 1$) | 2D $\Delta\chi^2$ ($\nu = 2$) |
|---:|---:|---:|---:|
| $1\sigma$ | $68.2689\%$ | $1.0000$ | **$2.2957$** |
| $2\sigma$ | $95.4500\%$ | $4.0000$ | $6.1801$ |
| $3\sigma$ | $99.7300\%$ | $9.0000$ | $11.8292$ |
| $4\sigma$ | $99.9937\%$ | $16.0000$ | $19.3339$ |

The **covariance matrix** $V_{ij} = \langle (x_i - \mu_i)(x_j - \mu_j) \rangle$ and dimensionless **correlation matrix** $\rho_{ij} = V_{ij}/\sqrt{V_{ii} V_{jj}}$ govern the bivariate Gaussian exponent:

$$-2\ln f(x, y) = \text{const} + (\mathbf{x} - \boldsymbol{\mu})^\top V^{-1}(\mathbf{x} - \boldsymbol{\mu}) = \text{const} + \frac{1}{1-\rho^2}\!\left[\frac{(x-\mu_1)^2}{\sigma_1^2} + \frac{(y-\mu_2)^2}{\sigma_2^2} - \frac{2\rho(x-\mu_1)(y-\mu_2)}{\sigma_1\sigma_2}\right].$$

That quadratic form follows a **$\chi^2_{\nu=2}$ distribution**, explaining why $\Delta\chi^2 = 1$ encloses only **$39.3\%$** of the probability in 2D (its 1D *projections* give $\pm 1\sigma$ marginalized intervals), whereas **$68.27\%$** requires $\Delta\chi^2 = 2.30$ and **$95\%$** requires $\Delta\chi^2 = 5.99$!

![Bivariate normal scatter and Delta-chi-square contours for rho=0 and rho=0.7](../Assets/fig_02_binormal_contours.png)

> [!WARNING]
> **Zero correlation $\ne$ independence.** Correlation $\rho$ measures only *linear* association. If $X \sim \mathcal{N}(0, 1)$ and $Y = X^2$ (Exercise 2.3), $\rho(X, Y) \approx 0$ even though $Y$ is 100% determined by $X$!

---

## 4. Analysis of Time-Series Data (Syllabus U3.2)

Not every dataset politely shuffles itself into independent coin tosses. When measurements arrive in time order—solar cycles, cosmic-ray monitors, temperature drifts, seismic signals—today's reading remembers yesterday's! Sequential measurements $Y_1, Y_2, \dots, Y_T$ are **autocorrelated**, quietly breaking the independent-samples assumption of elementary statistics.

1. **Additive Decomposition**: Separate the series into slow **Trend** $T_t$, repeating **Seasonal** component $S_t$, and random **Residual** $R_t$:
   $$Y_t = T_t + S_t + R_t.$$
2. **Moving Average**: A centered window average smooths short-timescale noise to highlight the underlying cycle or drift.
3. **Autocorrelation Function (ACF)**: Measures the correlation $\rho_k = \mathrm{Corr}(Y_t, Y_{t-k})$ at lag $k$. Periodic signals produce oscillating peaks at multiples of the period!
4. **Stationarity & Differencing**: Many forecasting methods require constant mean and variance over time. The **Augmented Dickey-Fuller (ADF)** test checks for a stochastic unit root; note that a *deterministic* sine wave can confuse a naive ADF check after first-differencing (`NB02`: raw ADF $= -3.103, p = 0.026$; differenced ADF $= -1.173, p = 0.685$ due to the strong residual 11-year oscillation — always inspect plots and ACF alongside any single $p$-value!).

![Solar-activity proxy time series, trend, seasonal component, and ACF](../Assets/fig_02_timeseries_decomposition_acf.png)

---

## 5. Curated Visual & Video Resources

- **StatQuest** — [*Normal Distribution*](https://www.youtube.com/watch?v=rzFX5NWojp0), [*Why divide by $n-1$?*](https://www.youtube.com/watch?v=sJVivjuMfWA), [*Covariance & Correlation*](https://www.youtube.com/watch?v=qtaqvPAeEJY)
- **PDG Review on Statistics** — §40.1 (Probability, distributions, moments)
- **J.R. Taylor** — *An Introduction to Error Analysis*, Ch. 4–5

> **Next Module:** [Module 03 — Parameter Estimation: MLE, Least Squares & Constraints](03_Parameter_Estimation_MLE_LeastSquares_Constraints.md)
