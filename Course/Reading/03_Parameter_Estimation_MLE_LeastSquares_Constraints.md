---
title: "Module 03: Parameter Estimation — MLE, Least Squares & Constraints"
module: "03"
track: "Unit 3 (Lectures 5–7)"
syllabus: "U3.3b Method of maximum likelihood; U3.3c Method of least squares; U3.3d Parameter estimation with constraints"
notebook: "../Notebooks/NB03_Parameter_Estimation_MLE_LeastSquares_Constraints.ipynb"
colab_url: "https://colab.research.google.com/github/sunandopatra/VU_ML/blob/main/Course/Notebooks/NB03_Parameter_Estimation_MLE_LeastSquares_Constraints.ipynb"
---

# Module 03: Parameter Estimation — MLE, Least Squares & Constraints

**Hands-On Companion:** [NB03_Parameter_Estimation_MLE_LeastSquares_Constraints.ipynb](../Notebooks/NB03_Parameter_Estimation_MLE_LeastSquares_Constraints.ipynb) · [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sunandopatra/VU_ML/blob/main/Course/Notebooks/NB03_Parameter_Estimation_MLE_LeastSquares_Constraints.ipynb)

---

## 1. Method of Maximum Likelihood (MLE)

So far we've described data we *already* have. Now comes the fun detective game of physics: **given the noisy footprints nature left behind in our detector, which model parameters were most likely responsible?**

Suppose independent observations $\{x_1, \dots, x_N\}$ come from a PDF $f(x; \boldsymbol{\theta})$. Flipping our viewpoint around, the **likelihood** is the product of individual densities viewed as a function of the unknown parameters $\boldsymbol{\theta}$:

$$\mathcal{L}(\boldsymbol{\theta}) = \prod_{i=1}^{N} f(x_i; \boldsymbol{\theta}).$$

Because products underflow rapidly in floating-point arithmetic, we maximize $\ln \mathcal{L}(\boldsymbol{\theta})$ — or equivalently **minimize $-2\ln\mathcal{L}(\boldsymbol{\theta})$**, which connects directly to $\chi^2$ for Gaussian errors:

$$-2\ln\mathcal{L}(\mu, \sigma) = \sum_{i=1}^{N}\left[\ln(2\pi\sigma^2) + \frac{(x_i - \mu)^2}{\sigma^2}\right].$$

In `NB03`, minimizing $-2\ln\mathcal{L}$ on $50{,}000$ draws from $\mathcal{N}(0.3, 0.05)$ recovers $\hat{\mu} = 0.29989$ and $\hat{\sigma} = 0.04999$, agreeing identically with `scipy.stats.norm.fit` and the closed-form MLEs.

For **Poisson counting data** (where Gaussian approximations break down at small counts), the profile likelihood rule $\Delta(-2\ln\mathcal{L}) = 1$ yields accurate, naturally asymmetric $1\sigma$ intervals:

![Gaussian 50k MLE fit and Poisson profile likelihood interval](../Assets/fig_03_mle_gaussian_and_poisson.png)

---

## 2. Linear Least Squares & Regression Diagnostics

For a model $y = m x + c$ with homoscedastic Gaussian noise, MLE reduces to minimizing the sum of squared residuals:

$$S(m, c) = \sum_{i=1}^{N}(m x_i + c - y_i)^2.$$

On `dataLinear = [[0,1], [1,0], [3,2], [5,4]]`, the loss surface $S(m, c)$ is a smooth convex paraboloid with unique minimum $\hat{m} = 0.69492$, $\hat{c} = 0.18644$.

### Going Beyond the Best-Fit Line: Diagnostics

A fit is incomplete without inspecting residuals and influential points:
- **Fit residuals**: $e_i = y_i - \hat{y}_i$ — should look random with zero mean and constant spread.
- **Hat diagonal ($h_{ii}$)**: measures *leverage* (how extreme $x_i$ is relative to other predictors).
- **Standardized residuals**: $r_i = e_i / \sqrt{s^2(1 - h_{ii})}$ — accounts for smaller residual variance at high-leverage points.
- **Cook's distance ($D_i$)**: combines residual size and leverage to flag single points that disproportionately pull the fit (rule of thumb: investigate points with $D_i > 4/n$).

![Least-squares loss contour surface, OLS prediction band, and Cook's distance stem plot](../Assets/fig_03_ols_loss_and_diagnostics.png)

---

## 3. Weighted Nonlinear Least Squares & The `absolute_sigma` Trap

When measurements carry known, unequal uncertainties $\sigma_i$, we minimize:

$$\chi^2(\boldsymbol{\theta}) = \sum_{i=1}^{N}\left(\frac{y_i - f(\mathbf{x}_i; \boldsymbol{\theta})}{\sigma_i}\right)^2.$$

On the 10-point 2D dataset fitted to $z(x, y) = a\ln(bx + cy)$ in `NB03`:
- Best-fit parameters: $\hat{a} = 2.68807$, $\hat{b} = 0.94137$, $\hat{c} = 5.01540$
- Goodness-of-fit: $\chi^2_{\min} = 26.4970$ with $\nu = 10 - 3 = 7$, so the estimated variance scale is $s^2 = \chi^2_{\min}/\nu = 3.78528$.

> [!CAUTION]
> **The `curve_fit` error-scaling trap:**
> - With default `absolute_sigma=False`, SciPy treats `sigma` purely as **relative weights** and multiplies the covariance matrix by $s^2 = \chi^2_{\min}/\nu$. Multiplying all weights by $100$ (dividing `sigma` by $10$) leaves parameter uncertainties **unchanged**!
> - Pass **`absolute_sigma=True`** whenever `sigma` represents genuine physical measurement uncertainties ($\hat{\sigma}_a: 0.18962 \to 0.09746$, ratio $= \sqrt{s^2} = 1.94558$).

![Comparison of parameter uncertainties under absolute_sigma=False vs True and weighted residuals](../Assets/fig_03_weighted_nlm_comparison.png)

---

## 4. Parameter Estimation with Constraints (Syllabus U3.3d)

Real physics doesn't let every parameter wander wherever optimization pleases—conservation laws, probability/branching-fraction normalization ($\sum_i \mathcal{B}_i = 1$), and positivity ($\mathcal{B}_i \ge 0$, $\Gamma \ge 0$) fence in the allowed universe.

### Method of Lagrange Multipliers

To minimize $F(\boldsymbol{\theta}) = \chi^2(\boldsymbol{\theta})$ subject to equality constraint $g(\boldsymbol{\theta}) = 0$, introduce a Lagrange multiplier $\lambda$ and extremize $\mathcal{L}_{\text{Lag}}(\boldsymbol{\theta}, \lambda) = F(\boldsymbol{\theta}) - \lambda\, g(\boldsymbol{\theta})$:

$$\nabla_{\boldsymbol{\theta}} F(\boldsymbol{\theta}) = \lambda\,\nabla_{\boldsymbol{\theta}} g(\boldsymbol{\theta}), \qquad g(\boldsymbol{\theta}) = 0.$$

Geometrically, the constrained optimum occurs where a level contour of $\chi^2$ is **just tangent** to the constraint surface!

![Lagrange tangency showing chi-square contours touching the constraint line theta1 + theta2 = 1](../Assets/fig_03_constrained_estimation.png)

### Decay Branching Fractions Example (`SLSQP`)

Three independent branching-fraction measurements give $(0.41, 0.36, 0.29) \pm (0.04, 0.03, 0.03)$ — an unphysical raw sum of $1.06$. Enforcing $\sum_{i=1}^3 \mathcal{B}_i = 1$ and $\mathcal{B}_i \ge 0$ via `scipy.optimize.minimize(..., method="SLSQP")` yields $\hat{\boldsymbol{\mathcal{B}}} = (0.3818, 0.3441, 0.2741)$ (sum $= 1.000000$, $\chi^2 = 1.0588$), matching the exact Lagrange-multiplier solution $\hat{\mathcal{B}}_i = \mathcal{B}_i^{\text{obs}} - \frac{\lambda}{2}\sigma_i^2$.

---

## 5. Curated Visual & Video Resources

- **StatQuest** — [*Maximum Likelihood, clearly explained*](https://www.youtube.com/watch?v=XepXtl9YKwc) and [*Linear Regression*](https://www.youtube.com/watch?v=nk2CQITm_eo)
- **PDG Review on Statistics** — §40.2 (Point estimation: MLE & Least Squares)
- **J.R. Taylor** — *An Introduction to Error Analysis*, Ch. 8 (Least-squares fitting)

> **Next Module:** [Module 04 — $\chi^2$ Tests, Hypothesis Testing & Physics Data Combination](04_ChiSquare_Tests_and_Physics_Combination.md)
