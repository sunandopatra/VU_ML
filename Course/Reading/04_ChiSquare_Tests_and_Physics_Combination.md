---
title: "Module 04: Chi-Square Tests, Hypothesis Testing & Physics Data Combination"
module: "04"
track: "Unit 3 (Lectures 8–9)"
syllabus: "U3.4 chi-square test"
notebook: "../Notebooks/NB04_ChiSquare_Tests_and_Physics_Combination.ipynb"
colab_url: "https://colab.research.google.com/github/sunandopatra/VU_ML/blob/main/Course/Notebooks/NB04_ChiSquare_Tests_and_Physics_Combination.ipynb"
---

# Module 04: $\chi^2$ Tests, Hypothesis Testing & Physics Data Combination

**Hands-On Companion:** [NB04_ChiSquare_Tests_and_Physics_Combination.ipynb](../Notebooks/NB04_ChiSquare_Tests_and_Physics_Combination.ipynb) · [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sunandopatra/VU_ML/blob/main/Course/Notebooks/NB04_ChiSquare_Tests_and_Physics_Combination.ipynb)

---

## 1. The $\chi^2_\nu$ and Reduced $\chi^2 / \nu$ Distributions

Fitting a curve is only half the story—anyone can draw a straight line through six dots! The real question is whether the remaining wiggles are harmless random noise or nature politely tapping us on the shoulder saying, *"Try a better hypothesis."*

If $Z_1, \dots, Z_\nu$ are independent standard normals $\mathcal{N}(0, 1)$, the sum of their squares follows the **chi-square distribution** with $\nu$ degrees of freedom:

$$\chi^2_\nu = \sum_{i=1}^{\nu} Z_i^2, \qquad \mathbb{E}[\chi^2_\nu] = \nu, \qquad \mathrm{Var}(\chi^2_\nu) = 2\nu.$$

Dividing by $\nu$ gives the **reduced chi-square** $\chi^2_\nu / \nu$, which has mean $1$ and variance $2/\nu$. As $\nu$ becomes large, its peak sharpens around $1$:

![Verification of Z^2 as chi2(1), family of chi2 PDFs, and reduced chi2/nu concentrating at 1](../Assets/fig_04_chi2_and_reduced.png)

---

## 2. Hypothesis Testing & $p$-Values

For a model fitted to $N$ independent measurements with $p$ free parameters ($\nu = N - p$), the **$p$-value** is the upper-tail probability of observing a $\chi^2$ at least as large as $\chi^2_{\min}$ assuming the hypothesis is true:

$$p\text{-value} = \int_{\chi^2_{\min}}^{\infty} f(\chi^2 \mid \nu)\, d\chi^2.$$

On the two 6-point datasets from `NB04` comparing **H1** ($y = c, \nu = 5$) against **H2** ($y = mx + c, \nu = 4$):

| Dataset | Hypothesis | Best-Fit Parameters | $\chi^2_{\min}$ | $\nu$ | $\chi^2_{\min}/\nu$ | $p$-value |
|---|---|---|---:|---:|---:|---:|
| `data1` | H1 ($y = c$) | $c = 1.358 \pm 0.225$ | $6.169$ | $5$ | $1.234$ | $0.290$ |
| `data1` | H2 ($y = mx + c$) | $m = 0.281, c = 0.454$ | $2.102$ | $4$ | $0.525$ | $0.717$ |
| `data2` | H1 ($y = c$) | $c = 1.208 \pm 0.191$ | $10.418$ | $5$ | $2.084$ | $0.064$ |
| `data2` | H2 ($y = mx + c$) | $m = 0.323, c = 0.153$ | $2.983$ | $4$ | $0.746$ | $0.561$ |

![H1 vs H2 fits and shaded chi-square p-value tail areas for data1 and data2](../Assets/fig_04_hypothesis_pvalues.png)

> [!TIP]
> **Tea Time With Ronald Fisher *(from `banglaml.in`, Feed-forward ANN – 3)*:**  
> One sunny 1920s afternoon at Rothamsted research station near London, mathematician **Ronald A. Fisher** poured tea into a cup—*then* added milk—for biologist **Muriel Bristol**. She refused it, insisting milk-first tasted unmistakably different! Amused, Fisher and a colleague staged a blind test of **8 cups** (4 milk-first, 4 tea-first). Bristol nailed *every single cup*! (Chance of guessing blindly: $1/\binom{8}{4} = 1/70 \approx 1.4\%$!) Determined to quantify when luck stops explaining results, Fisher helped launch modern hypothesis testing and experimental design—and modern chemistry later vindicated Bristol's palate too! *(We'll meet Fisher again in Module 06 with his famous Iris flower dataset—while keeping an honest eye on historical context, noting Fisher also sadly championed eugenics.)*

---

## 3. Pearson $\chi^2$ Goodness-of-Fit & Independence Tests

### Goodness-of-Fit (Binned Counts)

For $k$ mutually exclusive bins with observed counts $O_i$ and expected counts $E_i$ (all $E_i \gtrsim 5$):

$$\chi^2 = \sum_{i=1}^{k} \frac{(O_i - E_i)^2}{E_i}, \qquad \nu = k - 1 - p,$$

where $p$ is the number of parameters *estimated from the data* (`ddof=p` in `scipy.stats.chisquare`). In `NB04`, testing 120 rolls of a suspect die (`[12, 18, 22, 16, 19, 33]`) yields $\chi^2 = 12.900$ ($\nu = 5, p = 0.0243$), rejecting fairness at the 5% level.

### Test of Independence (Contingency Tables)

Given an $r \times c$ contingency table of counts $O_{ij}$, the expected counts under independence are $E_{ij} = (\text{row}_i \times \text{col}_j)/N$, with $\nu = (r-1)(c-1)$. The effect size **Cramér's $V$** is:

$$V = \sqrt{\frac{\chi^2}{N \cdot \min(r-1, c-1)}} \in [0, 1].$$

In `NB04`, the trigger-vs-topology table yields $\chi^2 = 112.522$ ($\nu = 4, p = 2.11 \times 10^{-23}, V = 0.4009$), confirming strong dependence.

---

## 4. Physics Capstone: 1D & 2D Correlated HFLAV $R(D)$–$R(D^*)$ Combination

In particle physics flavor anomalies, multiple experiments (BaBar, Belle, LHCb) measure the lepton-flavor-universality ratios $\mathcal{R}(D)$ and $\mathcal{R}(D^*)$ — often **simultaneously**, introducing correlated statistical and systematic errors!

### 1D Weighted Averages (Ignoring Cross-Correlations)

- **$\mathcal{R}(D^*)$** (6 measurements): $0.2979 \pm 0.0133$ ($\chi^2/\nu = 3.298/5$, $p = 0.654$)
- **$\mathcal{R}(D)$** (3 measurements): $0.3464 \pm 0.0313$ ($\chi^2/\nu = 2.835/2$, $p = 0.242$)

![1D weighted-average Delta-chi-square parabolas for R(D*) and R(D)](../Assets/fig_04_rd_rdst_1d.png)

### Full 2D Correlated Combination

Combining all 9 measurements with full covariance $V = V_{\text{stat}} + V_{\text{syst}}$:

$$\chi^2(\mathbf{p}) = (\mathbf{y} - A\mathbf{p})^\top V^{-1}(\mathbf{y} - A\mathbf{p}), \qquad \hat{\mathbf{p}} = (A^\top V^{-1} A)^{-1} A^\top V^{-1}\mathbf{y}.$$

Using the **exact column-4 systematic uncertainties** inside $V_{\text{syst}}$ and symmetric quadrature bands $\pm\sqrt{\sigma_{\text{stat}}^2 + \sigma_{\text{syst}}^2}$ gives:

$$\mathcal{R}(D) = 0.3387 \pm 0.0298, \qquad \mathcal{R}(D^*) = 0.2971 \pm 0.0133, \qquad \rho = -0.3865, \qquad \chi^2/\nu = 8.766 / 7 \;\; (p = 0.270).$$

![2D correlated combination of R(D) and R(D*) with individual experiment ellipses, single-observable bands, and combined contours](../Assets/fig_04_hflav_2d_combination.png)

> [!NOTE]
> **Reproducibility Note vs the Legacy Mathematica `.wb`:**  
> In `HandsOn_SunandoPatra_PKC_2026 - Copy.wb` (Cell 388), `sysCov` inadvertently multiplied `sysCorr` by column 3 (`stat`) instead of column 4 (`syst`), yielding $\mathcal{R}(D) = 0.3422 \pm 0.0374$, $\mathcal{R}(D^*) = 0.2944 \pm 0.0136$, $\chi^2 = 6.794$. With your approval, `NB04` uses the physically exact column-4 `sysCov` as the primary result and prints the legacy number as a side-by-side footnote.

---

## 5. Curated Visual & Video Resources

- **StatQuest** — [*Chi-Square Test*](https://www.youtube.com/watch?v=7_cs1YlZoug) and [*p-values, clearly explained*](https://www.youtube.com/watch?v=vemZtEM63GY)
- **PDG Review on Statistics** — §40.3 (Hypothesis tests, goodness-of-fit, $\Delta\chi^2$ intervals)
- **J.R. Taylor** — *An Introduction to Error Analysis*, Ch. 12 (The $\chi^2$ Test)

> **Next Step:** Companion Mathematica WolfBook supplement (`Unit3_Statistics_Supplement_PKC_2026.wb`), followed by **Unit 4 — AI & ML in Research** ([Module 05](05_AI_ML_in_Science_and_Classical_ML.md)).
