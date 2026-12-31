---
title: "Appendix A2: Practical Lab Sheets & Viva-Voce Guide"
appendix: "A2"
syllabus: "VU CRM Practical (1 Credit, 30 hrs — Viva with hands-on activity)"
---

# Appendix A2: Practical Lab Sheets & Viva-Voce Guide

**Back to:** [Course Portal](../README.md) · **Rosetta Stone:** [Appendix A1](A1_Mathematica_to_Python_Rosetta_Stone.md)

This guide maps straight onto the **1-Credit Practical (30 hrs — Viva with hands-on activity)** of the Vidyasagar University Compulsory Research Methodology (CRM) syllabus for 7th-semester B.Sc. (Hons.) Physics students at PKC Contai.

---

## Part 1: Three Graded Hands-On Practical Lab Sheets (20 Marks Each)

### Lab 1 — Estimates for Mean, Variance & Median (Sampling, Skew & Bootstrap)

- **Companion Notebooks:** [NB01](../Notebooks/NB01_Chance_Regularity_and_Updating_Belief.ipynb) & [NB02](../Notebooks/NB02_Samples_Shapes_and_Honest_Summaries.ipynb)
- **Learning Goal:** Measure unbiasedness, Bessel's $(N-1)$ correction, outlier robustness of the median vs the mean, and sampling-strategy variance reduction.
- **Procedure:**
  1. Plot the **Maxwell–Boltzmann molecular speed PDF** for $\mathrm{N}_2$ at $T = 300\text{ K}$ (`scipy.stats.maxwell`) alongside a seeded sample of $N = 10{,}000$ draws (`default_rng(1234)`).
  2. Compare theoretical vs sample **mode**, **median**, **mean**, and **variance** using *both* `ddof=0` and `ddof=1`.
  3. Inject 2 cosmic-ray glitch outliers into a 40-point laboratory sample and compare how far the **sample mean** shifts vs the **sample median**.
  4. Verify the Fano factor ($\mathrm{Var}/\mathrm{Mean}$) of **Rutherford & Geiger (1910)** alpha counts (`2,608` windows) and compare **Simple Random**, **Stratified**, and **Convenience** sampling on a 5-layer detector.
  5. Compute a 2,000-resample **bootstrap 68% CI** for both the sample mean and the sample median.
  6. *(From `NB01` Parts 2–3)* Using the embedded Hammurabi or Declaration bigram matrix, demonstrate numerically why **Disjoint ($A \cap B = \varnothing$)** events are *not* independent, and measure $P(x_2=\text{'h'} \mid x_1=\text{'t'})$ vs unconditional $P(\text{'h'})$.
- **Required Outputs:** (a) Histogram with PDF overlay marking mean, median, and mode; (b) Sampling-distribution comparison plot; (c) Printed summary lines with units/errors.
- **Grading Rubric (20 Marks):** Clean reproducible Colab run (`4`) · Correct `ddof=1` & analytical comparison (`5`) · Outlier & sampling-bias demonstration (`5`) · Bootstrap uncertainty + plots (`4`) · Interpretation & Viva clarity (`2`).

---

### Lab 2 — Method of Least Squares, Weighted Fits & $\chi^2$ Goodness-of-Fit

- **Companion Notebooks:** [NB04](../Notebooks/NB04_Playing_Detective_Parameter_Estimation.ipynb) & [NB05](../Notebooks/NB05_Putting_Nature_on_Trial_ChiSquare_and_Discovery.ipynb)
- **Learning Goal:** Perform OLS diagnostics and weighted nonlinear least squares correctly, run Pearson goodness-of-fit tests, and evaluate discovery significance with $\Delta\chi^2$.
- **Procedure:**
  1. Load **Edwin Hubble's (1929) 24 galaxies** from `NB04`, plot the OLS fit ($v = H_0 r + c$) alongside residuals and Cook's distance, and compare with the constrained Big-Bang fit $v(0) = 0$.
  2. Fit the 30-bin **CERN 2012-calibrated diphoton spectrum** (`100–160 GeV`) with (a) background-only exponential and (b) background + Gaussian peak using `scipy.optimize.curve_fit`, **once with `absolute_sigma=False` and once with `absolute_sigma=True`**. Explain the ratio $\sqrt{\chi^2/\nu}$ between the two sets of parameter errors!
  3. On `data2` from `NB05`, compare **H1 ($y = c$)** vs **H2 ($y = mx + c$)** using upper-tail `scipy.stats.chi2.sf`.
  4. Perform Pearson $\chi^2$ goodness-of-fit tests on both the 120 die rolls (`chi2 = 12.900`, `p = 0.0243`) and **Rutherford & Geiger (1910)** (pooled $k \ge 10$, `ddof=1`, $\chi^2 = 12.873$, $\nu = 9$, $p = 0.1685$).
- **Required Outputs:** (a) Hubble OLS + residuals/Cook's distance plot; (b) Two-panel Higgs fit + excess plot; (c) Rutherford GoF plot with standardized residuals; (d) Short paragraph comparing `absolute_sigma=True` vs `False` and explaining one-sided $p_{\text{local}}/2$.
- **Grading Rubric (20 Marks):** Clean OLS + residuals (`4`) · Weighted NLLS & `absolute_sigma` check (`6`) · Correct `chi2.sf` $p$-values (`5`) · Clear plots & physical interpretation (`3`) · Viva clarity (`2`).

---

### Lab 3 — Classical ML, Neural Networks & Responsible Generative AI Audit

- **Companion Notebooks:** [NB06](../Notebooks/NB06_AI_ML_in_Science_and_Classical_ML.ipynb), [NB07](../Notebooks/NB07_Neural_Networks_Backprop_and_MLPs.ipynb) / [NB08](../Notebooks/NB08_Image_Processing_and_CNNs.ipynb), and [NB09](../Notebooks/NB09_Attention_Generative_AI_and_Responsible_Research.ipynb)
- **Learning Goal:** Train and evaluate a classifier beyond raw accuracy, compare MLP vs CNN parameter efficiency, and demonstrate disciplined verification of AI-generated code/citations.
- **Procedure:**
  1. Fit Logistic Regression on `examDataLogReg` (both unregularized `C=1e9` and default `C=1.0`), plot the ROC curve, report AUC, and justify a threshold $t \neq 0.5$ for a hypothetical high-recall physics trigger.
  2. Pick one binary MNIST pair (e.g., `3 vs 8` or `4 vs 9`), train two classical classifiers, print their confusion matrices, and display 4 misclassified digits.
  3. Run either `NB07`'s ReLU MLP or `NB08`'s LeNet-5 on MNIST and report parameter count + test accuracy. **Bonus check:** verify the **Cartesian → Polar** feature transform (`NB06` Exercise 5) or break the **XOR wall** with a tiny `2 → 4 → 1` MLP (`NB07` Exercise 5), and test `NB07`'s `4 → 10 → 3` Fisher's Iris Softmax network.
  4. **Responsible AI Audit Log (Mandatory!):** Paste one short AI-assisted calculation or literature query you ran (or use `NB09`'s buggy helper), document **every bug/hallucination you caught**, attach your automated verification `assert` test, and write a 2-sentence **AI Disclosure Statement** suitable for a Methods/Acknowledgments section.
- **Required Outputs:** (a) ROC & Confusion Matrix figure; (b) Misclassified digits gallery; (c) Completed Verification & Disclosure Log.
- **Grading Rubric (20 Marks):** Logistic/ROC-AUC rigor (`5`) · MNIST benchmark + error inspection (`5`) · Neural net / CNN run (`4`) · AI Audit, `assert` test & Disclosure Statement (`6`).

---

## Part 2: 51-Question Viva-Voce Bank (With Concise Model Answers)

### Group A — Chance, Regularity, Bayes & Sampling (Modules 01–02)

1. **What is the difference between a population and a sample?**  
   A *population* is the complete set of interest (e.g., all possible $pp$ collisions); a *sample* is the finite subset we actually measure.
2. **Why do deterministic PRNGs need a seed like `default_rng(42)`?**  
   So every experiment, plot, and uncertainty estimate is 100% reproducible by other scientists and examiners.
3. **Explain Bayes' theorem in plain words for a physics detector.**  
   Posterior $\propto$ Likelihood $\times$ Prior: $P(\text{signal} \mid \text{trigger}) = P(\text{trigger} \mid \text{signal})P(\text{signal}) / P(\text{trigger})$. *Trap:* ignoring a tiny prior produces the **base-rate fallacy** (false positives swamp rare signals!).
4. **How does stratified sampling beat simple random sampling?**  
   By dividing the population into homogeneous strata and sampling within each, it eliminates cross-stratum variation—reducing estimator variance (by $3.45\times$ in `NB02`!).
5. **What causes selection/convenience bias, and does increasing sample size $N$ fix it?**  
   Non-representative sampling (e.g., measuring only the front rows of a queue). Increasing $N$ only shrinks the *error bar* around the **wrong** number—it never removes bias!
6. **State the Central Limit Theorem (CLT) and its main caveat.**  
   For i.i.d. variables with finite variance $\sigma^2$, the sample mean approaches $\mathcal{N}(\mu, \sigma^2/N)$ as $N \to \infty$ regardless of the parent shape. *Caveat:* heavy-tailed distributions with infinite variance (like Cauchy) violate CLT!
7. **Compare the standard error of the sample mean vs the sample median for a Gaussian.**  
   $\mathrm{SE}(\bar{x}) = \sigma/\sqrt{N}$, while $\mathrm{SE}(\text{median}) \approx 1.253\,\sigma/\sqrt{N}$—the median is slightly noisier on pure Gaussians, but far safer when outliers appear.

### Group B — Shapes, Honest Summaries, Time Series & Correlation (Modules 02–03)

8. **When do mean, median, and mode disagree sharply?**  
   In skewed distributions such as **Maxwell–Boltzmann molecular speeds** ($\mathrm{N}_2$ at $300\text{ K}$), where the fast right tail pulls the mean (`476.2 m/s`) above the median (`459.0 m/s`) and mode (`422.0 m/s`).
9. **Why do we divide sample variance by $N - 1$ instead of $N$ (Bessel's correction)?**  
   Because deviations $(x_i - \bar{x})$ are measured from the *sample* mean rather than the true $\mu$, losing 1 degree of freedom; dividing by $N$ systematically underestimates $\sigma^2$ by $(N-1)/N$.
10. **What is the 68.27% confidence region in 1D vs 2D Gaussian contours?**  
    In 1D it is $\Delta\chi^2 = 1.00$ ($\pm 1\sigma$); in 2D it expands to **$\Delta\chi^2 = 2.30$** (never `1.00`!).
11. **Can two variables have zero correlation ($\rho = 0$) yet still be statistically dependent?**  
    Yes! Correlation measures only *linear* dependence (e.g., $y = x^2$ on a symmetric interval has $\rho = 0$ even though $y$ is completely determined by $x$).
12. **What are the components of a classical time-series decomposition?**  
    Trend ($T_t$), Seasonality ($S_t$), and Residual/Irregular noise ($R_t$): additive $T+S+R$ when seasonal swings stay constant, multiplicative $T\cdot S\cdot R$ when swings scale with level.
13. **Why does stationarity matter in time-series analysis, and what does the ACF tell you?**  
    Stationary series have constant mean, variance, and lag-dependent covariance, making forecasts/correlations meaningful. The **ACF** measures self-similarity at lag $k$; slow decay signals a trend, while periodic spikes reveal seasonality.

### Group C — MLE, Least Squares & Constrained Estimation (Module 04)

14. **Why do we minimize $-2\ln\mathcal{L}$ instead of maximizing $\mathcal{L}$ directly?**  
    Products of many small probabilities underflow to `0.0` in floating point; taking logs turns products into sums, and the factor of $-2$ puts Gaussian likelihoods straight onto the $\chi^2$ scale!
15. **When does Least Squares equal Maximum Likelihood?**  
    When measurement errors are independent, Gaussian, and have known variances $\sigma_i^2$.
16. **In `scipy.optimize.curve_fit`, what happens if you forget `absolute_sigma=True`?**  
    SciPy multiplies the parameter covariance matrix by the reduced $\chi^2/\nu$, ignoring the absolute scale of your measurement uncertainties `sigma`.
17. **What do the hat matrix diagonal $h_{ii}$ and Cook's distance measure?**  
    $h_{ii}$ measures *leverage* (extreme $x$-position); Cook's distance combines leverage and residual size to spot single data points that unduly pull the fit.
18. **Why is a high $R^2$ alone never proof of a good model?**  
    A straight line through a curved physics law can still achieve $R^2 = 0.99$ while showing obvious U-shaped residuals! Always inspect residual plots.
19. **Give a physics example of parameter estimation with equality constraints.**  
    Fitting decay branching fractions satisfying $\sum_i \mathcal{B}_i = 1$ with inequality bounds $0 \le \mathcal{B}_i \le 1$, solved via Lagrange multipliers or `SLSQP`.
20. **Geometrically, what does the Lagrange multiplier condition $\nabla f = \lambda \nabla g$ mean?**  
    At the constrained optimum, the level curves of the objective $f$ are tangent to the constraint surface $g = 0$—moving along the allowed surface cannot improve $f$ to first order.

### Group D — $\chi^2$ Tests, $p$-Values & Discovery Significance (Module 05)

21. **Define the $\chi^2_\nu$ distribution and state its mean and variance.**  
    Sum of $\nu$ squared independent standard normals: $\mathbb{E}[\chi^2_\nu] = \nu$, $\mathrm{Var}(\chi^2_\nu) = 2\nu$. Reduced $\chi^2_\nu/\nu$ centers at $1$.
22. **What is the exact definition of a $p$-value?**  
    The probability of obtaining a test statistic *at least as extreme* as the observed value **assuming the null hypothesis $H_0$ is true**. *(Trap: it is NOT $P(H_0 \text{ is true} \mid \text{data})$!)*
23. **Why must we use `chi2.sf(x, df)` instead of `chi2.cdf(x, df)`?**  
    `cdf` integrates the *lower* tail $[0, x]$; the upper-tail $p$-value requires $[x, \infty)$, which is the survival function `sf`.
24. **When is the Pearson $\chi^2$ goodness-of-fit approximation unreliable?**  
    When expected bin counts fall below roughly $E_i \lesssim 5$; merge neighboring bins or use an exact test.
25. **How many degrees of freedom does an $r \times c$ contingency table test have, and what does Cramér's $V$ measure?**  
    $\nu = (r - 1)(c - 1)$. Cramér's $V \in [0, 1]$ measures the *strength* of association independent of sample size $N$.
26. **In the Higgs diphoton discovery, why do we divide `chi2.sf(Δχ², 1)` by 2 for $p_{\text{local}}$, and what is the Look-Elsewhere Effect?**  
    A standard $\chi^2_1$ tail is two-sided (counting both upward excesses $S>0$ and unphysical downward dips $S<0$); a resonance discovery only counts excesses, halving the local $p$-value ($p_{\text{local}} = \frac{1}{2}\,\text{chi2.sf}(\Delta\chi^2, 1)$). Scanning many independent mass windows inflates the chance of a random fluke somewhere (*Look-Elsewhere Effect* — `4.06%` for $3\sigma$ across 30 windows!), which is why HEP requires **$5\sigma$**!

### Group E — Classical ML, Logistic Regression & ROC-AUC (Module 06)

27. **Contrast classical programming, machine learning, and deep learning.**  
    Classical: Data + hand-written Rules → Answer. ML: Data + Answer → Rules (using hand-crafted features). Deep learning: Raw Data + Answer → learned features *and* Rules.
28. **Why does linear regression fail for binary classification?**  
    It is unbounded (predicting probabilities $<0$ or $>1$), sensitive to far-off outliers, and treats errors symmetrically instead of using Bernoulli log-loss.
29. **Why does default `sklearn.LogisticRegression()` differ slightly from pure MLE?**  
    Because it enables L2 regularization (`C=1.0`) by default, shrinking weights toward zero. Setting `C=1e9` recovers pure unregularized MLE.
30. **Why is accuracy misleading on imbalanced datasets (e.g., rare Higgs events)?**  
    Predicting the majority background class every time gives high accuracy (e.g., 99.9%) with zero signal recall.
31. **Define Precision, Recall (TPR), Specificity (TNR), and F1.**  
    Precision $= \mathrm{TP}/(\mathrm{TP}+\mathrm{FP})$, Recall $= \mathrm{TP}/(\mathrm{TP}+\mathrm{FN})$, Specificity $= \mathrm{TN}/(\mathrm{TN}+\mathrm{FP})$, F1 = harmonic mean of Precision and Recall.
32. **What does ROC-AUC = `0.5` vs `1.0` mean?**  
    `0.5` means no discrimination (random guessing); `1.0` means there exists a threshold separating positives and negatives perfectly.
33. **Why did Gaussian Naive Bayes underperform on MNIST `4 vs 9` (`75.3%`)?**  
    Its "naive" conditional-independence assumption breaks down completely when neighboring pixels belong to correlated strokes.

### Group F — Neural Networks, Backpropagation & CNNs (Modules 07–08)

34. **What happens if you remove all activation functions from a 10-layer MLP?**  
    The product of linear matrices collapses into a *single* linear transformation—zero extra expressive power!
35. **Why does ReLU usually train faster than Sigmoid in deep networks?**  
    Sigmoid's derivative peaks at `0.25` and shrinks exponentially for large $|z|$ (*vanishing gradient*), whereas ReLU's slope is exactly `1` for all $z > 0$.
36. **How do you verify a hand-coded backpropagation formula?**  
    Compare the analytical gradient against a central finite difference $(\mathcal{L}(w+\epsilon) - \mathcal{L}(w-\epsilon))/(2\epsilon)$; relative error should be $\lesssim 10^{-7}$ (`4.2e-9` in `NB07`!).
37. **How does a CNN shrink parameters so drastically compared to a dense MLP?**  
    Through *local receptive fields* and *weight sharing*—one tiny $5\times 5$ filter slides across the entire image instead of wiring a separate weight to every pixel (LeNet-5: `61,706` params vs MLP: `235,146`, yet `96.75%` vs `93.05%`!).
38. **What is the difference between `MaxPool2d` and `AvgPool2d`, and what shape does a `Conv2d` output have?**  
    Max pooling keeps the strongest local feature (edges); average pooling smooths. Spatial size follows $\lfloor(H + 2P - K)/S\rfloor + 1$.
39. **Why do PyTorch CNN tensors fail if you pass a Matplotlib RGB image directly?**  
    Matplotlib/NumPy use `(H, W, C)`, while PyTorch `Conv2d` requires **`(N, C, H, W)`**.

### Group G — Attention, Generative AI, Workflows & Ethics (Modules 09–10)

40. **Why are word embeddings superior to one-hot vectors?**  
    One-hot vectors are mutually orthogonal (zero similarity between `"proton"` and `"neutron"`), while dense embeddings encode semantic relationships as geometric directions.
41. **Why do we divide $QK^\top$ by $\sqrt{d_k}$ inside Scaled Dot-Product Attention?**  
    To keep dot-product variance near $1$ as dimension $d_k$ grows; otherwise `softmax` saturates near `0`/`1` and kills gradients.
42. **What is a causal mask in GPT-style Transformers?**  
    An upper-triangular $-\infty$ mask added before `softmax` so token $t$ can attend only to positions $\le t$ and never peek into the future.
43. **Contrast Autoencoders/VAEs, GANs, Diffusion Models, and Autoregressive LLMs in one sentence each.**  
    *AE/VAE:* encode to a latent manifold and decode back; *GAN:* generator duels discriminator; *Diffusion:* learn to reverse gradual Gaussian noise; *LLM:* predict next-token probabilities via Transformers.
44. **Why do LLMs hallucinate plausible-looking fake citations?**  
    They optimize next-token statistical plausibility, not ground-truth lookup—so an invented paper with a famous author and realistic journal format can score high probability!
45. **Can an AI tool be listed as a co-author on a research paper? What *must* you do instead?**  
    **No** (per COPE, ICMJE, Nature, Science, and APS policies)—an AI cannot accept accountability. You must verify all claims/code/DOIs yourself, disclose the tool/version and role in Methods/Acknowledgments, protect confidential data, and record reproducible seeds/prompts.

### Group H — `banglaml.in` Conceptual Bridges & Governance (Cross-Module)

46. **Are two mutually exclusive (disjoint) events with positive probability ever independent?**  
    **Never!** If $A \cap B = \varnothing$, then $P(A \cap B) = 0$, whereas $P(A)P(B) > 0$. Knowing $A$ occurred *guarantees* $B$ did not—maximal dependence!
47. **What did Ronald Fisher's "Lady Tasting Tea" blind 8-cup experiment teach us about $p$-values?**  
    Even a single lucky guess is easy, so Fisher designed a randomized test with 4 milk-first and 4 tea-first cups: guessing all 8 right by pure chance happens only $1/\binom{8}{4} = 1/70 \approx 1.4\%$ of the time!
48. **Why does switching from Cartesian $(x, y)$ to Polar $(r, \theta)$ turn an impossible linear classification into 100% accuracy?**  
    Because concentric rings are separated purely by radius $r$. Changing *representation* lets a simple straight cut solve a curved problem (`35.0%` → `100.0%` in `NB06`!).
49. **Why did a single-layer Perceptron hit two walls (Minsky–Papert XOR & step discontinuity)?**  
    One line cannot separate diagonal XOR corners (`50%` accuracy), and a Heaviside step has zero derivative almost everywhere with a violent jump at $0$. Adding hidden layers + smooth activations (Sigmoid/ReLU) solves both!
50. **What does permuting `[R, G, B]` channels into all `3! = 6` orders demonstrate about image tensors?**  
    An RGB image is a Rank-3 tensor `(H, W, 3)` whose last axis stores independent color-intensity planes; swapping planes changes false colors without changing spatial geometry!
51. **Briefly contrast the EU AI Act (2024) and India's IndiaAI Mission (2024).**  
    The **EU AI Act** establishes risk-tiered legal regulation (guardrails & transparency for high-risk AI); **IndiaAI** focuses on building sovereign public compute, datasets, talent, and safe sector-wide adoption across healthcare, agriculture, and education.

---

## Part 3: Pre-Viva Quick Checklist

- [ ] Can I explain `ddof=1` vs `ddof=0` and `absolute_sigma=True` vs `False` without looking at notes?
- [ ] Can I read a Confusion Matrix and compute Precision, Recall, and Specificity on the chalkboard?
- [ ] Do all my submitted Colab notebooks pass **Runtime → Run all** cleanly from top to bottom with zero errors?
- [ ] Did I click and verify *every* DOI/arXiv reference and include an **AI Disclosure Statement** if any AI tool assisted me?
