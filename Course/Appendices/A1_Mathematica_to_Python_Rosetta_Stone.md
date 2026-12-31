---
title: "Appendix A1: Mathematica ↔ Python Rosetta Stone"
appendix: "A1"
audience: "Students & Instructors transitioning from Wolfram Language to Python"
---

# Appendix A1: Mathematica ↔ Python Rosetta Stone

**Back to:** [Course Portal](../README.md) · **WolfBook Supplement:** [Unit3_Statistics_Supplement_PKC_2026.wb](../Mathematica_Supplement/Unit3_Statistics_Supplement_PKC_2026.wb)

Every Python notebook in this course (`NB00`–`NB10`) faithfully mirrors Dr. Sunando K. Patra's Mathematica/WolfBook classroom notebooks (`HandsOn_SunandoPatra_PKC_2026.wb`, `Unit3_Statistics_Supplement_PKC_2026.wb`, and the `OMRGroup/*.nb` series). Whether you are checking an equation in Mathematica or porting your own research code to Google Colab, use this side-by-side guide as your quick translation sheet.

---

## 1. Core Arrays, Randomness & Interactive Plotting

| Task | Mathematica / WolfBook | Python (`NumPy` / `Matplotlib` / `ipywidgets`) |
|---|---|---|
| Equally spaced grid | `Range[0, 10, 0.5]` / `Subdivide[0, 10, 20]` | `np.arange(0, 10.1, 0.5)` / `np.linspace(0, 10, 21)` |
| Reproducible PRNG seed | `SeedRandom[1234]` | `rng = np.random.default_rng(1234)` |
| Random draws | `RandomVariate[NormalDistribution[5, 1], 1000]` | `rng.normal(5.0, 1.0, size=1000)` |
| List mapping | `f /@ list` or `Table[f[x], {x, list}]` | Vectorized `f(arr)` or `[f(x) for x in lst]` |
| Matrix multiplication | `A . B` | `A @ B` (or `np.matmul(A, B)`) |
| Density histogram | `Histogram[data, {bw}, "PDF"]` | `plt.hist(data, bins=..., density=True)` |
| Scatter / overlay plots | `Show[ListPlot[...], Plot[...]]` | Call `plt.scatter(...)` and `plt.plot(...)` on the same axes |
| Interactive slider | `Manipulate[expr, {p, 0.1, 0.9}]` | `ipywidgets.interact(fn, p=(0.1, 0.9, 0.05))` |
| Array shape / rank | `Dimensions[tensor]` / `TensorRank[tensor]` | `arr.shape` / `arr.ndim` |

---

## 2. Probability, Distributions & Descriptive Statistics (`NB01`–`NB02`)

| Task | Mathematica / WolfBook | Python (`NumPy` / `SciPy`) |
|---|---|---|
| Normal distribution | `NormalDistribution[mu, sigma]` | `scipy.stats.norm(loc=mu, scale=sigma)` |
| Poisson & Maxwell–Boltzmann | `PoissonDistribution[lam]`, `MaxwellDistribution[a]` | `scipy.stats.poisson(mu=lam)`, `scipy.stats.maxwell(scale=a)` |
| PDF, CDF, Quantile | `PDF[d, x]`, `CDF[d, x]`, `InverseCDF[d, q]` | `d.pdf(x)`, `d.cdf(x)`, `d.ppf(q)` |
| Upper-tail survival ($p$-value) | `1 - CDF[d, x]` or `SurvivalFunction[d, x]` | `d.sf(x)` *(preferred — avoids cancellation!)* |
| Sample mean & median | `Mean[x]`, `Median[x]` | `np.mean(x)`, `np.median(x)` |
| Sample variance & std (Bessel $N-1$) | `Variance[x]`, `StandardDeviation[x]` | `np.var(x, ddof=1)`, `np.std(x, ddof=1)` |
| Skewness & excess kurtosis | `Skewness[x]`, `Kurtosis[x] - 3` | `scipy.stats.skew(x)`, `scipy.stats.kurtosis(x)` |
| 2D Gaussian | `BinormalDistribution[{mx,my}, {sx,sy}, rho]` | `scipy.stats.multivariate_normal(mean, cov)` |
| Covariance & correlation | `Covariance[X]`, `Correlation[X]` | `np.cov(X, rowvar=False)`, `np.corrcoef(X, rowvar=False)` |

---

## 3. Time Series, Parameter Estimation & $\chi^2$ Tests (`NB03`–`NB05`)

| Task | Mathematica / WolfBook | Python (`SciPy` / `Statsmodels`) |
|---|---|---|
| Moving average | `MovingAverage[y, k]` | `pd.Series(y).rolling(k).mean()` |
| Autocorrelation (ACF) | `CorrelationFunction[ts, {0, lag}]` | `statsmodels.tsa.stattools.acf(y, nlags=lag)` |
| Trend / seasonal decomposition | `TimeSeries` + smoothing / residual | `statsmodels.tsa.seasonal.seasonal_decompose(...)` |
| Unconstrained optimization | `NMinimize[f[x], x]` / `FindMinimum[...]` | `scipy.optimize.minimize(f, x0=...)` |
| Constrained optimization | `NMinimize[{f, g == 0, h >= 0}, x]` | `scipy.optimize.minimize(f, x0, method="SLSQP", bounds=..., constraints=...)` |
| Ordinary Least Squares (OLS) | `LinearModelFit[data, x, x]` | `statsmodels.api.OLS(y, sm.add_constant(x)).fit()` |
| Influence / Cook's distance | `lmf["CookDistances"]`, `lmf["HatDiagonal"]` | `res.get_influence().cooks_distance[0]`, `.hat_matrix_diag` |
| Weighted NLLS (known $\sigma_i$) | `NonlinearModelFit[d, m, p, v, Weights -> 1/err^2, VarianceEstimatorFunction -> (1&)]` | `scipy.optimize.curve_fit(m, x, y, sigma=err, absolute_sigma=True)` |
| $\chi^2$ distribution | `ChiSquareDistribution[dof]` | `scipy.stats.chi2(df=dof)` |
| Pearson GoF test | `PearsonChiSquareTest[obs, dist]` | `scipy.stats.chisquare(f_obs, f_exp, ddof=p)` |
| Contingency independence | `PearsonChiSquareTest[...]` / manual $\sum (O-E)^2/E$ | `scipy.stats.chi2_contingency(table)` |

---

## 4. Classical ML & Deep Learning (`NB06`–`NB10`, `OMRGroup`)

| Task | Mathematica / WolfBook (`OMRGroup`) | Python (`Scikit-learn` / `PyTorch`) |
|---|---|---|
| Logistic regression (unreg. MLE) | `LogitModelFit[data, x, x]` | `LogisticRegression(C=1e9, max_iter=5000)` |
| Quick classifier zoo | `Classify[train, Method -> "RandomForest"]` | `RandomForestClassifier()`, `SVC()`, `HistGradientBoostingClassifier()`, etc. |
| Confusion matrix & ROC-AUC | `ClassifierMeasurements[c, test, "ConfusionMatrix"]` | `confusion_matrix(y, pred)`, `roc_auc_score(y, prob)` |
| Sequential layers | `NetChain[{...}]` | `nn.Sequential(...)` |
| General DAG / skip / attention | `NetGraph[{...}, {...}]` | Custom `class Model(nn.Module)` |
| Dense layer | `LinearLayer[n]` | `nn.Linear(in_features, n)` |
| Activations | `ElementwiseLayer["ReLU"]`, `LogisticSigmoid` | `nn.ReLU()`, `nn.Sigmoid()`, `nn.Tanh()` |
| 2D convolution & pooling | `ConvolutionLayer[c, {k, k}]`, `PoolingLayer[2]` | `nn.Conv2d(in_c, c, k)`, `nn.MaxPool2d(2)` |
| Recurrent layers | `BasicRecurrentLayer[h]`, `LongShortTermMemoryLayer[h]` | `nn.RNN(in_d, h, batch_first=True)`, `nn.LSTM(...)` |
| Dot-product attention | `AttentionLayer["Dot"]` | `F.softmax((Q @ K.T) / sqrt(d_k), dim=-1) @ V` |
| Training loop | `NetTrain[net, data, ...]` | Explicit `zero_grad() -> forward -> loss -> backward() -> step()` |
| Inspect feature maps | `NetExtract[net, layerName]` | Run sub-layers or attach a PyTorch forward hook |
| `ImageIdentify[img]` | `torchvision.models.mobilenet_v3_small(weights="DEFAULT")` |
| `FindTextualAnswer[text, q]` | `transformers.pipeline("question-answering", ...)` |
| `FindDistribution[data]` | Compare `scipy.stats.*.fit` via AIC/BIC or KS test |
| `NetInitialize[net]` | Automatic on `nn.Module` creation (requires explicit `in_features`!) |
| `NetEncoder` / `NetDecoder` | Preprocessing transforms / `torch.softmax` + `argmax` class mapping |
| `ColorCombine[Permutations[ColorSeparate[img]]]` | `[img[:, :, list(p)] for p in itertools.permutations([0, 1, 2])]` |

---

## 5. Top 8 Subtle Translation Pitfalls (Read Before Viva!)

1. **1-Based vs 0-Based Indexing:** Mathematica's `list[[1]]` is Python's `arr[0]`. Always double-check matrix slices when porting correlation tables (`statCorr[[i, j]]`).
2. **Bessel's Correction Default:** Mathematica's `Variance[x]` and `StandardDeviation[x]` divide by **`N - 1`**, whereas `np.var(x)` and `np.std(x)` default to **`N`** (`ddof=0`)! Always pass `ddof=1` for sample estimates.
3. **Weighted Least Squares Errors (`sigma` vs `weights` & `absolute_sigma`):**
   - Mathematica takes **`Weights -> 1 / err^2`**. SciPy's `curve_fit` takes **`sigma = err`** (not squared, not inverted!).
   - Without **`absolute_sigma=True`**, `curve_fit` silently rescales your parameter errors by $\sqrt{\chi^2/\nu}$—losing exact equivalence with `VarianceEstimatorFunction -> (1&)`.
4. **Logistic Regression Regularization:** Mathematica's `LogitModelFit` computes **unregularized MLE**. `sklearn.linear_model.LogisticRegression()` applies **L2 penalty (`C = 1.0`) by default**, gently shrinking slopes. Pass `C=1e9` when you want pure MLE parity.
5. **Image / Tensor Channel Order:** Mathematica, NumPy, and Matplotlib store RGB images as **`(Height, Width, Channels)`**. PyTorch `nn.Conv2d` expects **`(Batch, Channels, Height, Width)`** (`NCHW`).
6. **Convolution vs Cross-Correlation:** `ImageConvolve[..., Padding -> None]` flips the kernel $180^\circ$ (mathematical convolution). CNN layers and `scipy.signal.correlate2d(..., mode="valid")` skip the flip (cross-correlation)—identical for symmetric kernels like Box/Gaussian blur, opposite sign for asymmetric edge kernels like Sobel!
7. **Upper-Tail $p$-Values:** Always use **`scipy.stats.chi2.sf(chi2_obs, df=dof)`** (mirroring `1 - CDF[...]`). Accidentally calling `chi2.cdf(...)` gives the *lower* tail and flips your hypothesis conclusion—exactly like Bug #3 in [Module 09](../Reading/09_Attention_Generative_AI_and_Responsible_Research.md)!
8. **Banker's Rounding:** Both Mathematica's `Round` and Python's `round()` round `.5` to the *nearest even* integer (`round(2.35, 1) -> 2.4`, `round(2.65, 1) -> 2.6`). That's why [NB00](../Notebooks/NB00_Python_and_Colab_Crash_Course.ipynb) writes an explicit `round_half_up` helper using `Decimal`.

---

## 6. Verified Anchor Parity Benchmarks

Every numerical anchor below was checked directly across both languages during course construction:

| Benchmark | Module | Verified Result | Parity Check |
|---|---:|---|---|
| Hammurabi & Declaration Bigram Ensembles | [NB01](../Notebooks/NB01_Chance_Regularity_and_Updating_Belief.ipynb) | `th` jump: **`6.73×`** (Hammurabi), **`6.57×`** (Declaration); Hogwarts **`9.02%`**, Trigger **`8.94%`** | Mirrors `StatPost1/2.nb` MacKay framework |
| Maxwell–Boltzmann ($\mathrm{N}_2, 300\text{ K}$) & Bessel | [NB02](../Notebooks/NB02_Samples_Shapes_and_Honest_Summaries.ipynb) | Mode **`422.0`**, Median **`459.0`**, Mean **`476.2 m/s`**; `ddof=1` **`3.996`** vs `ddof=0` **`3.330`** | Exact analytical + MC check |
| Mauna Loa $\mathrm{CO}_2$ (`1990–2001`) | [NB03](../Notebooks/NB03_Signals_in_Time_and_Correlated_Worlds.ipynb) | Lag-1 **`+0.831`**, Lag-6 **`-0.847`**, Lag-12 **`+0.990`**; 2D $\Delta\chi^2 \le 2.30$: **`68.01%`** | Exact `statsmodels` offline slice |
| Rutherford & Geiger (1910) MLE & GoF | [NB04](../Notebooks/NB04_Playing_Detective_Parameter_Estimation.ipynb) / [NB05](../Notebooks/NB05_Putting_Nature_on_Trial_ChiSquare_and_Discovery.ipynb) | $\hat{\lambda} = 3.87155 \pm 0.03853$; pooled GoF $\chi^2 = 12.873$, $\nu = 9$, $p = 0.1685$ | Exact *Phil. Mag.* 1910 table |
| Hubble (1929) 24 Galaxies | [NB03](../Notebooks/NB03_Signals_in_Time_and_Correlated_Worlds.ipynb) / [NB04](../Notebooks/NB04_Playing_Detective_Parameter_Estimation.ipynb) | $r = 0.7896$; OLS $H_0 = 454.16 \pm 75.24$; $v(0)=0$: **$423.94\text{ km/s/Mpc}$** | Exact *PNAS* 1929 Table 1 |
| CERN 2012-Calibrated Diphoton Fit & Discovery | [NB04](../Notebooks/NB04_Playing_Detective_Parameter_Estimation.ipynb) / [NB05](../Notebooks/NB05_Putting_Nature_on_Trial_ChiSquare_and_Discovery.ipynb) | $\hat{m}_H = 125.10 \pm 0.40\text{ GeV}$; $\chi^2: 57.19 \to 25.88$, $\Delta\chi^2 = 31.31$, $Z_{\text{local}} = 5.60\sigma$ | `p_local = 1.10e-08` (one-sided) |
| `examDataLogReg` MLE | [NB06](../Notebooks/NB06_AI_ML_in_Science_and_Classical_ML.ipynb) | $\beta_0 = -4.0777$, $\beta_1 = 1.5047$, $P(2.95) = 0.5893$, AUC `0.895` | Matches `sklearn(C=1e9)` & textbook |
| Cartesian → Polar Concentric Rings | [NB06](../Notebooks/NB06_AI_ML_in_Science_and_Classical_ML.ipynb) | Acc: **`35.0%`** → **`100.0%`**, AUC: `0.561` → **`1.000`** | Mirrors `golpo2.html` representation shift |
| Affine Layer `W·x + b` & Iris `4→10→3` MLP | [NB07](../Notebooks/NB07_Neural_Networks_Backprop_and_MLPs.ipynb) | Affine diff = **`0.0`**; Iris `83` params, **`91.1%`** test | Mirrors `post5/6/7.nb` `net2` |
| `mario8Bit` $3\times 3$ Box filter | [NB08](../Notebooks/NB08_Image_Processing_and_CNNs.ipynb) | Output `(14, 10)` from `(16, 12)` input | Max diff vs `correlate2d` = **`0.0`** |
| Manual `rnn_step` vs `nn.RNN` | [NB10](../Notebooks/NB10_Bonus_Sequence_Learning_RNN_LSTM_Attention.ipynb) | 5-step sequence hidden states | Max abs diff = **`1.22 × 10⁻⁷`** |
