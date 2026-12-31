---
title: "Module 00: Python & Google Colab Crash Course for Physicists"
module: "00"
track: "Refresher"
syllabus: "Preparation for Unit 3 (Statistics) & Unit 4 (AI/ML)"
notebook: "../Notebooks/NB00_Python_and_Colab_Crash_Course.ipynb"
colab_url: "https://colab.research.google.com/github/sunandopatra/VU_ML/blob/main/Course/Notebooks/NB00_Python_and_Colab_Crash_Course.ipynb"
---

# Module 00: Python & Google Colab Crash Course for Physicists

**Hands-On Companion:** [NB00_Python_and_Colab_Crash_Course.ipynb](../Notebooks/NB00_Python_and_Colab_Crash_Course.ipynb) · [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sunandopatra/VU_ML/blob/main/Course/Notebooks/NB00_Python_and_Colab_Crash_Course.ipynb)

---

## 1. Why Google Colab?

Every notebook in this course runs **free in your browser** via **Google Colab** with zero local installation:
- **Pre-installed scientific stack**: `numpy`, `scipy`, `pandas`, `statsmodels`, `matplotlib`, `scikit-learn`, `torch`, `torchvision`, and `ipywidgets`.
- **Save a personal copy**: Click **File → Save a copy in Drive** before editing exercises so your work persists.
- **CPU vs GPU**: Modules 00–05 run instantaneously on the default CPU runtime. For Modules 06–09 (PyTorch Deep Learning), you can optionally enable **Runtime → Change runtime type → T4 GPU**.
- **Essential shortcuts**: `Shift + Enter` executes a cell and advances; `Ctrl/Cmd + Enter` runs in place; `b` inserts a cell below (in command mode); `m` turns a cell into Markdown/LaTeX.

---

## 2. Thinking in Arrays & Tensors

As a Physics student, you are already comfortable with scalars, vectors, and matrices. Scientific Python (`NumPy`) and Deep Learning (`PyTorch`) generalize these into **multidimensional arrays (tensors)**:

| Rank (`ndim`) | Physics / ML Object | Example Shape | Typical Use in This Course |
|---:|---|---|---|
| **0** | Scalar | `()` | Higgs mass $m_H = 125.1\text{ GeV}$, loss value $L$ |
| **1** | Vector | `(4,)` or `(N,)` | 4-momentum $p^\mu = (E, p_x, p_y, p_z)$, time series |
| **2** | Matrix | `(N, d)` | Dataset table ($N$ samples, $d$ features), covariance matrix $V$ |
| **3** | Rank-3 Tensor | `(16, 12, 3)` | RGB image (height $\times$ width $\times$ color channels) |
| **4** | Rank-4 Tensor | `(B, C, H, W)` | Mini-batch of $B$ images inside a PyTorch CNN |

### Why Vectorization Beats Python `for` Loops

A pure Python `for` loop checks object types at every iteration. `NumPy` executes compiled C loops over contiguous memory blocks — routinely yielding **$10\times$–$100\times$ speedups** while making mathematical formulas read almost identically to blackboard notation:

```python
x = np.linspace(0.0, 10.0, 500_000)
y = np.sin(x)**2 + np.cos(x)**2   # vectorized: no explicit loop!
```

### Broadcasting

When adding or subtracting arrays of compatible shapes (such as centering every feature column of a dataset matrix `X` of shape `(N, d)`), `NumPy` automatically stretches the smaller array along size-1 axes:

```python
X_centered = X - X.mean(axis=0)   # subtracts each column mean cleanly
```

---

## 3. Reproducible Random Numbers

Whenever a simulation, Monte Carlo check, train/test split, or neural-network initialization uses random numbers, **always seed your generator explicitly**:

```python
rng = np.random.default_rng(1234)
sample = rng.normal(loc=0.0, scale=1.0, size=100)
```

Using `default_rng(seed)` ensures every student and the instructor can reproduce identical numerical results and figures.

---

## 4. Publication-Quality Physics Plots

Every scientific plot should communicate clearly without guessing:
1. Label both axes with **physical quantity and units** (e.g., `Time t [s]`, `Displacement x(t) [m]`).
2. Add a clear **title** and **legend** when multiple curves appear.
3. Show **error bars** (`plt.errorbar`) whenever plotting measured or Poisson count data.
4. Use **interactive sliders** (`ipywidgets.interact`) to build intuition for how parameters reshape physics equations:

![Damped harmonic oscillator curves comparing three damping coefficients](../Assets/fig_00_damped_oscillator.png)

In `NB00`, dragging the `gamma`, `omega`, and `A` sliders updates the damped harmonic oscillator $x(t) = A e^{-\gamma t}\cos(\omega t)$ live in Google Colab.

---

## 5. A Quick Note on Floating-Point Rounding

In Python (and IEEE 754 standard arithmetic), built-in `round(x, n)` performs **round-half-to-even** (*banker's rounding*), so `round(2.65, 1)` and `round(2.35, 1)` may surprise you due to binary representation. Exercise 0.2 walks you through implementing exact scientific **round-half-up** using Python's `decimal.Decimal` module.

---

## 6. Practice Checklist (in `NB00`)

- **Exercise 0.1**: Vectorized noisy sine wave $y = \sin(x) + U(0, 1)$ + plot.
- **Exercise 0.2**: Scientific `round_half_up(x, decimals=1)` tested on 8 boundary values.
- **Exercise 0.3**: Simulated radioactive decay $N(t) = 200 e^{-0.25 t}$ with Poisson noise and $\pm\sqrt{N}$ error bars.
- **Exercise 0.4**: Two-wave interference beats $\cos(20t) + \cos(22t)$ with analytic envelope.

> **Next Module:** [Module 01 — Probability, Randomness to Regularity & Sampling Methods](01_Probability_Regularity_and_Sampling.md)
