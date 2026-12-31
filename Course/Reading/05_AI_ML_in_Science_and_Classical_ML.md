---
title: "Module 05: AI & ML in Scientific Research, Classical ML & Binary Classification"
module: "05"
track: "Unit 4 (Lectures 10–12)"
syllabus: "U4.1 Intro to AI/ML in Research, U4.2 Scientific Applications"
notebook: "../Notebooks/NB05_AI_ML_in_Science_and_Classical_ML.ipynb"
colab_url: "https://colab.research.google.com/github/sunandopatra/VU_ML/blob/main/Course/Notebooks/NB05_AI_ML_in_Science_and_Classical_ML.ipynb"
---

# Module 05: AI & ML in Scientific Research, Classical ML & Binary Classification

**Hands-On Companion:** [NB05_AI_ML_in_Science_and_Classical_ML.ipynb](../Notebooks/NB05_AI_ML_in_Science_and_Classical_ML.ipynb) · [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sunandopatra/VU_ML/blob/main/Course/Notebooks/NB05_AI_ML_in_Science_and_Classical_ML.ipynb)

---

## 1. Does a Machine Learn Science?

In October 2024, something extraordinary happened in Stockholm. The **Nobel Prize in Physics** went to John Hopfield (a physicist) and Geoffrey Hinton (a computer scientist and cognitive psychologist) *"for foundational discoveries and inventions that enable machine learning with artificial neural networks."* The very next day, the **Nobel Prize in Chemistry** went to David Baker, Demis Hassabis, and John Jumper for computational protein design and **AlphaFold** protein structure prediction.

For a physics student, that raises a wonderful—and slightly unsettling—question: **how did statistical pattern matching end up winning the Nobel Prize in Physics?**

Let's zoom out for a moment. AI has been through dramatic booms and painful busts before:

- **1940s–1960s (Cybernetics & Optimism):** Early linear neurons (1943) and the Perceptron (1960) sparked bold claims—Marvin Minsky famously predicted in 1967 that *"within a generation… the problem of creating 'artificial intelligence' will substantially be solved."*
- **1974–1980 (The First AI Winter):** The Lighthill Report (1973) criticized exaggerated promises; defense funding dried up.
- **1980s–2000 (Expert Systems & The Second Cooling):** Rule-based systems boomed into a half-billion-dollar hardware industry (Lisp machines), then collapsed once cheaper desktops arrived and hand-coded rules proved brittle. Meanwhile, quiet connectionism research kept going—Hinton, Bengio, and LeCun persisted, and Yann LeCun built **LeNet** (1989).
- **2009–Present (Data, GPUs & Transformers):** ImageNet (2009, 14 million labelled images), deep CNNs, Google's *"Attention Is All You Need"* (2017, cited over 100,000 times), and ChatGPT (November 2022) launched our current wave.

And while the headlines chased hype cycles, **physicists quietly put ML to work in real detectors**:

- **LEP Era (1989–2000):** Multilayer perceptrons (MLPs) became standard for $b$-tagging (identifying jets from bottom quarks) and measuring the $W$ boson mass.
- **Tevatron & Early LHC (2000–2012):** Boosted Decision Trees (BDTs) helped discover the single top quark and boosted the sensitivity of the **2012 Higgs boson discovery** at ATLAS and CMS beyond simple cut-and-count methods.
- **2013–2018:** Calorimeter cells were treated as **Jet Images** and fed into CNNs.
- **2019–Present:** Graph Neural Networks (GNNs) and Transformers (*ParT*, *OmniLearn*) set new benchmarks for irregular detector geometries; GANs and VAEs (*CaloGAN*) accelerate expensive calorimeter simulations; unsupervised anomaly detection hunts for unexpected "new physics"; and fast networks run directly on **FPGAs** inside hardware triggers! *(Explore the live catalog at the [HEP-ML Living Review](https://iml-wg.github.io/HEPML-LivingReview/).)*

---

## 2. Classical Programming vs Machine Learning vs Deep Learning

Cassie Kozyrkov puts it memorably: *"Machine learning is a thing-labeler, essentially."* The easiest way to see the shift in mindset is to ask **what you give the computer, and what it gives back**:

- **Classical Programming:** You supply `Data` + hand-written `Rules` (`if`/`else`, physics equations) $\to$ computer outputs `Answers`.
- **Machine Learning:** You supply `Data` + known `Answers` + a `Performance Metric` $\to$ computer learns the `Rules` (parameters). You still hand-design useful features (like invariant mass $m_{\ell\ell}$ or missing transverse energy).
- **Deep / Representation Learning:** You supply raw `Data` (as multidimensional arrays called **tensors**: rank-0 scalar energy, rank-1 four-momentum, rank-2 covariance matrix, rank-3+ image batches) + `Answers` $\to$ the network learns *both* useful intermediate representations and the final decision boundary.

Most scientific ML falls into three broad paradigms: **Supervised learning** (labelled pairs, split into *classification* like gravitational-wave binary neutron star detection in Krastev, `arXiv:1908.03151`, and *regression* like energy calibration), **Unsupervised learning** (finding clusters, manifolds, or anomalies without labels), and **Reinforcement learning** (learning actions via reward signals, like plasma shaping in tokamaks).

---

## 3. Why a Straight Line Fails at Yes/No Questions

In [NB05](../Notebooks/NB05_AI_ML_in_Science_and_Classical_ML.ipynb), we meet the classic 20-student exam dataset (`hours studied` vs `0 = fail, 1 = pass`). Try fitting an ordinary straight line (`LinearRegression`) to those binary outcomes and you immediately run into trouble: it happily predicts probabilities *below zero* and *above one*!

To keep probabilities cleanly trapped inside $(0, 1)$, **Logistic Regression** wraps a linear score $z = \beta_0 + \beta_1 x$ inside the smooth **sigmoid** function:

$$\sigma(z) = \frac{1}{1 + e^{-z}}, \qquad P(y=1 \mid x) = \sigma(\beta_0 + \beta_1 x).$$

And instead of least-squares error, we maximize the Bernoulli likelihood—equivalently minimizing **binary cross-entropy (log-loss)**:

$$\mathcal{L}(\beta_0, \beta_1) = -\sum_{i=1}^{N}\Bigl[y_i \ln p_i + (1 - y_i)\ln(1 - p_i)\Bigr].$$

Look how intuitive that penalty is: if the true label is $y = 1$ and your model smugly predicts $p = 0.01$, $-\ln(0.01) \approx 4.6$ slams it hard!

![Linear regression vs Logistic MLE fit on exam data alongside binary cross-entropy penalty curves](../Assets/fig_05_logistic_vs_linear.png)

When we minimize that exact loss from scratch with `scipy.optimize.minimize`, we get:

$$\hat{\beta}_0 = -4.0777, \qquad \hat{\beta}_1 = 1.5047, \qquad P(\text{pass} \mid x = 2.95\text{ hrs}) = 0.5893.$$

Notice one practical Python gotcha we verify live in `NB05`: `sklearn.linear_model.LogisticRegression()` turns on **L2 regularization by default** (`C = 1.0`), gently shrinking the parameters to $\beta_0 = -3.1400, \beta_1 = 1.1488$ ($P(2.95) = 0.5619$). Passing `C=1e9` removes the penalty and recovers our pure MLE solution ($\beta_0 = -4.0787, \beta_1 = 1.5050$)!

---

## 4. Probabilities Are Not Decisions: Confusion Matrix & ROC-AUC

A binary classifier hands you a probability $p \in (0, 1)$. Turning that number into a physical decision (*"keep this event as a signal candidate"* vs *"discard as background"*) requires choosing a **threshold** $t$.

At $t = 0.5$ on our 20-student dataset, we get $\mathrm{TP} = 8$, $\mathrm{TN} = 8$, $\mathrm{FP} = 2$, $\mathrm{FN} = 2$ (80% accuracy). Lowering $t$ catches more true signals (**Recall / TPR** $= \mathrm{TP}/(\mathrm{TP}+\mathrm{FN})$ rises), at the cost of admitting more false alarms (**FPR** $= \mathrm{FP}/(\mathrm{FP}+\mathrm{TN}) = 1 - \text{Specificity}$).

Sweep $t$ continuously from $1$ down to $0$ and you trace the **ROC curve**. Its **Area Under the Curve (AUC)** measures ranking quality across *all* thresholds at once: `0.500` is random guessing, `1.000` is perfect separation, and our exam model earns **AUC = `0.895`**.

![ROC curve with threshold operating points and confusion matrix at t = 0.5](../Assets/fig_05_roc_and_confusion.png)

> [!TIP]
> **Why Accuracy Lies in Rare-Event Physics:** If a collider search has 999 background events for every 1 Higgs event, a broken classifier that shouts *"BACKGROUND!"* on every event achieves **99.9% accuracy**—and discovers nothing. Always inspect **Precision, Recall, Confusion Matrices, and ROC-AUC**!

---

## 5. Jumping to 784 Dimensions: 7 Classifiers on MNIST

In `NB05`, we move from 1 feature (`hours`) to **784 pixel features** ($28 \times 28$ handwritten digits). Separating `0` from `1` is almost trivially easy—five of our seven classical models hit **100.0%** accuracy on 400 test digits!

So the real fun is **`4` vs `9`**, where slanting handwriting fools simple assumptions. Here is how our 7 classifiers fared (trained on 1,600 balanced digits, tested on 400 unseen digits):

| Classifier | Accuracy (`4 vs 9`) | ROC-AUC (`4 vs 9`) | Train Time |
|---|---:|---:|---:|
| **HistGradientBoosting** | **0.9750** | **0.9978** | 0.73 s |
| Random Forest | 0.9725 | 0.9959 | 0.14 s |
| k-NN ($k=5$) | 0.9700 | 0.9888 | <0.01 s |
| SVM (RBF) | 0.9625 | 0.9953 | 0.55 s |
| Logistic Regression | 0.9600 | 0.9904 | 0.02 s |
| Decision Tree (depth 10) | 0.9250 | 0.9048 | 0.10 s |
| Gaussian Naive Bayes | 0.7525 | 0.7616 | 0.01 s |

Look why **Gaussian Naive Bayes** collapses (`75.3%`): it assumes every pixel is *statistically independent* of its neighbors—clearly false for curved ink strokes! And before you celebrate `97.5%`, always look at the model's **worst mistakes**: in the right panel below, even a human has to squint at a couple of those `4`s and `9`s.

![Seven-classifier accuracy and ROC-AUC comparison on MNIST 4 vs 9 alongside the hardest misclassified digits](../Assets/fig_05_mnist_49_benchmark.png)

Finally, `NB05` includes a quick **tabular regression** check on a synthetic 6-feature calorimeter energy-calibration dataset *(replacing the deprecated Boston Housing dataset from older tutorials)*. Interestingly, `LinearRegression` scores $R^2 = 0.9887$ ($\mathrm{RMSE} = 3.55\text{ GeV}$), virtually tying `RandomForestRegressor` ($R^2 = 0.9885$, $\mathrm{RMSE} = 3.58\text{ GeV}$)—a great reminder to **always compare fancy models against a simple baseline** instead of assuming complexity automatically wins!

---

## 6. Curated Visual & Video Resources

- **StatQuest** — [*Logistic Regression*](https://www.youtube.com/watch?v=yIYKR4sgzI8), [*ROC and AUC, Clearly Explained!*](https://www.youtube.com/watch?v=4jRBRDbJemM), and [*The Confusion Matrix*](https://www.youtube.com/watch?v=Kdsp6soqA7o)
- **HEP-ML Living Review** — [https://iml-wg.github.io/HEPML-LivingReview/](https://iml-wg.github.io/HEPML-LivingReview/)
- **Physics Highlight** — P. G. Krastev, *"Real-Time Detection of Gravitational Waves from Binary Neutron Stars using Artificial Neural Networks"*, `arXiv:1908.03151`

> **Next Step:** We stop relying on hand-engineered features and lift the hood inside a neural network in **[Module 06 — Neural Networks, Backpropagation & MLPs](06_Neural_Networks_Backprop_and_MLPs.md)**.
