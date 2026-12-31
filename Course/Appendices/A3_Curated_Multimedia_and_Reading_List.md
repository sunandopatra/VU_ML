---
title: "Appendix A3: Curated Multimedia, Interactive Labs & Reading List"
appendix: "A3"
audience: "Students & Instructors (VU CRM — Statistics & AI/ML)"
---

# Appendix A3: Curated Multimedia, Interactive Labs & Reading List

**Back to:** [Course Portal](../README.md)

The very best way to build deep physics-and-ML intuition is to combine **rigorous textbooks** (equations & caveats) with **extraordinary visual explainers** (geometry & motion) and **live code** ([Colab Notebooks `NB00`–`NB09`](../README.md)). Use this annotated map as your reading companion.

---

## 1. Core Statistics & Physics Data Analysis Textbooks

| Reference | Why Read It | Best Modules |
|---|---|---|
| **Particle Data Group (PDG)** — *Review of Particle Physics*, Ch. 40 (*Statistics*) & Ch. 41 (*Probability*) | Gold-standard concise reference for physicists: MLE, $\Delta\chi^2 = 1$ vs $2.30$, Feldman–Cousins, hypothesis tests. Free at [pdg.lbl.gov](https://pdg.lbl.gov/). | `01`–`04` |
| **J. R. Taylor** — *An Introduction to Error Analysis* (2nd ed.) | Warm, crystal-clear undergraduate classic: error propagation, weighted averages, least squares (Ch. 8), $\chi^2$ test (Ch. 12). | `01`–`04` |
| **G. Cowan** — *Statistical Data Analysis* (Oxford) | Bridges undergrad physics straight to collider-level likelihoods, covariance matrices, and data combination. | `02`–`04` |
| **R. J. Barlow** — *Statistics: A Guide to the Use of Statistical Methods in the Physical Sciences* | Friendly, intuition-first physics textbook—wonderful companion to Dr. Patra's Unit 3 lectures. | `01`–`04` |
| **P. R. Bevington & D. K. Robinson** — *Data Reduction and Error Analysis for the Physical Sciences* | Practical numerical recipes for nonlinear fitting and goodness-of-fit in lab courses. | `03`–`04` |
| **D. J. C. MacKay** — *Information Theory, Inference, and Learning Algorithms* | Free online gem tying physics, entropy, Bayesian inference, and early neural networks together. | `01`, `03`, `06` |
| **C. M. Bishop** — *Pattern Recognition and Machine Learning* (Springer) | Deep mathematical bridge from probability & Gaussian distributions to logistic regression, SVMs, and MLPs. | `05`–`06` |

---

## 2. Visual Video Series & Free Online Deep Learning Books

### 3Blue1Brown (Grant Sanderson) — Unmatched Geometric Intuition
- **Probability & Statistics:** [*Bayes theorem, the geometry of changing beliefs*](https://www.youtube.com/watch?v=HZGCoVF3YvM) · [*But what is the Central Limit Theorem?*](https://www.youtube.com/watch?v=zeJD6dqJ5lo) · [*But what is a convolution?*](https://youtu.be/KuXjwB4LzSA) ([live deep dive](https://www.youtube.com/live/8rrHTtUzyZA))
- **Deep Learning Series (Ch. 1–4 — Module 06):**
  1. [*But what is a neural network?*](https://www.youtube.com/watch?v=aircAruvnKk)
  2. [*Gradient descent, how neural networks learn*](https://www.youtube.com/watch?v=IHZwWFHWa-w)
  3. [*What is backpropagation really doing?*](https://www.youtube.com/watch?v=Ilg3gGewQ5U)
  4. [*Backpropagation calculus*](https://www.youtube.com/watch?v=tIeHLnjs5U8)
- **Transformers & LLMs (Ch. 5–7 — Module 08):**
  5. [*Transformers, the tech behind LLMs*](https://www.youtube.com/watch?v=wjZofJX0v4M)
  6. [*Attention in transformers, step-by-step*](https://www.youtube.com/watch?v=eMlx5fFNoYc)
  7. [*How might LLMs store facts*](https://www.youtube.com/watch?v=9-Jl0dxWQs8)

### StatQuest with Josh Starmer — Clear, Bite-Sized Explanations
- [*Variance, $N-1$*, clearly explained](https://www.youtube.com/watch?v=EuBBz3bI-aA) · [*Maximum Likelihood*](https://www.youtube.com/watch?v=XepXtl9YKwc) · [*Chi-Square Test*](https://www.youtube.com/watch?v=7_cs1YlZoug) · [*p-values*](https://www.youtube.com/watch?v=vemZtEM63GY)
- [*Logistic Regression*](https://www.youtube.com/watch?v=yIYKR4sgzI8) · [*The Confusion Matrix*](https://www.youtube.com/watch?v=Kdsp6soqA7o) · [*ROC and AUC, Clearly Explained!*](https://www.youtube.com/watch?v=4jRBRDbJemM)

### Free Illustrated Guides & Textbooks
- **Michael Nielsen** — [*Neural Networks and Deep Learning*](http://neuralnetworksanddeeplearning.com/) (Ch. 1–3: the classic physics-friendly tutorial on MNIST MLPs and backprop!).
- **Jay Alammar** — [*The Illustrated Transformer*](https://jalammar.github.io/illustrated-transformer/) (the single clearest diagram walkthrough of $Q, K, V$ and multi-head attention).
- **Christopher Olah** — [*Understanding LSTM Networks*](https://colah.github.io/posts/2015-08-Understanding-LSTMs/) (ideal companion to Bonus Module 09).
- **Andrej Karpathy** — [*The Unreasonable Effectiveness of Recurrent Neural Networks*](https://karpathy.github.io/2015/05/21/rnn-effectiveness/) & [*Intro to Large Language Models*](https://www.youtube.com/watch?v=zjkBMFhNj_g).
- **I. Goodfellow, Y. Bengio & A. Courville** — [*Deep Learning*](https://www.deeplearningbook.org/) (standard encyclopedic reference, free online).

---

## 3. Interactive Browser Sandboxes

- **[TensorFlow Playground](https://playground.tensorflow.org/):** Train tiny neural networks on spirals and circles in real time—test ReLU vs Tanh, learning rates, and L1/L2 penalties live!
- **[CNN Explainer](https://poloclub.github.io/cnn-explainer/):** Click directly into convolution kernels, ReLU gates, pooling layers, and softmax outputs in your browser.
- **[Distill.pub](https://distill.pub/):** Interactive, peer-reviewed visual essays on machine learning concepts and feature visualization.
- **[Stanford CS231n Notes](https://cs231n.github.io/convolutional-networks/):** Crisp mathematical reference for convolution arithmetic, padding, and architectures.

---

## 4. Scientific ML, Landmark Papers & Responsible AI Policies

### Physics & ML Landmarks
- **[HEP-ML Living Review](https://iml-wg.github.io/HEPML-LivingReview/):** Community-maintained bibliography of machine learning in high-energy physics (jet tagging, GNNs, anomaly detection, CaloGAN, FPGA triggers).
- **P. G. Krastev (2020):** *"Real-Time Detection of Gravitational Waves from Binary Neutron Stars using Artificial Neural Networks"*, `arXiv:1908.03151` (highlighted in `Module 05`).
- **D. Bahdanau, K. Cho & Y. Bengio (2015):** *"Neural Machine Translation by Jointly Learning to Align and Translate"*, `arXiv:1409.0473` (Seq2Seq attention).
- **A. Vaswani et al. (2017):** *"Attention Is All You Need"*, NeurIPS 2017, `arXiv:1706.03762` (the Transformer paper).

### Ethics, Authorship & Philosophy of AI
- **COPE Position Statement on Authorship & AI Tools:** [publicationethics.org](https://publicationethics.org/cope-position-statements/ai-author)
- **ICMJE Recommendations (AI in Scientific Writing):** [icmje.org](https://www.icmje.org/recommendations/)
- **A. M. Turing (1950):** *"Computing Machinery and Intelligence"*, *Mind* **59**(236), 433–460 (`doi:10.1093/mind/LIX.236.433`).
- **J. Searle (1980):** *"Minds, Brains and Programs"*, *Behavioral and Brain Sciences* **3**(3), 417–457 (`doi:10.1017/S0140525X00005756`).
- **D. C. Dennett (1995):** *Darwin's Dangerous Idea* / reflections on the unrestricted Turing Test.
- **R. Bandyopadhyay (2024):** *"Mirror, Mirror on the Wall, Can ChatGPT Reveal it All?": Noam Chomsky's Perspective and Various Critiques of AI*, *Antrocom J. of Anthropology* **20**(1), 267–276.

---

## 5. Dr. Patra's `banglaml.in` Archive & Interactive Companions

Many stories, Bengali epigraphs, and intuitive demos across this course draw directly from Dr. Sunando K. Patra's companion sites **[banglaml.in](https://www.banglaml.in/)** (*Creative Commons BY-NC 4.0*):

### Original 2020 Bengali ML & Statistics Series
- **Probability & Statistics:** [Hammurabi থেকে Kolmogorov (`stat-1`)](https://www.banglaml.in/2020/05/stat-1.html) · [Jefferson থেকে Bayes (`stat-2`)](https://www.banglaml.in/2020/04/stat-2.html)
- **Foundations & Storytelling:** [মেশিন লার্নিং কারে কয়? (`MLStart`)](https://www.banglaml.in/2020/10/MLStart.html) · [একটু গল্পগাছা – 1 (`golpo1`)](https://www.banglaml.in/2020/04/golpo1.html) · [একটু গল্পগাছা – 2 (`golpo2`)](https://www.banglaml.in/2020/04/golpo2.html) · [Mathematica আর Machine-Learning](https://www.banglaml.in/2020/04/why-mathematica.html)
- **Feed-Forward Neural Networks:** [ANN-1: Perceptron → Neuron](https://www.banglaml.in/2020/05/feed-forward-1.html) · [ANN-2: Neuron → Fully Connected](https://www.banglaml.in/2020/05/feed-forward-2.html) · [ANN-3: Data → Training (Fisher's Iris)](https://www.banglaml.in/2020/05/feed-forward-3.html) · [ANN-4: Encoder → Decoder](https://www.banglaml.in/2020/05/feed-forward-4.html)

### 2025 `AI4Every1` Book Track (English, CU SEC–II)
- [Preamble](https://www.banglaml.in/2025/05/ai4every1-preamble.html) · [Introduction (*Defining AI*)](https://www.banglaml.in/2025/05/ai4every1-introduction.html) · [Chapter 1, Part 1 (*Ancient Myths to Dartmouth*)](https://www.banglaml.in/2025/05/ai4every1-chapter-1.html) · [Chapter 1, Part 2 (*AI Winters to Transformers*)](https://www.banglaml.in/2025/05/ai4every1-chapter-1-part-2.html)

### Live Interactive Applets, Quizzes & Historical Primary Sources
- **Wolfram Cloud Interactive Applets:** [Perceptron (`perceptron1`)](https://www.wolframcloud.com/obj/effex.package/perceptron1) · [Sigmoid Neuron (`perceptron3`)](https://www.wolframcloud.com/obj/effex.package/perceptron3) · [Fisher's Iris Explorer (`iris1`)](https://www.wolframcloud.com/obj/effex.package/iris1)
- **Interactive Self-Test Quizzes (`AI4Every1`):** [AI History Part 1 Quiz](https://g.co/gemini/share/51ec5a068f35) · [AI History Part 2 Quiz](https://g.co/gemini/share/d5a8fb3c9b74)
- **Primary Milestones & Governance:** [1956 Dartmouth Workshop Proposal (`jmc.stanford.edu`)](https://www-formal.stanford.edu/jmc/history/dartmouth/dartmouth.html) · [EU AI Act Explorer](https://artificialintelligenceact.eu/) · [IndiaAI Mission](https://en.wikipedia.org/wiki/INDIAai)
