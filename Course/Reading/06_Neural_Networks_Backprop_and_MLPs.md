---
title: "Module 06: Artificial Neural Networks, Backpropagation & MLPs"
module: "06"
track: "Unit 4 (Lectures 13–14)"
syllabus: "U4.2 Pattern Recognition & Deep Learning Foundations"
notebook: "../Notebooks/NB06_Neural_Networks_Backprop_and_MLPs.ipynb"
colab_url: "https://colab.research.google.com/github/sunandopatra/VU_ML/blob/main/Course/Notebooks/NB06_Neural_Networks_Backprop_and_MLPs.ipynb"
---

# Module 06: Artificial Neural Networks, Backpropagation & MLPs

**Hands-On Companion:** [NB06_Neural_Networks_Backprop_and_MLPs.ipynb](../Notebooks/NB06_Neural_Networks_Backprop_and_MLPs.ipynb) · [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sunandopatra/VU_ML/blob/main/Course/Notebooks/NB06_Neural_Networks_Backprop_and_MLPs.ipynb)

---

## 1. One Neuron Is Just Logistic Regression With a Fancy Name

Strip away the sci-fi hype, and a single artificial neuron is genuinely humble. It takes an input vector $\mathbf{x}$, multiplies by learned weights $\mathbf{w}$, adds a bias $b$, and passes the result through a **nonlinear activation function** $\phi$:

$$z = \mathbf{w}\cdot\mathbf{x} + b, \qquad a = \phi(z).$$

That's literally Logistic Regression from Module 05! The magic happens when you stack layers of neurons together into a **Multilayer Perceptron (MLP)** so earlier layers invent intermediate features and later layers combine them into curved, intricate decision boundaries.

*(If you haven't watched **3Blue1Brown's Deep Learning Chapters 1–4** yet, pause and treat yourself—his visual animations of neurons, gradient descent, and backpropagation are unmatched.)*

---

## 2. Why Every Layer Needs a Nonlinear Activation

Suppose someone asks, *"Why bother with Sigmoid or ReLU at all? Why not stack ten clean linear layers?"* Do the algebra:

$$\mathbf{y} = W_2(W_1\mathbf{x}) = (W_2 W_1)\mathbf{x} = W_{\text{eff}}\mathbf{x}.$$

Ten linear layers collapse mathematically into **one single straight line**! You spent ten times the memory to learn nothing new.

So we break linearity with an activation function $\phi(z)$—and its **derivative $\phi'(z)$** quietly dictates how fast a deep network can learn:

- **Sigmoid** $\sigma(z) = 1/(1+e^{-z})$: smoothly squashes values into $(0, 1)$, but its derivative peaks at only **`0.25`** and dies near $0$ for large $|z|$ (**vanishing gradients**).
- **Tanh** $\tanh(z)$: zero-centered in $(-1, 1)$, derivative $1 - \tanh^2(z)$ peaks at `1.0`. Still saturates at extremes, though usually easier to train than Sigmoid.
- **ReLU** $\max(0, z)$: dead simple—slope is exactly **`1`** everywhere $z > 0$! That constant slope is a huge reason modern deep networks train far faster. *(Watch out for "dead neurons" stuck at $z < 0$; Exercise 1 in `NB06` explores **LeakyReLU** as the fix.)*
- **Softmax** (output layer for $K$ classes): turns raw scores (*logits*) $z_k$ into probabilities summing to $1$: $p_k = e^{z_k}/\sum_j e^{z_j}$.

---

## 3. Backpropagation Is Just the Chain Rule on a Budget

Imagine adjusting a weight $W_{1,ij}$ buried deep inside a network to nudge the loss $\mathcal{L}$ downward:

$$W \leftarrow W - \eta\,\frac{\partial \mathcal{L}}{\partial W}.$$

You could wiggle every single parameter one by one with finite differences—fine for 2 parameters, catastrophic for 200,000! **Backpropagation** computes *all* partial derivatives in **one backward sweep** by reusing intermediate sensitivities (the multivariate chain rule).

For our pure-NumPy 2-layer MLP (`2 → 32 → 2`, $\tanh$ hidden layer, Softmax Cross-Entropy output):

$$\begin{aligned}
\delta_2 &= \frac{\partial \mathcal{L}}{\partial Z_2} = \frac{1}{N}(P - Y), \\
\frac{\partial \mathcal{L}}{\partial W_2} &= A_1^\top \delta_2, \qquad \frac{\partial \mathcal{L}}{\partial \mathbf{b}_2} = \sum \delta_2, \\
\delta_1 &= (\delta_2 W_2^\top) \odot (1 - A_1^2), \\
\frac{\partial \mathcal{L}}{\partial W_1} &= X^\top \delta_1, \qquad \frac{\partial \mathcal{L}}{\partial \mathbf{b}_1} = \sum \delta_1.
\end{aligned}$$

In `NB06`, we follow a physicist's golden habit: **verify our analytical derivative against a central finite difference** $\bigl(\mathcal{L}(w+\epsilon) - \mathcal{L}(w-\epsilon)\bigr)/(2\epsilon)$. The relative error comes out to **`4.21 × 10⁻⁹`**—exact!

Now watch what happens when we pit a straight line against those 32 neurons on **two intertwined 2D spirals**: Logistic Regression struggles at **`54.8%`** accuracy, while our pure-NumPy MLP twists its boundary cleanly around both arms and hits **`99.25%`**!

![Activation functions showing vanishing sigmoid derivative alongside the pure-NumPy 2-layer MLP spiral decision boundary](../Assets/fig_06_activations_and_spiral.png)

---

## 4. From Scratch to PyTorch: Classifying All 10 MNIST Digits

Once you trust the chain rule by hand, **PyTorch's `autograd`** automates that exact backward sweep for millions of parameters—and lets us swap optimizers like **Adam** (adaptive momentum gradient descent) in one line.

Mirroring `OMRGroup/Practice_3.nb`'s `vecNet`, `NB06` flattens each $28\times 28$ image into a 784-number vector and trains two `784 → 256 → 128 → 10` MLPs (**`235,146` parameters** each) on 10,000 training / 2,000 validation / 2,000 test digits for **8 epochs**:

- **`SigmoidMLP`:** reaches **`92.9%`** validation / **`90.55%`** test accuracy.
- **`ReLU + Dropout(0.2)` MLP:** climbs faster right from epoch 1 and hits **`95.2%`** validation / **`93.05%`** test accuracy!

*(Running on a free Colab T4 GPU? Raise `N_TRAIN` from `10,000` to `50,000` and watch both cross `97%`!)*

![Validation accuracy curves comparing Sigmoid vs ReLU+Dropout MLPs, 10x10 confusion matrix, and highest-confidence mistakes](../Assets/fig_06_mlp_mnist_training.png)

> [!NOTE]
> **Look closely at what our MLP *threw away*.** The moment we called `.view(-1, 784)`, we tore the 2D image into a 1D ribbon of numbers. Shuffling the pixels into a random fixed order would give the MLP the exact same accuracy! In **Module 07**, we fix that blindness with **Convolutional Neural Networks (CNNs)**—and watch accuracy jump *while shrinking the parameter count nearly 4×*.

---

## 5. Curated Visual, Interactive & Reading Resources

- **3Blue1Brown** — [*But what is a neural network?*](https://www.youtube.com/watch?v=aircAruvnKk), [*Gradient descent*](https://www.youtube.com/watch?v=IHZwWFHWa-w), [*Backpropagation intuition*](https://www.youtube.com/watch?v=Ilg3gGewQ5U), and [*Backpropagation calculus*](https://www.youtube.com/watch?v=tIeHLnjs5U8)
- **Michael Nielsen** — [*Neural Networks and Deep Learning*](http://neuralnetworksanddeeplearning.com/), Chapters 1–3 (classic free online textbook written with physics-level clarity)
- **Interactive Sandbox** — [TensorFlow Playground](https://playground.tensorflow.org/) (play with spirals, activations, learning rates, and L1/L2 regularization live in your browser!)

> **Next Step:** Give the network eyes that respect 2D geometry in **[Module 07 — Image Processing & Convolutional Neural Networks](07_Image_Processing_and_CNNs.md)**.
