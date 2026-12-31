---
title: "Module 08: Image Processing & Convolutional Neural Networks (CNNs)"
module: "08"
track: "Unit 4 (Lectures 15–16)"
syllabus: "U4.2 Image Processing, Pattern Recognition & Scientific Vision"
notebook: "../Notebooks/NB08_Image_Processing_and_CNNs.ipynb"
colab_url: "https://colab.research.google.com/github/sunandopatra/VU_ML/blob/main/Course/Notebooks/NB08_Image_Processing_and_CNNs.ipynb"
---

# Module 08: Image Processing & Convolutional Neural Networks (CNNs)

**Hands-On Companion:** [NB08_Image_Processing_and_CNNs.ipynb](../Notebooks/NB08_Image_Processing_and_CNNs.ipynb) · [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sunandopatra/VU_ML/blob/main/Course/Notebooks/NB08_Image_Processing_and_CNNs.ipynb)

---

## 1. Why Flattening Images Breaks Physics Intuition

Think back to a **calorimeter jet image** at the LHC, a telescope photograph of a spiral galaxy, or a simple handwritten `7`. Neighboring pixels belong together! An edge is a sudden jump between adjacent pixels—no matter *where* on the detector it lands.

Flattening a $28\times 28$ image into 784 separate features forces an MLP to re-learn what a vertical stroke looks like independently at *every* coordinate, burning hundreds of thousands of weights. **Convolutional Neural Networks (CNNs)** bake two physical symmetries straight into their architecture:

1. **Locality:** a small filter (kernel), say $3\times 3$ or $5\times 5$, inspects only a tiny neighborhood at a time.
2. **Weight sharing (translation equivariance):** the *exact same* filter slides across the entire image. If a kernel detects a vertical edge in the top-left corner, it detects it automatically in the bottom-right corner too!

---

## 2. From 1D Detector Pulses to 2D Mario Kernels

Every physics student has already met convolution in optics, electronics, or Green's functions:

$$(f * g)(x) = \int_{-\infty}^{\infty} f(\tau)\,g(x - \tau)\,d\tau.$$

In [NB08](../Notebooks/NB08_Image_Processing_and_CNNs.ipynb), we start with `OMRGroup/Ref.s/Conv_Trials1.nb`'s exact 1D warm-up: convolving a sharp box pulse $f(x) = \mathrm{UnitBox}(x)$ with a causal exponential decay $g(x) = e^{-x}\Theta(x)$ (just like passing a square pulse through an RC filter!). Our numeric `np.convolve(f, g) * dx` matches the exact piecewise integral to within the discrete step size (`0.01`).

Now slide into 2D using the exact **`16 × 12 × 3` 8-bit Mario sprite** from class! Given a $3\times 3$ kernel $K$ over an image $I$, each output pixel is a tiny elementwise multiply-and-sum:

$$O[i, j] = \sum_{u=0}^{2}\sum_{v=0}^{2} I[i+u, j+v]\,K[u, v].$$

*(A quick terminology heads-up: CNN libraries technically compute **cross-correlation** without flipping $K$ by $180^\circ$. Since the network learns $K$ from scratch anyway, the flip changes nothing—and our 7-line `conv2d_valid` matches `scipy.signal.correlate2d` to **`0.0`**, literally bit-for-bit!)*

![1D convolution of UnitBox with decaying exponential, plus 8-bit grayscale Mario passed through Box blur, Gaussian blur, Vertical Sobel, and Horizontal Sobel kernels](../Assets/fig_08_conv1d_and_mario_kernels.png)

Watch how different kernels bring out completely different physics:

- **Box Blur** (`1/9` everywhere) and **Gaussian Blur** (`[1,2,1; 2,4,2; 1,2,1]/16`) smooth out pixel jitter.
- **Vertical Sobel** (`[-1,0,1; -2,0,2; -1,0,1]`) fires strongly on left–right intensity jumps (red = dark→bright, blue = bright→dark) and stays silent on flat regions!
- **Horizontal Sobel** (its transpose) picks out top–bottom edges.

Notice the output shrinks from `16 × 12` to `14 × 10` (`valid` convolution, with no padding). In general, for input height $H$, kernel size $K$, zero-padding $P$, and stride $S$:

$$H_{\text{out}} = \left\lfloor \frac{H + 2P - K}{S} \right\rfloor + 1.$$

---

## 3. Color Channels & Pooling

Color images (and multi-layer calorimeter images: ECAL, HCAL, tracker!) stack multiple 2D channels—Mario is `16 × 12 × 3` (R, G, B). PyTorch uses **`(Batch, Channels, Height, Width)`** (`NCHW`) order, whereas NumPy/Matplotlib images use `(H, W, C)`—remember that swap when debugging shape errors!

After convolution comes **Pooling**, which gently compresses spatial resolution (e.g., `2 × 2` blocks shrinking `16 × 12 → 8 × 6`): **Max Pooling** keeps the strongest local activation (crisp edges survive!), while **Average Pooling** takes the mean (softer summary).

![RGB 8-bit Mario with Box blur, vertical edge magnitude, 2x2 Max Pooling, and 2x2 Average Pooling](../Assets/fig_08_mario_rgb_and_pooling.png)

Want to *see* that last channel axis `(H, W, 3)` come alive? Directly mirroring `banglaml.in`'s *Encoder থেকে Decoder* (`post7.nb`) color-channel permutation experiment, `NB08` slices Mario's Red, Green, and Blue planes and reassembles them in all **`3! = 6` permutations**:

![All 6 permutations of the RGB color channel axis on the 16x12 8-bit Mario sprite](../Assets/fig_08_mario_rgb_permutations.png)

---

## 4. LeNet-5 on MNIST: Better Accuracy With 3.8× Fewer Parameters!

Instead of hand-crafting Sobel filters, Yann LeCun's **LeNet-5** *learns* 6 filters in `conv1` ($5\times 5$) and 16 filters in `conv2` ($5\times 5$) straight from labelled digits! Let's put it head-to-head against Module 07's Dense MLP on the **exact same `10,000 / 2,000 / 2,000` MNIST split and 8 training epochs**:

| Model | Trainable Parameters | Validation Accuracy | Test Accuracy |
|---|---:|---:|---:|
| Module 07 `SigmoidMLP` (`784→256→128→10`) | 235,146 | 92.9% | 90.55% |
| Module 07 `ReLU + Dropout MLP` | 235,146 | 95.2% | 93.05% |
| **Module 08 `LeNet-5` CNN** | **61,706** | **96.8%** | **96.75%** |

Read that table twice! By respecting 2D geometry, LeNet-5 cuts the parameter count by **3.81×** and simultaneously slashes the error rate nearly in half (from `6.95%` down to **`3.25%`**)!

And when we peek inside the trained network (`NB08` mirrors `Conv_Trials2.nb`'s `NetExtract`), we can literally watch the hierarchy of vision emerge for test digit **`7`**: **Layer 1** detects crisp slanted strokes and edges; **Layer 2** combines those into corners, junctions, and parts!

![LeNet-5 feature map visualization for input digit 7 showing 6 Layer-1 feature maps and 10 of 16 Layer-2 feature maps](../Assets/fig_08_lenet_feature_maps.png)

---

## 5. Beyond LeNet: Scientific Imaging, ResNets & Inception

Modern scientific CNNs scale this exact recipe to astonishing heights:

- **HEP Jet Images:** Treat $(\eta, \phi)$ calorimeter towers as pixels and energy deposits $E_T$ as brightness (`SunandoPatra_PKC_2026.pptx`, Slide 13) to separate boosted $W/Z$/top/Higgs jets from ordinary QCD jets.
- **Astronomy & Microscopy:** Galaxy morphology classification, gravitational-lens finding, cell segmentation.
- **ResNets (Skip Connections):** Adding an identity shortcut $\mathbf{y} = F(\mathbf{x}) + \mathbf{x}$ lets gradients flow effortlessly through 50–150+ layers without vanishing.
- **Inception ($1\times 1$ Convolutions):** Parallel multi-scale filters ($1\times 1, 3\times 3, 5\times 5$) capture both fine hits and broad clusters at once.

---

## 6. Curated Visual & Interactive Resources

- **3Blue1Brown** — [*But what is a convolution?*](https://youtu.be/KuXjwB4LzSA) (and the live deep dive [here](https://www.youtube.com/live/8rrHTtUzyZA))
- **Interactive Web App** — [CNN Explainer](https://poloclub.github.io/cnn-explainer/) (click through a live browser-based CNN pixel by pixel!)
- **Stanford CS231n** — [*Convolutional Neural Networks for Visual Recognition*](https://cs231n.github.io/convolutional-networks/)

> **Next Step:** Move from grids of pixels to words, meaning, generative manifolds, and scientific ethics in **[Module 09 — Attention, Generative AI & Responsible Research](09_Attention_Generative_AI_and_Responsible_Research.md)**.
