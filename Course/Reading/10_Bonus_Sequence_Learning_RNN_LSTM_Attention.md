---
title: "Module 10 (Bonus): Sequence Learning — RNN, LSTM & Attention Sorting"
module: "10"
track: "Bonus / Enrichment"
syllabus: "Enrichment (OMRGroup Sequence & Attention Labs in PyTorch)"
notebook: "../Notebooks/NB10_Bonus_Sequence_Learning_RNN_LSTM_Attention.ipynb"
colab_url: "https://colab.research.google.com/github/sunandopatra/VU_ML/blob/main/Course/Notebooks/NB10_Bonus_Sequence_Learning_RNN_LSTM_Attention.ipynb"
---

# Module 10 (Bonus): Sequence Learning — RNN, LSTM & Attention Sorting

**Hands-On Companion:** [NB10_Bonus_Sequence_Learning_RNN_LSTM_Attention.ipynb](../Notebooks/NB10_Bonus_Sequence_Learning_RNN_LSTM_Attention.ipynb) · [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sunandopatra/VU_ML/blob/main/Course/Notebooks/NB10_Bonus_Sequence_Learning_RNN_LSTM_Attention.ipynb)

---

## 1. Why Order Breaks Ordinary Networks

In a particle-detector track, a seismic waveform, a musical melody, or a simple arithmetic string like `"10+25"`, **order is the whole story**. Shuffle the tokens of `"10+25"` into `"51+02"` and the sum jumps from $35$ to $53$!

Before Transformers conquered NLP with pure self-attention (Module 09), the workhorses of sequence learning were **Recurrent Neural Networks (RNNs)** and **Long Short-Term Memory (LSTM)** cells. This bonus module translates our classic `OMRGroup` Mathematica labs (`Sequence_HandsOn_1.nb`, `Sequence_Learning_RNN.nb`, and `Ref.s/Attention_1.nb`) directly into clean PyTorch.

---

## 2. One Recurrent Step by Hand

An RNN reads a sequence one token $x_t$ at a time and carries a **hidden state** $h_t$ forward like a rolling summary notebook:

$$h_t = \tanh\bigl(W_{ih} x_t + b_{ih} + W_{hh} h_{t-1} + b_{hh}\bigr).$$

In [NB10](../Notebooks/NB10_Bonus_Sequence_Learning_RNN_LSTM_Attention.ipynb), we pull the raw weight matrices straight out of a PyTorch `nn.RNN(4, 6)` and run that single line in NumPy across 5 time steps. Maximum difference vs PyTorch: **`1.22 × 10⁻⁷`** (pure `float32` rounding parity!).

### Why Vanilla RNNs Forget — and How LSTMs Help

As you unroll an RNN across many time steps, backpropagation multiplies repeatedly by $W_{hh}^\top$ and $\tanh'$. Just like in deep MLPs, gradients can **vanish** (forgetting early tokens) or explode.

**LSTMs** solve this by adding a gentle **cell-state conveyor belt** $c_t$ guarded by three learned gates (forget $f_t$, input $i_t$, and output $o_t$):

$$c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t,$$

allowing important memories (like the tens digit `"1"` in `"10+25"`!) to glide almost untouched across time. *(For the finest visual explanation ever written, read Christopher Olah's [Understanding LSTM Networks](https://colah.github.io/posts/2015-08-Understanding-LSTMs/).)*

---

## 3. Experiment 1: Learning Integer Addition (`"a+b" → a + b`)

Can a neural network learn carry arithmetic purely from **3,000 examples** of strings like `"37+18" → 55`? We right-align every string to 5 characters over the alphabet `"0123456789+ "` and **hold out 4 famous probe strings** from training so they are 100% unseen tests:

- **Feed-Forward baseline** (`40 → 20 → 1`, no cross-time memory): collapses with **MAE = `34.27`**, guessing near the average sum (~`98`) regardless of the digits!
- **2-layer RNN** (`40 → 20 → 1`): drops error massively to **MAE = `1.52`**.
- **2-layer LSTM** (`40 → 20 → 1`): nails it at **MAE = `0.29`**!

| Unseen Probe | True Sum | Feed-Forward | 2-Layer RNN | 2-Layer LSTM |
|---|---:|---:|---:|---:|
| `"5+2"` | 7 | 96.5 | 11.7 | **7.2** |
| `"10+25"` | 35 | 100.9 | 37.2 | **35.2** |
| `"9+11"` | 20 | 98.2 | 22.3 | **20.6** |
| `"44+44"` | 88 | 96.9 | 89.1 | **88.4** |

![Training MAE curves for Feed-Forward vs RNN vs LSTM on character-level addition alongside unseen test predictions](../Assets/fig_10_rnn_addition_comparison.png)

*(Think of Exercise 1 in `NB10`: notice how sharp it is *inside* `[0, 99]`—and remember from Module 09 to always test boundary/extrapolation cases rather than assuming generalization beyond training range!)*

---

## 4. Experiment 2: Sequence-to-Sequence Integer Sorting With Attention

Finally, we port `OMRGroup/Ref.s/Attention_1.nb`: given a variable-length list of digits `1..6` (length `3` to `6`), output the **sorted list**. We hold out `[6, 6, 1, 4, 2] → [1, 2, 4, 6, 6]` from training!

We pit two architectures head-to-head:
1. **Plain Seq2Seq LSTM:** squeezes the entire unsorted input into a single hidden state `(h, c)` and hands it to the decoder.
2. **Attention Seq2Seq LSTM:** projects encoder outputs into Keys/Values, lets each decoder step send a Query using scaled dot-product attention (`softmax(QKᵀ/√d_k) V`), and concatenates the retrieved context vector directly before predicting the next digit!

Both architectures reach **`100.0%`** exact-sequence accuracy across all 400 unseen test lists (lengths `3, 4, 5, 6`) and nail `[6, 6, 1, 4, 2] → [1, 2, 4, 6, 6]`. Yet look at the **Attention alignment heatmap** on the right—it gives us something the plain LSTM never could: **interpretability**, showing the decoder actively querying each input slot!

![Plain LSTM vs Attention LSTM sorting accuracy by sequence length alongside the attention alignment heatmap for [6,6,1,4,2]](../Assets/fig_10_attention_sorting_heatmap.png)

*(For much longer sequences—say length 30 or 100—the fixed bottleneck in a plain LSTM starts breaking down rapidly, which is precisely why **Attention + Transformers** took over modern sequence modelling!)*

---

## 5. Curated Visual & Reading Resources

- **Christopher Olah** — [*Understanding LSTM Networks*](https://colah.github.io/posts/2015-08-Understanding-LSTMs/)
- **Andrej Karpathy** — [*The Unreasonable Effectiveness of Recurrent Neural Networks*](https://karpathy.github.io/2015/05/21/rnn-effectiveness/)
- **Bahdanau et al. (2015)** — *"Neural Machine Translation by Jointly Learning to Align and Translate"*, `arXiv:1409.0473` (the paper that introduced Seq2Seq Attention!)

> **Congratulations!** You've completed all 10 modules (`00`–`09`) of the Vidyasagar University CRM Statistics & AI/ML course sequence. Head back to the [Course Portal](../README.md) whenever you'd like to review a chapter or launch a Colab notebook.
