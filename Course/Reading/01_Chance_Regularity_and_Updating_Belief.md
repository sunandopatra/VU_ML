---
title: "Module 01: Chance, Regularity & Updating Belief"
module: "01"
track: "Unit 3 (L1–L2)"
syllabus: "U3.1"
notebook: "../Notebooks/NB01_Chance_Regularity_and_Updating_Belief.ipynb"
colab_url: "https://colab.research.google.com/github/sunandopatra/VU_ML/blob/main/Course/Notebooks/NB01_Chance_Regularity_and_Updating_Belief.ipynb"
---

# Module 01: Chance, Regularity & Updating Belief

*Unit 3 (Lectures 1–2): Tonomura Double-Slit, Kolmogorov Axioms, Ensembles & Bayes' Theorem*  
**Hands-On Companion:** [NB01_Chance_Regularity_and_Updating_Belief.ipynb](../Notebooks/NB01_Chance_Regularity_and_Updating_Belief.ipynb) · [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sunandopatra/VU_ML/blob/main/Course/Notebooks/NB01_Chance_Regularity_and_Updating_Belief.ipynb)

> **Auto-exported textbook snapshot:** This chapter is generated directly from the live Colab notebook so every equation, story, figure, and exercise stays 100% synchronized. Click **Open in Colab** above to run every simulation yourself!

---

> *"Randomness থেকে Regularity — এলোমেলোর ভিড়ের ভেতর লুকানো শৃঙ্খলা।"*  
> — *Adapted from Dr. Patra's [banglaml.in](https://www.banglaml.in/2020/05/stat-1.html)*

Welcome to **Unit 3 (Statistics)**. Before we touch a single fancy formula, pause and ask a very simple question:

> **If an individual atom, electron, or coin flip is genuinely unpredictable, how on earth can Physics be the most precise science in human history?**

Think about this notebook as a slow, curious walk together through four connected ideas:
1. **Random clicks, crisp order** — watching single quantum electrons and blind coin flips assemble unmistakable patterns.
2. **Rules of fair betting (Kolmogorov)** — and the classic trap where people confuse *disjoint* events with *independent* events.
3. **Memory inside ensembles** — digging into 3,700-year-old Babylonian law (*Hammurabi's Code*) to discover conditional probability.
4. **Updating belief (Bayes' Theorem)** — starting with a **Hogwarts owl letter** and ending at a **rare-signal particle detector**.

Notice what we are *not* doing yet: we are **not** rushing into sampling formulas, histograms, or curve fitting. We will earn each of those in Modules 02–05 once the story demands it.

---
## Part 1 — Random Clicks, Crisp Order

### 1.1 One Electron at a Time (Tonomura, 1989)
In 1989, Akira Tonomura and colleagues sent electrons **one by one** through a double slit. No electron knows where the previous one landed, and no electron cares about the next. After 10 clicks, the screen looks like random dust. Wait long enough, though, and crisp bright-and-dark interference fringes rise out of nowhere!

![Real single-electron buildup in a double-slit experiment (Tonomura et al., Am. J. Phys. 57, 117, 1989)](../Assets/source_copies/tonomura_double_slit.png)

Let's replay that exact wonder inside Python. First, write the tiny two-slit arrival probability pattern and draw 50,000 independent electron positions `all_x` (with random vertical heights `all_y` just to spread them out visually on the screen).

```python
def slit_pdf(x):
    return np.cos(2.8 * x) ** 2 * np.exp(-0.18 * x ** 2)

xg = np.linspace(-4.5, 4.5, 1000)
p_slit = slit_pdf(xg)
p_slit /= p_slit.sum()

rng = np.random.default_rng(1989)  # Tonomura's paper year!
all_x = rng.choice(xg, size=50_000, p=p_slit)
all_y = rng.uniform(0.0, 1.0, size=50_000)
print(f"Simulated {len(all_x):,} independent electron hits.")
```

Now reveal the detector screen in four snapshots: $N = 10$, $100$, $1{,}000$, and $50{,}000$. Predict: *at which snapshot do your eyes first feel sure there are stripes?*

![Simulated single-electron double-slit buildup from N=10 to N=50,000](../Assets/fig_01_tonomura_simulation.png)

**Pause & Look!**
At $N = 10$, nobody on Earth would dare claim interference. At $N = 100$, you start squinting — *maybe* there are gaps? By $N = 1{,}000$ the bands emerge, and at $N = 50{,}000$ the pattern looks carved in stone. That single shift — from noisy individuals to a sharp *distribution* — is the entire reason Statistics exists in Physics.

### 1.2 Can Blind Coin Flips Paint a Leaf?
Maybe you think the double-slit stripes only appeared because of a quantum wave. What if we take a plain starting point $(0, 0)$ and roll a 4-sided fair die ($p_k = 1/4$) to pick one of four tiny affine stretches? Let's define the function first.

```python
def ifs_points(n, seed=1234):
    local_rng = np.random.default_rng(seed)
    A = np.array([
        [[0.8, 0.0], [0.0, 0.8]],
        [[0.5, 0.0], [0.0, 0.5]],
        [[0.355, -0.355], [0.355, 0.355]],
        [[0.355, 0.355], [-0.355, 0.355]],
    ])
    b = np.array([[0.1, 0.04], [0.25, 0.4], [0.266, 0.078], [0.378, 0.434]])
    choices = local_rng.choice(4, size=n)
    pts, p = np.zeros((n, 2)), np.zeros(2)
    for i, c in enumerate(choices):
        p = A[c] @ p + b[c]
        pts[i] = p
    return pts
```

Run `ifs_points` for $N = 100$, $1{,}000$, $10{,}000$, and $100{,}000$ steps and watch what rises from the dust.

![Four-rule affine IFS fractal emerging from uniform random choices](../Assets/fig_01_ifs_leaf_collage.png)

**Pause & Look!**
We never told Python to draw a leaf! We gave it four tiny linear maps and threw a four-sided die over and over. Yet *statistical regularity* locked the random trajectory onto one exact geometric attractor. Keep that phrase in your pocket — we will come back to this exact law-of-large-numbers magic in **Module 02** when we study the Central Limit Theorem.

---
## Part 2 — Kolmogorov's Rules & The Disjoint Trap

To talk precisely about chances like the ones you just simulated, Andrei Kolmogorov (1933) condensed all of probability into three tiny, unbreakable rules on a **sample space** $\Omega$ of all possible outcomes:

$$\begin{aligned}
1.\quad & P(A) \ge 0 \quad \text{for every event } A \subseteq \Omega, \\
2.\quad & P(\Omega) = 1 \quad \text{(something in the universe must happen)}, \\
3.\quad & P(A \cup B) = P(A) + P(B) \quad \text{whenever } A \cap B = \varnothing.
\end{aligned}$$

From just those three rules, two everyday ideas follow — and **students mix them up in almost every viva**:
- **Disjoint (mutually exclusive):** $A$ and $B$ *cannot happen together*: $P(A \cap B) = 0$.
- **Independent:** Knowing $A$ happened gives *zero clue* about $B$: $P(A \cap B) = P(A)\,P(B)$.

![Kolmogorov probability axioms illustrated as regions inside a sample space Omega](../Assets/source_copies/kolmogorov_venn.png)

Let's check that trap on a fair six-sided die! Let $A = \{2, 4, 6\}$ (even), $B = \{1, 3, 5\}$ (odd), and $C = \{1, 2, 3\}$ (low half). Run this 10-line check.

```python
omega = [1, 2, 3, 4, 5, 6]
A, B, C = {2, 4, 6}, {1, 3, 5}, {1, 2, 3}
P = lambda S: len(S) / len(omega)

print(f"Disjoint pair (A=even, B=odd): P(A∩B) = {P(A & B):.3f} vs P(A)P(B) = {P(A)*P(B):.3f}")
print(f"Wait — are A and B independent? {np.isclose(P(A & B), P(A)*P(B))}!")
# Compare (A=even, C={1,2,3}) vs (A=even, D={1,2})
D = {1, 2}
print(f"Overlap pair (A=even, D={{1,2}}): P(A∩D) = {P(A & D):.3f} vs P(A)P(D) = {P(A)*P(D):.3f}")
print(f"Are A and D independent? {np.isclose(P(A & D), P(A)*P(D))}!")
```

**Pause & Look!**
Read those two lines again:
- Even and odd numbers are **disjoint** — zero overlap! — so if I whisper *"it's even!"*, you **100% know** it is NOT odd. They are *maximally dependent*!
- Meanwhile, knowing the roll landed in $\{1, 2\}$ tells you *nothing* about whether it is even or odd (still 50/50). That is independence.

---
## Part 3 — Hidden Correlations Inside Ensembles (Hammurabi to MacKay)

> *In Physics, we often measure long streams of symbols or detector clicks. Are adjacent symbols independent — or does one whisper clues about the next?*

Following David MacKay's *Information Theory* and Dr. Patra's `banglaml.in` essays ([Probability 1](https://www.banglaml.in/2020/05/stat-1.html) & [Probability 2](https://www.banglaml.in/2020/04/stat-2.html)), let's treat a translated slice of **King Hammurabi's Code (1754 BCE)** and the **US Declaration of Independence (1776)** as 27-symbol random ensembles (`a–z` + space `_`).

First, check the single-letter probabilities $P(x)$ for Hammurabi — vowels, consonants, and spaces should partition the sample space cleanly and sum to $1$.

```python
p_vowel = sum(h_pmf[C2I[v]] for v in "aeiou")
p_cons = sum(h_pmf[C2I[c]] for c in "bcdfghjklmnpqrstvwxyz")
p_space = h_pmf[C2I[" "]]

print(f"P(vowel)     = {p_vowel:.3f}")
print(f"P(consonant) = {p_cons:.3f}")
print(f"P(space)     = {p_space:.3f}")
print(f"Total sum    = {p_vowel + p_cons + p_space:.6f}  (Kolmogorov Axiom 2!)")
```

**Pause & Look!**
In Hammurabi's Code, roughly **30.3%** of characters are vowels, **47.8%** are consonants, and **21.9%** are spaces — adding cleanly to `1.000000`. Now ask the deeper question: *if the current letter is **`'t'`**, what happens to the probability that the **next** letter is **`'h'`**?*

Let's define conditional probability explicitly:

$$P(x_2 \mid x_1) = \frac{P(x_1, x_2)}{P(x_1)}.$$

Run the comparison across *both* historical texts!

```python
for label, pmf, jpmf in [("Hammurabi", h_pmf, h_jpmf), ("Declaration", d_pmf, d_jpmf)]:
    p_h = pmf[C2I["h"]]
    p_h_given_t = jpmf[C2I["t"], C2I["h"]] / jpmf[C2I["t"]].sum()
    print(f"{label:12s}: P('h') = {p_h:.4f} | P('h' | 't') = {p_h_given_t:.4f}  ({p_h_given_t/p_h:.2f}x jump!)")
```

**Pause & Look!**
Both texts separated by **3,500 years** agree almost identically!
- In Hammurabi: `P('h')` is only **0.0649**, yet once you spot a `'t'`, `P('h' | 't')` leaps to **0.4368** (**6.73× higher**!).
- In the Declaration: `P('h')` is **0.0567**, yet `P('h' | 't')` leaps to **0.3725** (**6.57× higher**!).

Let's draw the entire 27-symbol histogram beside the 27×27 bigram heat map — every bright square is a clue that *order carries information* (remember that idea when we reach **Time Series** in Module 03!).

![Hammurabi 27-symbol PMF and joint bigram probability matrix](../Assets/fig_01_hammurabi_ensemble.png)

---
## Part 4 — Updating Belief: Bayes' Theorem

So far we asked: *"Given `'t'`, how likely is `'h'` next?"* Now flip the arrow! Suppose we observe a **clue** $E$ (a letter, a medical test, a detector trigger) and want to update our belief about a **hidden cause** $H$:

$$P(H \mid E) = \frac{P(E \mid H)\,P(H)}{P(E)} = \frac{P(E \mid H)\,P(H)}{P(E \mid H)\,P(H) + P(E \mid \neg H)\,P(\neg H)}.$$

Each factor has a plain-English name:
- **$P(H)$ — Prior:** how common was $H$ *before* we saw any clue?
- **$P(E \mid H)$ — Likelihood:** if $H$ were true, how likely would our clue be?
- **$P(E)$ — Total Evidence:** how often does the clue appear overall (from true causes *and* false alarms)?
- **$P(H \mid E)$ — Posterior:** our updated probability *after* seeing the clue.

### 4.1 Wait — Did an Owl Just Drop a Hogwarts Letter on Your Desk?
Imagine it is your eleventh birthday. A barn owl taps on your window in Contai and drops a parchment envelope stamped with the Hogwarts crest! Your friends gasp: *"Hogwarts owls are **99% accurate** — you're definitely a wizard!"*

Hold on! Slow down and think like a physicist:
- Suppose only **1 in 1,000** children is actually magical: $P(W) = 0.001$ (so **999 in 1,000** are Muggles!).
- A truly magical child gets an owl letter **99%** of the time: $P(L \mid W) = 0.99$.
- Even the best owl occasionally gets confused by a stray enchantable parrot and drops a letter at a Muggle house **1%** of the time: $P(L \mid \neg W) = 0.01$.

Before running the code, **guess**: if you hold a real Hogwarts letter in your hand, is the chance you are a wizard closer to **99%**, **50%**, or **10%**?

```python
# Imagine a population of 100,000 children!
N_kids = 100_000
p_W = 0.001                   # 1 in 1,000 is magical
p_L_given_W = 0.99            # 99% of wizards receive a letter
p_L_given_notW = 0.01         # 1% of Muggles get a mistaken letter

wizards_with_letter = N_kids * p_W * p_L_given_W
muggles_with_letter = N_kids * (1.0 - p_W) * p_L_given_notW
total_letters = wizards_with_letter + muggles_with_letter
p_W_given_L = wizards_with_letter / total_letters

print(f"Real wizards who got a letter  : {wizards_with_letter:6.1f}")
print(f"Confused Muggles with a letter : {muggles_with_letter:6.1f}")
print(f"P(Wizard | Owl Letter)         : {p_W_given_L:.4f} ({100*p_W_given_L:.2f}%)")
```

**Pause & Look!**
Read those two counts out loud — no algebra needed to *feel* the shock!
Out of 100,000 children:
- **99** real wizards get an owl letter.
- **999** Muggles get a mistaken owl letter (1% of a *huge* crowd beats 99% of a *tiny* crowd!).

So holding that envelope raises your odds from `0.1%` to **9.02%** — nearly a 100-fold jump! — yet you are still **~10 times more likely to be a Muggle** whose owl got lost. Statisticians call forgetting the prior $P(W)$ the **base-rate fallacy**!

*(Hold onto this exact logic — in **Module 05**, when we meet $p$-values, we will come straight back here to explain why $p = P(\text{data} \mid H_0)$ is NOT $P(H_0 \mid \text{data})$!)*

### 4.2 The Exact Same Owl Lives Inside a Particle Detector!
Now swap *"wizard"* for **"real rare signal $S$"** (say, a dark-matter recoil or rare decay) and *"owl letter"* for **"detector trigger $T$"**:
- Prior signal fraction: $P(S) = 0.002$ (`0.2%`)
- Trigger efficiency (sensitivity): $P(T \mid S) = 0.98$ (`98%`)
- Background false-trigger rate: $P(T \mid B) = 0.02$ (`2%`)

Let's verify Bayes' formula **and** check it against a 500,000-event Monte Carlo detector simulation.

```python
p_S, p_T_given_S, p_T_given_B = 0.002, 0.98, 0.02
p_T = p_T_given_S * p_S + p_T_given_B * (1.0 - p_S)
p_S_given_T = (p_T_given_S * p_S) / p_T

# Verify by simulating 500,000 independent collision events
mc_rng = np.random.default_rng(2026)
is_sig = mc_rng.random(500_000) < p_S
trig = np.where(is_sig, mc_rng.random(500_000) < p_T_given_S, mc_rng.random(500_000) < p_T_given_B)

print(f"Exact Bayes P(Signal | Trigger) : {100*p_S_given_T:.2f}%")
print(f"Monte Carlo (500k events)       : {100*is_sig[trig].mean():.2f}%  ({trig.sum():,} triggers)")
```

**Pause & Look!**
Even with a brilliant 98%-efficient trigger and only 2% false alarms, **91.1%** of triggered events are still boring background! Let's plot how posterior purity $P(S \mid T)$ behaves as the signal gets rarer and rarer — that curve explains why LHC physicists spend decades driving false-trigger rates down to $10^{-4}$ or better.

![Posterior signal purity P(S|T) versus prior rarity P(S) on a log axis](../Assets/fig_01_bayes_trigger_curve.png)

---
## Looking Ahead to Module 02
Take a breath and notice what we built today — *without rushing*:
- Single random clicks can assemble crisp, unmistakable laws (double-slit fringes, fractal fern).
- Disjoint $\neq$ Independent, and symbols in nature carry conditional memory (`'t' → 'h'`).
- Bayes' Theorem turns vague surprise into exact updating — and exposes the base-rate trap.

**Next question (Module 02):** *Now that we know chance behaves cleanly in the long run, how do we actually generate trustworthy random samples in Python, how should we sample a giant population without fooling ourselves, what famous shapes do Physics measurements take, and how do we summarize noisy data honestly?*

---
## Hands-On Exercises (Try in Colab!)

> ### Exercise 1.1 — Double-Slit Fringe Visibility
> Using our `all_x` electron hits, compute what fraction of electrons land in the **central bright band** $|x| < 0.5$ versus the **first dark minimum** $0.45 < |x| < 0.65$ (or compare your own narrow windows). Explain why you still need a few hundred clicks before those two fractions look clearly different.

> ### Exercise 1.2 — Disjoint vs. Independent Check
> Pick two new events on a fair 6-sided die: $E = \{1, 2, 3, 4\}$ and $F = \{3, 4, 5\}$. Print $P(E \cap F)$ and $P(E)P(F)$. Are $E$ and $F$ disjoint? Are they independent?

> ### Exercise 1.3 — Ask Your Own Bigram Question
> In English, `'q'` almost always drags `'u'` behind it, and `'e'` loves coming after `'h'`. Using `h_pmf`/`h_jpmf` (Hammurabi) and `d_pmf`/`d_jpmf` (Declaration), compare $P(\text{'e'} \mid \text{'h'})$ with unconditional $P(\text{'e'})$.

> ### Exercise 1.4 — Chaining Two Independent Triggers
> Return to our rare-signal detector (`P(S) = 0.002`, `P(T|S) = 0.98`, `P(T|B) = 0.02`). Suppose a **second independent** detector layer fires on the same event! Plug the first posterior $P(S \mid T_1)$ in as your new prior and compute $P(S \mid T_1, T_2)$.
---

**← Previous:** [00: Python & Colab Crash Course](00_Python_and_Colab_Crash_Course.md) · **Course Portal:** [README](../README.md) · **Next →:** [02: Samples, Shapes & Honest Summaries](02_Samples_Shapes_and_Honest_Summaries.md)
