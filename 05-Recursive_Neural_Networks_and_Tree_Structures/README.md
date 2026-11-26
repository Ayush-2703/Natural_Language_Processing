<div align="center">

![Phase 5: Recursive Neural Networks and Tree Structures](https://capsule-render.vercel.app/api?type=waving&color=0:18181B,100:3F3F46&height=220&section=header&text=Phase:%20Recursive%20Neural%20Networks%20and%20Tree%20Structures&fontSize=28&fontColor=FFFFFF&fontAlignY=38&animation=fadeIn&desc=Composing%20meaning%20bottom-up%20over%20a%20parse%20tree%2C%20not%20left-to-right&descSize=16&descAlignY=62)

**Made with ❤️ by [Ayush Kumar Singh](https://github.com/Ayush-2703)**

*[`Natural_Language_Processing`](../README.md) — a topic-wise, theory-to-implementation*

</div>

---

## Table of Contents

- [Overview](#overview)
- [The Arc of This Phase](#the-arc-of-this-phase)
- [Topics at a Glance](#topics-at-a-glance)
- [Repository Structure](#repository-structure)
- [Dataset and Scope](#dataset-and-scope)
- [Build Progress](#build-progress)
- [Getting Started](#getting-started)
- [Key References](#key-references)
- [Navigate](#navigate)
- [License](#license)
- [Author](#author)

---

## Overview

Every recurrent model built so far in this repository — Phase 2's neural bigram model, Phase 4's RNN taggers — processes a sentence the same way: strictly left to right, one token after another. Phase 5 challenges that assumption directly. A sentence isn't just a sequence, it has *syntactic structure* — `"the movie was not good"` is negated at the phrase level (`"not good"`), not just token by token — and a **recursive** neural network is built to exploit exactly that structure, composing a vector for each node of a sentence's parse tree from its children, bottom-up, until a single vector represents the whole sentence at the root.

This is also the phase that closes the loop on the classical-vs-neural pattern this repository has run since Phase 2: where Phases 2–4 replaced sequential, hand-engineered models (n-grams, HMMs) with sequential neural ones (RNNs), Phase 5 asks whether the sequential assumption itself was ever necessary, and builds the tree-structured alternative pioneered by Socher et al.

## The Arc of This Phase

**5.1** motivates the shift: why linear, left-to-right composition (an RNN's hidden state) can miss structure that's obvious from a parse tree, and introduces the recursive neural network as a composition function applied bottom-up over tree nodes rather than a chain-structured cell applied left to right.

**5.2** covers how a sentence becomes a tree a network can consume. The current examples use parsed Penn Treebank trees from NLTK; they do not load the Stanford Sentiment Treebank or its per-node sentiment labels.

**5.3** implements the Tree Neural Network itself: a single shared composition function, applied recursively — combine two children's vectors into their parent's vector, repeat up the tree — that turns a variable-shaped parse tree into one fixed-size vector at the root.

**5.4** addresses a genuinely open question once you have tree-structured representations: how to convert or relate them back to sequences, for comparison with — or integration into — the sequence models built in Phase 4, in the spirit of linearizing parse-tree structure into a form a sequence model can consume or predict.

**5.5** upgrades the plain Tree Neural Network to a **Recursive Neural Tensor Network** by adding a bilinear tensor term. Its current script is an architecture demonstration on Penn Treebank parses with weak binary labels from a small hand-written word list; it is not a benchmark evaluation on the Sentiment Treebank.

## Topics at a Glance

| # | Topic | Folder | Planned to cover |
|---|-------|--------|--------------------|
| 5.1 | Introduction to Recursive Neural Networks | [`01-Introduction_to_Recursive_Neural_Networks`](01-Introduction_to_Recursive_Neural_Networks) | Why tree-structured composition differs from an RNN's chain-structured composition, and where it helps |
| 5.2 | Parsing Sentences as Trees and Data Description for RNNs | [`02-Parsing_Sentences_as_Trees`](02-Parsing_Sentences_as_Trees) | Loading and inspecting Penn Treebank parses from NLTK |
| 5.3 | Tree Neural Network (TNN) utilizing Recursion | [`03-Tree_Neural_Networks_TNN`](03-Tree_Neural_Networks_TNN) | A shared recursive composition function applied bottom-up over parse trees |
| 5.4 | Converting Trees to Sequences | [`04-Converting_Trees_to_Sequences`](04-Converting_Trees_to_Sequences) | Linearizing tree structure into sequence form, connecting back to Phase 4's sequence models |
| 5.5 | Recursive Neural Tensor Networks (RNTN) | [`05-Recursive_Neural_Tensor_Networks_RNTN`](05-Recursive_Neural_Tensor_Networks_RNTN) | A bilinear-tensor composition function, demonstrated with weak labels on Penn Treebank parses |

This mirrors the [lab-practicals mapping](../README.md#lab-practicals-mapping) already listed in the root README: Lab 15 (Recursive Tree Neural Network over parse trees) → Topic 5.3, Lab 16 (RNTN architecture demonstration with weak labels) → Topic 5.5.

## Repository Structure

Each topic folder contains its own `README.md`, `implementation.py`, and `explanation.md`. The `Image/` directory contains supporting figures.

## Dataset and Scope

The current implementations use constituency parses from NLTK's **Penn Treebank**. Topic 5.1 uses toy labeled phrases; Topics 5.3–5.5 assign weak binary sentiment labels with a small hand-written positive/negative word list. These labels are teaching conveniences, not Stanford Sentiment Treebank annotations or benchmark results. The published RNTN paper's SST results are historical context only.

## Build Progress

- [x] 5.1 — Introduction to Recursive Neural Networks: README, implementation, explanation
- [x] 5.2 — Parsing Sentences as Trees: README, implementation, explanation
- [x] 5.3 — Tree Neural Networks (TNN): README, implementation, explanation
- [x] 5.4 — Converting Trees to Sequences: README, implementation, explanation
- [x] 5.5 — Recursive Neural Tensor Networks (RNTN): README, implementation, explanation

## Getting Started

Repo-wide setup (shared with every phase):

```bash
git clone https://github.com/Ayush-2703/Natural_Language_Processing.git
cd Natural_Language_Processing

python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

Each topic has an `implementation.py` in its topic folder. NLTK downloads the Penn Treebank data on first run; review each topic README for the exact scope and requirements.

## Key References

These references anchor the topics above; each topic README cites the relevant subset where available.

1. Goller, C., & Küchler, A. (1996). *Learning Task-Dependent Distributed Representations by Backpropagation Through Structure.* ICNN. (The original recursive-neural-network / backprop-through-structure formulation underlying Topic 5.1.)
2. Socher, R., Lin, C. C., Ng, A., & Manning, C. (2011). *Parsing Natural Scenes and Natural Language with Recursive Neural Networks.* ICML. (Already the root README's anchor reference for this phase — the Tree Neural Network architecture Topic 5.3 plans to implement.)
3. Vinyals, O., Kaiser, Ł., Koo, T., Petrov, S., Sutskever, I., & Hinton, G. (2015). *Grammar as a Foreign Language.* NeurIPS. (Linearizing parse trees into sequences for a seq2seq model — directly relevant to Topic 5.4's planned scope.)
4. Tai, K. S., Socher, R., & Manning, C. D. (2015). *Improved Semantic Representations from Tree-Structured Long Short-Term Memory Networks.* ACL. (Tree-LSTM — a natural extension once Topics 5.3–5.4 establish tree-structured composition and tree-to-sequence conversion.)
5. Socher, R., Perelygin, A., Wu, J., Chuang, J., Manning, C. D., Ng, A., & Potts, C. (2013). *Recursive Deep Models for Semantic Compositionality Over a Sentiment Treebank.* EMNLP. (The original RNTN paper and SST benchmark, included here as historical context; this repository's demo does not use SST.)

## Navigate

⬅ [Phase 4 — Sequence Tagging and Recurrent Networks](../04-Sequence_Tagging_and_Recurrent_Networks) · [Repository root](../README.md)

---

<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:18181B,100:3F3F46&height=100&section=footer" width="100%"/>

</div>

