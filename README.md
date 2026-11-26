<div align="center">
    
![Natural Language Processing](https://capsule-render.vercel.app/api?type=waving&color=0:F0FDF4,100:BBF7D0&height=250&section=header&text=Natural%20Language%20Processing&fontSize=60&fontColor=14532D&fontAlignY=36&animation=fadeIn&desc=A%20comprehensive%20blueprint%20for%20Mastering%20Natural%20Language%20Processing&descSize=20&descAlignY=60)

![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?logo=tensorflow&logoColor=white)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
![Status](https://img.shields.io/badge/status-under%20construction-yellow)

</div>

A topic-wise curriculum for **Natural Language Processing**, from distributional word vectors to Recursive Neural Tensor Networks. Most topics include conceptual notes, a Python implementation, an explanation, and supporting figures; the build progress section identifies the known gap.

<div align="center">

![Course roadmap: five phases from word vectors to recursive neural tensor networks](assets/roadmap-overview.png)

</div>

---

## Table of Contents

- [Overview](#overview)
- [Repository Design Philosophy](#repository-design-philosophy)
- [Full Curriculum](#full-curriculum)
- [Repository Structure](#repository-structure)
- [Datasets Used](#datasets-used)
- [Getting Started](#getting-started)
- [Lab Practicals Mapping](#lab-practicals-mapping)
- [Key References](#key-references)
- [Build Progress](#build-progress)
- [Contributing](#contributing)
- [License](#license)
- [Author](#author)

---

## Overview

The path NLP itself took: from counting and factorizing co-occurrence statistics, to predicting words with shallow neural networks, to recurrent and recursive architectures that respect sequence and syntax. This repository follows that same arc, and three papers anchor its structure rather than sitting as footnotes.

Bengio et al.'s 2003 neural probabilistic language model is the ancestor of everything in Modules II and III — the original argument that a network conditioned on a fixed context window can learn distributed word representations *and* a language model jointly. Collobert & Weston's "almost from scratch" architecture is the case, running through Module IV, for learning general-purpose word representations once and reusing them across POS tagging, NER, and other tasks rather than hand-engineering features per task. And Pennington, Socher & Manning's GloVe paper is the reason Module III is structured as one continuous story — PMI → matrix factorization → Word2Vec → GloVe — instead of four disconnected algorithms; GloVe is explicitly the reconciliation of the count-based and predictive views.

The repository is meant to work equally well as a coursework companion, an interview-prep reference, and a portfolio piece — every implementation here is written to be read, not just run.

## Repository Design Philosophy

Each topic is organized as a self-contained folder. The current common format is a topic `README.md` for concepts and usage, an `implementation.py`, and an `explanation.md`; supporting figures live in topic-specific `Image/` directories when present. A few topics are still missing one or more of these files, as noted in the build progress section. The README often carries the conceptual material directly rather than using a separate `README.md`.

## Full Curriculum

### Phase 1: Word Vectors and Basics (Module I)

| # | Topic | Folder |
|---|-------|--------|
| 1.1 | Introduction to Vectors and Word Analogy | [`01-Introduction_to_Word_Vectors_and_Analogies`](01-Word_Vectors_and_Basics/01-Introduction_to_Word_Vectors_and_Analogies/) |
| 1.2 | Assessing Word Vectors using TF-IDF and t-SNE Dimensionality Reduction | [`02-Assessing_Word_Vectors_TFIDF_and_tSNE`](01-Word_Vectors_and_Basics/02-Assessing_Word_Vectors_TFIDF_and_tSNE/) |
| 1.3 | Visualizing Data and Analogies (t-SNE, Embedding Projectors) | [`03-Visualizing_Embeddings_and_Analogies`](01-Word_Vectors_and_Basics/03-Visualizing_Embeddings_and_Analogies/) |
| 1.4 | Text Classification utilizing Word Vectors | [`04-Text_Classification_with_Word_Vectors`](01-Word_Vectors_and_Basics/04-Text_Classification_with_Word_Vectors/) |
| 1.5 | Basics of Computational Frameworks: TensorFlow and Theano | [`05-Frameworks_TensorFlow_and_Theano`](01-Word_Vectors_and_Basics/05-Frameworks_TensorFlow_and_Theano/) |

### Phase 2: Language Modeling and Neural Networks (Module II)

| # | Topic | Folder |
|---|-------|--------|
| 2.1 | Introduction to Language Modeling and Neural Networks | [`01-Introduction_to_Language_Modeling`](02-Language_Modeling_and_Neural_Networks/01-Introduction_to_Language_Modeling/) |
| 2.2 | Bigrams and Language Constructs | [`02-Bigrams_and_Language_Constructs`](02-Language_Modeling_and_Neural_Networks/02-Bigrams_and_Language_Constructs/) |
| 2.3 | Implementation of the Neural Network Bigram Model | [`03-Neural_Network_Bigram_Model`](02-Language_Modeling_and_Neural_Networks/03-Neural_Network_Bigram_Model/) |

### Phase 3: Deep Word Embeddings and Matrix Factorization (Module III)

| # | Topic | Folder |
|---|-------|--------|
| 3.1 | Introduction to Word Embedding (CBOW and Skip-Gram) | [`01-Word_Embeddings_CBOW_and_SkipGram`](03-Embeddings_and_Matrix_Factorization/01-Word_Embeddings_CBOW_and_SkipGram/) |
| 3.2 | Word2Vec Training: Hierarchical Softmax and Negative Sampling | [`02-Word2Vec_Hierarchical_Softmax_and_Negative_Sampling`](03-Embeddings_and_Matrix_Factorization/02-Word2Vec_Hierarchical_Softmax_and_Negative_Sampling/) |
| 3.3 | Implementing Word2Vec (NumPy and TensorFlow) | [`03-Implementing_Word2Vec_NumPy_and_TensorFlow`](03-Embeddings_and_Matrix_Factorization/03-Implementing_Word2Vec_NumPy_and_TensorFlow/) |
| 3.4 | Matrix Factorization: Introduction, Training, Models, Regularization | [`04-Matrix_Factorization_for_Word_Representations`](03-Embeddings_and_Matrix_Factorization/04-Matrix_Factorization_for_Word_Representations/) |
| 3.5 | Global Vectors (GloVe): Unifying Word2Vec with GloVe | [`05-GloVe_Unifying_Count_and_Predict_Models`](03-Embeddings_and_Matrix_Factorization/05-GloVe_Unifying_Count_and_Predict_Models/) |
| 3.6 | Implementing GloVe using ALS and Gradient Descent | [`06-Implementing_GloVe_ALS_and_Gradient_Descent`](03-Embeddings_and_Matrix_Factorization/06-Implementing_GloVe_ALS_and_Gradient_Descent/) |
| 3.7 | Pointwise Mutual Information (PMI) Implementations | [`07-Pointwise_Mutual_Information_PMI`](03-Embeddings_and_Matrix_Factorization/07-Pointwise_Mutual_Information_PMI/) |

### Phase 4: Sequence Tagging and Recurrent Networks (Module IV)

| # | Topic | Folder |
|---|-------|--------|
| 4.1 | Introduction to Parts-of-Speech (POS) Tagging | [`01-Introduction_to_POS_Tagging`](04-Sequence_Tagging_and_Recurrent_Networks/01-Introduction_to_POS_Tagging/) |
| 4.2 | Hidden Markov Models (HMM) for POS Tagging | [`02-HMMs_for_POS_Tagging`](04-Sequence_Tagging_and_Recurrent_Networks/02-HMMs_for_POS_Tagging/) |
| 4.3 | Neural Networks and RNNs applied to POS Tagging | [`03-RNNs_for_POS_Tagging`](04-Sequence_Tagging_and_Recurrent_Networks/03-RNNs_for_POS_Tagging/) |
| 4.4 | NER Basics and NER utilizing RNNs | [`04-Named_Entity_Recognition_with_RNNs`](04-Sequence_Tagging_and_Recurrent_Networks/04-Named_Entity_Recognition_with_RNNs/) |

### Phase 5: Recursive Neural Networks and Tree Structures (Module V)

| # | Topic | Folder |
|---|-------|--------|
| 5.1 | Introduction to Recursive Neural Networks | [`01-Introduction_to_Recursive_Neural_Networks`](05-Recursive_Neural_Networks_and_Tree_Structures/01-Introduction_to_Recursive_Neural_Networks/) |
| 5.2 | Parsing Sentences as Trees and Data Description for RNNs | [`02-Parsing_Sentences_as_Trees`](05-Recursive_Neural_Networks_and_Tree_Structures/02-Parsing_Sentences_as_Trees/) |
| 5.3 | Tree Neural Network (TNN) utilizing Recursion | [`03-Tree_Neural_Networks_TNN`](05-Recursive_Neural_Networks_and_Tree_Structures/03-Tree_Neural_Networks_TNN/) |
| 5.4 | Converting Trees to Sequences | [`04-Converting_Trees_to_Sequences`](05-Recursive_Neural_Networks_and_Tree_Structures/04-Converting_Trees_to_Sequences/) |
| 5.5 | Recursive Neural Tensor Networks (RNTN): Concepts and TensorFlow Implementation | [`05-Recursive_Neural_Tensor_Networks_RNTN`](05-Recursive_Neural_Networks_and_Tree_Structures/05-Recursive_Neural_Tensor_Networks_RNTN/) |

**24 planned topics across 5 modules.** Currently, 23 have a topic README, implementation, and explanation; the GloVe overview in Phase 3 is missing its implementation.

## Repository Structure

```
Natural_Language_Processing/
├── README.md
├── LICENSE                                                 (MIT License)
├── requirements.txt
├── .gitignore
├── assets/
│   └── roadmap-overview.png
│
├── 01-Word_Vectors_and_Basics/
├── 02-Language_Modeling_and_Neural_Networks/
├── 03-Embeddings_and_Matrix_Factorization/
├── 04-Sequence_Tagging_and_Recurrent_Networks/
├── 05-Recursive_Neural_Networks_and_Tree_Structures/
└── assets/
```

`assets/` holds repository-level visuals. Each topic's own `Image/` folder holds figures specific to that topic.

## Datasets Used

| Phase | Primary Dataset(s) | Source |
|-------|--------------------|--------|
| 1 | Brown, Gutenberg, and Movie Reviews; Movie Reviews labels | `nltk.corpus` |
| 2 | Brown corpus | `nltk.corpus` |
| 3 | Brown, Gutenberg, and Movie Reviews | `nltk.corpus` |
| 4 | Penn Treebank (POS); CoNLL-2002 Spanish (NER) | `nltk.corpus` |
| 5 | Penn Treebank parse trees; weak sentiment labels from a small word list in the demo | `nltk.corpus` |

Datasets are downloaded on first run by topic code rather than committed to the repo. Some generated caches are currently tracked; the `.gitignore` prevents new cache files from being added by default.

## Getting Started

### Prerequisites

- Python 3.10 or 3.11 (best PyTorch + TensorFlow compatibility)
- Disk and memory needs depend on the corpus and model used by a topic.
- CPU/GPU requirements vary by implementation; see each topic README.

### Installation

```bash
git clone https://github.com/Ayush-2703/Natural_Language_Processing.git
cd Natural_Language_Processing

python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1

pip install -r requirements.txt

python -c "import nltk; [nltk.download(p) for p in ['punkt', 'punkt_tab', 'universal_tagset', 'treebank', 'brown', 'gutenberg', 'movie_reviews', 'conll2002']]"
```

### Verifying the setup

```bash
python -c "import numpy, nltk, torch, tensorflow as tf; print('NumPy', numpy.__version__); print('NLTK', nltk.__version__); print('PyTorch', torch.__version__); print('TensorFlow', tf.__version__)"
```

### Running a topic

```bash
cd 01-Word_Vectors_and_Basics/01-Introduction_to_Word_Vectors_and_Analogies
python implementation.py
```

The repository currently uses Python scripts for its topic implementations.

## Lab Practicals Mapping

The syllabus's implementation-oriented bullets translate into these hands-on labs:

| Lab | Title | Topic(s) | Folder |
|-----|-------|----------|--------|
| 1 | Word vector arithmetic & analogy solving | 1.1 | [`01-Introduction_to_Word_Vectors_and_Analogies`](01-Word_Vectors_and_Basics/01-Introduction_to_Word_Vectors_and_Analogies/) |
| 2 | TF-IDF vectorization & t-SNE projection | 1.2 | [`02-Assessing_Word_Vectors_TFIDF_and_tSNE`](01-Word_Vectors_and_Basics/02-Assessing_Word_Vectors_TFIDF_and_tSNE/) |
| 3 | Embedding-projector-style interactive visualization | 1.3 | [`03-Visualizing_Embeddings_and_Analogies`](01-Word_Vectors_and_Basics/03-Visualizing_Embeddings_and_Analogies/) |
| 4 | Text classifier on top of pretrained word vectors | 1.4 | [`04-Text_Classification_with_Word_Vectors`](01-Word_Vectors_and_Basics/04-Text_Classification_with_Word_Vectors/) |
| 5 | Computational graphs in TensorFlow (+ Theano theory) | 1.5 | [`05-Frameworks_TensorFlow_and_Theano`](01-Word_Vectors_and_Basics/05-Frameworks_TensorFlow_and_Theano/) |
| 6 | Bigram frequency language model | 2.2 | [`02-Bigrams_and_Language_Constructs`](02-Language_Modeling_and_Neural_Networks/02-Bigrams_and_Language_Constructs/) |
| 7 | Neural bigram language model | 2.3 | [`03-Neural_Network_Bigram_Model`](02-Language_Modeling_and_Neural_Networks/03-Neural_Network_Bigram_Model/) |
| 8 | Word2Vec from scratch: CBOW & Skip-Gram, with hierarchical softmax & negative sampling | 3.1–3.3 | [`03-Implementing_Word2Vec_NumPy_and_TensorFlow`](03-Embeddings_and_Matrix_Factorization/03-Implementing_Word2Vec_NumPy_and_TensorFlow/) |
| 9 | Matrix factorization for word representations | 3.4 | [`04-Matrix_Factorization_for_Word_Representations`](03-Embeddings_and_Matrix_Factorization/04-Matrix_Factorization_for_Word_Representations/) |
| 10 | GloVe via Alternating Least Squares and via gradient descent | 3.6 | [`06-Implementing_GloVe_ALS_and_Gradient_Descent`](03-Embeddings_and_Matrix_Factorization/06-Implementing_GloVe_ALS_and_Gradient_Descent/) |
| 11 | PMI matrix construction | 3.7 | [`07-Pointwise_Mutual_Information_PMI`](03-Embeddings_and_Matrix_Factorization/07-Pointwise_Mutual_Information_PMI/) |
| 12 | HMM POS tagger with Viterbi decoding | 4.2 | [`02-HMMs_for_POS_Tagging`](04-Sequence_Tagging_and_Recurrent_Networks/02-HMMs_for_POS_Tagging/) |
| 13 | RNN-based POS tagger | 4.3 | [`03-RNNs_for_POS_Tagging`](04-Sequence_Tagging_and_Recurrent_Networks/03-RNNs_for_POS_Tagging/) |
| 14 | RNN-based NER tagger | 4.4 | [`04-Named_Entity_Recognition_with_RNNs`](04-Sequence_Tagging_and_Recurrent_Networks/04-Named_Entity_Recognition_with_RNNs/) |
| 15 | Recursive Tree Neural Network over parse trees | 5.3 | [`03-Tree_Neural_Networks_TNN`](05-Recursive_Neural_Networks_and_Tree_Structures/03-Tree_Neural_Networks_TNN/) |
| 16 | RNTN architecture demonstration with weak labels on Penn Treebank parses | 5.5 | [`05-Recursive_Neural_Tensor_Networks_RNTN`](05-Recursive_Neural_Networks_and_Tree_Structures/05-Recursive_Neural_Tensor_Networks_RNTN/) |

## Key References

1. Bengio, Y., Ducharme, R., Vincent, P., & Jauvin, C. (2003). *A Neural Probabilistic Language Model.* JMLR.
2. Collobert, R., & Weston, J. (2008). *A Unified Architecture for Natural Language Processing.* ICML.
3. Collobert, R., Weston, J., Bottou, L., Karlen, M., Kavukcuoglu, K., & Kuksa, P. (2011). *Natural Language Processing (Almost) from Scratch.* JMLR.
4. Mikolov, T., Chen, K., Corrado, G., & Dean, J. (2013). *Efficient Estimation of Word Representations in Vector Space.* ICLR Workshop.
5. Mikolov, T., Sutskever, I., Chen, K., Corrado, G., & Dean, J. (2013). *Distributed Representations of Words and Phrases and their Compositionality.* NeurIPS.
6. Pennington, J., Socher, R., & Manning, C. D. (2014). *GloVe: Global Vectors for Word Representation.* EMNLP.
7. Church, K. W., & Hanks, P. (1990). *Word Association Norms, Mutual Information, and Lexicography.* Computational Linguistics.
8. Rabiner, L. R. (1989). *A Tutorial on Hidden Markov Models and Selected Applications in Speech Recognition.* Proceedings of the IEEE.
9. Socher, R., Lin, C. C., Ng, A., & Manning, C. (2011). *Parsing Natural Scenes and Natural Language with Recursive Neural Networks.* ICML.
10. Socher, R., Perelygin, A., Wu, J., Chuang, J., Manning, C. D., Ng, A., & Potts, C. (2013). *Recursive Deep Models for Semantic Compositionality Over a Sentiment Treebank.* EMNLP.

Topic READMEs and explanations cite relevant references where available.

## Build Progress

- [x] Root setup — README, requirements.txt, .gitignore
- [x] Phase 1 — Word Vectors and Basics (5 topics)
- [x] Phase 2 — Language Modeling and Neural Networks (3 topics)
- [ ] Phase 3 — Embeddings and Matrix Factorization (GloVe overview lacks `implementation.py`)
- [x] Phase 4 — Sequence Tagging and Recurrent Networks (4 topics)
- [x] Phase 5 — Recursive Neural Networks and Tree Structures (5 topics)

## Contributing

This started as a personal coursework/portfolio repository, but issues and PRs that fix a bug, sharpen an explanation, or add a missing edge case are welcome — open an issue first for anything beyond a small fix.


---

## 📜 License

Distributed under the **MIT License**. See [`LICENSE`](LICENSE) for details.  
You're free to use, fork, and build on this for personal and commercial projects.

---

## 👤 Author

<div align="center">

### Ayush Kumar Singh

*Entry-level engineer in AI, ML, DL, GenAI, LLM, NLP, Adversarial ML, Geospatial AI Systems*<br>
Building practical ML systems with careful evaluation and clear, reproducible engineering.

[![GitHub](https://img.shields.io/badge/GitHub-Ayush%20Kumar%20Singh-181717?style=for-the-badge&logo=github)](https://github.com/Ayush-2703)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Ayush%20Kumar%20Singh-0A66C2?style=for-the-badge&logo=linkedin)](https://linkedin.com/in/ayushsingh2703)
[![Email](https://img.shields.io/badge/Email-Ayush%20Kumar%20Singh-D14836?style=for-the-badge&logo=gmail&logoColor=white)](mailto:ab49ayush@gmail.com)

</div>

---

<div align="center">

**If this repository helped you, please consider giving it a ⭐**  
*It takes 2 seconds and helps others discover it.*

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:F0FDF4,100:BBF7D0&height=100&section=footer" width="100%"/>

</div>

