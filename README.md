<div align="center">

# Multi-Paradigm Text Classification on AG News

</div>

---

## Table of Contents

1. [Executive Summary](#executive-summary)
3. [Dataset Overview](#dataset-overview)
4. [Benchmark Results & Error Analysis](#benchmark-results--error-analysis)
5. [Methodology by Paradigm](#methodology-by-paradigm)
6. [Quickstart & Reproducibility](#quickstart--reproducibility)
7. [Engineering Notes & Optimization Opportunities](#engineering-notes--optimization-opportunities)
8. [Production Selection Guide](#production-selection-guide)
9. [References & Citations](#references--citations)

---

## Executive Summary

Choosing the right NLP architecture for text classification is an engineering trade-off across **labeled data availability**, **inference latency**, **compute budget**, and **classification accuracy**. This project systematically implements and benchmarks three distinct modern NLP paradigms on the full **AG News** test split (7,600 balanced news articles across 4 categories):

1. **Task-Specific Representation Model (Supervised Fine-Tuning):** [`textattack/roberta-base-ag-news`](https://huggingface.co/textattack/roberta-base-ag-news) achieves **95% accuracy** in **21 seconds** (`345.65 articles/sec`).
2. **Frozen Dense Embeddings + Linear Classifier (Feature Extraction):** [`sentence-transformers/all-mpnet-base-v2`](https://huggingface.co/sentence-transformers/all-mpnet-base-v2) paired with `scikit-learn`'s `LogisticRegression` achieves **91% accuracy** without fine-tuning any transformer weights, encoding the 7,600 test set in **14 seconds**.
3. **Instruction-Tuned Generative Encoder-Decoder (Zero-Shot Prompting):** [`google/flan-t5-large`](https://huggingface.co/google/flan-t5-large) achieves **89% accuracy** with **zero training examples**, demonstrating strong out-of-the-box generalization at the cost of higher autoregressive inference latency (**3 min 37 sec**).

---

## Dataset Overview

Experiments are conducted on the official Hugging Face Hub mirror of AG News: [`fancyzhx/ag_news`](https://huggingface.co/datasets/fancyzhx/ag_news) (originally introduced by Zhang et al., 2015).

| Property | Specification |
| :--- | :--- |
| **Source** | `load_dataset("fancyzhx/ag_news")` |
| **Training Split** | `120,000` articles (`30,000` per class) |
| **Test Split** | `7,600` articles (`1,900` per class, strictly balanced) |
| **Schema** | `{"text": string, "label": ClassLabel}` |
| **Classes** | `0: World`, `1: Sports`, `2: Business`, `3: Sci/Tech` |

**Data Hygiene Observation:** Raw AG News entries contain escaped backslashes (e.g., `dwindling\\band`) and HTML character entities. For zero-shot prompting with Flan-T5, text is normalized via `html.unescape(text).replace("\\", " ").strip()` prior to tokenization and truncation.

---

## Benchmark Results & Error Analysis

All benchmarks were executed on a GPU-accelerated Google Colab High-RAM runtime (`NVIDIA T4`, CUDA `cuda:0`) and evaluated on the full `7,600`-sample test split.

### High-Level Model Comparison

| Paradigm | Model / Stack | Training Data Used | Accuracy | Macro F1 | Weighted F1 | Test Inference Time |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **Fine-Tuned Encoder** | `textattack/roberta-base-ag-news` | 120,000 (End-to-End Fine-Tuned) | **0.95** | **0.95** | **0.95** | **00:21** (`345.65 it/s`) |
| **Frozen Embeddings + LR** | `all-mpnet-base-v2` + `LogisticRegression` | 120,000 (Linear Head Only)* | **0.91** | **0.91** | **0.91** | **00:14** (Test Encoding)† |
| **Zero-Shot Generative** | `google/flan-t5-large` | **0** (Prompted Only) | **0.89** | **0.89** | **0.89** | **03:37** (`1.10 batches/s`) |

<sub>*Encoding all 120,000 training articles into 768-dimensional embeddings took `03:55` (`3,750` batches at `29.79 it/s`). †Test set encoding took `00:14` (`238` batches at `27.38 it/s`), followed by sub-second linear inference.</sub>

### Per-Class Diagnostic Breakdown

| Category (Support = 1,900 each) | RoBERTa-base (P / R / F1) | MPNet + LogReg (P / R / F1) | Flan-T5-Large Zero-Shot (P / R / F1) |
| :--- | :---: | :---: | :---: |
| **World** | `0.96` / `0.96` / `0.96` | `0.92` / `0.89` / `0.91` | `0.82` / `0.94` / `0.88` |
| **Sports** | `0.99` / `0.99` / `0.99` | `0.96` / `0.98` / `0.97` | `0.97` / `0.98` / `0.97` |
| **Business** | `0.92` / `0.91` / `0.92` | `0.86` / `0.87` / `0.87` | `0.91` / `0.79` / `0.85` |
| **Sci/Tech** | `0.92` / `0.93` / `0.92` | `0.88` / `0.88` / `0.88` | `0.87` / `0.85` / `0.86` |

### Key Analytical Takeaways

- **Highest Separability (`Sports`):** Across every paradigm—including zero-shot prompting—`Sports` achieves `0.97–0.99` F1 due to distinct domain vocabulary (teams, tournaments, scores, athletes).
- **Hardest Supervised Boundary (`Business` vs. `Sci/Tech`):** Both supervised pipelines (`RoBERTa-base` and `MPNet + LogisticRegression`) exhibit their primary confusion between `Business` and `Sci/Tech`, where technology-sector earnings, M&A, and corporate product launches share overlapping semantic features.
- **Zero-Shot Prompt Calibration Skew (`World` vs. `Business`):** `google/flan-t5-large` exhibits high recall (`0.94`) and lower precision (`0.82`) on `World`, paired with high precision (`0.91`) and lower recall (`0.79`) on `Business`. Without task-specific gradient updates, macroeconomic and international trade stories frequently route to `World` because the prompt descriptor includes international affairs and geopolitics.
- **Efficiency vs. Adaptability:** Fine-tuning closes the final 6% accuracy gap over zero-shot prompting and runs **~10x faster** at inference time than autoregressive generation on Flan-T5-Large.

---

## Methodology by Paradigm

### 1. Representation Model (`textattack/roberta-base-ag-news`)
- **Architecture:** RoBERTa-base sequence classifier fine-tuned on AG News with cross-entropy loss via the TextAttack framework (reported benchmark eval accuracy: `94.70%` after 4 epochs).
- **Inference:** Loaded through Hugging Face `transformers.pipeline(..., top_k=None, device="cuda:0")` with `KeyDataset` streaming (`batch_size=32`, `truncation=True`).
- **Label Mapping:** Dynamically aligns `pipe.model.config.id2label` indices (`0–3`) before taking `np.argmax` over class scores.

### 2. Dense Sentence Embeddings (`sentence-transformers/all-mpnet-base-v2`)
- **Architecture:** Pretrained `microsoft/mpnet-base` fine-tuned via contrastive learning on 1B+ sentence pairs, mapping text (up to 384 word pieces by default) into a `768`-dimensional dense semantic vector space.
- **Classifier:** `LogisticRegression(random_state=42, max_iter=1000)` trained directly on the `(120000, 768)` embedding matrix and evaluated on `(7600, 768)` test embeddings.

### 3. Zero-Shot Generative Seq2Seq (`google/flan-t5-large`)
- **Architecture:** `770M`-parameter T5-Large encoder-decoder architecture instruction-finetuned across 1,000+ NLP tasks (Flan collection).
- **Input Control:** Articles are cleaned (`html.unescape`, backslash removal) and truncated to `max_article_tokens=380` to stay safely inside T5's 512-token input limit after adding instructions.
- **Inference:** Executed in `torch.no_grad()` evaluation mode on `cuda:0` with `batch_size=32` and `model.generate(**inputs, max_new_tokens=100)`.

<details>
<summary><strong>View Exact Zero-Shot Prompt Template</strong></summary>

```text
Classify the following news article into one of the four categories.

Options:
A: World (international news, politics, conflicts, diplomacy)
B: Sports (athletics, games, teams, tournaments)
C: Business (markets, economy, finance, corporate earnings, oil)
D: Sci/Tech (science, computing, internet, software, hardware, tech companies)

Article: {safe_text}

Answer (A, B, C, or D):
```

</details>

---

## Quickstart & Reproducibility

### Prerequisites
- **Python:** `3.10+` *(required for structural pattern matching `match`/`case` in the Flan-T5 output parser)*
- **Hardware:** CUDA-enabled GPU recommended (verified on Google Colab **NVIDIA T4**, ~16 GB VRAM)

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>

# 2. Create and activate a virtual environment (Python 3.10+)
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# 3. Install core dependencies pinned to notebook versions
pip install "transformers==4.41.2" "sentence-transformers==3.0.1" -U datasets
pip install torch scikit-learn numpy matplotlib seaborn tqdm
```

> **Note:** The notebook's setup cell also installs `openai`; it is not invoked in the current three-paradigm pipeline and can be omitted unless extending the notebook to proprietary API benchmarks.

### Running the Notebook
1. Launch Jupyter Lab / Notebook (`jupyter lab`) or upload `Text_Classification_ag_news.ipynb` to **Google Colab** (`Runtime -> Change runtime type -> GPU`).
2. Execute cells sequentially to reproduce the dataset download, model inference, confusion matrix heatmaps (`seaborn.heatmap`), and `sklearn.metrics.classification_report` outputs.

---

## Engineering Notes & Optimization Opportunities

To harden this experimental notebook for production or extended benchmarking, note the following implementation details observed during execution:

- **Seq2Seq Pipeline Warning:** Instantiating `pipeline("text-generation", ...)` on `T5ForConditionalGeneration` emits a compatibility warning because T5 is an encoder-decoder (`text2text-generation`) model rather than a causal LM. The notebook correctly bypasses `pipe` and invokes `model.generate(...)` directly; the unused `pipe` wrapper in the Flan-T5 setup cell can be safely removed.
- **RoBERTa Pooler Load Notice:** Loading `textattack/roberta-base-ag-news` logs `roberta.pooler.dense.* | UNEXPECTED`, which is expected behavior when loading sequence-classification checkpoints with `RobertaForSequenceClassification` and does not affect inference accuracy.
- **Defensive Parsing:** Adding a default wildcard branch (`case _:`) to the `match out:` block guarantees `len(y_pred) == len(y_true)` even if a model produces verbose or malformed text on noisier out-of-domain datasets.

---

## Production Selection Guide

| Scenario | Recommended Paradigm | Rationale |
| :--- | :--- | :--- |
| **High-volume, fixed taxonomy, labeled data available** | Fine-Tuned Encoder (`RoBERTa`) | Highest accuracy (`95%`), lowest inference latency (`~2.8 ms/doc` batched), compact deployment footprint. |
| **Rapid iteration, CPU-friendly classifier updates, or multi-task reuse (search + classification)** | Frozen Embeddings (`all-mpnet-base-v2`) + Linear Classifier | Compute embeddings once; retrain lightweight classifiers in seconds without GPU fine-tuning. |
| **Cold-start / zero labeled data / dynamically changing labels** | Zero-Shot Instruction Model (`Flan-T5-Large`) | Immediate `89%` accuracy via natural-language label definitions; ideal for bootstrapping weak labels to train a faster encoder later. |

---

## References & Citations

### Official Model Cards, Datasets & Documentation
- **AG News Dataset:** [Hugging Face — `fancyzhx/ag_news`](https://huggingface.co/datasets/fancyzhx/ag_news)
- **Fine-Tuned Encoder:** [Hugging Face — `textattack/roberta-base-ag-news`](https://huggingface.co/textattack/roberta-base-ag-news)
- **Sentence Embedding Model:** [Hugging Face — `sentence-transformers/all-mpnet-base-v2`](https://huggingface.co/sentence-transformers/all-mpnet-base-v2) & [SBERT Pretrained Models Docs](https://www.sbert.net/docs/sentence_transformer/pretrained_models.html)
- **Generative Seq2Seq Model:** [Hugging Face — `google/flan-t5-large`](https://huggingface.co/google/flan-t5-large) & [Transformers Flan-T5 Docs](https://huggingface.co/docs/transformers/model_doc/flan-t5)
- **Inference & Evaluation APIs:** [Hugging Face Pipelines Documentation](https://huggingface.co/docs/transformers/main_classes/pipelines), [scikit-learn `LogisticRegression`](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html), and [scikit-learn `classification_report`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html)

### Foundational Papers
- **AG News Benchmark:** Zhang, X., Zhao, J., & LeCun, Y. (2015). *Character-level Convolutional Networks for Text Classification*. NeurIPS 2015. [`arXiv:1509.01626`](https://arxiv.org/abs/1509.01626)
- **RoBERTa:** Liu, Y., Ott, M., Goyal, N., et al. (2019). *RoBERTa: A Robustly Optimized BERT Pretraining Approach*. [`arXiv:1907.11692`](https://ar5iv.labs.arxiv.org/html/1907.11692)
- **TextAttack:** Morris, J. X., Lifland, E., Yoo, J. Y., et al. (2020). *TextAttack: A Framework for Adversarial Attacks, Data Augmentation, and Adversarial Training in NLP*. EMNLP 2020. [`arXiv:2005.05909`](https://arxiv.org/html/2005.05909v4)
- **Sentence-BERT:** Reimers, N., & Gurevych, I. (2019). *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks*. EMNLP 2019. [`arXiv:1908.10084`](https://arxiv.org/abs/1908.10084)
- **MPNet:** Song, K., Tan, X., Qin, T., Lu, J., & Liu, T.-Y. (2020). *MPNet: Masked and Permuted Pre-training for Language Understanding*. NeurIPS 2020. [`arXiv:2004.09297`](https://arxiv.org/abs/2004.09297)
- **Flan-T5:** Chung, H. W., Hou, L., Longpre, S., et al. (2022/2024). *Scaling Instruction-Finetuned Language Models*. JMLR 25(70). [`arXiv:2210.11416`](https://arxiv.org/abs/2210.11416)

