# NLP-Driven Decision-Focused Learning for CVRP

**Learning routing costs from natural-language operational reports, with an emphasis on downstream decision quality.**

This repository is an ongoing research project at the intersection of **Natural Language Processing (NLP)**, **Decision-Focused Learning (DFL)**, and **Combinatorial Optimization**. It investigates whether training a neural cost predictor with a decision-oriented objective improves solutions to the **Capacitated Vehicle Routing Problem (CVRP)** compared with conventional mean-squared-error (MSE) regression.

Node-level descriptions encode operational conditions—including weather, traffic, and local events. A Transformer predicts directed edge costs from these descriptions; a CVRP solver then uses the predicted costs to choose routes. The main evaluation criterion is **decision regret under the true costs**, measured using an exact integer CVRP model.

> **Status:** Research in progress. The experimental protocol and training pipelines are being developed and validated; this README does not claim that SPO+ outperforms MSE.

## 1. Problem and evaluation metric

Let $G=(V,E)$ be a directed graph, $S_I \subseteq \{0,1\}^{|E|}$ the set of feasible CVRP routing decisions, and $c \in \mathbb{R}^{|E|}$ the true arc-cost vector.

Given text inputs $T=(t_i)_{i\in V}$, the model predicts $\hat c=f_\theta(T)$. Its predicted-cost decision is

$$
\hat w\in\arg\min_{w\in S_I}\hat c^\top w.
$$

Define the true optimal objective as

$$
z_I^*(c)=\min_{w\in S_I}c^\top w.
$$

The **integer decision regret** is

$$
R_I(\hat c,c)=c^\top\hat w-z_I^*(c)\geq 0.
$$

All reported decision regret should be computed with **integer-feasible routing solutions**. Prediction MSE is tracked separately: lower prediction error does not necessarily mean lower routing regret.

## 2. Synthetic textual CVRP data

The textual dataset was generated for a fixed-size CVRP setting:

| Setting | Value |
| --- | --- |
| Generated instances | 2,500 |
| Customers | 10 (plus one depot) |
| Vehicles | 3 |
| Cost nonlinearity | `deg = 4` |
| Multiplicative noise width | `noise_width = 0.1` |
| Data-generation seed | `135` |
| Text generation | Qwen2.5-7B via Ollama |

Each node has latent operational attributes (weather, traffic, events) that are used to generate a natural-language report. Reports also include semantically irrelevant contextual details.

The arc-cost generation mechanism is

$$
c_{ij}=d_{ij}+\frac{(p_i+p_j+3)^4}{3^3}\,\varepsilon_{ij},
\qquad \varepsilon_{ij}\sim\mathcal U(0.9,1.1),
$$

where $d_{ij}$ is the fixed geometric distance and $p_i$ is a penalty constructed from the operational attributes of node $i$.

**Important distinction:** The latent operational attributes influence the costs, but the per-arc noise is not recoverable from the text. In the current text-only architecture, geographic distances are not explicitly supplied as model features either; their role as fixed arc-specific structure is a modeling limitation to investigate.

### Dataset diagnostics

The diagnostic script `scripts/check_text_signal.py` studies:

- **Non-additive cost variation:** the relative residual after fitting node-additive changes of the form $a_i+a_j$ to instance-specific costs relative to the training mean.
- **Mean-cost baseline regret:** the loss incurred by using a single route optimized under mean training costs, evaluated under each instance's true costs.
- **Absolute and relative regret:** complementary measures of decision sensitivity.

Plots are written to `plots/diagnostics/text_signal/`, and numerical results and experiment metadata to `results/diagnostics/text_signal/`.

These diagnostics show whether instance-dependent costs matter for routing. **They do not, on their own, establish how much decision-relevant information a text encoder can recover.**

## 3. NLP cost-prediction architecture

The model uses a shared **DeBERTa-v3-base** encoder with **Low-Rank Adaptation (LoRA)** and a shared edge-prediction multilayer perceptron (MLP).

For node $i$ and directed edge $(i,j)$:

$$
h_i=f_\theta(t_i),\qquad \hat c_{ij}=g_\phi([h_i;h_j]).
$$

- The same text encoder processes each node description.
- Source and destination embeddings are concatenated in order, allowing directed predictions.
- The edge head outputs nonnegative cost estimates.
- Model parameters are shared across nodes and edges.

Shared weights allow the architecture to be *applied* to different graph sizes, but **generalization beyond the fixed-size training instances has not been demonstrated**.



## 4. Learning Objectives

### 4.1 MSE Regression

The predictive baseline minimizes

```math
\mathcal{L}_{\mathrm{MSE}}(\hat{c},c)
=
\frac{1}{|E|}\left\|\hat{c}-c\right\|_{2}^{2}.
```

### 4.2 Standard SPO+

For minimization over the integer-feasible set, the standard SPO+ surrogate is

```math
\mathcal{L}_{\mathrm{SPO+}}(\hat{c},c)
=
-z_{I}^{*}(2\hat{c}-c)
+2\hat{c}^{\top}w_{I}^{*}(c)
-z_{I}^{*}(c).
```

where $w_{I}^{*}(c)$ is a true-cost optimal integer decision.

### 4.3 Hybrid Integer–LP Surrogate

To avoid an integer solve for every SPO+ training example, the project investigates

```math
\boxed{
\mathcal{L}_{\mathrm{hybrid}}(\hat{c},c)
=
-z_{L}^{*}(2\hat{c}-c)
+2\hat{c}^{\top}w_{I}^{*}(c)
-z_{I}^{*}(c)
}
```

with

```math
z_{L}^{*}(q)
=
\min_{w\in S_{L}}q^{\top}w,
\qquad
S_{I}\subseteq S_{L}.
```

where $S_{L}$ is a continuous CVRP relaxation. Exact integer decisions and objective values are precomputed, while a relaxed optimization model is used during training through **PyEPO**.

Since $S_{I}\subseteq S_{L}$,

```math
\mathcal{L}_{\mathrm{hybrid}}(\hat{c},c)
\geq
\mathcal{L}_{\mathrm{SPO+}}(\hat{c},c)
\geq
R_{I}(\hat{c},c).
```

A subgradient with respect to the predicted costs is

```math
2\left(
w_{I}^{*}(c)
-
w_{L}^{*}(2\hat{c}-c)
\right).
```

**Caveat:** This is a relaxation-based *hybrid surrogate*, not the standard SPO+ loss over a single feasible region. It can remain strictly positive even when $\hat{c}=c$, owing to the integrality gap. The gradient implementation and its empirical behavior require explicit verification; the upper-bound property alone does not establish improved regret or faster end-to-end training.


## 5. Experimental comparison

The primary planned comparison is **MSE-only versus MSE warm-up followed by hybrid SPO+**.

| Stage | MSE-only baseline | MSE + hybrid SPO+ |
| --- | --- | --- |
| Shared initialization | Same model and MSE warm-up checkpoint | Same model and MSE warm-up checkpoint |
| Warm-up | 15 epochs MSE | 15 epochs MSE |
| Continuation | 50 additional epochs MSE | 50 epochs hybrid SPO+ |
| Routing evaluation | Exact integer CVRP regret | Exact integer CVRP regret |

A shared checkpoint at the end of the warm-up is intended to isolate the **training-objective change** from the effects of initialization and extra training epochs. Both branches should use the same data partition, evaluation instances, and controlled random seeds.

**Primary metric:** mean and distribution of exact CVRP regret.  
**Additional metrics:** relative regret, cost-prediction MSE, training time, and optimization-solver time.

The current dataset is split into training and validation subsets (80/20). A **separate held-out test set**, multiple random seeds, and paired comparisons on identical instances are planned for final claims. Validation regret is used for model selection and should not be reported as an unbiased final test result.

### Checkpoints and reproducibility

The intended workflow uses one shared MSE warm-up checkpoint followed by branch-specific checkpoints and metrics. The experiment directories distinguish `mse_only` from `mse_spo_plus` to avoid overwriting outputs. Checkpoints should preserve trainable weights, optimizer state, epoch/phase, and relevant random-number-generator states.

The exact continuation and checkpoint-resume behavior should be smoke-tested locally before long GPU runs.

## 6. Optimization models

The optimization layer uses **Gurobi** and **PyEPO**.

- **Exact MTZ MILP:** generates integer-optimal reference decisions and evaluates regret.
- **MTZ LP relaxation:** provides a lower-cost optimization oracle for hybrid SPO+ training.
- **Additional formulations:** assignment-based, flow-based, and subtour/capacity-cut formulations are available for numerical investigation of formulation strength and computational cost.

A stronger relaxation may change both the surrogate and the computational cost. The impact on trained decision quality is an empirical question rather than an assumed result.

## 7. Repository organization

```text
nlp_spo_plus/
├── data/
│   ├── raw/
│   ├── processed/
│   └── synthetic/
│       └── textual/
├── models/
│   ├── numerical_dfl/
│   └── textual_dfl/
├── notebooks/
│   ├── numerical_dfl/
│   └── textual_dfl/
├── plots/
│   ├── diagnostics/
│   │   └── text_signal/
│   ├── numerical_dfl/
│   └── textual_dfl/
├── results/
│   └── diagnostics/
│       └── text_signal/
├── scripts/
│   └── check_text_signal.py
├── scientific_papers/
├── src/
│   └── nlp_spo_plus/
│       ├── data/
│       ├── models/
│       ├── optimization/
│       └── training/
│           ├── cvrp_experiment.py
│           ├── train_debertav3_cvrp_mse.py
│           └── train_debertav3_cvrp_mse_spo+.py
├── pyproject.toml
├── uv.lock
└── README.md
```

The `src/nlp_spo_plus/` tree contains reusable Python implementation; `scripts/` contains stand-alone diagnostics; `models/`, `plots/`, and `results/` hold generated experiment artifacts. The precise presence of generated subdirectories depends on which experiments have been run.

### Running the experiments

Install the project dependencies from the repository root using the existing `pyproject.toml` / `uv.lock`, and configure a working Gurobi license before running optimization-backed experiments.

```powershell
# dataset diagnostic (from the repository root)
python scripts/check_text_signal.py

# training experiments (from the repository root)
python src/nlp_spo_plus/training/train_debertav3_cvrp_mse.py
python "src/nlp_spo_plus/training/train_debertav3_cvrp_mse_spo+.py"
```

Training scripts require substantially more compute than dataset diagnostics. A GPU is recommended for DeBERTa training; optimization workloads also require adequate CPU resources.

## 8. Research questions and current status

The project is investigating:

1. **Predictive versus decision-oriented learning:** Does hybrid SPO+ fine-tuning improve exact integer routing regret compared with an MSE-only continuation under a comparable training budget?
2. **Relaxation quality versus computation:** How do alternative CVRP relaxations affect surrogate behavior, training time, and final decision quality?
3. **Robustness to textual distractors:** How sensitive are learned routing decisions to operationally irrelevant language?
4. **Generalization:** How does performance change across random seeds, new operational regimes, and potentially new CVRP graph configurations?

**Implemented or prepared:** synthetic textual data generation, DeBERTa/LoRA arc-cost prediction, exact and relaxed CVRP models, two-stage training logic, exact-regret evaluation, and diagnostic scripts for cost variation and mean-cost baseline regret.

**Still to validate experimentally:** correct hybrid-gradient behavior, end-to-end training and checkpoint restoration in the reorganized scripts, the controlled MSE-only versus SPO+ comparison, held-out testing, and robustness/generalization experiments.

This repository is a **research work in progress**. Findings will be reported only after the relevant experiments have been run and checked.
