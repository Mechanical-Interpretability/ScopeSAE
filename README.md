# ScopeSAE: Model-Scope Feature Discovery with Interpretable Layer Selection

<p align="center">
  <a href="">
    <img alt="Paper" src="https://img.shields.io/badge/Paper-OpenReview-b31b1b.svg">
  </a>
  <a href="">
    <img alt="PDF" src="https://img.shields.io/badge/PDF-Download-2563eb.svg">
  </a>
  <a href="">
    <img alt="Code" src="https://img.shields.io/badge/Code-GitHub-181717.svg">
  </a>
  <a href="#citation">
    <img alt="Citation" src="https://img.shields.io/badge/Cite-ScopeSAE-4b5563.svg">
  </a>
</p>

ScopeSAE is a sparse autoencoder (SAE) that chooses its modeling subspace by **predictive relevance** rather than by **layer identity**. Existing SAEs are trained on activations from one fixed layer, so the features they learn are tied to that layer whether or not it drives the model's prediction. ScopeSAE instead attributes each next-token prediction to its **most influential token-layer state** and trains a single SAE on the resulting **prediction-relevant subspace**.

We argue that fixing the subspace to one layer is a structural cause of known SAE limitations: low feature utilization, high dictionary redundancy, and features with weak behavioral grounding. Learning over the prediction-relevant subspace addresses all three. It also yields an effect we call **reconstruction-better-than-original**: writing ScopeSAE's reconstructions back into the model gives *lower* next-token cross-entropy than the model's own activations.

<p align="center">
  <img src="assets/ScopeSAE.png" alt="ScopeSAE framework overview" width="92%">
  <br>
  <em>Overview of ScopeSAE.</em>
</p>

## Highlights

| Contribution | What ScopeSAE Adds |
| --- | --- |
| **Diagnosing fixed-layer SAEs** | Identifies layer-local modeling as a structural cause of input-blind layer selection, reconstruction–prediction misalignment, and subspace underutilization. |
| **Prediction-relevant subspace** | Picks the most prediction-relevant layer for each token using normalized gradient × activation attribution, then trains one SAE over the union of the selected states. |
| **Reconstruction-better-than-original** | Written-back reconstructions reach ΔCE = −0.20 and Recovered = 1.03 at k = 64. To our knowledge, this effect has not been reported for SAEs before. |
| **Causal explanation** | Geometric, statistical, and interventional analyses, plus a KL fine-tuning counter-experiment, show that the sparse bottleneck removes prediction-orthogonal residuals. The effect comes from the subspace choice, not from the architecture. |
| **Better feature quality** | Extracts ~1.8× more interpretable features than TopK, with the highest interpretability score, the highest utilization, the lowest redundancy, and consistent causal steering. |

## Method

### 1. Attributing each prediction to a token-layer state

For each token *t* and candidate layer *l*, ScopeSAE takes a first-order estimate of how much the next-token log-probability would drop if the hidden state were ablated: s<sub>l</sub><sup>(t)</sup> = ⟨∇<sub>h<sub>l</sub></sub> J<sup>(t)</sup>, h<sub>l</sub><sup>(t)</sup>⟩. It computes all layers' scores in one backward pass and z-normalizes them across layers. The token's selected layer is l\*(t) = argmax<sub>l</sub> s̃<sub>l</sub><sup>(t)</sup>. Unlike a fixed layer, this selection depends on the input.

### 2. Learning features over the prediction-relevant subspace

The selected states {h<sub>l\*(t)</sub><sup>(t)</sup>} form a dynamic training distribution that spans depth. Each state is token-wise normalized so that one TopK SAE can train stably on the mix of layers. Training uses a scale-invariant normalized reconstruction loss.

### 3. Inference and writeback

At inference, ScopeSAE selects the layer the same way, encodes and decodes the state, de-normalizes it, and writes it back only at position l\*(t) in the residual stream. The interface matches a fixed-layer SAE: one hidden state in and one reconstruction out per token. Standard SAE evaluation and intervention pipelines therefore work without modification.
