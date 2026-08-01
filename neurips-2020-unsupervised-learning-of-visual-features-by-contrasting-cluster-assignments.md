# Unsupervised Learning of Visual Features by Contrasting Cluster Assignments

**PDF:** [https://proceedings.neurips.cc/paper_files/paper/2020/file/70feb62b69f16e0238f741fab228fec2-Paper.pdf](https://proceedings.neurips.cc/paper_files/paper/2020/file/70feb62b69f16e0238f741fab228fec2-Paper.pdf)  
**Tags:** `self-supervised-learning`, `contrastive-learning`, `representation-learning`, `optimization`

## 1. Problem

- Contrastive instance learning obtains transformation-invariant visual features by comparing **image views** directly, but its many pairwise feature comparisons make training memory- and computation-intensive and often motivate large batches, memory banks, or momentum encoders.
- Earlier clustering-based representation learners avoid instance-level comparisons, yet repeatedly alternate between clustering the entire dataset and predicting fixed **cluster assignments**, so they are not naturally online and become impractical at very large scale.
- Training with more **image views** can enrich the learned invariances, but using several full-resolution crops increases memory and computation sharply.

## 2. Solution

- **SwAV** maps each augmented image view through a shared encoder, matches its normalized feature to trainable **prototype vectors**, and predicts the assignment code of one view from the feature of another. This **swapped prediction** objective ([**4a**](#4a), [**4b**](#4b)) contrasts assignments rather than features; the full data flow and its distinction from instance contrastive learning are shown in [(5a)](#5a).
- The method computes soft **cluster assignments** online within each minibatch by solving an entropy-regularized optimal-transport problem ([**4c**](#4c)). Equipartition constraints distribute the batch across prototypes and prevent the collapsed solution in which every image receives the same code.
- Encoder parameters and **prototype vectors** are updated together by backpropagation, while a short Sinkhorn-Knopp normalization computes the assignment matrix efficiently on the GPU. For small batches, a modest queue of recent features supplies enough examples for balanced assignment without becoming a contrastive memory bank.
- **Multi-crop augmentation** uses two standard-resolution views plus several low-resolution local views. Codes are computed only from the two global views, and every other view predicts those codes through the generalized swapped loss ([**4d**](#4d)), increasing view diversity at limited additional cost.

## 3. Key concepts

- **Swapped prediction** makes consistency the supervisory signal: if two **image views** preserve the same semantic content, each view's feature should identify the prototype mixture assigned to the other view. The prototypes therefore mediate comparison instead of acting as fixed semantic labels.
- **Online clustering** differs from alternating offline clustering because **soft codes** are recomputed from the current minibatch and current prototypes during training. No dataset-wide assignment pass or persistent per-image pseudo-label is required.
- Balanced **optimal transport** is the anti-collapse mechanism. Maximizing feature-prototype similarity alone could send all samples to one prototype; the row and column marginal constraints in [**4c**](#4c) force approximately uniform prototype use and one unit of assignment mass per sample.
- Multi-crop couples local-to-global information: low-resolution crops may expose only an object part, yet they are trained to predict codes derived from global crops. Restricting code computation to global views keeps assignment targets reliable while the local views broaden the invariances learned by the encoder.

## 4. Math

<a id="4a"></a>

**4a** swapped prediction loss for two views:

$$\mathcal{L}(\mathbf{z}_t,\mathbf{z}_s)=\ell(\mathbf{z}_t,\mathbf{q}_s)+\ell(\mathbf{z}_s,\mathbf{q}_t)$$

Where:
- $\mathbf{z}_t,\mathbf{z}_s$ — unit-normalized encoder features of two transformations t and s of the same image
- $\mathbf{q}_t,\mathbf{q}_s$ — soft prototype-assignment codes computed from the corresponding views
- $\ell(\mathbf{z},\mathbf{q})$ — cross-entropy for predicting target code q from feature z through prototype similarities

<a id="4b"></a>

**4b** prototype prediction cross-entropy:

$$\ell(\mathbf{z}_t,\mathbf{q}_s)=-\sum_{k=1}^{K}q_s^{(k)}\log\frac{\exp(\mathbf{z}_t^{\mathrm{T}}\mathbf{c}_k/\tau)}{\sum_{k'=1}^{K}\exp(\mathbf{z}_t^{\mathrm{T}}\mathbf{c}_{k'}/\tau)}$$

Where:
- $K$ — number of trainable prototypes
- $q_s^{(k)}$ — soft assignment mass of view s for prototype k
- $\mathbf{c}_k$ — k-th trainable prototype vector
- $\tau$ — temperature controlling the sharpness of prototype prediction probabilities
- $k'$ — prototype index used in the softmax normalizer

<a id="4c"></a>

**4c** balanced online assignment:

$$
\[
\begin{aligned}
\mathbf{Q}^{\ast}
&=
\underset{\mathbf{Q}\in\mathcal{Q}}{\operatorname{arg\,max}}
\;
\operatorname{Tr}\!\left(\mathbf{Q}^{\mathrm{T}}\mathbf{C}^{\mathrm{T}}\mathbf{Z}\right)
+\varepsilon H(\mathbf{Q}),
\\[0.5em]
\mathcal{Q}
&=
\left\{
\mathbf{Q}\in\mathbb{R}_{+}^{K\times B}
\;\middle|\;
\mathbf{Q}\mathbf{1}_B=\frac{1}{K}\mathbf{1}_K,\;
\mathbf{Q}^{\mathrm{T}}\mathbf{1}_K=\frac{1}{B}\mathbf{1}_B
\right\},
\\[0.5em]
H(\mathbf{Q})
&=
-\sum_{k=1}^{K}\sum_{b=1}^{B}
Q_{kb}\log Q_{kb}.
\end{aligned}
\]
$$

Where:
- $\mathbf{Q}^{\ast}$ — optimal K-by-B matrix of soft assignment codes for the minibatch
- $\mathbf{Z}=[\mathbf{z}_1,\ldots,\mathbf{z}_B]$ — matrix of B minibatch feature vectors
- $\mathbf{C}=[\mathbf{c}_1,\ldots,\mathbf{c}_K]$ — matrix of K trainable prototype vectors
- $\mathcal{Q}$ — transportation polytope imposing balanced prototype and sample marginals
- $B$ — number of feature vectors participating in the online assignment
- $\mathbf{1}_d$ — d-dimensional vector of ones
- $\varepsilon$ — entropy-regularization strength controlling assignment smoothness
- $H(\mathbf{Q})$ — entropy of the assignment matrix
- $Q_{kb}$ — assignment mass from sample b to prototype k

<a id="4d"></a>

**4d** multi-crop swapped prediction loss:

$$\mathcal{L}(\mathbf{z}_{t_1},\ldots,\mathbf{z}_{t_{V+2}})=\sum_{i\in\{1,2\}}\sum_{v=1}^{V+2}\mathbb{1}_{v\ne i}\,\ell(\mathbf{z}_{t_v},\mathbf{q}_{t_i})$$

Where:
- $t_1,t_2$ — transformations producing the two standard-resolution global views
- $t_3,\ldots,t_{V+2}$ — transformations producing V additional low-resolution local views
- $\mathbf{z}_{t_v}$ — encoder feature of view v
- $\mathbf{q}_{t_i}$ — soft code computed only from global view i
- $\mathbb{1}_{v\ne i}$ — indicator excluding prediction of a view's code from its own feature
- $V$ — number of additional low-resolution crops


## 5. Visualisation

<a id="5a"></a>

### 5a — Contrastive instance learning versus SwAV swapped assignment prediction

![5a](assets/neurips-2020-unsupervised-learning-of-visual-features-by-contrasting-cluster-assignments-5a.png)
