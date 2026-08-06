# Momentum Contrast for Unsupervised Visual Representation Learning

**PDF:** [https://openaccess.thecvf.com/content_CVPR_2020/papers/He_Momentum_Contrast_for_Unsupervised_Visual_Representation_Learning_CVPR_2020_paper.pdf](https://openaccess.thecvf.com/content_CVPR_2020/papers/He_Momentum_Contrast_for_Unsupervised_Visual_Representation_Learning_CVPR_2020_paper.pdf)  
**Tags:** `contrastive-learning`, `self-supervised-learning`, `representation-learning`

## 1. Problem

- Unsupervised visual representation learning lacks the natural discrete vocabulary available to language models, so contrastive methods must construct a useful dictionary from continuous, high-dimensional image data.
- A contrastive dictionary should contain many **negative keys** to represent the visual space well, but end-to-end methods couple its size to the mini-batch and therefore to accelerator memory.
- Memory banks can hold many keys, but those keys were produced by encoders from widely separated training steps; this inconsistency makes their similarities to a current query less reliable.

## 2. Solution

- **Momentum Contrast** treats contrastive learning as dictionary lookup: two augmented views of one image form a **positive pair**, while encoded views of other images supply **negative keys**, and the query encoder is trained with the **InfoNCE** objective [**4a**](#4a).
- MoCo stores keys from recent mini-batches in a first-in, first-out **key queue**, enqueuing the newest batch and discarding the oldest. This decouples dictionary size from mini-batch size and keeps the dictionary both large and reasonably recent [(5a)](#5a).
- A separate **momentum encoder** produces keys and is updated as an exponential moving average of the query encoder rather than by back-propagation [**4b**](#4b). Its slow evolution makes keys generated across successive mini-batches mutually consistent [(5a)](#5a).
- Compared with end-to-end and memory-bank mechanisms, MoCo combines a large dictionary with an encoder that changes smoothly [(5b)](#5b); **shuffled Batch Normalization** additionally prevents the two branches from exploiting shared batch statistics.

## 3. Key concepts

- The queue and **momentum encoder** solve complementary parts of the same design tension. The queue increases the number of **negative keys** without requiring a huge mini-batch, while the slow parameter update [**4b**](#4b) limits representation drift among keys that remain in that queue [(5a)](#5a).
- Under the dictionary-lookup view, the learning signal is not a human label: the positive key is another augmentation of the query image, and all queued keys act as alternatives in a softmax classifier [**4a**](#4a). **Instance discrimination** therefore rewards augmentation-invariant representations while separating different images.
- MoCo differs from a memory bank at the level where momentum is applied. A memory bank updates each stored sample representation when that sample is revisited; MoCo updates the key encoder itself and stores only a rolling subset, which avoids retaining one vector for every training image [(5b)](#5b).
- The key branch is deliberately detached from gradient computation. Directly copying the rapidly changing query encoder would make queued keys incompatible across steps, whereas a **momentum encoder** changes slowly enough to preserve a coherent comparison space.

## 4. Math

<a id="4a"></a>

**4a** InfoNCE contrastive loss:

$$\mathcal{L}_{\mathbf{q}}=-\log\frac{\exp(\mathbf{q}^{\mathrm{T}}\mathbf{k}_{+}/\tau)}{\sum_{i=0}^{K}\exp(\mathbf{q}^{\mathrm{T}}\mathbf{k}_{i}/\tau)}$$

Where:
- $\mathcal{L}_{\mathbf{q}}$ — contrastive loss for the encoded query
- $\mathbf{q}$ — L2-normalized representation produced by the query encoder
- $\mathbf{k}_{+}$ — positive key produced from another augmented view of the same image
- $\mathbf{k}_{i}$ — a key in the dictionary; non-matching keys serve as negatives
- $K$ — number of negative keys
- $\tau$ — softmax temperature

<a id="4b"></a>

**4b** momentum update of the key encoder:

$$\theta_k\leftarrow m\theta_k+(1-m)\theta_q$$

Where:
- $\theta_k$ — parameters of the key encoder
- $\theta_q$ — parameters of the query encoder, updated by back-propagation
- $m$ — momentum coefficient in [0,1), set to 0.999 by default


## 5. Visualisation

<a id="5a"></a>

### 5a — Momentum Contrast training architecture

![5a](assets/momentum-contrast-cvpr-2020-5a.png)

<a id="5b"></a>

### 5b — Comparison of contrastive dictionary mechanisms

![5b](assets/momentum-contrast-cvpr-2020-5b.png)
