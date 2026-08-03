# ConvNeXt V2: Co-designing and Scaling ConvNets with Masked Autoencoders

**PDF:** [https://openaccess.thecvf.com/content/CVPR2023/papers/Woo_ConvNeXt_V2_Co-Designing_and_Scaling_ConvNets_With_Masked_Autoencoders_CVPR_2023_paper.pdf](https://openaccess.thecvf.com/content/CVPR2023/papers/Woo_ConvNeXt_V2_Co-Designing_and_Scaling_ConvNets_With_Masked_Autoencoders_CVPR_2023_paper.pdf)  
**Tags:** `auto-encoders`, `masked-image-modeling`, `self-supervised-learning`, `representation-learning`

## 1. Problem

- Masked autoencoders were designed around transformer token sequences: their expensive encoder can omit masked patches, whereas a dense ConvNet preserves a spatial grid, processes masked locations, and can leak information across mask boundaries.
- Naively introducing mask tokens on the ConvNet encoder side wastes computation and creates a pre-training-to-fine-tuning mismatch because those tokens are absent during downstream use.
- Combining the original ConvNeXt architecture with **masked image modeling** produces **feature collapse**, especially in the **dimension-expansion MLP**: many channels become dead, saturated, or mutually redundant, limiting the quality of the learned representation.
- Architecture design and self-supervised objectives are usually optimized separately, so a ConvNet tuned for supervised ImageNet training need not have the feature dynamics required by masked reconstruction.

## 2. Solution

- **FCMAE** treats a masked image as a sparse 2D array. It removes 60% of 32-by-32 patches, runs a ConvNeXt encoder built from **submanifold sparse convolution** only on visible locations, and uses a single lightweight ConvNeXt block to decode the latent grid plus mask tokens [(5a)](#5a).
- The **asymmetric encoder-decoder** predicts patch-wise normalized pixels and applies the reconstruction objective [**4a**](#4a) only at masked locations, concentrating encoder computation on observed context while preventing masked-region leakage.
- **ConvNeXt V2** adds **global response normalization** immediately after each **dimension-expansion MLP** and removes the now-redundant LayerScale branch [(5b)](#5b). GRN computes each channel's global spatial energy, normalizes it relative to all channels, and calibrates the original response with the residual affine form [**4b**](#4b).
- The same GRN-equipped block is used during both pre-training and fine-tuning; sparse convolutions are converted directly to ordinary dense convolutions for downstream use, so the co-designed representation transfers without a special sparse inference path.

## 3. Key concepts

- Sparse masked encoding is a structural anti-shortcut constraint, not merely an efficiency trick: keeping masked sites inactive throughout the hierarchical encoder prevents neighboring convolutions from propagating hidden-region placeholders into visible features [(5a)](#5a).
- The decoder is deliberately much lighter than the encoder. A single ConvNeXt block receives encoded visible features and mask tokens, while the masked-only loss [**4a**](#4a) makes missing-content reconstruction the pretext task without requiring a transformer decoder.
- **Feature collapse** here is channel-wise redundancy in **FCMAE**-pre-trained ConvNeXt activations, concentrated in high-dimensional expansion layers. This diagnosis motivates changing the backbone itself rather than only changing the reconstruction target or decoder.
- **Global response normalization** implements **inter-channel feature competition** from global spatial energies: a channel is amplified or attenuated according to its energy relative to the mean channel energy, encouraging selective and diverse responses rather than independently normalizing every channel [(4b)](#4b).
- Zero-initialized affine parameters and the residual path make GRN start as an identity mapping and learn calibration gradually. Its placement inside the **ConvNeXt V2** block [(5b)](#5b), and its retention in both learning stages, make pre-training and fine-tuning use the same feature geometry.
- The paper's co-design principle is objective-dependent architecture design: **FCMAE** supplies sparse masked learning signals, while GRN addresses the channel dynamics that those signals expose. Either component alone misses part of this interaction.

## 4. Math

<a id="4a"></a>

**4a** masked patch reconstruction objective:

$$\mathcal{L}_{\mathrm{rec}}=\frac{1}{|\mathcal{M}|}\sum_{p\in\mathcal{M}}\left\|\hat{\mathbf{x}}_p-\tilde{\mathbf{x}}_p\right\|_2^2$$

Where:
- $\mathcal{L}_{\mathrm{rec}}$ — FCMAE mean-squared reconstruction loss
- $\mathcal{M}$ — set of masked patch indices on which the loss is evaluated
- $p$ — masked patch index
- $\hat{\mathbf{x}}_p$ — decoder prediction for the pixels of patch p
- $\tilde{\mathbf{x}}_p$ — patch-wise normalized target pixels for patch p

<a id="4b"></a>

**4b** global response normalization:

$$g_i=\left\|\mathbf{X}_i\right\|_2,\qquad n_i=\frac{g_i}{\frac{1}{C}\sum_{j=1}^{C}g_j},\qquad \mathbf{Y}_i=\mathbf{X}_i+\gamma_i\left(n_i\mathbf{X}_i\right)+\beta_i\mathbf{1}_{H\times W}$$

Where:
- $\mathbf{X}\in\mathbb{R}^{H\times W\times C}$ — input activation tensor to a GRN layer
- $\mathbf{X}_i\in\mathbb{R}^{H\times W}$ — spatial feature map of input channel i
- $g_i$ — global L2 response magnitude of channel i
- $n_i$ — channel-i response magnitude divided by the mean magnitude across channels
- $C$ — number of feature channels
- $H,W$ — spatial height and width of the activation tensor
- $\gamma_i,\beta_i$ — learnable per-channel scale and bias, both initialized to zero
- $\mathbf{Y}_i$ — calibrated output feature map for channel i
- $\mathbf{1}_{H\times W}$ — all-ones matrix that broadcasts the channel bias spatially


## 5. Visualisation

<a id="5a"></a>

### 5a — Fully convolutional masked autoencoder framework

![5a](assets/convnext-v2-cvpr-2023-5a.png)

<a id="5b"></a>

### 5b — ConvNeXt V1 and V2 block designs

![5b](assets/convnext-v2-cvpr-2023-5b.png)
