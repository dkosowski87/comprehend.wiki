# On the Spectral Bias of Neural Networks

**PDF:** [https://proceedings.mlr.press/v97/rahaman19a/rahaman19a.pdf](https://proceedings.mlr.press/v97/rahaman19a/rahaman19a.pdf)  
**Tags:** `optimization`, `robustness`, `representation-learning`, `data-representation`

## 1. Problem

- Over-parameterized neural networks can fit random labels, so expressivity alone does not explain why gradient training often favors simpler functions that generalize.
- Standard complexity views miss training dynamics: the paper asks whether gradient descent learns different frequency components at different speeds.
- When data lies on a lower-dimensional manifold, it is unclear how the manifold's shape changes the apparent difficulty of learning high-frequency targets.

## 2. Solution

- Analyze **ReLU networks** as **continuous piecewise-linear functions** partitioned into activation regions; this gives an explicit Fourier-domain form whose high-frequency magnitude decays with frequency and is controlled by parameter and Lipschitz norms ([**4a**](#4a), [**4b**](#4b)).
- Use synthetic sinusoid regression and MNIST noise experiments to show the empirical signature of **spectral bias**: lower-frequency components are fitted earlier, while higher-frequency components require later training and more finely coordinated parameters ([**4c**](#4c)).
- Measure high-dimensional spectra using **Gaussian RBF kernel eigenfunctions**, where increasing eigen-index acts as a frequency proxy; Figure 6 [(5a)](#5a) explains this proxy for the MNIST experiments.
- Study targets defined on embedded manifolds by comparing input-space frequencies with latent-space frequencies; the kernel connecting \tilde f(k) to \widehat{f \circ \gamma}(l) explains why more complex manifold embeddings can make high latent frequencies accessible through lower input-space frequencies ([**4d**](#4d), [**4e**](#4e)).

## 3. Key concepts

- **Spectral bias** is the training tendency of these networks to fit smooth, low-frequency components before rapidly oscillating ones, even when the high-frequency components have larger amplitudes.
- The paper's **Fourier analysis** links this behavior to the ReLU network's continuous piecewise-linear structure: activation regions form polytopes, and their Fourier transforms impose frequency decay whose numerator is controlled by norms of the network parameters.
- Parameter-space robustness is frequency dependent: after training, perturbing the weights damages high-frequency components more than low-frequency components, suggesting that high-frequency fits occupy narrower parameter-volume regions.
- For real data, direct **Fourier analysis** is infeasible, so the paper projects network outputs onto **Gaussian RBF kernel eigenfunctions**; Figure 6 [(5a)](#5a) shows why the eigenfunction index can be treated as a generalized frequency.
- Manifold geometry can attenuate **spectral bias**: if the embedding \gamma has high-frequency coordinate functions, then a target that is high frequency in latent coordinates can correspond to a lower-frequency function in the ambient input space.

## 4. Math

<a id="4a"></a>

**4a** ReLU network as a continuous piecewise-linear function:

$$f_\theta(x) = \sum_\epsilon \mathbf{1}_{P_\epsilon}(x)(W_\epsilon x + b_\epsilon)$$

Where:
- $\theta$ — parameters of the ReLU network
- $\epsilon$ — index over activation patterns and their linear regions
- $P_\epsilon$ — polytope where one activation pattern is fixed
- $\mathbf{1}_{P_\epsilon}$ — indicator function for region $P_\epsilon$
- $W_\epsilon, b_\epsilon$ — effective affine map used by the network on region $P_\epsilon$

<a id="4b"></a>

**4b** Fourier decay form of ReLU networks:

$$\tilde f_\theta(k) = \sum_{n=0}^{d} \frac{C_n(\theta,k)\mathbf{1}_{H_n^\theta}(k)}{\|k\|^{n+1}}$$

Where:
- $\tilde f_\theta(k)$ — Fourier component of the network at frequency k
- $d$ — input dimension
- $C_n(\theta,k)$ — bounded coefficient term determined by the network parameters and frequency direction
- $H_n^\theta$ — union of subspaces orthogonal to faces of activation-region polytopes
- $\|k\|$ — frequency magnitude

<a id="4c"></a>

**4c** frequency-dependent residual dynamics:

$$\left|\frac{d\tilde h(k)}{dt}\right| = \left|\frac{d\tilde f(k)}{d\theta}\right|\left|\frac{d\theta}{dt}\right| = O(\|k\|^{-\Delta})$$

Where:
- $h$ — residual function f - \lambda between the network and target
- $\tilde h(k)$ — Fourier component of the residual at frequency k
- $t$ — continuous training time
- $\theta$ — network parameters updated by gradient descent
- $\Delta$ — frequency-decay exponent for a fixed frequency direction

<a id="4d"></a>

**4d** regression on a data manifold:

$$\mathrm{MSE}^{(x)}_\mu[f,\tau] = \mathbb{E}_{x\sim\mu}|f(x)-\tau(x)|^2 = \mathbb{E}_{z\sim U}|f(\gamma(z))-\lambda(z)|^2 = \mathrm{MSE}^{(z)}_U[f\circ\gamma,\lambda]$$

Where:
- $\mu$ — data distribution supported on the manifold
- $\tau$ — target function defined on the data manifold
- $\gamma$ — embedding map from latent coordinates to input space
- $z$ — latent coordinate sampled uniformly from the latent domain
- $\lambda$ — target function expressed in latent coordinates, equal to \tau \circ \gamma

<a id="4e"></a>

**4e** input-space and latent-space frequency correspondence:

$$\widehat{(f\circ\gamma)}(l)=\int \tilde f(k)P_\gamma(l,k)\,dk,\quad P_\gamma(l,k)=\int_{[0,1]^m} e^{i(k\cdot\gamma(z)-l\cdot z)}\,dz,\quad l=J_\gamma(\bar z)k$$

Where:
- $l$ — frequency in latent coordinates
- $k$ — frequency in ambient input space
- $P_\gamma(l,k)$ — kernel induced by the manifold embedding that couples latent and input-space frequencies
- $J_\gamma(\bar z)$ — Jacobian of the embedding at a stationary phase point
- $m$ — dimension of the latent manifold parameterization


## 5. Visualisation

<a id="5a"></a>

### 5a — Gaussian RBF kernel eigenvectors as generalized frequencies

![5a](assets/mlr-2019-rahaman-5a.png)
