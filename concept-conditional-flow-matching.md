# Conditional flow matching

**Related papers:** [π₀: A Vision-Language-Action Flow Model for General Robot Control](arxiv-2410-24164)  
**Tags:** `vision`, `robotics`  

## What it is

- **Conditional flow matching (CFM)** trains a neural network to predict a **velocity field** that transports samples along a path from a simple source distribution (e.g. Gaussian noise) to a target data distribution.
- Instead of regressing against an intractable **marginal** vector field, CFM uses a **per-sample conditional** path: for each data point, one defines how a noisy intermediate state should evolve toward that example.
- The training objective is a squared error between the learned field and a tractable **conditional target field**; in expectation this matches marginal flow matching, so training stays simulation-free and stable.

## How it works

- Pick a data sample x₁ and draw a source sample x₀ (often standard Gaussian). Choose a time t in [0, 1] and sample an intermediate state x_t from a **conditional probability path** — see [**m1**](#m1).
- Compute the **conditional velocity** that would move mass along that path. Train the network to match it using the [**m2**](#m2) objective.
- At inference, integrate the learned ODE from t=0 (noise) to t=1 (sample) as in [**m3**](#m3). CFM avoids score-based SDE simulation while still modeling rich, multimodal targets—useful when many valid outputs exist for one condition.

## Math

<a id="m1"></a>

**m1** conditional probability path (example):

$$x_t \sim p_t(x \mid x_1), \quad t \in [0,1]$$

<a id="m2"></a>

**m2** conditional flow matching loss:

$$\mathcal{L}_{\mathrm{CFM}}(\theta) = \mathbb{E}_{t, x_1, x_t}\left[\left\|v_\theta(t, x_t) - u_t(x_t \mid x_1)\right\|^2\right]$$

<a id="m3"></a>

**m3** sampling ODE:

$$\frac{\mathrm{d}x}{\mathrm{d}t} = v_\theta(t, x), \quad x(0) \sim p_{\mathrm{init}}, \; x(1) \sim p_{\mathrm{data}}$$


## Visualisation

### Conditional path from noise to data — the model learns the velocity along each per-sample bridge

![Conditional path from noise to data — the model learns the velocity along each per-sample bridge](assets/concept-conditional-flow-matching-visual.png)
