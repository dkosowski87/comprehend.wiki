# Conditional flow matching

**Related papers:** [π₀: A Vision-Language-Action Flow Model for General Robot Control](arxiv-2410-24164)  
**Tags:** `vision`, `robotics`  

## What it is

- **Conditional flow matching (CFM)** trains a neural network to predict a **velocity field** that transports samples along a path from a simple source distribution (e.g. Gaussian noise) to a target data distribution.
- Instead of regressing against an intractable **marginal** vector field, CFM uses a **per-sample conditional** path: for each data point, one defines how a noisy intermediate state should evolve toward that example.
- The training objective is a squared error between the learned field and a tractable **conditional target field**; in expectation this matches marginal flow matching, so training stays simulation-free and stable.

## How it works

- Pick a data sample \(x_1\) and draw a source sample \(x_0\) (often standard Gaussian). Choose a time \(t \in [0,1]\) and sample an intermediate state \(x_t\) from a **conditional probability path** \(p_t(x \mid x_1)\) (e.g. linear interpolation between noise and data).
- Compute the **conditional velocity** \(u_t(x \mid x_1)\) that would move mass along that path (for a straight Gaussian path, \(u_t \approx x_1 - x_0\)). Train \(v_\theta(t, x)\) to match it: \(\mathbb{E}\|v_\theta(t,x) - u_t(x \mid x_1)\|^2\).
- At inference, integrate the learned ODE \(\mathrm{d}x/\mathrm{d}t = v_\theta(t,x)\) from \(t=0\) (noise) to \(t=1\) (sample). CFM avoids score-based SDE simulation while still modeling rich, multimodal targets—useful when many valid outputs exist for one condition.

## Visualisation

### Conditional path from noise to data — the model learns the velocity along each per-sample bridge

![Conditional path from noise to data — the model learns the velocity along each per-sample bridge](assets/concept-conditional-flow-matching-visual.png)
