# Euler integration

**Related papers:** [π₀: A Vision-Language-Action Flow Model for General Robot Control](arxiv-2410-24164)  
**Tags:** `vision`, `robotics`  

## What it is

- **Euler integration** (forward Euler) is a first-order numerical method for solving ordinary differential equations (ODEs) by taking small fixed steps along the derivative.
- Given a state \(x\) at time \(t\) and a velocity \(v_\theta(x,t)\), one Euler step updates \(x \leftarrow x + \delta\, v_\theta(x,t)\) with step size \(\delta\).
- In flow-matching generative models, repeated Euler steps integrate from a noise prior at \(t=0\) to a generated sample at \(t=1\).

## How it works

- Initialize \(x\) from the source distribution (e.g. \(A_t^0 \sim \mathcal{N}(0,I)\) for an action chunk). Set \(\tau=0\) and choose a step size \(\delta\) (and number of steps so \(\tau\) reaches 1).
- At each step, evaluate the learned vector field \(v_\theta(x, \tau, \text{condition})\), then update \(x \leftarrow x + \delta\, v_\theta\) and \(\tau \leftarrow \tau + \delta\). This is explicit Euler: only the current state enters the update.
- More steps (smaller \(\delta\)) usually improve accuracy but cost more network evaluations; higher-order solvers (RK4, adaptive Dormand–Prince) trade implementation complexity for fewer steps. Euler remains common when speed matters and the field is smooth enough.

## Visualisation

### Forward Euler steps along a learned velocity field from noise to a generated sample

![Forward Euler steps along a learned velocity field from noise to a generated sample](assets/concept-euler-integration-visual.png)
