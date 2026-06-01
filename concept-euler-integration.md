# Euler integration

**Related papers:** [π₀: A Vision-Language-Action Flow Model for General Robot Control](arxiv-2410-24164)  
**Tags:** `vision`, `robotics`  

## What it is

- **Euler integration** (forward Euler) is a first-order numerical method for solving ordinary differential equations (ODEs) by taking small fixed steps along the derivative.
- Given a state and velocity field, one Euler step updates the state by adding the velocity scaled by a step size — see [**m1**](#m1).
- In flow-matching generative models, repeated Euler steps integrate from a noise prior at t=0 to a generated sample at t=1.

## How it works

- Initialize the state from the source distribution (e.g. [**m2**](#m2)) and set τ=0 with a chosen step size δ.
- At each step, evaluate the learned vector field, apply [**m1**](#m1), and advance τ by δ. This is explicit Euler: only the current state enters the update.
- More steps (smaller δ) usually improve accuracy but cost more network evaluations; higher-order solvers (RK4, adaptive Dormand–Prince) trade implementation complexity for fewer steps. Euler remains common when speed matters and the field is smooth enough.

## Math

<a id="m1"></a>

**m1** forward Euler update:

$$x \leftarrow x + \delta\, v_\theta(x, t)$$

<a id="m2"></a>

**m2** typical initialization (action chunk):

$$A_t^0 \sim \mathcal{N}(0, I), \quad A_t^{\tau+\delta} = A_t^{\tau} + \delta\, v_\theta(A_t^{\tau}, o_t)$$


## Visualisation

### Forward Euler steps along a learned velocity field from noise to a generated sample

![Forward Euler steps along a learned velocity field from noise to a generated sample](assets/concept-euler-integration-visual.png)
