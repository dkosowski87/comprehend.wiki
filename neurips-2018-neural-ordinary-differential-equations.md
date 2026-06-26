# Neural Ordinary Differential Equations

**PDF:** [https://proceedings.neurips.cc/paper_files/paper/2018/file/69386f6bb1dfed68692a24c8686939b9-Paper.pdf](https://proceedings.neurips.cc/paper_files/paper/2018/file/69386f6bb1dfed68692a24c8686939b9-Paper.pdf)  
**Tags:** `optimization`, `normalizing-flows`, `auto-encoders`, `representation-learning`

## 1. Problem

- Residual networks, recurrent decoders, and normalizing flows usually define transformations as fixed discrete layer sequences, which ties model depth to a hand-chosen discretization and makes computation scale with that sequence length.
- Backpropagating directly through the internal operations of a numerical solver or a very deep residual stack stores many intermediate states, creating a memory bottleneck and adding numerical error.
- Standard normalizing flows rely on Jacobian log determinants, which constrain layer design and make wide transformations expensive.
- Irregularly sampled time series are awkward for RNN-style models because observation times are often binned or discretized even when the underlying dynamics are naturally continuous.

## 2. Solution

- Replace a discrete stack of transformations with a **continuous-depth model** whose hidden state follows a neural differential equation; the network output is the result of a **black-box ODE solver** applied to [**4a**](#4a), as illustrated by the residual-network versus ODE-network contrast in [(5a)](#5a).
- Train through any ODE solver by solving an augmented reverse-time system with the **adjoint sensitivity method**, so the forward trajectory need not be stored and gradients can be computed with **constant memory** in depth ([**4b**](#4b)) and [(5b)](#5b).
- Use the **instantaneous change of variables** theorem to build continuous normalizing flows: log-density evolution uses a trace rather than a log determinant, enabling wider flow dynamics at linear cost ([**4c**](#4c)), [(5c)](#5c), and [(5d)](#5d).
- Model irregular time series with a **latent ODE** variational model: an encoder infers the initial latent state, an ODE solver generates latent states at arbitrary times, and a decoder emits observations ([**4d**](#4d)) and [(5e)](#5e).
- When observation times themselves are informative, combine the latent trajectory with a **Poisson process likelihood** whose intensity depends on the latent state ([**4e**](#4e)) and [(5f)](#5f).

## 3. Key concepts

- A **neural ODE** treats the residual update limit as the model: instead of learning a separate transformation for each layer, it learns a vector field whose flow transports the hidden representation continuously through time.
- The **black-box ODE solver** controls numerical error and chooses evaluation locations adaptively, so the **number of function evaluations** becomes an input-dependent proxy for effective depth and can trade accuracy for speed.
- The **adjoint sensitivity method** avoids differentiating through every solver operation. It reconstructs the state while integrating backward and carries an adjoint variable that represents how the loss changes with the state at each time.
- Continuous normalizing flows exploit uniqueness of ODE solutions: the transformation is invertible by integrating backward, and the log-density correction depends on a trace, not a full Jacobian determinant.
- The **latent ODE** model separates per-sequence initial conditions from shared continuous dynamics, making interpolation and extrapolation natural for observations at arbitrary timestamps.
- A **Poisson process likelihood** lets the model account for the timing of observations as data, rather than treating irregular sampling only as missingness.

## 4. Math

<a id="4a"></a>

**4a** continuous-depth hidden dynamics:

$$\mathbf{h}(T)=\mathrm{ODESolve}(\mathbf{h}(0), f, 0, T, \theta),\quad \frac{d\mathbf{h}(t)}{dt}=f(\mathbf{h}(t),t,\theta)$$

Where:
- $\mathbf{h}(t)$ — hidden state at continuous depth or time t
- $f$ — neural network parameterizing the hidden-state derivative
- $\theta$ — parameters of the derivative network
- $T$ — terminal integration time defining the output layer

<a id="4b"></a>

**4b** adjoint sensitivity dynamics:

$$\frac{d\mathbf{a}(t)}{dt}=-\left(\frac{\partial f(\mathbf{z}(t),t,\theta)}{\partial \mathbf{z}}\right)^{\mathrm{T}}\mathbf{a}(t),\quad \frac{dL}{d\theta}=\int_{t_1}^{t_0}\mathbf{a}(t)^{\mathrm{T}}\frac{\partial f(\mathbf{z}(t),t,\theta)}{\partial \theta}\,dt$$

Where:
- $\mathbf{z}(t)$ — ODE state whose terminal value is used by the loss
- $\mathbf{a}(t)$ — adjoint state, the sensitivity of the loss to the ODE state
- $L$ — scalar loss depending on the ODE solution
- $t_0,t_1$ — start and stop times of the forward solve; the adjoint solve runs backward

<a id="4c"></a>

**4c** instantaneous change of variables:

$$\frac{d\mathbf{z}(t)}{dt}=f(\mathbf{z}(t),t),\quad \frac{\partial \log p(\mathbf{z}(t))}{\partial t}=-\mathrm{tr}\left(\frac{\partial f}{\partial \mathbf{z}(t)}\right)$$

Where:
- $\mathbf{z}(t)$ — random variable transformed continuously by the flow
- $p(\mathbf{z}(t))$ — time-dependent density of the transformed variable
- $\mathrm{tr}$ — trace of the Jacobian of the dynamics with respect to the state

<a id="4d"></a>

**4d** latent ODE generative model:

$$\mathbf{z}_{t_0}\sim p(\mathbf{z}_{t_0}),\quad \mathbf{z}_{t_1},\ldots,\mathbf{z}_{t_N}=\mathrm{ODESolve}(\mathbf{z}_{t_0},f,\theta_f,t_0,\ldots,t_N),\quad \mathbf{x}_{t_i}\sim p(\mathbf{x}\mid \mathbf{z}_{t_i},\theta_x)$$

Where:
- $\mathbf{z}_{t_0}$ — initial latent state inferred for a time series
- $\mathbf{z}_{t_i}$ — latent state produced by the ODE solver at observation time t_i
- $\mathbf{x}_{t_i}$ — observation emitted at time t_i
- $\theta_f,\theta_x$ — parameters of the latent dynamics and observation decoder

<a id="4e"></a>

**4e** Poisson process likelihood for observation times:

$$\log p(t_1,\ldots,t_N\mid t_{\mathrm{start}},t_{\mathrm{end}})=\sum_{i=1}^{N}\log \lambda(\mathbf{z}(t_i))-\int_{t_{\mathrm{start}}}^{t_{\mathrm{end}}}\lambda(\mathbf{z}(t))\,dt$$

Where:
- $\lambda(\mathbf{z}(t))$ — event intensity determined by the latent state at time t
- $t_1,\ldots,t_N$ — observed event or measurement times
- $t_{\mathrm{start}},t_{\mathrm{end}}$ — time interval over which events are modeled


## 5. Visualisation

<a id="5a"></a>

### 5a — Residual network versus ODE network

![5a](assets/neurips-2018-neural-ordinary-differential-equations-5a.png)

<a id="5b"></a>

### 5b — Reverse-mode differentiation of an ODE solution

![5b](assets/neurips-2018-neural-ordinary-differential-equations-5b.png)

<a id="5c"></a>

### 5c — Normalizing flows versus continuous normalizing flows

![5c](assets/neurips-2018-neural-ordinary-differential-equations-5c.png)

<a id="5d"></a>

### 5d — Transformation from noise to data with continuous-time normalizing flows

![5d](assets/neurips-2018-neural-ordinary-differential-equations-5d.png)

<a id="5e"></a>

### 5e — Computation graph of the latent ODE model

![5e](assets/neurips-2018-neural-ordinary-differential-equations-5e.png)

<a id="5f"></a>

### 5f — Latent ODE dynamics with a Poisson process likelihood

![5f](assets/neurips-2018-neural-ordinary-differential-equations-5f.png)
