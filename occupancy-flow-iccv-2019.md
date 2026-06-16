# Occupancy Flow: 4D Reconstruction by Learning Particle Dynamics

**PDF:** [https://openaccess.thecvf.com/content_ICCV_2019/papers/Niemeyer_Occupancy_Flow_4D_Reconstruction_by_Learning_Particle_Dynamics_ICCV_2019_paper.pdf](https://openaccess.thecvf.com/content_ICCV_2019/papers/Niemeyer_Occupancy_Flow_4D_Reconstruction_by_Learning_Particle_Dynamics_ICCV_2019_paper.pdf)  
**Tags:** `4d-reconstruction`, `implicit-representations`, `flow-maps`, `motion-estimation`, `temporal-coherence`

## 1. Problem

- Existing 4D reconstruction methods often require dense multi-view capture, fixed-topology templates, or smooth temporally dense inputs, which limits general dynamic-shape reconstruction.
- A naive time-discretized extension of continuous 3D reconstruction increases memory and inference cost because meshes must be extracted independently at many time steps.
- Continuous 3D implicit representations can model arbitrary topology, but by themselves they do not explain how geometry evolves or which points correspond across time.

## 2. Solution

- **Occupancy Flow** represents motion with a continuous **velocity field** over 3D space and time; integrating it yields forward and **backward flow** maps that move points between time steps and implicitly define correspondences [**4a**](#4a), [**4b**](#4b), [**5a**](#5a).
- The method stores shape in a reference coordinate system at t=0 with an occupancy network, then uses the **backward flow** to map queried space-time points to that reference before predicting occupancy [**4c**](#4c), [**5b**](#5b).
- Training combines binary-cross-entropy reconstruction from occupancy samples with an optional **correspondence loss** when trajectories are available, both driven by differentiable ODE integration [**4d**](#4d), [**4e**](#4e), [**5b**](#5b).
- At inference, a mesh is extracted only once at t=0 and its vertices are propagated through the learned **forward flow**, giving fast 4D meshes with shared vertex identities [**4f**](#4f).
- Separate spatial and temporal encoders condition the occupancy and velocity networks on point-cloud or image sequences, while the velocity network itself is a ResNet-style MLP over point coordinates and time [(5c)](#5c).

## 3. Key concepts

- **Occupancy Flow** treats a dynamic surface as particles moving through a learned continuous **velocity field**, which turns temporal correspondence into an intrinsic property of the representation rather than a post-processing step.
- The **backward flow** is essential for learning from occupancy samples at arbitrary times: it maps a query point at time t back to the reference frame where the static **occupancy function** is defined.
- Unlike an ONet 4D baseline that directly classifies points in space-time and must extract a mesh at every frame, **OFlow** decouples reference geometry from motion, so mesh topology and vertex identity persist across time.
- The method can use only reconstruction supervision, but optional trajectory supervision makes the learned flow align with observed point correspondences when those labels are available.
- Conditioning separates what the object looks like at the reference time from how it moves: a spatial encoder provides shape context and a temporal encoder provides motion context.

## 4. Math

<a id="4a"></a>

**4a** particle dynamics:

$$\frac{\partial \mathbf{s}(t)}{\partial t}=\mathbf{v}(\mathbf{s}(t),t),\quad \mathbf{s}(0)=\mathbf{p}$$

Where:
- $\mathbf{s}(t)$ — continuous 3D trajectory of a point at time t
- $\mathbf{v}$ — continuous velocity field assigning a 3D motion vector to each point and time
- $\mathbf{p}$ — initial spatial position at t=0
- $t$ — time in the interval [0,T]

<a id="4b"></a>

**4b** forward flow map:

$$\Phi(\mathbf{p},\tau)=\mathbf{p}+\int_0^{\tau}\mathbf{v}(\Phi(\mathbf{p},t),t)\,dt$$

Where:
- $\Phi$ — forward flow map that moves a reference-frame point through the velocity field
- $\tau$ — target time for propagation
- $\mathbf{v}$ — learned velocity field integrated by an ODE solver

<a id="4c"></a>

**4c** occupancy prediction by backward flow:

$$\hat{o}_{\theta,\hat{\theta}}(\mathbf{p},t,\mathbf{x})=f_{\theta}^{\mathbf{x}}(\Psi_{\hat{\theta}}^{\mathbf{x}}(\mathbf{p},t))$$

Where:
- $\hat{o}_{\theta,\hat{\theta}}$ — predicted occupancy probability at a point, time, and observation
- $f_{\theta}^{\mathbf{x}}$ — input-conditioned occupancy network in the reference coordinate system
- $\Psi_{\hat{\theta}}^{\mathbf{x}}$ — input-conditioned backward flow mapping a space-time point to t=0
- $\mathbf{x}$ — conditioning observation such as an image sequence or point-cloud sequence

<a id="4d"></a>

**4d** reconstruction loss:

$$\mathcal{L}_{\mathrm{recon}}(\theta,\hat{\theta})=\frac{1}{|\mathcal{B}|}\sum_{(\mathbf{p},\tau,\mathbf{x},o)\in\mathcal{B}}\mathrm{BCE}(\hat{o}_{\theta,\hat{\theta}}(\mathbf{p},\tau,\mathbf{x}),o)$$

Where:
- $\mathcal{B}$ — mini-batch of occupancy samples from multiple sequences and times
- $o$ — ground-truth occupancy label for the sampled point and time
- $\mathrm{BCE}$ — binary cross-entropy between predicted and observed occupancy

<a id="4e"></a>

**4e** optional correspondence loss:

$$\mathcal{L}_{\mathrm{corr}}(\hat{\theta})=\frac{1}{|\mathcal{B}|}\sum_{(\mathbf{s},\tau,\mathbf{x})\in\mathcal{B}}\left\lVert\Phi_{\hat{\theta}}^{\mathbf{x}}(\mathbf{s}(0),\tau)-\mathbf{s}(\tau)\right\rVert_2$$

Where:
- $\Phi_{\hat{\theta}}^{\mathbf{x}}$ — input-conditioned learned forward flow
- $\mathbf{s}(0)$ — ground-truth point position at the reference time
- $\mathbf{s}(\tau)$ — observed corresponding point position at target time tau

<a id="4f"></a>

**4f** mesh propagation at inference:

$$\mathcal{M}_t=\left(\{\Phi_{\hat{\theta}}(\mathbf{p}_i,t)\mid \mathbf{p}_i\in\mathcal{V}_0\},\mathcal{F}_0\right)$$

Where:
- $\mathcal{M}_t$ — predicted mesh at time t
- $\mathcal{V}_0$ — vertices of the mesh extracted once at t=0
- $\mathcal{F}_0$ — faces of the reference mesh reused at later times
- $\mathbf{p}_i$ — reference mesh vertex propagated by the learned flow


## 5. Visualisation

<a id="5a"></a>

### 5a — Occupancy Flow representation

![5a](assets/occupancy-flow-iccv-2019-5a.png)

<a id="5b"></a>

### 5b — Forward and backward flow for training and inference

![5b](assets/occupancy-flow-iccv-2019-5b.png)

<a id="5c"></a>

### 5c — Velocity network architecture

![5c](assets/occupancy-flow-iccv-2019-5c.png)
