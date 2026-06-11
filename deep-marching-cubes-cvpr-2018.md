# Deep Marching Cubes: Learning Explicit Surface Representations

**PDF:** [https://openaccess.thecvf.com/content_cvpr_2018/papers/Liao_Deep_Marching_Cubes_CVPR_2018_paper.pdf](https://openaccess.thecvf.com/content_cvpr_2018/papers/Liao_Deep_Marching_Cubes_CVPR_2018_paper.pdf)  
**Tags:** `3d-reconstruction`, `data-representation`, `optimization`

## 1. Problem

- Learning-based 3D reconstruction methods often predict points, occupancy grids, or signed distance fields, then rely on a separate meshing step to obtain the actual surface.
- Classical **Marching Cubes** is hard to train through: its interpolated vertex position has a singularity when adjacent signed distances match, and topology changes block useful gradients ([**4a**](#4a)).
- Implicit targets such as TSDFs or occupancy grids require dense inside/outside supervision that is difficult or unreliable for sparse, noisy, incomplete, or non-watertight point clouds.
- Auxiliary losses on intermediate representations do not directly constrain the final mesh geometry, so the learned model is not optimized for the surface that users care about.

## 2. Solution

- **Deep **Marching Cubes**** replaces signed-distance prediction with an explicit surface representation: each grid voxel predicts an occupancy probability and each cell edge receives a vertex displacement, separating topology from geometry [(5c)](#5c).
- The **Differentiable **Marching Cubes** Layer** treats the eight corner occupancies of each cell as Bernoulli variables and induces a probability distribution over cell topologies ([**4b**](#4b)), restricted in practice to singly connected cases [(5b)](#5b).
- A point-cloud encoder uses **grid pooling** followed by a 3D encoder-decoder with skip connections; the decoder splits into occupancy and displacement heads whose outputs feed the **Differentiable **Marching Cubes** Layer** [(5d)](#5d).
- Training minimizes expected point-to-mesh error under the **topology distribution** ([**4c**](#4c)) together with occupancy, smoothness, and curvature terms ([**4d**](#4d)), allowing direct **surface-based supervision** from sparse points.
- The occupancy prior anchors the scene boundary as free space and encourages an interior sub-volume to be occupied ([**4e**](#4e)), helping the model infer inside versus outside without watertight ground-truth meshes.

## 3. Key concepts

- **Explicit surface prediction** in this paper means the network outputs local mesh parameters rather than an implicit field followed by post-processing; this is why the approach can optimize the final surface directly instead of a proxy representation [(5a)](#5a).
- **Topology distribution** is the paper's differentiable substitute for the discrete **Marching Cubes** lookup: occupancies define probabilities over local face configurations, while **vertex displacement field** values define where the selected faces lie.
- Separating topology from geometry avoids the zero-crossing singularity of classical **Marching Cubes**: topology can change through **occupancy probabilities**, and geometry can move through bounded edge displacements.
- **Grid pooling** couples PointNet-style local feature extraction to the regular voxel lattice, preserving point-order invariance while producing features that a 3D convolutional decoder can process with skip connections [(5d)](#5d).
- **Surface-based supervision** is central to the method: sparse observed points supervise distance to the predicted mesh, while priors and smoothness losses prevent trivial extra surfaces and propagate occupancy information away from observed cells.

## 4. Math

<a id="4a"></a>

**4a** classical Marching Cubes zero crossing:

$$x = \frac{d}{d - d'}$$

Where:
- $x$ — relative position of a mesh vertex along an edge between two cell corners
- $d, d'$ — signed distance values at the two adjacent corners of the edge

<a id="4b"></a>

**4b** cell topology probability:

$$p_n(T) = \prod_{m \in \{0,1\}^3} (o_{n+m})^{t_m}(1 - o_{n+m})^{1-t_m}$$

Where:
- $p_n(T)$ — probability of topology T in grid cell n
- $o_{n+m}$ — predicted occupancy probability at one of the eight cell corners
- $t_m$ — binary occupied/unoccupied state of corner m in topology T
- $m \in \{0,1\}^3$ — offset indexing the eight corners of the cell

<a id="4c"></a>

**4c** expected point-to-mesh loss:

$$\mathcal{L}^{\mathrm{mesh}}_n(\theta) = \mathbb{E}_{p_n(T\mid\theta)}\left[\sum_{y \in Y_n} \Delta(M_n(T, X(\theta)), y)\right]$$

Where:
- $\theta$ — parameters of the neural network
- $Y_n$ — observed 3D points falling inside cell n
- $M_n(T, X(\theta))$ — mesh induced in cell n by topology T and predicted vertex displacement field X
- $\Delta(M,y)$ — Euclidean point-to-mesh distance from point y to mesh M

<a id="4d"></a>

**4d** training objective:

$$\mathcal{L}(\theta) = w_1\sum_n \mathcal{L}^{\mathrm{mesh}}_n(\theta) + w_2\mathcal{L}^{\mathrm{occ}}(\theta) + w_3\sum_{n\sim m}\mathcal{L}^{\mathrm{smooth}}_{n,m}(\theta) + w_4\sum_{n\sim m}\mathcal{L}^{\mathrm{curve}}_{n,m}(\theta)$$

Where:
- $w_1, w_2, w_3, w_4$ — weights balancing the mesh, occupancy, occupancy-smoothness, and curvature losses
- $n \sim m$ — adjacent grid cells
- $\mathcal{L}^{\mathrm{smooth}}_{n,m}$ — loss encouraging neighboring occupancies to agree
- $\mathcal{L}^{\mathrm{curve}}_{n,m}$ — expected loss encouraging connected neighboring faces to have similar normals

<a id="4e"></a>

**4e** occupancy prior:

$$\mathcal{L}^{\mathrm{occ}}(\theta) = \frac{1}{|\Gamma|}\sum_{n\in\Gamma} o_n(\theta) + w\left(1 - \frac{1}{|\Omega|}\sum_{n\in\Omega} o_n(\theta)\right)$$

Where:
- $\Gamma$ — boundary voxels on the six faces of the scene cube, encouraged to be unoccupied
- $\Omega$ — interior sub-volume encouraged to contain occupied voxels
- $o_n(\theta)$ — predicted occupancy probability for voxel n
- $w$ — adaptive weight for the interior occupancy term


## 5. Visualisation

<a id="5a"></a>

### 5a — Point prediction, implicit surface prediction, and explicit surface prediction

![5a](assets/deep-marching-cubes-cvpr-2018-5a.png)

<a id="5b"></a>

### 5b — Marching Cubes mesh topology classes

![5b](assets/deep-marching-cubes-cvpr-2018-5b.png)

<a id="5c"></a>

### 5c — Classical Marching Cubes versus Differentiable Marching Cubes representation

![5c](assets/deep-marching-cubes-cvpr-2018-5c.png)

<a id="5d"></a>

### 5d — Deep Marching Cubes network architecture

![5d](assets/deep-marching-cubes-cvpr-2018-5d.png)
