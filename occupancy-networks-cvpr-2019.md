# Occupancy Networks: Learning 3D Reconstruction in Function Space

**PDF:** [https://openaccess.thecvf.com/content_CVPR_2019/papers/Mescheder_Occupancy_Networks_Learning_3D_Reconstruction_in_Function_Space_CVPR_2019_paper.pdf](https://openaccess.thecvf.com/content_CVPR_2019/papers/Mescheder_Occupancy_Networks_Learning_3D_Reconstruction_in_Function_Space_CVPR_2019_paper.pdf)  
**Tags:** `3d-reconstruction`, `implicit-representations`, `data-representation`

## 1. Problem

- Learning-based 3D reconstruction lacks a canonical output representation that is both memory efficient and able to express high-resolution geometry with arbitrary topology.
- Voxel grids discretize space directly, so their memory and parameter costs grow cubically with resolution; point sets lack connectivity, and mesh-deformation methods often require templates or restrict topology [(5a)](#5a).
- The paper asks for a representation that can be inferred from images, point clouds, or coarse voxels while still producing detailed closed surfaces rather than coarse discrete outputs.

## 2. Solution

- **Occupancy Networks** replace a fixed output grid with a learned **occupancy function** [**4a**](#4a): a neural classifier whose **continuous decision boundary** is treated as the reconstructed surface [(5a)](#5a).
- For conditional reconstruction, the model evaluates a network f_theta(p, x) [**4b**](#4b) at arbitrary 3D query points p while conditioning on an observation x, such as a single image, noisy point cloud, low-resolution voxel grid, or latent code.
- Training samples 3D points in the object's bounding volume and applies a binary cross-entropy objective [**4c**](#4c) against ground-truth occupancy labels, making the decoder learn inside/outside classification rather than signed distances.
- At inference, **Multiresolution IsoSurface Extraction** (**MISE**) evaluates the network only where occupancy changes across grid cells, recursively subdivides active voxels, and finally extracts the threshold surface [**4d**](#4d) with **Marching Cubes** [(5b)](#5b).
- The resulting mesh can be simplified and refined with gradients of the occupancy network, which removes discretization artifacts that would remain if the model had predicted voxels directly.

## 3. Key concepts

- **Implicit representation**: the object is not stored as voxels, points, or vertices; it is stored in the parameters of a function that can answer occupancy queries anywhere in continuous 3D space.
- **Continuous decision boundary**: because f_theta outputs an occupancy probability, the surface is the level set where the classifier is exactly at threshold tau; this lets the same learned function be sampled at different resolutions [**4d**](#4d).
- Conditioning by functional equivalence: instead of outputting an entire function from an observation x, the paper represents that map as a single network over pairs (p, x), so standard neural architectures can learn reconstruction [**4b**](#4b).
- **MISE** is an adaptive extraction strategy: it avoids evaluating a dense high-resolution grid by focusing network calls near cells whose corners disagree on occupancy, which are the cells likely to intersect the surface [(5b)](#5b).
- The method separates representation from input modality: the same occupancy decoder can be paired with a ResNet-18 image encoder, a PointNet point-cloud encoder, a 3D CNN voxel encoder, or a latent-variable encoder for unconditional generation.

## 4. Math

<a id="4a"></a>

**4a** occupancy function:

$$o : \mathbb{R}^3 \to \{0, 1\}$$

Where:
- $o$ — binary occupancy function of a 3D object
- $\mathbb{R}^3$ — continuous 3D space of query locations

<a id="4b"></a>

**4b** conditional occupancy network:

$$f_\theta : \mathbb{R}^3 \times \mathcal{X} \to [0, 1]$$

Where:
- $f_\theta$ — neural network classifier parameterized by theta
- $\mathcal{X}$ — space of conditioning observations such as images, point clouds, voxels, or latent codes
- $[0, 1]$ — predicted occupancy probability for a queried 3D location

<a id="4c"></a>

**4c** sampled occupancy training loss:

$$L_B(\theta) = \frac{1}{|B|}\sum_{i=1}^{|B|}\sum_{j=1}^{K} L\bigl(f_\theta(p_{ij}, x_i), o_{ij}\bigr)$$

Where:
- $B$ — mini-batch of training objects
- $K$ — number of sampled 3D query points per object
- $p_{ij}$ — j-th sampled 3D point for the i-th training observation
- $x_i$ — conditioning observation for the i-th training object
- $o_{ij}$ — ground-truth occupancy value o(p_ij) at the sampled point
- $L$ — binary cross-entropy classification loss

<a id="4d"></a>

**4d** extracted isosurface:

$$\{p \in \mathbb{R}^3 \mid f_\theta(p, x) = \tau\}$$

Where:
- $p$ — 3D location queried by the occupancy network
- $x$ — conditioning observation for the reconstructed object
- $\tau$ — occupancy threshold that defines the surface thickness and extraction level set


## 5. Visualisation

<a id="5a"></a>

### 5a — Overview of discrete 3D representations versus the occupancy-network surface

![5a](assets/occupancy-networks-cvpr-2019-5a.png)

<a id="5b"></a>

### 5b — Multiresolution IsoSurface Extraction

![5b](assets/occupancy-networks-cvpr-2019-5b.png)
