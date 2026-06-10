# Differentiable Volumetric Rendering: Learning Implicit 3D Representations without 3D Supervision

**PDF:** [https://openaccess.thecvf.com/content_CVPR_2020/papers/Niemeyer_Differentiable_Volumetric_Rendering_Learning_Implicit_3D_Representations_Without_3D_Supervision_CVPR_2020_paper.pdf](https://openaccess.thecvf.com/content_CVPR_2020/papers/Niemeyer_Differentiable_Volumetric_Rendering_Learning_Implicit_3D_Representations_Without_3D_Supervision_CVPR_2020_paper.pdf)  
**Tags:** `3d-reconstruction`, `implicit-representations`, `neural-rendering`, `multi-view-stereo`, `depth-estimation`

## 1. Problem

- Learning-based 3D reconstruction often depends on accurate 3D ground truth, which is hard to obtain for real-world objects and scenes.
- Existing differentiable rendering approaches that learn from 2D observations are mostly tied to voxels or meshes, which introduce discretization artifacts, memory limits, or topology constraints.
- Implicit representations can model shape and texture continuously, but prior implicit methods still need 3D supervision because the ray-surface intersection is not straightforward to differentiate.
- The paper asks whether an implicit **occupancy network** and **texture field** can be trained directly from 2D images, masks, and optional **depth maps** without storing volumetric forward-pass state [(5a)](#5a).

## 2. Solution

- **DVR** represents geometry with an **occupancy network** and surface level set, and represents color with a **texture field** evaluated on that surface [**4a**](#4a) [(5c)](#5c).
- For each sampled pixel, the renderer casts a camera ray, finds the first **isosurface** intersection as a **surface depth**, unprojects it to a 3D point, and evaluates the **texture field** to produce the rendered pixel [**4c**](#4c) [(5b)](#5b).
- Training compares rendered pixels to observed image features with a **photometric reconstruction loss** [**4b**](#4b), while **object masks** define freespace and occupancy constraints for rays that miss or should hit the object.
- The central contribution is an analytic expression for the gradient of **surface depth** with respect to network parameters via **implicit differentiation** [**4d**](#4d), so the depth-prediction operator can participate in backpropagation without unrolling and storing all ray samples.
- The method can be conditional for single-view reconstruction by adding an image encoder that predicts a **latent code** shared by the **occupancy network** and **texture field** [(5b)](#5b).

## 3. Key concepts

- An **occupancy network** defines a continuous decision function over 3D space; the object surface is the **isosurface** where the predicted occupancy equals a threshold, rather than a fixed voxel grid or deformable mesh.
- A **texture field** maps surface points, optionally conditioned by the same **latent code**, to RGB values, letting geometry and appearance be learned in one implicit representation.
- The surface point for a pixel is implicit because it is defined by both a ray equation and the constraint that the occupancy value equals the **isosurface** threshold [(5c)](#5c).
- **Implicit differentiation** turns that constraint into a closed-form depth gradient [**4d**](#4d), which is why the renderer can backpropagate through the ray-surface hit even though the forward ray search uses sampling and secant refinement.
- **Object masks** make **2D supervision** usable beyond visible surface colors: rays outside the mask penalize spurious occupied space, while rays inside the mask without a hit encourage occupied space along the ray.

## 4. Math

<a id="4a"></a>

**4a** implicit shape and texture representation:

$$\begin{aligned} f_\theta &: \mathbb{R}^3 \times \mathcal{Z} \to [0, 1] \\ t_\theta &: \mathbb{R}^3 \times \mathcal{Z} \to \mathbb{R}^3 \\ \mathcal{S}_\theta &= \{\mathbf{p} \in \mathbb{R}^3 \mid f_\theta(\mathbf{p}, \mathbf{z}) = \tau\} \end{aligned}$$

Where:
- $f_\theta$ — occupancy network that predicts whether a 3D point belongs to the object
- $t_\theta$ — texture field that predicts RGB color at a 3D point
- $\mathbf{p}$ — 3D point in object or world coordinates
- $\mathbf{z}$ — optional latent code, such as the descriptor produced by the single-view image encoder
- $\tau$ — occupancy threshold defining the isosurface
- $\mathcal{S}_\theta$ — implicit object surface represented by the level set of the occupancy network

<a id="4b"></a>

**4b** photometric reconstruction loss:

$$\mathcal{L}(\hat{I}, I) = \sum_{\mathbf{u}} \left\|\hat{I}_{\mathbf{u}} - I_{\mathbf{u}}\right\|$$

Where:
- $I$ — observed image used as 2D supervision
- $\hat{I}$ — image rendered by the implicit model
- $\mathbf{u}$ — sampled pixel location
- $\|\cdot\|$ — robust photo-consistency measure, implemented with RGB values and optionally image gradients

<a id="4c"></a>

**4c** ray-surface rendering:

$$\mathbf{r}(d) = \mathbf{r}_0 + d\mathbf{w}, \quad \hat{\mathbf{p}} = \mathbf{r}(\hat{d}), \quad \hat{I}_{\mathbf{u}} = t_\theta(\hat{\mathbf{p}})$$

Where:
- $\mathbf{r}_0$ — camera origin
- $\mathbf{w}$ — ray direction from the camera through pixel u
- $d$ — depth parameter along the ray
- $\hat{d}$ — predicted surface depth at the first isosurface hit
- $\hat{\mathbf{p}}$ — predicted 3D surface point for the pixel

<a id="4d"></a>

**4d** analytic surface-depth gradient:

$$\frac{\partial \hat{d}}{\partial \theta} = -\left(\frac{\partial f_\theta(\hat{\mathbf{p}})}{\partial \hat{\mathbf{p}}} \cdot \mathbf{w}\right)^{-1}\frac{\partial f_\theta(\hat{\mathbf{p}})}{\partial \theta}$$

Where:
- $\theta$ — parameters of the implicit shape and texture network
- $\frac{\partial f_\theta(\hat{\mathbf{p}})}{\partial \hat{\mathbf{p}}}$ — spatial gradient of occupancy at the predicted surface point
- $\frac{\partial f_\theta(\hat{\mathbf{p}})}{\partial \theta}$ — parameter gradient of occupancy at the predicted surface point
- $\mathbf{w}$ — ray direction, converting depth changes into surface-point changes
- $\hat{d}$ — surface depth whose parameter gradient makes DVR differentiable


## 5. Visualisation

<a id="5a"></a>

### 5a — Overview of differentiable volumetric rendering for implicit representations

![5a](assets/differentiable-volumetric-rendering-cvpr-2020-5a.png)

<a id="5b"></a>

### 5b — Differentiable Volumetric Rendering pipeline

![5b](assets/differentiable-volumetric-rendering-cvpr-2020-5b.png)

<a id="5c"></a>

### 5c — Ray, isosurface, and rendering notation

![5c](assets/differentiable-volumetric-rendering-cvpr-2020-5c.png)
