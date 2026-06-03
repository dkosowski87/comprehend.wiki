# Cross-scale feature fusion

**Related papers:** [Segment Anything](arxiv-2304-02643)  
**Tags:** `vision`, `instance-segmentation`  

## What it is

- **Cross-scale feature fusion** (CCFF) combines representations from different spatial resolutions of a vision backbone so a downstream head sees both coarse semantics and fine spatial detail.
- Backbones naturally form a pyramid: shallow stages preserve edges and texture at high resolution; deep stages encode object- and scene-level context at low resolution.
- Fusion modules (FPN-style necks, PANet paths, attention blenders, or cascaded stages) align scales and merge them into a shared multi-level feature representation for detection, segmentation, or dense prediction.

## How it works

- A typical **top-down** path upsamples a coarse map and adds or concatenates it with the same-scale backbone feature, as in [**m1**](#m1), propagating global context downward.
- **Bottom-up** or lateral links pass high-resolution detail upward so fused features at each level stay sharp enough for mask boundaries and small objects.
- Learned fusion (1×1 convolutions, deformable alignment, or cross-attention) compensates for scale mismatch and channel statistics between levels instead of relying on naive resizing alone.
- The fused pyramid lets instance and semantic heads attach predictors at several resolutions, improving objects that span a wide range of sizes in one image.

## Math

<a id="m1"></a>

**m1** top-down lateral fusion (FPN-style):

$$P_\ell = \mathrm{Conv}_{1\times1}\!\left(\mathrm{Up}(P_{\ell+1}) + C_\ell\right)$$


## Visualisation

### Multi-scale backbone features merged by a top-down fusion path into a shared pyramid

![Multi-scale backbone features merged by a top-down fusion path into a shared pyramid](assets/concept-ccff-visual.png)
