# Cross-scale feature fusion

**Related papers:** [DETRs Beat YOLOs on Real-time Object Detection](arxiv-2304-08069)  
**Tags:** `vision`, `object-detection`, `transformers`  

## What it is

- **Cross-scale feature fusion** (CCFF) merges backbone features from several spatial scales—typically shallow maps for detail and a deep map for semantics—into a unified multi-scale representation for a detection encoder or head.
- In efficient hybrid encoders, CCFF is often **CNN-based**: convolutional fusion blocks align channels and combine adjacent scales instead of running transformer self-attention over a long concatenated multi-scale sequence.
- CCFF is commonly paired with a separate **intra-scale** interaction step (e.g. self-attention on only the deepest scale) so global context and cross-scale mixing are decoupled for lower latency.

## How it works

- Shallow-to-deep backbone stages (e.g. S3, S4, S5) supply features at different resolutions; the deepest map may first be refined by intra-scale interaction to produce an enhanced coarse feature **F5**.
- CCFF then fuses the multi-scale set—see [**m1**](#m1)—using a **top-down / PANet-style** path: upsample the coarser fused map, align channels with 1×1 convolutions, pass through stacked conv fusion blocks (often Rep-style blocks), and merge with the lateral feature by element-wise addition.
- Processing **adjacent scales stepwise** propagates semantic context downward while preserving fine-grained structure from high-resolution stages, without attending over every pixel at every scale simultaneously.
- The fused output **O** feeds downstream modules (e.g. query selection and a transformer decoder) as a compact multi-scale feature sequence for object detection.

## Math

<a id="m1"></a>

**m1** CCFF output from multi-scale encoder features:

$$O = \mathrm{CCFF}(\{S_3, S_4, F_5\}), \quad F_5 = \mathrm{Reshape}(\mathrm{AIFI}(\mathrm{Flatten}(S_5)))$$


## Visualisation

### AIFI refines the deepest scale (S5); CCFF fuses S3, S4, and F5 with CNN blocks into output O

![AIFI refines the deepest scale (S5); CCFF fuses S3, S4, and F5 with CNN blocks into output O](assets/concept-ccff-visual.png)
