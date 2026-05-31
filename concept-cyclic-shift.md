# Cyclic shift

**Related papers:** [Swin Transformer: Hierarchical Vision Transformer using Shifted Windows](arxiv-2103-14030)  
**Tags:** `vision`, `transformers`  

## What it is

- A **cyclic shift** (or roll) moves every row and column of a 2D feature map by a fixed offset, with indices that wrap around at the borders — like a torus.
- In shifted-window attention, the feature map is rolled before window partitioning so that the shifted windows align with a regular M×M grid.
- After attention, the roll is reversed so token layout matches the original spatial coordinates.

## How it works

- Naive shifted-window partitioning creates irregular window sizes at image edges and increases the window count (e.g. 2×2 → 3×3 windows), adding batching overhead.
- Rolling the map by (⌊M/2⌋, ⌊M/2⌋) before partitioning keeps the **same number** of M×M windows as regular window attention, enabling efficient batched GPU kernels.
- A batched window after the roll can contain tokens from regions that were far apart in the original map; an **attention mask** zeroes logits between those sub-regions so self-attention stays local to each true neighborhood.
- Alternating regular window blocks (W-MSA) with shifted-window blocks (SW-MSA) propagates information across window boundaries without global O((HW)²) attention.

## Visualisation

### Cyclic roll before window partitioning — tokens wrap at edges, then partition into regular windows

![Cyclic roll before window partitioning — tokens wrap at edges, then partition into regular windows](assets/concept-cyclic-shift-visual.png)
