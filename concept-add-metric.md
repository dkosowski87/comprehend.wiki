# ADD (Average Distance)

**Related papers:** [FoundationPose: Unified 6D Pose Estimation and Model-Based Tracking](arxiv-2312-08344)  
**Tags:** `6dof-pose-estimation`, `object-tracking`, `representation-learning`  

## What it is

- **ADD** (**Average Distance** of **model points**) is the standard 3D error metric for **6D object pose estimation**: it measures how far apart a predicted pose places the object model from the ground-truth pose.
- Given a 3D mesh or point sample **M**, **ADD** averages the Euclidean distance between each model point transformed by the ground-truth pose and the same point transformed by the estimated pose — see [**m1**](#m1).
- For objects with rotational symmetry, **ADD-S** (sometimes called ADI) replaces point-to-point matching with distance to the closest model point under the predicted pose — see [**m2**](#m2) — so visually equivalent poses are not penalized.
- In benchmarks, a pose is often counted correct when **ADD** (or ****ADD**-S**) falls below a threshold, commonly 10% of the object diameter; **ADD AUC** integrates accuracy over a range of such thresholds.

## How it works

- Sample **m** points from the object CAD model (vertices or a dense surface sample). Each point **x** is rigidly transformed by rotation **R** and translation **t** to its world position **Rx + t**.
- Compute the same transform for the predicted pose **(R̂, t̂)** and take the mean L2 distance across all points. Lower **ADD** means the estimated 6D pose aligns the model with ground truth in 3D.
- When training or mining examples (e.g. **ADD-sorted** triplet pairs), hypotheses are ranked by **ADD** distance to ground truth: closer poses become positives, farther ones negatives, so contrastive losses reflect true pose quality.
- **ADD** is widely used on LINEMOD, YCB-Video, and BOP-style evaluations; symmetric objects switch to ****ADD**-S** so the metric matches human-perceived pose correctness.

## Math

<a id="m1"></a>

**m1** ADD for asymmetric objects:

$$\mathrm{ADD} = \frac{1}{m} \sum_{x \in M} \left\| (R x + t) - (\hat{R} x + \hat{t}) \right\|_2$$

Where:
- $M$ — set of 3D model points (size m)
- $R, t$ — ground-truth rotation and translation
- $\hat{R}, \hat{t}$ — predicted rotation and translation

<a id="m2"></a>

**m2** ADD-S for symmetric objects:

$$\mathrm{ADD\text{-}S} = \frac{1}{m} \sum_{x_1 \in M} \min_{x_2 \in M} \left\| (R x_1 + t) - (\hat{R} x_2 + \hat{t}) \right\|_2$$

Where:
- $x_1, x_2$ — model points; x_2 is chosen to minimize distance when symmetry makes correspondence ambiguous


## Visualisation

### ADD averages point-wise 3D distance between ground-truth and predicted poses

![ADD averages point-wise 3D distance between ground-truth and predicted poses](assets/concept-add-metric-visual.png)
