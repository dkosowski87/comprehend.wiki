# Cosmos 3: Omnimodal World Models for Physical AI

**PDF:** [https://research.nvidia.com/labs/cosmos-lab/cosmos3/technical-report.pdf](https://research.nvidia.com/labs/cosmos-lab/cosmos3/technical-report.pdf)  
**Tags:** `world-simulation`, `video-generation`, `robotics`, `flow-matching`, `transformers`

## 1. Problem

- **Physical AI** systems commonly stitch together separate vision-language, video-generation, forward-dynamics, inverse-dynamics, and policy models. This fragmentation duplicates computation and prevents understanding, simulation, and action from improving through a shared world representation.
- A useful world model must handle language, images, video, audio, and actions in flexible input-output combinations. These modalities differ in representation, spatial structure, temporal sampling rate, generation objective, and action dimensionality across embodiments.
- Video-only prediction is not enough for controllable physical simulation: an agent must relate interventions to state changes, infer actions from observed transitions, predict both actions and their visual consequences, and keep sound synchronized with visible events.
- Training such an **omnimodal world model** requires web-scale curation, variable-resolution and variable-length sequence packing, long-context distributed training, efficient denoising inference, and specialized data for rare **Physical AI** dynamics that ordinary web corpora underrepresent.

## 2. Solution

- **Cosmos 3** unifies multimodal understanding and generation in one **Mixture-of-Transformers** backbone. With different token arrangements, the same network can act as a VLM, image or video **generator**, audio-visual **generator**, forward-dynamics model, inverse-dynamics model, or robot policy [(5a)](#5a).
- Modality-specific encoders map inputs into a common hidden space: a ViT supplies vision tokens for the **Reasoner**, a frozen video VAE supplies image/video latents for the **Generator**, a frozen audio VAE emits 25 audio tokens per second, and domain-aware projections map heterogeneous controls into a **unified action representation** [**4a**](#4a) [(5c)](#5c).
- Each task is serialized as an **autoregressive subsequence** followed by a **diffusion subsequence** [**4b**](#4b). Clean conditioning tokens precede noisy targets, so text-to-image, text-to-video, image/video continuation, transfer, audio generation, and action modeling differ primarily in which tokens are present and which are noised.
- The dual-tower **Mixture-of-Transformers** gives reasoning and generation independent LayerNorm, attention-projection, and MLP parameters while coupling them through **dual-stream joint attention** [**4c**](#4c). AR tokens remain causally self-contained; diffusion tokens attend bidirectionally to both the AR context and all diffusion tokens [(5e)](#5e).
- A modified **3D MRoPE** assigns spatial-temporal coordinates by modality and uses **absolute temporal modulation** [**4d**](#4d) to align video frames, audio hops, and action samples by elapsed physical time rather than raw token index [(5f)](#5f). A fixed positional gap between the AR and diffusion ranges reduces artifacts at the language-to-generation boundary.
- Action data is expressed with shared geometric components—relative ego pose, relative effector pose, and grasp state—plus domain-specific input/output projections. By changing which video and action tokens are clean or noisy, the model learns forward dynamics, inverse dynamics, and joint video-action policy prediction without changing the architecture [(5c)](#5c), [(5d)](#5d).
- The **Generator** is trained with a shared **rectified flow matching** objective [**4e**](#4e) across image, video, audio, and action latents. Independent per-modality noise levels, masked losses for clean conditions, modality-specific loss scaling, and resolution-dependent noise shifts let one denoiser cover heterogeneous targets.
- Training follows a progressive curriculum. The **Reasoner** moves from broad image/video/text pre-training to **Physical AI** supervised fine-tuning; the **Generator** moves from large-scale image, video, and audio pre-training to mid-training with action and control-transfer data, then optional task-specific post-training for text-to-image, image-to-video, or robot policy use [(5b)](#5b), [(5g)](#5g), [(5h)](#5h).
- Multi-resolution training covers 256p, 480p, and 720p streams with variable frame counts. Token-budget packing fills a fixed 74,000-token context without padding, while rank-synchronous stream selection and bounded look-ahead packing keep distributed ranks balanced despite orders-of-magnitude variation in per-sample token count [(5i)](#5i), [(5k)](#5k), [(5l)](#5l).
- The report treats data and systems as part of the method: **SILA** incrementally curates tens of billions of multimodal candidates in Lance-backed tables, and the training stack adds two-way variable-length attention, context parallelism, selective activation checkpointing, sharded tokenizer compilation, asynchronous checkpoints, and optimized serving paths [(5j)](#5j), [(5m)](#5m), [(5n)](#5n).
- At inference, a **prompt upsampling** stage expands a short user request into a schema-constrained scene program containing subjects, layout, temporal events, camera behavior, audio cues, and media controls. The same structured contract also describes multiview action inputs, making camera layout explicit to the model [(5o)](#5o).

## 3. Key concepts

- The architecture is omni-functional as well as multimodal: one parameterized system changes roles through sequence construction and noise masks, rather than through task-specific network surgery. This is the central mechanism behind the model-class unification shown in [(5a)](#5a).
- The **Reasoner** and **Generator** are asymmetric by design. Reasoning uses next-token prediction over causally masked discrete tokens; generation uses iterative denoising over continuous latents. Separate tower parameters protect these distinct computations, while shared attention lets generated modalities condition on semantic context [(5e)](#5e).
- Information flow is intentionally one-way across towers: diffusion queries may read AR keys and values, but AR queries never read diffusion tokens [**4c**](#4c). Consequently, generation can use the complete prompt and visual context without corrupting the pretrained autoregressive semantics.
- The **unified action representation** treats an action as the causal transition between neighboring visual states. Relative SE(3) pose changes remove dependence on low-level controllers, shared geometric components transfer across vehicles, cameras, human motion, and robots, and domain-specific projections preserve different native vector sizes [(5c)](#5c).
- Forward dynamics, inverse dynamics, and policy learning are three masks over the same video-action timeline: clean actions plus noisy future video model intervention-conditioned evolution; clean video plus noisy actions infer causes; jointly noisy actions and video predict an intervention and its consequence together [(5d)](#5d).
- Absolute-time position encoding is necessary because equal token steps do not imply equal elapsed time. Scaling the temporal increment by the ratio of base temporal steps per second to a modality's actual rate [**4d**](#4d) makes video, audio, and action tokens comparable on one physical clock [(5f)](#5f).
- The **rectified flow matching** target is a constant velocity along a straight path between clean data and Gaussian noise [**4e**](#4e). Using the same formulation for every continuous modality makes joint training possible, while masks exclude clean conditioning frames and separate noise draws allow modalities to be denoised at different stages.
- The training curriculum preserves capabilities while adding new ones. The **Reasoner** is frozen during **generator** pre-training, and existing image/video modes remain active when audio, action, and transfer streams are introduced, reducing catastrophic loss of the pretrained semantic and visual priors [(5h)](#5h).
- Synthetic data is used to cover rare physics, robotics, driving, human-motion, and warehouse situations, but it is mixed with real footage rather than treated as a replacement. The report's ablations indicate simulator-specific biases and a persistent sim-to-real gap for human appearance and behavior.
- Structured captions act as an explicit control interface. They separate static scene state, temporal rollout, camera behavior, audio consequences, and sampling metadata, giving both the **prompt upsampling** model and the renderer an inspectable contract instead of an underspecified prose prompt.
- Systems co-design is essential at the model's scale. Token-budget rather than sample-count batching bounds work, rank-synchronous modality selection prevents stragglers, two-way flat attention exposes the asymmetric mask to optimized kernels, and sharded compilation amortizes the many static video-tokenizer shapes [(5k)](#5k), [(5l)](#5l), [(5m)](#5m), [(5n)](#5n).
- Post-training specializes interfaces rather than architectures. The same mid-trained checkpoint can be adapted into a high-quality image **generator**, an image-to-video world simulator, or a low-latency robot policy; the shared backbone remains the common representation layer [(5b)](#5b).

## 4. Math

<a id="4a"></a>

**4a** domain-aware action projection:

$$\mathbf{z}=\mathbf{W}_{\mathrm{in}}^{(k)}\mathbf{x}+\mathbf{b}_{\mathrm{in}}^{(k)},\quad \widehat{\mathbf{x}}=\mathbf{W}_{\mathrm{out}}^{(k)}\mathbf{z}+\mathbf{b}_{\mathrm{out}}^{(k)}$$

Where:
- $\mathbf{x}$ — normalized action vector in embodiment domain k
- $\mathbf{z}$ — action token in the shared transformer hidden space
- $\widehat{\mathbf{x}}$ — decoded action prediction in the native domain space
- $k$ — embodiment or action-domain identifier
- $\mathbf{W}_{\mathrm{in}}^{(k)}$ — domain-specific input projection parameters
- $\mathbf{b}_{\mathrm{in}}^{(k)}$ — domain-specific input projection parameters
- $\mathbf{W}_{\mathrm{out}}^{(k)}$ — domain-specific output projection parameters
- $\mathbf{b}_{\mathrm{out}}^{(k)}$ — domain-specific output projection parameters

<a id="4b"></a>

**4b** unified autoregressive-diffusion token layouts:

$$\mathbf{S}_{\mathrm{T2I}}=[\mathbf{S}_{\mathrm{AR}},\widetilde{\mathbf{v}}_1],\quad \mathbf{S}_{\mathrm{T2V+A}}=[\mathbf{S}_{\mathrm{AR}},\widetilde{\mathbf{v}}_{1:N},\widetilde{\mathbf{s}}],\quad \mathbf{S}_{\mathrm{V2V}}=[\mathbf{S}_{\mathrm{AR}},\mathbf{v}_{1:P},\widetilde{\mathbf{v}}_{P+1:N}],\quad \mathbf{S}_{\mathrm{transfer}}=[\mathbf{S}_{\mathrm{AR}},\mathbf{v}_{1:N}^{\mathrm{ctrl}},\widetilde{\mathbf{v}}_{1:N}]$$

Where:
- $\mathbf{S}_{\mathrm{AR}}$ — shared autoregressive prefix containing language, optional ViT vision tokens, EOS, and begin-of-generation token
- $\mathbf{v}_{1:P}$ — clean conditioning image or video latent frames
- $\widetilde{\mathbf{v}}$ — noisy image or video target tokens to be denoised
- $\widetilde{\mathbf{s}}$ — noisy audio tokens for joint audio-video generation
- $\mathbf{v}^{\mathrm{ctrl}}$ — clean edge, blur, depth, segmentation, or scenario-map control-video tokens
- $P,N$ — number of conditioning latent frames and total latent frames

<a id="4c"></a>

**4c** dual-stream joint attention:

$$\mathbf{O}_{\mathrm{AR}}=\mathrm{Attn}_{\mathrm{causal}}(\mathbf{Q}_{\mathrm{AR}},\mathbf{K}_{\mathrm{AR}},\mathbf{V}_{\mathrm{AR}}),\quad \mathbf{O}_{\mathrm{DM}}=\mathrm{Attn}_{\mathrm{full}}(\mathbf{Q}_{\mathrm{DM}},[\mathbf{K}_{\mathrm{AR}};\mathbf{K}_{\mathrm{DM}}],[\mathbf{V}_{\mathrm{AR}};\mathbf{V}_{\mathrm{DM}}])$$

Where:
- $\mathbf{Q},\mathbf{K},\mathbf{V}$ — query, key, and value matrices in a transformer layer
- $\mathrm{AR}$ — autoregressive Reasoner stream
- $\mathrm{DM}$ — diffusion Generator stream
- $[\cdot;\cdot]$ — concatenation along the sequence dimension
- $\mathbf{O}_{\mathrm{AR}}$ — attention outputs for the Reasoner tower
- $\mathbf{O}_{\mathrm{DM}}$ — attention outputs for the Generator tower

<a id="4d"></a>

**4d** absolute temporal position modulation:

$$\delta t=\frac{\mathrm{TPS}_{\mathrm{base}}}{\mathrm{TPS}},\qquad \mathrm{TPS}_{\mathrm{base}}=\frac{24}{4}=6$$

Where:
- $\delta t$ — increment applied to the temporal coordinate for one modality token step
- $\mathrm{TPS}$ — temporal steps per physical second for the current video, audio, or action stream
- $\mathrm{TPS}_{\mathrm{base}}$ — reference temporal rate, derived from 24 FPS video with 4x temporal VAE compression

<a id="4e"></a>

**4e** multimodal rectified flow matching:

$$\mathbf{x}_{\sigma}=\sigma\boldsymbol{\epsilon}+(1-\sigma)\mathbf{x}_0,\quad \mathbf{v}^{*}=\boldsymbol{\epsilon}-\mathbf{x}_0,\quad \mathcal{L}_{\mathrm{FM}}=\mathbb{E}\left[\left\lVert\mathbf{M}\odot\left(\mathbf{v}_{\theta}(\mathbf{x}_{\sigma},\sigma,\mathbf{c})-\mathbf{v}^{*}\right)\right\rVert_2^2\right],\quad \sigma=\frac{s\bar{t}}{1+(s-1)\bar{t}},\;\bar{t}=1-t$$

Where:
- $\mathbf{x}_0$ — clean target latent from the image, video, audio, or action modality
- $\boldsymbol{\epsilon}$ — standard Gaussian noise sample
- $\sigma$ — shifted noise level used to interpolate between data and noise
- $\mathbf{v}_{\theta}$ — Cosmos 3 Generator velocity prediction conditioned on context c
- $\mathbf{M}$ — loss mask that excludes clean conditioning tokens
- $s$ — resolution-dependent rectified-flow shift parameter
- $t$ — unshifted diffusion-time sample


## 5. Visualisation

<a id="5a"></a>

### 5a — Cosmos 3 as a unified Physical AI backbone

![5a](assets/httpsresearchnvidiacomlabscosmos-labcosmos3technical-reportpdf-5a.png)

<a id="5b"></a>

### 5b — From foundation training to Physical AI specialization

![5b](assets/httpsresearchnvidiacomlabscosmos-labcosmos3technical-reportpdf-5b.png)

<a id="5c"></a>

### 5c — Unified action representation across embodiments

![5c](assets/httpsresearchnvidiacomlabscosmos-labcosmos3technical-reportpdf-5c.png)

<a id="5d"></a>

### 5d — Forward dynamics, inverse dynamics, and policy token masks

![5d](assets/httpsresearchnvidiacomlabscosmos-labcosmos3technical-reportpdf-5d.png)

<a id="5e"></a>

### 5e — Cosmos 3 Mixture-of-Transformers architecture

![5e](assets/httpsresearchnvidiacomlabscosmos-labcosmos3technical-reportpdf-5e.png)

<a id="5f"></a>

### 5f — Multimodal 3D MRoPE coordinate assignment

![5f](assets/httpsresearchnvidiacomlabscosmos-labcosmos3technical-reportpdf-5f.png)

<a id="5g"></a>

### 5g — Reasoner training-data curriculum

![5g](assets/httpsresearchnvidiacomlabscosmos-labcosmos3technical-reportpdf-5g.png)

<a id="5h"></a>

### 5h — Generator curriculum across training stages

![5h](assets/httpsresearchnvidiacomlabscosmos-labcosmos3technical-reportpdf-5h.png)

<a id="5i"></a>

### 5i — Multi-resolution generator training and token packing

![5i](assets/httpsresearchnvidiacomlabscosmos-labcosmos3technical-reportpdf-5i.png)

<a id="5j"></a>

### 5j — End-to-end Cosmos 3 infrastructure stack

![5j](assets/httpsresearchnvidiacomlabscosmos-labcosmos3technical-reportpdf-5j.png)

<a id="5k"></a>

### 5k — Rank-synchronous joint data loader

![5k](assets/httpsresearchnvidiacomlabscosmos-labcosmos3technical-reportpdf-5k.png)

<a id="5l"></a>

### 5l — Bounded look-ahead sequence packing

![5l](assets/httpsresearchnvidiacomlabscosmos-labcosmos3technical-reportpdf-5l.png)

<a id="5m"></a>

### 5m — Two-way flat attention implementation

![5m](assets/httpsresearchnvidiacomlabscosmos-labcosmos3technical-reportpdf-5m.png)

<a id="5n"></a>

### 5n — Sharded compilation of video-tokenizer graphs

![5n](assets/httpsresearchnvidiacomlabscosmos-labcosmos3technical-reportpdf-5n.png)

<a id="5o"></a>

### 5o — Structured multiview action prompt

![5o](assets/httpsresearchnvidiacomlabscosmos-labcosmos3technical-reportpdf-5o.png)
