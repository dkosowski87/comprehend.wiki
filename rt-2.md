# RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control

**PDF:** [https://robotics-transformer2.github.io/assets/rt2.pdf](https://robotics-transformer2.github.io/assets/rt2.pdf)  
**Tags:** `robotics`, `vlm`, `transformers`, `language`, `grounding`

## 1. Problem

- Robots need semantic generalization and visual reasoning, but collecting robot interaction data at the scale of Internet-trained vision-language models is impractical.
- Standard VLMs can answer visual-language prompts, yet they do not directly produce grounded low-level robot actions such as end-effector displacements and gripper commands.
- Many prior robotics uses of LLMs or VLMs keep the pretrained model at a high-level planning or perception layer, leaving the low-level controller unable to share the pretrained semantic knowledge.
- Large VLM backbones are computationally expensive, so using them as real-time **closed-loop control** policies also creates an inference-rate challenge.

## 2. Solution

- **RT-2** converts a pretrained VLM into a **vision-language-action model** by treating robot actions as another text-like language: each robot action is discretized into **action tokens** that fit the model output stream ([**4a**](#4a), [**5a**](#5a)).
- The model is trained with the same autoregressive next-token objective used for language generation, so robot policy learning becomes **behavior cloning** over action-token sequences conditioned on an image observation and instruction ([**4b**](#4b)).
- Instead of replacing web pretraining with robot-only fine-tuning, **RT-2** uses **co-fine-tuning** over **robot trajectory data** and the original vision-language data, preserving semantic concepts while adding low-level control ([**4c**](#4c)).
- At robot-action inference time, **RT-2** constrains decoding to valid **action tokens**, while retaining the full natural-language vocabulary for ordinary VQA or captioning tasks ([**4d**](#4d)).
- The paper instantiates the recipe with **PaLI-X** and **PaLM-E** backbones, and serves the largest models through a cloud TPU service to reach **closed-loop control** frequencies of about 1-3 Hz for 55B parameters and about 5 Hz for smaller variants.
- A **chain-of-thought** variant augments the target sequence with a natural-language Plan before the **Action tokens**, giving one model a bridge between visual reasoning language and executable robot controls.

## 3. Key concepts

- Vision-language-action modeling in **RT-2** is a unification of VLM generation and robot control: the same model weights map images and language either to natural-language text or to action-token strings.
- Action tokenization is the key interface trick. By quantizing the 6-DoF end-effector displacement, gripper extension, and termination command into 8 tokens, **RT-2** can reuse a pretrained language decoder without adding action-specific output heads.
- **Co-fine-tuning** matters because robot-only fine-tuning risks erasing the web-scale visual and semantic knowledge that makes the model useful for unseen objects, symbols, multilingual commands, and relational instructions.
- The paper's notion of emergent capability is semantic rather than motoric: **RT-2** does not learn fundamentally new physical skills from web data, but it can deploy robot-demonstrated skills in new semantically specified ways.
- The **output vocabulary constraint** is a grounding mechanism at decoding time. It prevents invalid language tokens from being interpreted as controls when the prompt asks for an action, but does not restrict the model on ordinary vision-language tasks.
- **Chain-of-thought** in this setting is not just a text answer; it is an intermediate plan followed by the same action-token behavior-cloning target, allowing planning-style language and low-level action prediction to coexist in one VLA sequence.

## 4. Math

<a id="4a"></a>

**4a** robot action as tokens:

$$\mathbf{a}_t = (c_t, \Delta x_t, \Delta y_t, \Delta z_t, \Delta r_{x,t}, \Delta r_{y,t}, \Delta r_{z,t}, g_t)^{\mathrm{T}},\quad \mathbf{y}_t = (\tau_1,\ldots,\tau_8),\quad \tau_i = \mathrm{token}(\mathrm{bin}_{256}(a_{t,i}))$$

Where:
- $\mathbf{a}_t$ — 8-dimensional robot action at control step t
- $c_t$ — discrete terminate command indicating successful episode completion
- $\Delta x_t, \Delta y_t, \Delta z_t$ — Cartesian end-effector displacement components
- $\Delta r_{x,t}, \Delta r_{y,t}, \Delta r_{z,t}$ — rotational displacement components of the end effector
- $g_t$ — gripper extension command
- $\mathrm{bin}_{256}$ — uniform discretization into the 256 bins used for continuous action dimensions
- $\tau_i$ — language-model token assigned to the i-th action dimension

<a id="4b"></a>

**4b** robot-action next-token objective:

$$\mathcal{L}_{\mathrm{robot}}(\theta) = -\mathbb{E}_{(\mathbf{o}_t,\mathbf{u},\mathbf{y}_t)\sim\mathcal{D}_{\mathrm{robot}}}\left[\sum_{i=1}^{8}\log p_{\theta}(y_{t,i}\mid \mathbf{o}_t,\mathbf{u},\mathbf{y}_{t,<i})\right]$$

Where:
- $\theta$ — parameters of the fine-tuned VLM/VLA model
- $\mathbf{o}_t$ — robot camera observation at step t
- $\mathbf{u}$ — natural-language task instruction
- $\mathbf{y}_t$ — target action-token sequence for the robot action
- $\mathcal{D}_{\mathrm{robot}}$ — instruction-annotated robot trajectory dataset used for behavior cloning

<a id="4c"></a>

**4c** co-fine-tuning mixture:

$$\mathcal{L}_{\mathrm{RT\text{-}2}}(\theta) = \lambda\,\mathbb{E}_{\mathcal{D}_{\mathrm{robot}}}[\mathcal{L}_{\mathrm{robot}}] + (1-\lambda)\,\mathbb{E}_{\mathcal{D}_{\mathrm{web}}}[\mathcal{L}_{\mathrm{VLM}}]$$

Where:
- $\mathcal{L}_{\mathrm{RT\text{-}2}}$ — combined fine-tuning objective for RT-2
- $\lambda$ — effective sampling weight assigned to robot data in the mixed training batches
- $\mathcal{D}_{\mathrm{web}}$ — original Internet-scale vision-language data mixture, including VQA and captioning data
- $\mathcal{L}_{\mathrm{VLM}}$ — standard VLM next-token loss on web-scale vision-language examples

<a id="4d"></a>

**4d** constrained action decoding:

$$p_{\theta}^{\mathrm{act}}(y_i\mid \cdot) = \frac{\mathbb{1}[y_i\in\mathcal{A}_{\mathrm{tok}}]p_{\theta}(y_i\mid \cdot)}{\sum_{y'\in\mathcal{A}_{\mathrm{tok}}}p_{\theta}(y'\mid \cdot)}$$

Where:
- $p_{\theta}^{\mathrm{act}}$ — renormalized token distribution used when RT-2 is prompted for robot actions
- $\mathcal{A}_{\mathrm{tok}}$ — set of valid action tokens reserved for executable robot commands
- $\mathbb{1}[\cdot]$ — indicator that masks out tokens outside the valid action vocabulary
- $p_{\theta}$ — unconstrained language-model token distribution


## 5. Visualisation

<a id="5a"></a>

### 5a — RT-2 overview: robot actions represented as language tokens

![5a](assets/rt-2-5a.png)
