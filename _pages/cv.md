---
layout: page
permalink: /cv/
title: CV
nav: true
nav_order: 5
published: true
description: Siyuan Liang · Algorithm Research Engineer
---

<p>Algorithm research engineer with six years of experience developing and shipping computer vision models at Megvii and JIIOV. My independent research has focused on long-term memory in sequence models, and my applied work includes personalized recommendation and conversational agents.</p>
<p><a href="https://github.com/siyuanseever">GitHub</a> · <a href="https://scholar.google.com/citations?user=TEoeyaQAAAAJ">Google Scholar</a></p>

<h2>Experience</h2>

<h3>Algorithm Engineer · Zymix <small>(2026)</small></h3>
<ul>
  <li>Built and launched a personalized news recommendation system, owning the recommendation algorithm and content distribution strategy.</li>
  <li>Designed a conversational recommendation agent that uses recommendation cards as entry points to multi-turn conversations. Defined the agent orchestration and long-term user memory design.</li>
  <li>Improved place-name matching and reduced unnecessary language model calls in a travel assistant. Evaluated the changes by replaying 1,762 examples.</li>
</ul>

<h3>Independent Researcher <small>(Aug 2025 – Jun 2026)</small></h3>
<ul>
  <li>Proposed the Truncated Recurrent Transformer and released a technical report and <a href="https://github.com/siyuanseever/llama2Rnn.c">open-source implementation</a>. Studied how carrying hidden state across training batches affects language modeling beyond the training sequence length.</li>
  <li>Co-authored LEDiT, a diffusion transformer that uses causal attention and local features to generate images at higher resolutions without explicit positional encodings.</li>
  <li>Designed and built <a href="https://siyuanseever.github.io/sensen-story/">Sensen Story</a>, a companion app with long-term memory for Mac and mobile.</li>
</ul>

<h3>Algorithm Researcher · Megvii / JIIOV <small>(Jul 2019 – Jul 2025)</small></h3>
<ul>
  <li>Developed fingerprint liveness and recognition models for production. Owned model search, ensembling, distillation, and releases, and improved generalization across sensor modules.</li>
  <li>Developed polarized-light face liveness models and built a prototype integrating hardware and software. Reduced the miss rate for 2D spoof attacks from 7% to 0.1% in project evaluation.</li>
  <li>Contributed to XR hand-tracking algorithms and built an internal retrieval-augmented question-answering prototype.</li>
</ul>

<h2>Technical Strengths</h2>
<ul>
  <li><strong>Large-scale training and model search.</strong> Worked with nearly 100 million images, automated model search and release workflows, and ran distributed training on a Kubernetes cluster with roughly 1,000 GPUs.</li>
  <li><strong>Domain generalization and robustness.</strong> Defined data collection standards across lighting, skin characteristics, and sensor configurations. Used MixUp and FMix to increase training diversity.</li>
  <li><strong>Image quality and recognition.</strong> Optimized fingerprint image quality against downstream recognition performance, improving the unlock rate by 2 percentage points in project evaluation.</li>
</ul>

<h2>Selected Publications</h2>
<ul>
  <li><a href="https://doi.org/10.5281/zenodo.22986243">Truncated Recurrent Transformer: Unlocking Length Extrapolation via TBPTT</a>. Preprint, 2026.</li>
  <li><a href="https://doi.org/10.52202/085713-0766">LEDiT: Your Length-Extrapolatable Diffusion Transformer without Positional Encoding</a>. NeurIPS 2025.</li>
  <li><a href="https://github.com/megvii-research/SimpleDG">SimpleDG: Simple Domain Generalization Baseline without Bells and Whistles</a>. ECCV Workshop, 2022.</li>
</ul>

<h2>Honors</h2>
<ul>
  <li>Second place in both tracks, NICO Challenge on domain generalization, 2022.</li>
  <li>First place, LivDet fingerprint liveness detection competition, 2021.</li>
</ul>

<h2>Education</h2>
<ul>
  <li>M.S., Electronic and Communication Engineering, Xidian University, 2016–2019.</li>
  <li>B.S., Electronic Information Science and Technology, Xidian University, 2012–2016.</li>
</ul>
