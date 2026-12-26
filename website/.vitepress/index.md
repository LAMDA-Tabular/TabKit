---
layout: page
title: Documentation
sidebar: false
search: false
---

<script setup>
import { withBase } from 'vitepress'
import Home from '@theme/Home.vue'
</script>

<main class="landing">
<Home />

<section class="examples" aria-labelledby="start-coding">
  <div class="section-heading">
    <h2 id="start-coding">TabKit in action</h2>
    <a :href="withBase('/examples.html')">All examples <span aria-hidden="true">→</span></a>
  </div>

<div class="vp-doc">

::: code-group

<!--@include: ../../docs/quickstart.md#classification-->

<!--@include: ../../docs/quickstart.md#regression-->

<!--@include: ../../docs/quickstart.md#training-->

:::

</div>
</section>

<section class="framework" aria-labelledby="framework-overview">
  <div class="section-heading">
    <h2 id="framework-overview">Framework overview</h2>
    <a :href="withBase('/architecture.html')">Architecture <span aria-hidden="true">→</span></a>
  </div>
  <img :src="withBase('/tabkit-architecture.svg')"
    alt="TabKit layers for model selection, training, inference and benchmarks. A Kumo prior, standardization, TabICLv2 and softmax form one classification example.">
</section>
</main>
