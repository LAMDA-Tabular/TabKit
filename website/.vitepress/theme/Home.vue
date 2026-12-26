<script setup lang="ts">
import { useData, withBase } from 'vitepress'
import layers from './layers.svg'

const { frontmatter } = useData()
const cards = [
  {
    title: 'Model catalog', path: 'models',
    text: `Compare ${frontmatter.value.coverage}.`,
    shape: 'M3 3h11v11H3zM3 20h11v11H3zM20 20h11v11H20z',
    accent: 'M20 3h11v11H20z', color: '#ff543e',
  },
  {
    title: 'Inference', path: 'inference',
    text: 'Predict labels, probabilities, and continuous values.',
    shape: 'M4 5h26v24H4zM4 13h26M4 21h14M12 13v16',
    accent: 'M20 13h10v16H20z', color: '#ffcf0b',
  },
  {
    title: 'Training', path: 'trainer',
    text: 'Pretrain from scratch or fine-tune on your own data.',
    shape: 'M2 17l15 8 15-8M2 24l15 8 15-8',
    accent: 'M2 10l15-8 15 8-15 8z', color: '#5985ff',
  },
  {
    title: 'Benchmarks', path: 'benchmarks',
    text: 'Compare accuracy and runtime on shared datasets.',
    shape: 'M2 31h30M4 26v-8h6v8zM24 26V4h6v22z',
    accent: 'M14 26V11h6v15z', color: '#62d6b3',
  },
]
</script>

<template>
  <section class="hero">
    <div class="intro">
      <p class="eyebrow">TabKit documentation</p>
      <h1>Tabular Foundation<br>Models in <span>PyTorch</span></h1>
      <p class="summary">
        Run TabPFN, TabICL, Kumo and Lattice with one Python API.
        Fine-tune a pretrained model or train your own architecture.
      </p>
      <a class="install" :href="withBase('/installation.html')">
        <code>pip install tfmkit</code> <span>→</span> <code>import tabkit as tk</code>
      </a>
      <div class="actions">
        <a class="primary" :href="withBase('/quickstart.html')">
          Get started
          <svg width="18" height="18" viewBox="0 0 20 20" aria-hidden="true">
            <path d="M3 10h14m-6-6 6 6-6 6" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>
          </svg>
        </a>
        <a href="https://colab.research.google.com/github/LAMDA-Tabular/TabKit/blob/main/examples/notebooks/TabKit_in_5_minutes.ipynb">
          <svg width="25" height="18" viewBox="0 0 32 20" aria-hidden="true" fill="none" stroke-width="4.6">
            <path d="M14.4 5.1a6.9 6.9 0 1 0 0 9.8" stroke="#f59d09"/>
            <circle cx="22.5" cy="10" r="6.9" stroke="#ffbc03"/>
            <path d="M4.6 5.1a6.9 6.9 0 0 0 0 9.8m13 0a6.9 6.9 0 0 0 9.8 0" stroke="#ef8200"/>
          </svg>
          Open in Colab
        </a>
      </div>
    </div>
    <div class="drawing" aria-hidden="true">
      <img :src="layers" alt="" width="540" height="410">
    </div>
  </section>
  <nav class="cards" aria-label="Explore TabKit">
    <a v-for="card in cards" :key="card.path" :href="withBase('/' + card.path + '.html')">
      <svg width="34" height="34" viewBox="0 0 34 34" aria-hidden="true" fill="none"
        stroke="currentColor" stroke-width="2.1" stroke-linejoin="round" stroke-linecap="round">
        <path :d="card.shape"/>
        <path :d="card.accent" :fill="card.color"/>
      </svg>
      <h2>{{ card.title }}</h2>
      <p>{{ card.text }}</p>
      <svg class="arrow" width="19" height="19" viewBox="0 0 20 20" aria-hidden="true">
        <path d="M3 10h14m-6-6 6 6-6 6" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/>
      </svg>
    </a>
  </nav>
</template>
