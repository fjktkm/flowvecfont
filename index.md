---
layout: home
title: FlowVecFont
hero:
  name: FlowVecFont
  text: Scalable Vector Font Generation via Latent Flow Matching
  tagline: >-
    Takumu Fujioka<sup>1</sup>,
    Gouhei Tanaka<sup>1,2</sup>
    <small><br><sup>1</sup> Nagoya Institute of Technology,
    <sup>2</sup> The University of Tokyo</small>
  image:
    src: /logo.svg
    alt: FUJIOKA Takumu
  actions:
    - theme: brand
      text: arXiv
      link: https://arxiv.org/abs/2611.32327
    - theme: alt
      text: GitHub
      link: https://github.com/fjktkm/flowvecfont
    - theme: alt
      text: Hugging Face
      link: https://huggingface.co/collections/fjktkm/flowvecfont-6b17db796ea96ef8e28d1351
features:
  - title: Pure Vector
    icon: "✒️"
    details: Fonts are natively represented as vector outlines consisting of variable-length sequences of drawing commands. The model is trained solely on vector data, without bitmap representations or external pretraining.
  - title: Fixed-Length Latents
    icon: "📦"
    details: A Transformer VAE encodes glyphs into fixed-length latent tokens. Conditional flow matching, a standard method in image generation, operates on these tokens, decoupling flow computation from outline length.
  - title: Flexible Conditioning
    icon: "🧩"
    details: Conditioning inputs can be class labels or vector reference glyphs. Vector references specify font style and character content, enabling generation for unseen fonts and characters.
  - title: Multilingual Coverage
    icon: "🌐"
    details: The Google Fonts dataset contains 5M glyphs from 3.8K font faces. It covers 109K code points, including non-Latin characters. This exceeds the coverage of most prior studies.
  - title: Scalability
    icon: "🚀"
    details: Larger models improved outline quality across all three conditioning strategies on Google Fonts. On Latin glyphs, the 800M model was competitive with the pretrained 27B VecGlypher.
  - title: TorchFont
    icon: "🔥"
    details: A machine learning library for vector fonts. It loads outlines on the fly, enabling random sampling from variable fonts during training.
    link: https://github.com/torchfont/torchfont
    linkText: View TorchFont on GitHub
---

<script setup>
import ZoomFigure from './.vitepress/components/ZoomFigure.vue'
</script>

## Abstract

Fonts are natively represented as vector outlines. Many existing studies on vector font generation have relied on specialized generation or refinement mechanisms, bitmap representations, or externally pretrained models to address the challenges of learning vector representations. These approaches often increase system complexity, incur additional computational and implementation costs, and introduce dependencies on external resources. We show that scaling a simple model enables high-quality pure vector font generation without external pretraining. We propose FlowVecFont, a scalable model for vector font generation based on latent flow matching and trained solely on vector outlines. A Transformer-based variational autoencoder maps glyph sequences into fixed-length continuous latent tokens, enabling standard conditional flow matching for vector glyph generation. The model supports conditioning on class labels or reference glyphs, with the latter enabling generalization to unseen characters and fonts. Experiments on 5M glyphs collected across Google Fonts, including non-Latin characters, show that generation quality improves with model scale across conditioning strategies. In a comparison on Latin glyphs, the 800M-parameter FlowVecFont outperforms DeepVecFont-v2 and DesigNet and achieves quality competitive with the pretrained 27B-parameter VecGlypher. We also provide TorchFont, a machine learning library for vector fonts.

## Related Work

<div class="figure-gallery wide-gallery">
    <ZoomFigure src="/figures/table-2.svg" alt="Prior methods compared by approach, character coverage, vector output, bitmap use, and pretraining" :width="2008" :height="792">
        Table 2 · Comparison of vector graphics and font generation methods. Red, amber, and green coverage markers indicate fewer than 1K, 1K–10K, and at least 10K characters, respectively.
    </ZoomFigure>
</div>

## Method

<div class="figure-gallery method-gallery">
    <ZoomFigure src="/figures/method-vae.svg" alt="Transformer VAE encoder, bottleneck, and decoder for vector outlines" :width="612" :height="984">
        Figure 1a · VAE. Vector outlines are encoded into fixed-length latents and reconstructed.
    </ZoomFigure>
    <ZoomFigure src="/figures/method-cls.svg" alt="Flow Transformer conditioned on character and font class labels" :width="592" :height="520">
        Figure 1b · CLS. Character and font class labels.
    </ZoomFigure>
    <ZoomFigure src="/figures/method-str.svg" alt="Flow Transformer conditioned on a character class label and style reference glyphs" :width="652" :height="520">
        Figure 1c · STR. A character class label and style reference glyphs.
    </ZoomFigure>
    <ZoomFigure src="/figures/method-ref.svg" alt="Flow Transformer conditioned on character and style reference glyphs" :width="744" :height="524">
        Figure 1d · REF. Character and style reference glyphs.
    </ZoomFigure>
    <ZoomFigure src="/figures/command-embedding.svg" alt="Drawing command types and coordinate vectors combine into command tokens" :width="976" :height="500">
        Figure 2 · Drawing command embedding. Command type and coordinate embeddings are added to form each token.
    </ZoomFigure>
</div>

## Results

<div class="figure-gallery results-gallery">
    <ZoomFigure src="/figures/generation.svg" alt="VAE reconstructions and generated glyph outlines by model size and conditioning strategy" :width="976" :height="1288">
        Figure 3 · VAE reconstructions and generated glyphs across model sizes and conditioning strategies. Blue shows target outlines and orange shows model outputs.
    </ZoomFigure>
    <ZoomFigure src="/figures/scaling.svg" alt="FID decreases as training compute increases for each conditioning strategy" :width="940" :height="600">
        Figure 4 · FID versus estimated training compute across model sizes and conditioning strategies.
    </ZoomFigure>
    <ZoomFigure src="/figures/comparison.svg" alt="Latin glyph outlines from DeepVecFont-v2, DesigNet, VecGlypher, and FlowVecFont" :width="976" :height="464">
        Figure 6 · Qualitative comparison on Latin glyphs from unseen fonts. Blue shows target outlines and orange shows generated outlines.
    </ZoomFigure>
    <ZoomFigure src="/figures/table-6.svg" alt="Quantitative comparison of DeepVecFont-v2, DesigNet, VecGlypher, and FlowVecFont on unseen fonts" :width="972" :height="300">
        Table 6 · Comparison on 3,170 Latin glyphs from 74 unseen Google Fonts faces. Quality metrics use outlines normalized to each glyph’s bounding box.
    </ZoomFigure>
</div>

## Citation

```bibtex
@misc{fujioka2026flowvecfont,
  title = {{FlowVecFont}: Scalable Vector Font Generation via Latent Flow Matching},
  author = {Takumu Fujioka and Gouhei Tanaka},
  year = {2026},
  eprint = {2611.32327},
  archivePrefix = {arXiv},
  primaryClass = {cs.CV},
  url = {https://arxiv.org/abs/2611.32327},
}
```

<style scoped>
.figure-gallery {
    display: grid;
    gap: 16px;
    margin-top: 16px;
}

.method-gallery {
    --method-image-height: clamp(200px, 30vw, 280px);
    grid-auto-rows: 1fr;
}

.method-gallery :deep(button) {
    flex: none;
    height: calc(var(--method-image-height) + 32px);
}

.method-gallery :deep(img) {
    max-height: var(--method-image-height);
    width: auto;
}

.results-gallery > :first-child :deep(img) {
    max-height: clamp(280px, 34vw, 460px);
    width: auto;
}

@media (min-width: 768px) {
    .figure-gallery {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }

    .wide-gallery > :only-child {
        grid-column: 1 / -1;
    }
}
</style>
