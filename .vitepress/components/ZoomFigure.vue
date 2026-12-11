<script lang="ts">
import mediumZoom, { type Zoom } from 'medium-zoom'

let zoom: Zoom | undefined
</script>

<script setup lang="ts">
import { withBase } from 'vitepress'
import { onBeforeUnmount, onMounted, ref } from 'vue'

defineProps<{
    src: string
    alt: string
    width: number
    height: number
}>()

const image = ref<HTMLImageElement | null>(null)

onMounted(() => {
    if (!image.value) return

    zoom ??= mediumZoom({ background: 'var(--vp-c-bg)', margin: 16 })
    zoom.attach(image.value)
})

onBeforeUnmount(() => {
    if (image.value) zoom?.detach(image.value)
})

function openFigure() {
    if (image.value) zoom?.open({ target: image.value })
}
</script>

<template>
    <figure class="research-figure">
        <button type="button" :aria-label="`Enlarge figure: ${alt}`" @click.stop="openFigure">
            <img ref="image" :src="withBase(src)" :alt="alt" :width="width" :height="height" loading="lazy">
        </button>
        <figcaption><slot /></figcaption>
    </figure>
</template>

<style scoped>
.research-figure {
    display: flex;
    flex-direction: column;
    min-width: 0;
    margin: 0;
    padding: 12px;
    border: 1px solid var(--vp-c-bg-soft);
    border-radius: 12px;
    background: var(--vp-c-bg-soft);
}

.research-figure button {
    display: grid;
    flex: 1;
    place-items: center;
    width: 100%;
    padding: 16px;
    border-radius: 6px;
    background: #fff;
    cursor: zoom-in;
}

.research-figure button:focus-visible {
    outline: 2px solid var(--vp-c-brand-1);
    outline-offset: 2px;
}

.research-figure img {
    display: block;
    width: 100%;
    height: auto;
}

.research-figure figcaption {
    padding: 10px 4px 2px;
    color: var(--vp-c-text-2);
    font-size: 0.875rem;
    line-height: 1.5;
}

:global(.medium-zoom-overlay),
:global(.medium-zoom-image--opened) {
    z-index: 100;
}
</style>
