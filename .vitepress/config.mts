import { defineConfig } from 'vitepress'

export default defineConfig({
    lang: 'en',
    title: 'FlowVecFont',
    description: 'Scalable Vector Font Generation via Latent Flow Matching',
    themeConfig: {
        logo: '/logo.svg',
        socialLinks: [
            { icon: 'github', link: 'https://github.com/fjktkm/flowvecfont' },
        ],
    },
    head: [
        ['script', {}, `
            (() => {
                const key = 'vitepress-theme-appearance';
                if (localStorage.getItem(key) === null) localStorage.setItem(key, 'light');
            })();
        `],
        ['link', { rel: 'icon', type: 'image/svg+xml', href: '/favicon.svg' }],
        ['link', { rel: 'canonical', href: 'https://flowvecfont.fjktkm.com/' }],
        ['meta', { property: 'og:type', content: 'website' }],
        ['meta', { property: 'og:url', content: 'https://flowvecfont.fjktkm.com/' }],
        ['meta', { property: 'og:title', content: 'FlowVecFont' }],
        ['meta', { property: 'og:description', content: 'Scalable Vector Font Generation via Latent Flow Matching' }],
        ['meta', { name: 'twitter:card', content: 'summary' }],
        ['style', {}, `
            :root {
                --vp-c-brand-1: hsl(220 90% 66%);
                --vp-c-brand-2: hsl(220 90% 60%);
                --vp-c-brand-3: hsl(220 90% 54%);
            }
        `],
    ],
})
