// @ts-check
import { defineConfig } from 'astro/config';
import mdx from '@astrojs/mdx';
import sitemap from '@astrojs/sitemap';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';
import { remarkDisplayMath } from './src/lib/remark-display-math.mjs';
import { rehypeFigures } from './src/lib/rehype-figures.mjs';
import { codeLight, codeDark } from './src/lib/code-themes.mjs';

// When you switch to the custom domain, change `site` to 'https://tushargautam.com'.
export default defineConfig({
  site: 'https://tgautam03.github.io',
  trailingSlash: 'ignore',
  devToolbar: { enabled: false },
  integrations: [mdx(), sitemap()],
  markdown: {
    remarkPlugins: [remarkMath, remarkDisplayMath],
    rehypePlugins: [[rehypeKatex, { strict: false, throwOnError: false }], rehypeFigures],
    shikiConfig: {
      themes: { light: codeLight, dark: codeDark },
      defaultColor: false,
      // CUDA has no grammar of its own in Shiki; C++ covers it well.
      langAlias: { cuda: 'cpp', 'c++': 'cpp', terminal: 'shellsession', assembly: 'asm', yml: 'yaml' },
      transformers: [
        {
          // Keep the language the author wrote (e.g. "cuda") for the label on the block
          pre(node) {
            node.properties['data-label'] = this.options.lang;
          },
        },
      ],
      wrap: false,
    },
  },
});
