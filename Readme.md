# tgautam03.github.io

Personal blog of Tushar Gautam, built with [Astro](https://astro.build) and published to GitHub Pages by GitHub Actions.

## Run it locally

```sh
npm install        # once
npm run dev        # http://localhost:4321, reloads as you edit (drafts are visible here)
npm run build      # production build into dist/ (drafts left out)
npm run preview    # serve dist/ to check the production build
```

Needs Node 22.23.4 or newer (Astro’s minimum).

## Write a post

1. Create `src/content/posts/YYYY-MM-DD-short-name.md` (or `.mdx` to use components).
   The file name is the URL: `2026-01-15-roofline.md` → `/2026/01/15/roofline/`.
2. Front matter:

   ```yaml
   ---
   title: "The roofline model"
   excerpt: "One sentence shown on the home page and in previews."
   date: 2026-01-15T10:00:00
   tags: [gpu, performance]
   # optional
   series: xgemm            # the topic; leave out for Miscellaneous
   seriesOrder: 7           # position inside the series
   shortTitle: "Roofline"   # label in the series navigation
   recommend: "Why this is worth reading, in one sentence."   # puts it under “Start here”
   draft: true              # visible in `npm run dev` only
   ---
   ```

3. Images go in `public/blog_imgs/<post-name>/` and are referenced as `/blog_imgs/<post-name>/fig1.png`.
4. Commit and push to `master`. The site rebuilds and goes live in a minute or two (watch the **Actions** tab).

The draft post `src/content/posts/2026-11-29-writing-guide/index.mdx` shows every feature with copy-pasteable examples. Run `npm run dev` and open it from the Writing page (drafts show only in development).

## What a post can contain

| Feature | How |
| --- | --- |
| Math | `$x$`, `$$x$$` inline; `$$ … $$` on its own lines for display (KaTeX) |
| Code | fenced blocks with a language: ` ```cuda `, ` ```julia `, ` ```python `, ` ```cpp ` … |
| Figure with caption | `<Figure src="/blog_imgs/…/fig.png" caption="Figure 1: …" />` (MDX) or a `<figure>` HTML block |
| Interactive plot | Python: `fig.write_json("public/plots/name.json")`, then `<Plot src="/plots/name.json" caption="…" />` |
| Jupyter notebook | put it in `public/notebooks/`, then `<Notebook src="/notebooks/name.ipynb" />` (adds Colab and download links) |
| Any iframe | `<Embed src="https://…" title="…" />` (YouTube, Observable, Desmos, Bokeh/Plotly HTML exports) |
| Side note | `<Callout type="tip" title="…">…</Callout>` (type: note, tip or warning), or a Markdown `> blockquote` |
| Scroll-in animation | add `data-reveal` to any element |

Components are available in every `.mdx` post without importing them.

## Add a topic

Topics are listed on the site under **Topics** (`/topics/`). In the code and front matter they are called `series`. Create `src/content/series/<id>.md`:

```yaml
---
title: My new series
tagline: One sentence about it.
order: 2              # position on the home page
kind: sequence        # "sequence" = numbered chapters, "collection" = read in any order
repo: https://github.com/tgautam03/…   # optional
---
A longer description shown on the series page.
```

Then set `series: <id>` on its posts. Add `art: gemm` to show the matrix illustration (C = A × B, computed tile by tile). On the topic's card (home page and `/topics/`) it sits faintly in the background, centred in the card behind the text, and fills in as the card scrolls up the screen (`progress="view"` in `GemmGrid`; `progress="loop"` would make it run on its own instead). In the sidebar of the topic's posts it fills as you read.

Each topic's card on the home page and on `/topics/` opens that topic's page when clicked anywhere except its post links and buttons: the title link is stretched over the card. Hovering the card lifts it slightly.

## Home page top (quote and mesh)

The home page opens with the Feynman quote, "What I cannot create, I do not understand.", across the full content width (in `src/pages/index.astro`). Each line is sized to the width: the font size is the content width divided by 8.45 (the width of "What I cannot create," in em, measured in this typeface), and the second line's letter spacing is opened a touch so both lines end at the same edge. If you change the quote or the typeface, measure the longer line again and update both numbers. At the top of the page only the quote shows, a little above the middle of the screen (a small script in `index.astro` sets the hero's top padding to centre it); the sections after it sit close below but stay hidden until you scroll, then fade in over the first ~18% of a screen. Scrolling back to the top hides them again.

Behind it is `src/components/BackgroundMesh.astro`, an interactive mesh that fills the screen: moving the pointer anywhere in the hero (quote included) sends a wave from node to node along the edges, the mesh is split into subdomains (dashed edges) with a small square flashing where a wave crosses one, and a gentle wave starts on its own every couple of seconds when nobody is pointing. It is at full strength at the top of the page and fades out as you scroll, gone once the Topics section (marked `data-mesh-fade`) is about a third of the way up the screen; on the way it splits into 4, 8 and 16 subdomains. Once faded it stops drawing. Mark any area with `data-mesh-live` to let the pointer start waves over its text too.

## About page

- The name and one-line description at the top are in `src/content/about.md` (`heading` and `lede`).
- Each stop on the timeline is one file in `src/content/timeline/`, shown newest first:

  ```yaml
  ---
  place: University of Utah
  link: https://www.utah.edu/          # optional
  role: PhD in Computing (Scientific Computing)
  start: 2021
  end: 2026                            # leave out for "now"
  ---
  Markdown details: a sentence, bullet points, links.
  ```

- "Featured writing" lists the posts that have `recommend:` in their front matter.

The page is one simple column, in the spirit of karpathy.ai: name, description and links, then the timeline, then featured writing. As you scroll, the text is typed at a reading line two thirds of the way down the screen. Characters above the line are solid, those below it are faint, and a small green caret marks where the typing has got to. A rail beside the timeline fills as you go, and each stop's node lights up when its text starts. Without JavaScript, or with reduced motion, the text is simply shown.

## Where things live

```
src/
  content/posts/        blog posts (Markdown / MDX)
  content/series/       topic descriptions (shown under Topics)
  pages/about.astro     the About page layout (content lives in content/about.md and content/timeline/)
  pages/                home, writing (all posts), topics, tags, RSS feed, 404, post pages
  components/           header, footer, background mesh, matrix art, topic panels…
  components/mdx/       Plot, Notebook, Figure, Embed, Callout
  styles/global.css     colours, fonts and spacing (light and dark themes)
  styles/prose.css      article typography
  site.config.ts        name, GitHub repo
public/                 files served as-is: images, notebooks, plot JSON, favicon
.github/workflows/      build-and-deploy workflow
```

## Colours

The interface uses one hue: a deep racing green (`#056544`, OKLCH hue 162), in a full scale. Shades do all the differentiating. It sits in the British-racing-green family, but it isn't any car maker's brand colour.

| Step | Hex | Typical use |
| --- | --- | --- |
| `--g-50` | `#F0FAF4` | note backgrounds (light) |
| `--g-100` | `#DEF3E7` | chips, active nav, tints (light) |
| `--g-200` | `#C2E7D3` | selection; numbers on green panels; link hover (dark) |
| `--g-300` | `#95D5B5` | links and green text (dark) |
| `--g-400` | `#69BB94` | buttons and indicators (dark) |
| `--g-500` | `#3E9E74` | indicators: current chapter, focus ring (light) |
| `--g-600` | `#1A825B` | chart series |
| `--g-700` | `#056544` | **brand green**: links, buttons (light) |
| `--g-800` | `#025034` | hover states; series panel gradient |
| `--g-900` | `#003B25` | series panel gradient (dark) |
| `--g-950` | `#012114` | reserve |

Backgrounds: light mode is `#F9FDFB` (near-white paper) with `#FFFFFF` cards. Dark mode is a soft warm charcoal, `#21211D`, with `#2C2C28` cards and `#1E1E1B` code blocks: the same family of greys as the Claude app. Text is green-tinted in light mode and warm grey (`#ECEBE6` / `#A9A79F`) in dark mode. Red is used only for error output in notebooks. All text colours pass WCAG AA contrast in both themes. Tokens live in `src/styles/global.css`.

Code is the one place that uses many colours, for readability. The themes are in `src/lib/code-themes.mjs`, and every token colour has at least 5:1 contrast on the code background in both modes:

| Token | Light | Dark |
| --- | --- | --- |
| keyword | `#8034B5` purple | `#C9A2FF` |
| storage / modifier | `#A1286A` magenta | `#FF8FC2` |
| string | `#2F7A16` green | `#A5DC86` |
| number / constant | `#B04A00` orange | `#FFB067` |
| function | `#1F5FB8` blue | `#7DB9FF` |
| type / class | `#00708A` cyan | `#5FD3E0` |
| macro / directive | `#B02A37` red | `#FF8A8A` |
| attribute | `#8A5A00` amber | `#F0C674` |
| comment | `#5E6B65` grey, italic | `#94928A` |

## Logo

The mark is a wavefront spreading through a triangular lattice from one corner node: the big node is the source, the bold line is the front four hops out, and the lattice behind it is drawn lightly. `src/components/Logo.astro` draws it from that description, in theme colours:

- 56px and up: the full mark, with the faint lattice the wave hasn't reached yet.
- Below 56px (header, footer): the lattice beyond the front is left out, and the covered area is tinted, so it stays readable.
- Hovering a link around the mark replays the wave: nodes pulse outward from the source.

The favicons are the small version of the same mark: `public/favicon.svg` (switches colours with the browser's dark mode), `public/favicon.ico` (16, 32 and 48px, for browsers without SVG favicons) and `public/apple-touch-icon.png` (180px, light mark on a green tile, for phone home screens).

## Custom domain

The site is served at https://tushargautam.com. The domain is set in the repo's Settings → Pages (with "Enforce HTTPS" on), the DNS records live at Namecheap (four A records for `@` pointing at GitHub Pages, and a CNAME for `www` pointing at `tgautam03.github.io`), and `site` in `astro.config.mjs` is `https://tushargautam.com`, which the RSS feed, the sitemap and canonical links use. The old address, tgautam03.github.io, redirects to it.

## RSS feed

The feed is at `/feed.xml` (the same address the old Jekyll site used, so existing subscribers keep working), built by `src/pages/feed.xml.ts`. Every published post goes in automatically, newest first, with its title, date, link, tags and the `excerpt` from its front matter as the summary; drafts are left out. Feed readers find it on their own from a link in every page's head, and the footer links to it.
