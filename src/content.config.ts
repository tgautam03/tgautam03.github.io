import { defineCollection } from 'astro:content';
import { glob } from 'astro/loaders';
import { z } from 'astro/zod';

/**
 * Blog posts.
 *
 * File name = URL. `src/content/posts/2024-11-22-xGeMM_Ch2.md` is served at
 * `/2024/11/22/xGeMM_Ch2/` (the same pattern the old Jekyll site used).
 * A post can also be a folder: `2026-01-15-my-post/index.mdx`, with its
 * images, plot JSON and notebooks next to it.
 */
const posts = defineCollection({
  loader: glob({
    pattern: '**/*.{md,mdx}',
    base: './src/content/posts',
    generateId: ({ entry }) => entry.replace(/\/index\.mdx?$/, '').replace(/\.mdx?$/, ''),
  }),
  schema: z.object({
    title: z.string(),
    excerpt: z.string(),
    date: z.coerce.date(),
    updated: z.coerce.date().optional(),
    /** id of a file in src/content/series (e.g. "xgemm"). Leave out for standalone posts. */
    series: z.string().optional(),
    /** Position inside the series: 0 for an overview, 1, 2, 3… for chapters. */
    seriesOrder: z.number().optional(),
    /** Short label used in series navigation, e.g. "Global memory coalescing". */
    shortTitle: z.string().optional(),
    tags: z.array(z.string()).default([]),
    /** Shows the post under "Start here" on the home page. The text is the reason to read it. */
    recommend: z.string().optional(),
    /** Drafts show up with `npm run dev` but are left out of the published site. */
    draft: z.boolean().default(false),
  }),
});

/** A series is a short Markdown file describing a group of posts. */
const series = defineCollection({
  loader: glob({ pattern: '*.md', base: './src/content/series' }),
  schema: z.object({
    title: z.string(),
    tagline: z.string(),
    /** Lower numbers appear first on the home page. */
    order: z.number().default(10),
    /** "sequence" = read in order (numbered chapters). "collection" = read in any order. */
    kind: z.enum(['sequence', 'collection']).default('collection'),
    repo: z.string().url().optional(),
    /** Optional scroll-driven illustration, shown on the topic's card on the home page and in its posts' sidebar. */
    art: z.enum(['gemm']).optional(),
  }),
});

/** The About page intro (src/content/about.md). */
const about = defineCollection({
  loader: glob({ pattern: 'about.md', base: './src/content' }),
  schema: z.object({
    heading: z.string(),
    lede: z.string(),
    interests: z.array(z.string()).default([]),
  }),
});

/**
 * Stops on the About page timeline: one Markdown file each in src/content/timeline/.
 * They are shown oldest first. Leave out `end` for something ongoing ("now").
 */
const timeline = defineCollection({
  loader: glob({ pattern: '*.md', base: './src/content/timeline' }),
  schema: z.object({
    place: z.string(),
    role: z.string(),
    start: z.number(),
    end: z.number().optional(),
    link: z.string().url().optional(),
  }),
});

export const collections = { posts, series, about, timeline };
