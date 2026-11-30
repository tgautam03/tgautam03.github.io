import { getCollection, type CollectionEntry } from 'astro:content';

export type Post = CollectionEntry<'posts'>;
export type Series = CollectionEntry<'series'>;

/** Posts with no `series` field belong here. */
export const DEFAULT_SERIES = 'misc';

const showDrafts = import.meta.env.DEV;

export async function getPosts(): Promise<Post[]> {
  const posts = await getCollection('posts', (p) => showDrafts || !p.data.draft);
  return posts.sort((a, b) => b.data.date.valueOf() - a.data.date.valueOf());
}

export async function getSeries(): Promise<Series[]> {
  const all = await getCollection('series');
  return all.sort((a, b) => a.data.order - b.data.order);
}

export function seriesOf(post: Post): string {
  return post.data.series ?? DEFAULT_SERIES;
}

/** `2024-11-22-xGeMM_Ch2` → `2024/11/22/xGeMM_Ch2` (same URLs as the old Jekyll site). */
export function postPath(post: Post): string {
  const m = post.id.match(/^(\d{4})-(\d{2})-(\d{2})-(.+)$/);
  if (m) return `${m[1]}/${m[2]}/${m[3]}/${m[4]}`;
  const d = post.data.date;
  const pad = (n: number) => String(n).padStart(2, '0');
  return `${d.getUTCFullYear()}/${pad(d.getUTCMonth() + 1)}/${pad(d.getUTCDate())}/${post.id}`;
}

export function postUrl(post: Post): string {
  return `/${postPath(post)}/`;
}

/** Posts of one series. Sequences are in reading order, collections newest first. */
export function postsInSeries(posts: Post[], series: Series): Post[] {
  const list = posts.filter((p) => seriesOf(p) === series.id);
  if (series.data.kind === 'sequence') {
    return list.sort((a, b) => (a.data.seriesOrder ?? 0) - (b.data.seriesOrder ?? 0));
  }
  return list;
}

export function readingTime(body: string | undefined): number {
  if (!body) return 1;
  const text = body
    .replace(/```[\s\S]*?```/g, (code) => ' '.repeat(Math.round(code.split(/\s+/).length / 3)))
    .replace(/<[^>]+>/g, ' ');
  const words = text.split(/\s+/).filter(Boolean).length;
  return Math.max(1, Math.round(words / 220));
}

export function formatDate(d: Date, style: 'long' | 'short' = 'long'): string {
  return d.toLocaleDateString('en-GB', {
    day: 'numeric',
    month: style === 'long' ? 'long' : 'short',
    year: 'numeric',
    timeZone: 'UTC',
  });
}

/**
 * "Read next" picks for a post, ranked by shared tags, then recency.
 * Other parts of the same read-in-order series are left out: the series
 * navigation already links them.
 */
export function relatedPosts(post: Post, posts: Post[], seriesList: Series[], count = 3): Post[] {
  const s = seriesList.find((x) => x.id === seriesOf(post));
  const sameSequence = (p: Post) => s?.data.kind === 'sequence' && seriesOf(p) === s.id;
  const tags = new Set(post.data.tags);
  return posts
    .filter((p) => p.id !== post.id && !sameSequence(p) && !p.data.draft)
    .map((p) => ({
      p,
      score: p.data.tags.filter((t) => tags.has(t)).length * 10 + p.data.date.valueOf() / 1e13,
    }))
    .sort((a, b) => b.score - a.score)
    .slice(0, count)
    .map(({ p }) => p);
}

export function tagSlug(tag: string): string {
  return tag.toLowerCase().replace(/[^a-z0-9]+/g, '-');
}
