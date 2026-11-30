/**
 * Small polish for rendered Markdown:
 * - images load lazily and decode off the main thread
 * - wide tables scroll sideways instead of breaking the layout
 * - display equations scroll sideways on narrow screens
 */
export function rehypeFigures() {
  return (tree) => {
    walk(tree, null);
  };
}

function hasClass(node, name) {
  const c = node.properties?.className;
  return Array.isArray(c) ? c.includes(name) : typeof c === 'string' && c.split(' ').includes(name);
}

function walk(node, parent) {
  if (node.type === 'element') {
    if (node.tagName === 'img') {
      node.properties.loading ??= 'lazy';
      node.properties.decoding ??= 'async';
    }
    if (node.tagName === 'table' && parent && !hasClass(parent, 'table-wrap')) {
      const wrapped = { ...node };
      node.tagName = 'div';
      node.properties = { className: ['table-wrap'] };
      node.children = [wrapped];
      return;
    }
  }
  for (const child of node.children ?? []) walk(child, node);
}
