/**
 * Kramdown (the old Jekyll renderer) treated `$$ … $$` standing alone in a
 * paragraph as display math. remark-math only does that when the `$$` fences
 * sit on their own lines. This plugin turns a paragraph whose only content is a
 * single math span into a display equation, so old and new posts both work.
 */
export function remarkDisplayMath() {
  return (tree) => {
    walk(tree);
  };
}

function walk(node) {
  if (!node.children) return;
  node.children = node.children.map((child) => {
    if (child.type === 'paragraph') {
      const meaningful = child.children.filter(
        (c) => !(c.type === 'text' && c.value.trim() === '') && c.type !== 'break',
      );
      if (meaningful.length === 1 && meaningful[0].type === 'inlineMath') {
        const value = meaningful[0].value;
        return {
          type: 'math',
          value,
          data: {
            hName: 'pre',
            hChildren: [
              {
                type: 'element',
                tagName: 'code',
                properties: { className: ['language-math', 'math-display'] },
                children: [{ type: 'text', value }],
              },
            ],
          },
          position: child.position,
        };
      }
    }
    walk(child);
    return child;
  });
}
