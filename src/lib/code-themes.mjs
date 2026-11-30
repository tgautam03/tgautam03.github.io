/**
 * Full-colour code highlighting, tuned for the site's code backgrounds.
 * Every token colour has at least 5:1 contrast on its background
 * (light: #F2F9F5, dark: #1E1E1B charcoal), so code stays readable in both themes.
 *
 *   token            light      dark
 *   keyword          #8034B5    #C9A2FF   purple
 *   storage/modifier #A1286A    #FF8FC2   magenta
 *   string           #2F7A16    #A5DC86   green
 *   number/constant  #B04A00    #FFB067   orange
 *   function         #1F5FB8    #7DB9FF   blue
 *   type/class       #00708A    #5FD3E0   cyan
 *   macro/directive  #B02A37    #FF8A8A   red
 *   attribute        #8A5A00    #F0C674   amber
 *   comment          #5E6B65    #94928A   grey, italic
 */
function theme(name, type, c) {
  return {
    name,
    type,
    colors: { 'editor.background': c.bg, 'editor.foreground': c.fg },
    tokenColors: [
      { settings: { foreground: c.fg } },
      { scope: ['comment', 'punctuation.definition.comment'], settings: { foreground: c.comment, fontStyle: 'italic' } },
      {
        scope: ['keyword', 'keyword.control', 'keyword.operator.new', 'keyword.operator.expression', 'keyword.other', 'keyword.operator.word'],
        settings: { foreground: c.keyword },
      },
      { scope: ['storage', 'storage.type', 'storage.modifier'], settings: { foreground: c.storage } },
      { scope: ['string', 'string.quoted', 'punctuation.definition.string', 'markup.inline.raw', 'string.regexp'], settings: { foreground: c.string } },
      {
        scope: ['constant.numeric', 'constant.language', 'constant.character', 'constant.other', 'support.constant', 'variable.other.constant', 'variable.language'],
        settings: { foreground: c.number },
      },
      {
        scope: ['entity.name.function', 'support.function', 'meta.function-call.generic', 'variable.function', 'entity.name.function.macro'],
        settings: { foreground: c.func },
      },
      {
        scope: ['entity.name.type', 'support.type', 'entity.name.class', 'entity.name.struct', 'storage.type.primitive', 'storage.type.built-in', 'support.class', 'entity.name.namespace'],
        settings: { foreground: c.type },
      },
      {
        scope: ['meta.preprocessor', 'keyword.control.directive', 'punctuation.definition.directive', 'entity.name.function.preprocessor', 'keyword.control.import', 'meta.preprocessor.include string'],
        settings: { foreground: c.macro },
      },
      { scope: ['keyword.operator', 'punctuation', 'meta.brace'], settings: { foreground: c.punct } },
      { scope: ['entity.name.tag', 'meta.tag.sgml', 'punctuation.definition.tag'], settings: { foreground: c.func } },
      { scope: ['entity.other.attribute-name', 'support.type.property-name', 'meta.object-literal.key'], settings: { foreground: c.attr } },
      { scope: ['variable.parameter'], settings: { foreground: c.fg, fontStyle: 'italic' } },
      { scope: ['markup.heading', 'entity.name.section'], settings: { foreground: c.keyword, fontStyle: 'bold' } },
      { scope: ['markup.bold'], settings: { fontStyle: 'bold' } },
      { scope: ['markup.italic'], settings: { fontStyle: 'italic' } },
      { scope: ['markup.inserted', 'meta.diff.header.to-file'], settings: { foreground: c.string } },
      { scope: ['markup.deleted', 'meta.diff.header.from-file'], settings: { foreground: c.macro } },
      { scope: ['invalid'], settings: { foreground: c.macro, fontStyle: 'underline' } },
    ],
  };
}

export const codeLight = theme('site-light', 'light', {
  bg: '#f2f9f5',
  fg: '#1a2620',
  comment: '#5e6b65',
  keyword: '#8034b5',
  storage: '#a1286a',
  string: '#2f7a16',
  number: '#b04a00',
  func: '#1f5fb8',
  type: '#00708a',
  macro: '#b02a37',
  punct: '#4e5b55',
  attr: '#8a5a00',
});

export const codeDark = theme('site-dark', 'dark', {
  bg: '#1e1e1b',
  fg: '#e6e5df',
  comment: '#94928a',
  keyword: '#c9a2ff',
  storage: '#ff8fc2',
  string: '#a5dc86',
  number: '#ffb067',
  func: '#7db9ff',
  type: '#5fd3e0',
  macro: '#ff8a8a',
  punct: '#aeada6',
  attr: '#f0c674',
});
