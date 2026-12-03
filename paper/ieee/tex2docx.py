"""Convert the IEEE TFS LaTeX manuscript (main.tex, compiled once so main.aux exists) into a Word
manuscript in IEEE layout: two columns, full width floats, numbered equations, IEEE references.
Usage: python tex2docx.py [output.docx]"""
import re, sys, subprocess, copy
from pathlib import Path
from docx import Document
from docx.shared import Pt, Cm, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.section import WD_SECTION
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

HERE = Path(__file__).parent
tex = (HERE / 'main.tex').read_text()
aux = (HERE / 'main.aux').read_text()
refs = (HERE / 'refs.tex').read_text()
LAB = {m.group(1): m.group(2).replace('\\mbox  {', '').replace('}', '') for m in re.finditer(r'\\newlabel\{([^}]+)\}\{\{(.*?)\}\{', aux)}
BIB = {m.group(1): int(m.group(2)) for m in re.finditer(r'\\bibcite\{([^}]+)\}\{(\d+)\}', aux)}

# ---------- front matter ----------
title = re.search(r'\\title\{(.+?)\}\n', tex).group(1)
abstract = re.search(r'\\begin\{abstract\}(.+?)\\end\{abstract\}', tex, re.S).group(1).strip()
keywords = re.search(r'\\begin\{IEEEkeywords\}(.+?)\\end\{IEEEkeywords\}', tex, re.S).group(1).strip()
thanks = re.findall(r'\\thanks\{(.+?)\}%', tex)
bios = re.findall(r'\\begin\{IEEEbiography\}\[\{\\includegraphics\[[^]]*\]\{([^}]+)\}\}\]\{([^}]+)\}\n(.+?)\\end\{IEEEbiography\}', tex, re.S)
body = tex.split('\\maketitle', 1)[1].split('\\bibliographystyle', 1)[0]
body = re.sub(r'\\begin\{abstract\}.+?\\end\{abstract\}', '', body, flags=re.S)
body = re.sub(r'\\begin\{IEEEkeywords\}.+?\\end\{IEEEkeywords\}', '', body, flags=re.S)
ack = ''

def cites(m):
    ns = sorted(BIB[k.strip()] for k in m.group(1).split(','))
    out, i = [], 0
    while i < len(ns):
        j = i
        while j + 1 < len(ns) and ns[j + 1] == ns[j] + 1: j += 1
        out.append(f'[{ns[i]}]--[{ns[j]}]' if j - i >= 2 else ', '.join(f'[{n}]' for n in ns[i:j + 1])); i = j + 1
    return ', '.join(out)

# equations: \begin{equation} ... \label{x} \end{equation}  -> marker table rows
EQ = []
def eqrep(m):
    b = m.group(2); lab = re.search(r'\\label\{([^}]+)\}', b).group(1); b = re.sub(r'\\label\{[^}]+\}', '', b).strip()
    if m.group(1) == 'align':      # two labelled lines -> two equations
        parts = [p for p in re.split(r'\\\\', m.group(2)) if p.strip()]
        out = ''
        for p in parts:
            l = re.search(r'\\label\{([^}]+)\}', p).group(1); p = re.sub(r'\\label\{[^}]+\}', '', p).replace('&=', '=').strip().rstrip(',')
            out += f'\n\nEQMARK{len(EQ)}\n\n'; EQ.append(([p + (',' if l == 'eq:yl' else '')], LAB[l]))
        return out
    b = b.replace('\\begin{split}', '').replace('\\end{split}', '').replace('&', '')
    b = b.replace('\\Bigl', '\\left').replace('\\Bigr', '\\right').replace('\\mathbb{1}', '\\mathbf{1}').replace(',,', ',')
    lines = [x.strip() for x in b.split('\\\\') if x.strip()]
    if len(lines) > 1:   # balance \\left/\\right across the line break
        lines = [lines[0].replace('\\left[', '[').replace('\\left\\{', '\\{') .replace('\\left(', '('), lines[1].replace('\\right]', ']').replace('\\right)', ')')]
        lines[0] = lines[0]; lines[1] = '\\quad ' + lines[1]
    if lab == 'eq:is':
        lines = ['\\mathrm{IS}=\\frac{1}{M}\\sum_{i=1}^{M}(y_{u,i}-y_{l,i})+\\frac{2}{\\alpha M}\\sum_{i=1}^{M}\\max(0,y_{l,i}-y_i)', '\\quad+\\frac{2}{\\alpha M}\\sum_{i=1}^{M}\\max(0,y_i-y_{u,i})']
    EQ.append((lines, LAB[lab])); return f'\n\nEQMARK{len(EQ) - 1}\n\n'
body = re.sub(r'\\begin\{(equation|align)\}(.+?)\\end\{\1\}', eqrep, body, flags=re.S)

# algorithm -> plain numbered lines inside a one column table
def algrep(m):
    a = m.group(0); cap = re.search(r'\\caption\{(.+?)\}\n', a).group(1)
    lines = []; n = 0; depth = 0
    for raw in a.split('\n'):
        s = raw.strip()
        if s.startswith('\\Require'): lines.append('\\textbf{Input:} ' + s[len('\\Require'):].strip())
        elif s.startswith('\\Ensure'): lines.append('\\textbf{Output:} ' + s[len('\\Ensure'):].strip())
        elif s.startswith('\\State'): n += 1; lines.append(f'{n}: ' + '\\quad ' * depth + s[6:].strip())
        elif s.startswith('\\For{'):
            n += 1; inner = re.match(r'\\For\{(.+?)\}(.*)$', s); rest = inner.group(2).strip()
            lines.append(f'{n}: ' + '\\quad ' * depth + f'\\textbf{{for}} {inner.group(1)} \\textbf{{do}}' + (f' {rest}' if rest else ''))
            depth += 1
        elif s.startswith('\\EndFor'): depth -= 1; n += 1; lines.append(f'{n}: ' + '\\quad ' * depth + '\\textbf{end for}')
    rows = ' \\\\\n'.join(lines)
    return f'\n\nALGOCAP Algorithm {LAB["alg:confit"]}. {cap}\n\n\\begin{{tabular}}{{l}}\n\\toprule\n{rows} \\\\\n\\bottomrule\n\\end{{tabular}}\n\n'
body = re.sub(r'\\begin\{algorithm\}.+?\\end\{algorithm\}', algrep, body, flags=re.S)

# floats: captions with IEEE labels, markers for full width placement
def floatrep(m):
    env, star, inner = m.group(1), m.group(2), m.group(3)
    lab = re.search(r'\\label\{([^}]+)\}', inner); lab = lab.group(1) if lab else ''
    cap = re.search(r'\\caption\{(.+?)\}\n\\label', inner, re.S).group(1)
    inner = re.sub(r'\\caption\{.+?\}\n\\label\{[^}]+\}', '', inner, flags=re.S)
    tag = 'WIDE' if star else 'NARROW'
    if env == 'figure':
        img = re.search(r'\\includegraphics\[[^]]*\]\{([^}]+)\}', inner).group(1)
        return f'\n\nFIGSTART{tag}\n\n\\includegraphics{{{img}}}\n\nFIGCAP Fig. {LAB[lab]}. {cap}\n\nFIGEND\n\n'
    inner = re.sub(r'\\(centering|footnotesize|scriptsize|small)', '', inner); inner = re.sub(r'\\setlength\{\\tabcolsep\}\{[^}]+\}', '', inner)
    return f'\n\nTABSTART{tag}\n\nTABCAP TABLE {LAB[lab]}\n\nTABCAP2 {cap}\n\n{inner}\n\nTABEND\n\n'
body = re.sub(r'\\begin\{(figure|table)(\*?)\}\[[^]]*\](.+?)\\end\{\1\*?\}', floatrep, body, flags=re.S)

# theorems and proofs
def thmrep(m):
    env, opt, inner = m.group(1), m.group(2), m.group(3)
    lab = re.search(r'\\label\{([^}]+)\}', inner).group(1); inner = re.sub(r'\\label\{[^}]+\}', '', inner).strip()
    return f'\n\n\\textit{{{env.capitalize()} {LAB[lab]} ({opt}):}} {inner}\n\n'
body = re.sub(r'\\begin\{(proposition|theorem|lemma)\}\[([^]]+)\](.+?)\\end\{\1\}', thmrep, body, flags=re.S)
body = re.sub(r'\\begin\{proofx\}(.+?)\\end\{proofx\}', lambda m: f'\n\n\\textit{{Proof:}} {m.group(1).strip()} ∎\n\n', body, flags=re.S)

# references to labels and citations
body = re.sub(r'\\cite\{([^}]+)\}', cites, body)
body = re.sub(r'\\ref\{([^}]+)\}', lambda m: LAB[m.group(1)], body)
body = body.replace('\\IEEEPARstart{P}{rognostics}', 'Prognostics').replace('~', ' ')
# sections: IEEE numbering
sec = [0]; sub = [0]
def secrep(m):
    if m.group(1) == 'section':
        if m.group(2) == '*': return f'\n\n\\section*{{{m.group(3)}}}\n\n'
        sec[0] += 1; sub[0] = 0
        roman = ['I', 'II', 'III', 'IV', 'V', 'VI', 'VII', 'VIII', 'IX', 'X'][sec[0] - 1]
        return f'\n\n\\section*{{{roman}. {m.group(3)}}}\n\n'
    sub[0] += 1; return f'\n\n\\subsection*{{{chr(64 + sub[0])}. {m.group(3)}}}\n\n'
body = re.sub(r'\\(section|subsection)(\*?)\{([^}]+)\}(\\label\{[^}]+\})?', secrep, body)
ack_m = re.search(r'\\section\*\{Acknowledgment\}(.+)$', body, re.S)
bib = re.findall(r'\\bibitem\{([^}]+)\}\n(.+?)\n\n', refs, re.S)
reflist = '\n\n'.join(f'REFITEM [{BIB[k]}] {v.strip()}' for k, v in bib)
front = (f'\\section*{{ABSTRACTHEAD}}\n\n\\textbf{{\\textit{{Abstract}}---{abstract}}}\n\n'
         f'\\textbf{{\\textit{{Index Terms}}---{keywords}}}\n\n')
bio_tex = '\n\n'.join(f'BIOSTART {img}\n\n\\textbf{{{name}}} {txt.strip()}\n\nBIOEND' for img, name, txt in bios)
full = ('\\documentclass{article}\n\\usepackage{amsmath}\n\\begin{document}\n' + front + body + '\n\n\\section*{References}\n\n' + reflist +
        '\n\n\\section*{Author Biographies}\n\n' + bio_tex + '\n\\end{document}\n')
full = full.replace('\\,', ' ')
(HERE / 'docx_build').mkdir(exist_ok=True)
(HERE / 'docx_build' / 'ms.tex').write_text(full)
subprocess.run(['pandoc', str(HERE / 'docx_build' / 'ms.tex'), '-f', 'latex', '-o', str(HERE / 'docx_build' / 'raw.docx'),
                '--resource-path', str(HERE)], check=True)

# ---------- post processing ----------
doc = Document(HERE / 'docx_build' / 'raw.docx')
FONT = 'Times New Roman'
def S(n):
    for st in doc.styles:
        if st.name.lower() == n.lower(): return st
    raise KeyError(n)
for st in doc.styles:
    try:
        if st.type == 1:
            st.font.name = FONT; st.font.color.rgb = RGBColor(0, 0, 0)
            rpr = st.element.get_or_add_rPr(); rf = rpr.find(qn('w:rFonts'))
            if rf is None: rf = OxmlElement('w:rFonts'); rpr.append(rf)
            for a in ('w:ascii', 'w:hAnsi', 'w:cs', 'w:eastAsia'): rf.set(qn(a), FONT)
    except Exception: pass
for name, size in [('Normal', 10), ('Body Text', 10), ('First Paragraph', 10), ('Compact', 10), ('Heading 1', 10), ('Heading 2', 10), ('Title', 24)]:
    try:
        st = S(name); st.font.size = Pt(size); pf = st.paragraph_format
        pf.space_after = Pt(0); pf.space_before = Pt(0); pf.line_spacing = 1.0
        if name in ('Body Text', 'First Paragraph', 'Normal'): pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY; pf.first_line_indent = Cm(0.35)
    except KeyError: pass
h1 = S('Heading 1'); h1.font.bold = False; h1.font.small_caps = True; h1.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
h1.paragraph_format.space_before = Pt(8); h1.paragraph_format.space_after = Pt(4)
h2 = S('Heading 2'); h2.font.bold = False; h2.font.italic = True; h2.paragraph_format.space_before = Pt(6); h2.paragraph_format.space_after = Pt(3)
for n in ('Heading 1', 'Heading 2'): S(n).font.color.rgb = RGBColor(0, 0, 0)

body_el = doc.element.body
def new_par_after(el, text='', size=10, align=None, bold=False, italic=False):
    p = OxmlElement('w:p'); el.addnext(p)
    from docx.text.paragraph import Paragraph
    par = Paragraph(p, doc._body)
    if text:
        r = par.add_run(text); r.font.size = Pt(size); r.bold = bold; r.italic = italic; r.font.name = FONT
    if align is not None: par.alignment = align
    return par

def set_cols(sectPr, n):
    cols = sectPr.find(qn('w:cols'))
    if cols is None: cols = OxmlElement('w:cols'); sectPr.append(cols)
    cols.set(qn('w:num'), str(n)); cols.set(qn('w:space'), str(int(Cm(0.5).twips)))
def section_break_after(par_el, ncols_before):
    """Insert a continuous section break ending at par_el; the section before has ncols_before columns."""
    pPr = par_el.find(qn('w:pPr'))
    if pPr is None: pPr = OxmlElement('w:pPr'); par_el.insert(0, pPr)
    sp = copy.deepcopy(doc.sections[-1]._sectPr)
    for c in sp.findall(qn('w:headerReference')) + sp.findall(qn('w:footerReference')): sp.remove(c)
    t = sp.find(qn('w:type'))
    if t is None: t = OxmlElement('w:type'); sp.insert(0, t)
    t.set(qn('w:val'), 'continuous'); set_cols(sp, ncols_before); pPr.append(sp)

def no_borders(tbl):
    tblPr = tbl._tbl.tblPr; b = tblPr.find(qn('w:tblBorders'))
    if b is not None: tblPr.remove(b)
    b = OxmlElement('w:tblBorders')
    for e in ('top', 'left', 'bottom', 'right', 'insideH', 'insideV'):
        el = OxmlElement(f'w:{e}'); el.set(qn('w:val'), 'nil'); b.append(el)
    tblPr.append(b)
def cell_border(cell, **kw):
    tcPr = cell._tc.get_or_add_tcPr(); b = tcPr.find(qn('w:tcBorders'))
    if b is None: b = OxmlElement('w:tcBorders'); tcPr.append(b)
    for edge, val in kw.items():
        el = OxmlElement(f'w:{edge}')
        for k, v in val.items(): el.set(qn(f'w:{k}'), str(v))
        b.append(el)
def width_pct(tbl, pct=5000):
    tblPr = tbl._tbl.tblPr; w = tblPr.find(qn('w:tblW'))
    if w is None: w = OxmlElement('w:tblW'); tblPr.append(w)
    w.set(qn('w:type'), 'pct'); w.set(qn('w:w'), str(pct))
LINE = {'val': 'single', 'sz': 6, 'color': '000000'}

# title block
from docx.text.paragraph import Paragraph
first = doc.paragraphs[0]
tp = first.insert_paragraph_before(); r = tp.add_run(title); r.font.size = Pt(22); r.font.name = FONT; tp.alignment = WD_ALIGN_PARAGRAPH.CENTER
ap = first.insert_paragraph_before(); r = ap.add_run('G. Arul Dalton, Member, IEEE, and A. Ramachandran'); r.font.size = Pt(11); r.font.name = FONT; ap.alignment = WD_ALIGN_PARAGRAPH.CENTER
ap.paragraph_format.space_before = Pt(8); ap.paragraph_format.space_after = Pt(10)
section_break_after(ap._p, 1)                         # title block in one column
# remove the ABSTRACTHEAD heading
for p in doc.paragraphs:
    if p.text.strip() == 'ABSTRACTHEAD': p._p.getparent().remove(p._p); break
for p in doc.paragraphs:                                 # abstract and index terms formatting
    if p.text.startswith('Abstract') or p.text.startswith('Index Terms'):
        p.paragraph_format.first_line_indent = Cm(0); p.paragraph_format.space_after = Pt(6)
        for r in p.runs: r.font.size = Pt(9)
# footnote style affiliations after the index terms
for p in doc.paragraphs:
    if p.text.startswith('Index Terms'):
        q = p
        for t in reversed(thanks):
            t = re.sub(r'\\url\{([^}]+)\}', r'\1', t)
            n = new_par_after(q._p, t, size=8); n.paragraph_format.first_line_indent = Cm(0)
        break

# equations
paras = list(doc.paragraphs)
for p in paras:
    m = re.fullmatch(r'EQMARK(\d+)', p.text.strip())
    if not m: continue
    body_i, num = EQ[int(m.group(1))]
    tbl = doc.add_table(rows=len(body_i), cols=2); no_borders(tbl); width_pct(tbl)
    grid = tbl._tbl.find(qn('w:tblGrid'))
    for gc, w in zip(grid.findall(qn('w:gridCol')), (Inches(2.95), Inches(0.45))): gc.set(qn('w:w'), str(int(w.twips)))
    for li, line in enumerate(body_i):
        tmp = HERE / 'docx_build' / 'eq.docx'
        line = line.replace('\\Bigl', '\\left').replace('\\Bigr', '\\right')
        if line.count('\\left') != line.count('\\right'): line = line.replace('\\left', '').replace('\\right', '')
        subprocess.run(['pandoc', '-f', 'latex', '-o', str(tmp)], input=f'\\[ {line} \\]'.encode(), check=True)
        om = Document(tmp).element.body.find('.//' + qn('m:oMathPara'))
        if om is None: raise ValueError(line)
        c0, c1 = tbl.rows[li].cells; c0.width = Inches(2.95); c1.width = Inches(0.45)
        c0.paragraphs[0]._p.append(om)
        if li == len(body_i) - 1:
            rr = c1.paragraphs[0].add_run(f'({num})'); rr.font.size = Pt(10)
        c1.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.RIGHT
        for c in (c0, c1): c.vertical_alignment = 1; c.paragraphs[0].paragraph_format.first_line_indent = Cm(0)
    p._p.addnext(tbl._tbl); p._p.getparent().remove(p._p)

# floats, captions, algorithm, references, biographies
def para_of(el):
    return Paragraph(el, doc._body)
els = list(body_el.iterchildren())
wide_open = None
WIDE_TBL = set()
for el in els:
    if el.tag == qn('w:tbl'):
        if wide_open: WIDE_TBL.add(id(el))
        continue
    if el.tag != qn('w:p'): continue
    txt = ''.join(t.text or '' for t in el.iter(qn('w:t'))).strip()
    p = para_of(el)
    if txt in ('FIGSTARTWIDE', 'TABSTARTWIDE'):
        prev = el.getprevious()
        while prev is not None and prev.tag != qn('w:p'): prev = prev.getprevious()
        section_break_after(prev, 2); el.getparent().remove(el); wide_open = True; continue
    if txt in ('FIGSTARTNARROW', 'TABSTARTNARROW'): el.getparent().remove(el); continue
    if txt in ('FIGEND', 'TABEND'):
        if wide_open:
            np_ = OxmlElement('w:p'); el.addprevious(np_)
            section_break_after(np_, 1); wide_open = None
        el.getparent().remove(el); continue
    if txt.startswith(('FIGCAP', 'TABCAP2', 'TABCAP', 'ALGOCAP')):
        kind = txt.split(' ', 1)[0]
        for t in el.iter(qn('w:t')):
            if t.text and t.text.lstrip().startswith(kind):
                t.text = t.text.lstrip()[len(kind):].lstrip(); break
        for r in p.runs: r.font.size = Pt(8) if kind != 'ALGOCAP' else Pt(9)
        if kind == 'FIGCAP': p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        elif kind == 'TABCAP': p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_before = Pt(6)
        elif kind == 'TABCAP2':
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_after = Pt(3)
            for r in p.runs: r.font.small_caps = True
        else:
            for r in p.runs: r.bold = True
            p.paragraph_format.space_before = Pt(6)
        p.paragraph_format.first_line_indent = Cm(0); continue
    if el.findall('.//' + qn('w:drawing')):
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.first_line_indent = Cm(0)
        for ext in el.iter(qn('wp:extent')):
            cx, cy = int(ext.get('cx')), int(ext.get('cy')); maxw = Inches(7.0) if wide_open else Inches(3.4)
            s = maxw / cx; ext.set('cx', str(int(cx * s))); ext.set('cy', str(int(cy * s)))
        for ext in el.iter(qn('a:ext')):
            cx, cy = int(ext.get('cx')), int(ext.get('cy')); maxw = Inches(7.0) if wide_open else Inches(3.4)
            s = maxw / cx; ext.set('cx', str(int(cx * s))); ext.set('cy', str(int(cy * s)))
        continue
    if txt.startswith('REFITEM'):
        for r in list(el.iter(qn('w:r'))):
            for t in r.iter(qn('w:t')):
                if t.text and t.text.startswith('REFITEM '): t.text = t.text[len('REFITEM '):]
        p.paragraph_format.first_line_indent = Cm(-0.5); p.paragraph_format.left_indent = Cm(0.5); p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        for r in p.runs: r.font.size = Pt(8)
        continue
    if txt.startswith('BIOSTART'):
        img = txt.split(' ', 1)[1]; p.text = ''
        p.add_run().add_picture(str(HERE / img), width=Inches(0.9)); p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.first_line_indent = Cm(0); continue
    if txt == 'BIOEND': el.getparent().remove(el); continue

# tables: three line style, small font
for tbl in doc.tables:
    cells = tbl.rows[0].cells
    if len(cells) == 2 and re.fullmatch(r'\(\d+\)', tbl.rows[-1].cells[1].text.strip()): continue
    no_borders(tbl); width_pct(tbl)
    # column widths proportional to the longest entry of each column
    total = Inches(7.0) if id(tbl._tbl) in WIDE_TBL else Inches(3.4)
    ncol = len(tbl.columns); L = [4] * ncol
    for row in tbl.rows:
        for j, c in enumerate(row.cells[:ncol]): L[j] = max(L[j], min(len(c.text) + 8 * len(c._tc.findall('.//' + qn('m:oMath'))), 60 if j == 0 else 30))
    if ncol == 6 and 'Symbol' in tbl.rows[0].cells[0].text: L = [1.1, 2.0, 1.1, 2.0, 1.1, 2.0]
    if ncol > 1: L = [L[0]] + [max(x, 7) for x in L[1:]]; L[0] = max(L[0], 12, 0.8 * max(L[1:]))
    if ncol == 1: L = [1]
    ws = [int(total * l / sum(L)) for l in L]
    grid = tbl._tbl.find(qn('w:tblGrid'))
    if grid is not None:
        for gc, w in zip(grid.findall(qn('w:gridCol')), ws): gc.set(qn('w:w'), str(int(w / 635)))
    for row in tbl.rows:
        for j, c in enumerate(row.cells[:ncol]): c.width = ws[j]
    lay = OxmlElement('w:tblLayout'); lay.set(qn('w:type'), 'fixed'); tbl._tbl.tblPr.append(lay)
    for i, row in enumerate(tbl.rows):
        for c in row.cells:
            for p in c.paragraphs:
                p.paragraph_format.first_line_indent = Cm(0); p.paragraph_format.space_after = Pt(0); p.alignment = WD_ALIGN_PARAGRAPH.CENTER if c._tc is not row.cells[0]._tc else WD_ALIGN_PARAGRAPH.LEFT
                for r in p.runs: r.font.size = Pt(7.5)
            if i == 0: cell_border(c, top=LINE, bottom=LINE)
            if i == len(tbl.rows) - 1: cell_border(c, bottom=LINE)
    if cells[0].text.startswith('Input:'):
        for row in tbl.rows:
            for p in row.cells[0].paragraphs:
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT
                for r in p.runs: r.font.size = Pt(8.5)

# page setup: letter, IEEE margins, last section two columns, page numbers
for s in doc.sections:
    s.page_width, s.page_height = Inches(8.5), Inches(11)
    s.left_margin = s.right_margin = Inches(0.65); s.top_margin = Inches(0.75); s.bottom_margin = Inches(0.9)
set_cols(doc.sections[-1]._sectPr, 2)
hp = doc.sections[0].header.paragraphs[0]; hp.text = 'IEEE TRANSACTIONS ON FUZZY SYSTEMS'; hp.runs[0].font.size = Pt(7.5); hp.runs[0].font.name = FONT
fp = doc.sections[0].footer.paragraphs[0]; fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
for t, x in (('begin', None), (None, 'PAGE'), ('end', None)):
    r = fp.add_run()
    if t: e = OxmlElement('w:fldChar'); e.set(qn('w:fldCharType'), t); r._r.append(e)
    else: e = OxmlElement('w:instrText'); e.set(qn('xml:space'), 'preserve'); e.text = x; r._r.append(e)
out = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / 'docx_build' / 'Manuscript_TFS.docx'
doc.save(out); print('saved', out, 'equations', len(EQ))
