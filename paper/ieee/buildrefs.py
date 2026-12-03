import re, mkrefs
mkrefs.OVR['claude'] = "Anthropic, ``Claude,'' large language model, 2026. [Online]. Available: \\url{https://claude.ai}"
src = open('main.tex').read()
order = []
for m in re.finditer(r'\\cite\{([^}]+)\}', src):
    for k in m.group(1).split(','):
        k = k.strip()
        if k not in order: order.append(k)
missing = [k for k in order if k not in mkrefs.R and k not in mkrefs.OVR]
assert not missing, missing
with open('refs.tex', 'w') as f:
    f.write('\\begin{thebibliography}{%d}\n' % len(order))
    for k in order: f.write(f'\\bibitem{{{k}}}\n{mkrefs.final(k)}\n\n')
    f.write('\\end{thebibliography}\n')
print(len(order), 'references; unused:', [k for k in mkrefs.R if k not in order])
