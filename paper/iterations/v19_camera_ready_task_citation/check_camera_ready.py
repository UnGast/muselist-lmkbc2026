"""Readability revision checks; run with the bundled Python runtime."""
from pathlib import Path
from collections import Counter
import re
from pypdf import PdfReader

root = Path(__file__).resolve().parent
previous = root.parent / 'v14_submission_ready_unified_method'
pattern = r'\\begin\{verbatim\}(.*?)\\end\{verbatim\}'
a = Counter(re.findall(pattern, (previous / 'supplement.tex').read_text(), re.S))
b = Counter(re.findall(pattern, (root / 'supplement.tex').read_text(), re.S))
assert a == b
print(f'PASS: all {sum(a.values())} verbatim blocks preserved exactly, reordered by relation')
readers = {}
for name, count in [('main.pdf', 6), ('supplement.pdf', 16), ('camera_ready.pdf', 22)]:
    r = readers[name] = PdfReader(root / name)
    assert len(r.pages) == count
    text = '\n'.join(p.extract_text() for p in r.pages)
    assert not re.search(r'\b[a-f0-9]{64}\b|\bv(?:1[0-9]|2[0-9])\b', text)
    print(f'PASS: {name}: {count} pages; no internal version numbers or hashes')
for name in ('main.log', 'supplement.log'):
    assert not re.search(r'Overfull|Float too large|Undefined control sequence|There were undefined references', (root / name).read_text())
print('PASS: no overflow or undefined-reference errors')
def annotations(r):
    return sum(len(p['/Annots']) if '/Annots' in p else 0 for p in r.pages)
combined = readers['camera_ready.pdf']
assert len(combined.named_destinations) == sum(len(readers[n].named_destinations) for n in ('main.pdf', 'supplement.pdf'))
assert annotations(combined) == sum(annotations(readers[n]) for n in ('main.pdf', 'supplement.pdf'))
for page in combined.pages:
    for ref in page['/Annots'] if '/Annots' in page else []:
        obj = ref.get_object()
        dest = obj.get('/Dest')
        action = obj.get('/A')
        if action and action.get('/S') == '/GoTo':
            dest = action.get('/D')
        if isinstance(dest, str):
            assert dest in combined.named_destinations, dest
print(f'PASS: {len(combined.named_destinations)} destinations and {annotations(combined)} annotations retained; internal links resolve')
assert 'Complete archived-response reconstruction: PASS' in (root / 'reproduction-check.txt').read_text()
print('PASS: archived responses reproduce the exact submitted predictions and ZIP')
