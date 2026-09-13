"""Combine camera-ready PDFs and generate compact page-review sheets."""
from pathlib import Path
from pypdf import PdfReader, PdfWriter
from pypdf.generic import TextStringObject, NameObject
from PIL import Image, ImageOps, ImageDraw

root = Path(__file__).resolve().parent
writer = PdfWriter()
def namespace_links(reader, prefix):
    # Independently compiled documents reuse section.1, figure.1, etc.
    # Namespace both destinations and references before combining them.
    def rename_tree(node):
        node = node.get_object()
        if '/Names' in node:
            pairs = node['/Names']
            for i in range(0, len(pairs), 2):
                pairs[i] = TextStringObject(prefix + str(pairs[i]))
        if '/Limits' in node:
            for i, value in enumerate(node['/Limits']):
                node['/Limits'][i] = TextStringObject(prefix + str(value))
        for child in node.get('/Kids', []):
            rename_tree(child)
    names = reader.trailer['/Root'].get('/Names')
    if names and '/Dests' in names.get_object():
        rename_tree(names.get_object()['/Dests'])
    for page in reader.pages:
        for ref in page.get('/Annots', []).get_object() if '/Annots' in page else []:
            obj = ref.get_object()
            if isinstance(obj.get('/Dest'), (TextStringObject, NameObject)):
                obj[NameObject('/Dest')] = TextStringObject(prefix + str(obj['/Dest']))
            if '/A' in obj:
                action = obj['/A']
                if action.get('/S') == '/GoTo' and isinstance(action.get('/D'), (TextStringObject, NameObject)):
                    action[NameObject('/D')] = TextStringObject(prefix + str(action['/D']))

for name in ('main.pdf', 'supplement.pdf'):
    reader = PdfReader(root / name)
    namespace_links(reader, name + ':')
    writer.append(reader, import_outline=False)
writer.add_metadata({'/Title': 'MuseList: Confidence-Gated Multi-Surface Recall for Closed-Book Knowledge Base Construction', '/Author': 'Adrian Zimmermann'})
writer.write(root / 'camera_ready.pdf')
files = sorted((root / 'renders').glob('main-*.png')) + sorted((root / 'renders').glob('appendix-*.png'))
for offset in range(0, len(files), 6):
    sheet = Image.new('RGB', (1260, 1800), 'white')
    draw = ImageDraw.Draw(sheet)
    for i, path in enumerate(files[offset:offset+6]):
        im = Image.open(path).convert('RGB')
        im.thumbnail((410, 850))
        x, y = (i % 3)*420, (i//3)*900
        sheet.paste(im, (x, y+30))
        draw.text((x+10,y+10), f'Combined page {offset+i+1}: {path.stem}', fill='black')
    sheet.save(root / 'renders' / f'contact-{offset//6+1}.jpg')
print(f'Combined {len(writer.pages)} pages; generated {len(files)} page previews.')
