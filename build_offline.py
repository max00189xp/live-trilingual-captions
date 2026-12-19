"""Create a self-contained desktop HTML file without fetching any resources."""
import base64
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
OUTPUT = ROOT / '聽譯.offline.html'
assets = [Path('translate.js'), Path('recognize.js'), *sorted(Path('vendor').glob('ort-*')),
          Path('vendor/transformers.min.js'), Path('models/vosk-cn.tar.gz')]
assets.extend(sorted(Path('vendor/asr').glob('ort*.mjs')))
assets.extend(sorted(Path('vendor/asr').glob('ort*.wasm')))
assets.extend(sorted(Path('models/x-asr').glob('*.onnx*')))
assets.append(Path('models/x-asr/tokens.txt'))
for folder in ['models/Xenova/opus-mt-zh-en',
               'models/client-onnx-hub/opus-mt-tc-big-zh-ja', 'licenses']:
    assets.extend(sorted(p for p in Path(folder).rglob('*') if p.is_file()
                         and p.suffix in {'.json','.onnx','.part0','.part1','.part2','.txt','.md'}))
mime = {'.wasm':'application/wasm','.js':'text/javascript','.mjs':'text/javascript',
        '.json':'application/json','.txt':'text/plain','.md':'text/plain'}
page = Path('index.html').read_text('utf-8')
page = page.replace('<link rel="stylesheet" href="style.css">',
                    '<style>'+Path('style.css').read_text('utf-8')+'</style>')
for script in ['vendor/opencc.js','vendor/vosk.js','app.js']:
    source = Path(script).read_text('utf-8').replace('</script',r'<\/script')
    pattern = rf'<script src="{re.escape(script)}(?:\?v=\d+)?"></script>'
    page, count = re.subn(pattern, lambda _: '<script>'+source+'</script>', page)
    if count != 1:
        raise ValueError(f'Expected one script tag for {script}')
start,end = page.split('<!-- embedded-assets -->')
with OUTPUT.open('wb') as out:
    out.write(start.encode())
    for path in assets:
        kind = mime.get(path.suffix,'application/octet-stream')
        out.write((f'<script type="application/octet-stream" data-file="{path.as_posix()}" '
                   f'data-mime="{kind}">').encode())
        with path.open('rb') as source:
            while block := source.read(3*1024*1024):
                out.write(base64.b64encode(block))
        out.write(b'</script>\n')
    out.write(end.encode())
print(OUTPUT, OUTPUT.stat().st_size)
