"""Adapt the bundled vosk-browser 0.0.8 worker to run without IndexedDB."""
import base64
from pathlib import Path

path = Path(__file__).parent / 'vendor' / 'vosk.js'
prefix, marker, tail = path.read_bytes().partition(b"var WorkerFactory = createBase64WorkerFactory('")
encoded, quote, suffix = tail.partition(b"'")
worker = base64.b64decode(encoded)
for old, new in [
    (b'const storagePath = "/vosk";', b'const storagePath = "/vosk"; if (modelUrl instanceof Blob) modelUrl = URL.createObjectURL(modelUrl);'),
    (b'this.Vosk.FS.mount(this.Vosk.IDBFS, {}, storagePath);', b'// Keep model in memory.'),
    (b'return this.Vosk.syncFilesystem(true);', b'return;'),
    (b'return this.Vosk.syncFilesystem(false);', b'return;'),
    (b'new URL(modelUrl, location.href.replace(/^blob:/, ""))', b'new URL(modelUrl)'),
]:
    if worker.count(old) != 1:
        raise SystemExit('Expected original vosk-browser 0.0.8. Already adapted?')
    worker = worker.replace(old, new)
path.write_bytes(b'// Modified for offline file URLs and in-memory model storage. See adapt_vosk.py.\n'
                 + prefix + marker + base64.b64encode(worker) + quote + suffix)
