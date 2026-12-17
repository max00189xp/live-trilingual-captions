"""Export the source SentencePiece vocabulary for the two-vocabulary zh-ja model."""
import io
import json
import struct
from pathlib import Path

folder = Path(__file__).parent / 'models/client-onnx-hub/opus-mt-tc-big-zh-ja'

def varint(stream):
    result = 0
    for shift in range(0, 64, 7):
        byte = stream.read(1)[0]
        result |= (byte & 127) << shift
        if byte < 128:
            return result
    raise ValueError('Invalid protobuf varint')

def piece(stream):
    body = io.BytesIO(stream.read(varint(stream)))
    assert body.read(1) == b'\x0a'
    token = body.read(varint(body)).decode()
    assert body.read(1) == b'\x15'
    return [token, struct.unpack('<f', body.read(4))[0]]

vocab = []
with (folder / 'source.spm').open('rb') as stream:
    while stream.read(1) == b'\x0a':
        vocab.append(piece(stream))
assert len(vocab) == 32000
vocab.append(['<pad>', 0])
spec = json.loads((folder / 'tokenizer.json').read_text('utf-8'))
spec['model']['vocab'] = vocab
(folder / 'source.json').write_text(json.dumps(spec, ensure_ascii=False, separators=(',', ':')), 'utf-8')
