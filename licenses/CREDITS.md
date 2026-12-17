# Third-party credits

* X-ASR Chinese-English streaming Zipformer transducer with punctuation by the
  X-ASR authors, Apache 2.0. https://github.com/Gilgamesh-J/X-ASR
  INT8 ONNX export by the k2-fsa/sherpa-onnx project from
  https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models
  Archive: sherpa-onnx-x-asr-160ms-streaming-zipformer-transducer-zh-en-punct-int8-2026-06-05.tar.bz2
  SHA-256: 8a6fca056e1a342546edd78be4d50274e2c01898e7b8ae8fc336f6410319c399
  We split the encoder into four parts without changing its weights.
  See X-ASR-README.md and apache-2.0.txt.
* ONNX Runtime Web 1.22.0 by Microsoft, MIT, in vendor/asr.
  https://github.com/microsoft/onnxruntime/tree/v1.22.0
  See onnxruntime.txt and onnx-notices.txt.

* Vosk API and vosk-model-small-cn-0.22 by Alpha Cephei, Apache 2.0.
  https://alphacephei.com/vosk/models/vosk-model-small-cn-0.22.zip
  The original ZIP is repacked as a gzipped tar archive with a model/ prefix.
* vosk-browser 0.0.8 by Ciaran O'Reilly and contributors, Apache 2.0.
  https://github.com/ccoreilly/vosk-browser
  Both builds adapt URL resolution and turn off persistent model caching.
  See vosk-notice.txt for Kaldi and other third-party notices.
* opencc-js 1.4.2, MIT and Apache 2.0 data. https://github.com/nk2028/opencc-js
* Transformers.js 3.8.1 by Hugging Face, Apache 2.0, with ONNX Runtime Web
  from Microsoft, MIT. https://github.com/huggingface/transformers.js
  https://github.com/microsoft/onnxruntime
* OPUS-MT Chinese to English by the University of Helsinki NLP group,
  https://huggingface.co/Helsinki-NLP/opus-mt-zh-en
  Creative Commons Attribution 4.0 International
  https://creativecommons.org/licenses/by/4.0/
  ONNX conversion and quantization by Xenova, distributed unchanged from
  https://huggingface.co/Xenova/opus-mt-zh-en/tree/39d480d52a9ea3065a1f117adfe4dbc55de10e6f
* OPUS-MT Chinese to Japanese by the University of Helsinki NLP group,
  https://huggingface.co/Helsinki-NLP/opus-mt-tc-big-zh-ja
  Creative Commons Attribution 4.0 International
  https://creativecommons.org/licenses/by/4.0/
  ONNX conversion and quantization by client-onnx-hub. We split the model into
  parts for distribution and losslessly reassemble them in the browser.
  The source tokenizer is rebuilt from source.spm using prepare_tokenizer.py.
  https://huggingface.co/client-onnx-hub/opus-mt-tc-big-zh-ja/tree/11dcf8c75b518ed925b8cf31b52c88071cf43c5c

OPUS-MT reference: Jörg Tiedemann and Santhosh Thottingal (2020).
OPUS-MT – Building open translation services for the World.
https://aclanthology.org/2020.eamt-1.61/

License texts and notices are bundled in the licenses/ directory and the portable page.
