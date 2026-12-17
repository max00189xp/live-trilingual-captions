// Each language has a dedicated worker so recognition never waits for decoding.
let translate;
async function load({ model, base, embedded }) {
  if (embedded) {
    for (const path in embedded) if(embedded[path] instanceof Blob) embedded[path] = URL.createObjectURL(embedded[path]);
  }
  const resolve = path => embedded ? embedded[path] : new URL(path, base).href;
  // Only request bundled assets. Reassemble the Japanese weights in memory
  // because a single file would exceed the GitHub limit.
  const read = self.fetch.bind(self);
  self.fetch = async input => {
    const url = typeof input === 'string' ? input : input.url || input.href;
    if (url.startsWith('blob:')) return read(url);
    const path = embedded ? url.replace(/^\/+/, '') : url;
    if (embedded && path.endsWith('.onnx')){
      const parts=[];
      if (embedded[path])parts.push(embedded[path]);
      else for(let i=0;embedded[path+'.part'+i];i++)parts.push(embedded[path+'.part'+i]);
      if(!parts.length)throw Error('Missing weights for '+path);
      const size=parts.reduce((sum,p)=>sum+p.byteLength,0);
      const stream=new ReadableStream({start(controller) {
        for(const part of parts)controller.enqueue(part);
        controller.close();
      }});
      return new Response(stream,{headers:{'Content-Length':String(size)}});
    }
    if (path.includes('/opus-mt-tc-big-zh-ja/') && path.endsWith('.onnx')) {
      const count = path.includes('encoder_model') ? 2 : 3;
      const parts = await Promise.all(Array.from({length:count},async (_,i)=>{
        const name = path+'.part'+i;
        const part = await read(name);
        if (!part.ok) throw Error('Missing model segment '+i);
        return part.blob();
      }));
      const modelFile = new Blob(parts);
      return new Response(modelFile,{headers:{'Content-Length':String(modelFile.size)}});
    }
    if (!embedded && url.startsWith(new URL('.',base).href)) return read(url);
    if (embedded?.[path]) return read(embedded[path]);
    return new Response(null, {status:404});
  };
  const { env, pipeline, MarianTokenizer } = await import(resolve('vendor/transformers.min.js'));
  env.allowRemoteModels = false;
  env.allowLocalModels = true;
  env.localModelPath = embedded ? '/models/' : resolve('models/');
  env.useBrowserCache = false;
  const wasm = env.backends.onnx.wasm;
  wasm.numThreads = 1;
  wasm.proxy = false;
  wasm.wasmPaths = {
    wasm: resolve('vendor/ort-wasm-simd-threaded.jsep.wasm'),
    mjs: resolve('vendor/ort-wasm-simd-threaded.jsep.mjs')
  };
  translate = await pipeline('translation', model, {
    device: 'wasm', dtype:'q8', local_files_only:true
  });
  if(embedded)for(const path in embedded)if(path.includes('.onnx'))delete embedded[path];
  // This model uses different token IDs for Chinese and Japanese.
  // tokenizer.json contains the target vocabulary. Encode with source.spm.
  if (model.endsWith('zh-ja')) {
    const loadJSON = async file => (await fetch(resolve('models/'+model+'/'+file))).json();
    const source = new MarianTokenizer(await loadJSON('source.json'),await loadJSON('tokenizer_config.json'));
    const target = translate.tokenizer;
    source.batch_decode = target.batch_decode.bind(target);
    translate.tokenizer = source;
  }
  postMessage({ready:true});
}

self.onmessage = async ({data}) => {
  try {
    if (data.model) return await load(data);
    const [{translation_text}] = await translate(data.text.normalize('NFKC'), {
      num_beams:1, max_new_tokens:Math.min(192, 14 + data.text.length * 3),
      no_repeat_ngram_size:4
    });
    postMessage({text:translation_text.trim()});
  } catch (e) {
    postMessage({error:e?.message || String(e)});
  }
};
