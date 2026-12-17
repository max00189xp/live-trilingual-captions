'use strict';
// One CPU-only WebAssembly runtime for both directions. No Blob assembly or
// parallel decoding sessions during initialization on memory-limited devices.
const specs = {
  ja: {repo:'client-onnx-hub/opus-mt-tc-big-zh-ja', heads:16, start:32000, eos:2,
    decoder:[60000000,60000000,48365284], encoder:[60000000,49777905]},
  en: {repo:'Xenova/opus-mt-zh-en', heads:8, start:65000, eos:0,
    decoder:[60212804], encoder:[52899742]}
};
let ort;
const models = {};
const options = {
  executionProviders:['wasm'],graphOptimizationLevel:'basic',
  enableCpuMemArena:false,enableMemPattern:false,logSeverityLevel:3,
  extra:{session:{disable_prepacking:'1'}}
};

async function download(url) {
  for(let attempt=0;attempt<2;attempt++){
    try {
      const r=await fetch(url,{cache:attempt?'reload':'default'});
      if(!r.ok)throw Error('HTTP '+r.status);
      return r;
    }catch(e){
      if(attempt)throw Error('下載失敗 '+url.split('/').pop()+' ('+e.message+')');
    }
  }
}
async function initializeGraph(root,name,sizes) {
  // Request only one file at a time and copy its chunks directly into the
  // final model buffer. This also works if the server compresses the reply.
  const buffer=new Uint8Array(sizes.reduce((a,b)=>a+b,0));
  let offset=0;
  for(let i=0;i<sizes.length;i++){
    const path=root+'onnx/'+name+'_quantized.onnx'+(sizes.length===1?'':'.part'+i);
    const start=offset;
    const response=await download(path);
    if(response.body?.getReader){
      const reader=response.body.getReader();
      try{
        for(;;){
          const {done,value}=await reader.read();
          if(done)break;
          buffer.set(value,offset);
          offset+=value.length;
        }
      }catch{ throw Error('下載中斷 '+name+' '+(i+1)); }
      finally{reader.releaseLock();}
    }else{
      const data=new Uint8Array(await response.arrayBuffer());
      buffer.set(data,offset);
      offset+=data.length;
    }
    if(offset-start!==sizes[i])throw Error('下載不完整 '+name+' '+(i+1));
  }
  return ort.InferenceSession.create(buffer,options);
}

// SentencePiece unigram segmentation using the same vocabulary and scores as
// the desktop models. Only keep token strings, IDs and scores in memory.
function tokenizer(vocabulary,eos) {
  const ids=new Map(), scores=new Float32Array(vocabulary.length);
  let longest=1;
  vocabulary.forEach(([piece,score],id)=>{
    ids.set(piece,id);
    scores[id]=score;
    longest=Math.max(longest,piece.length);
  });
  return text=>{
    const source='▁'+text.normalize('NFKC').trim().replace(/\s+/g,'▁');
    const n=source.length;
    const best=new Float64Array(n+1).fill(-Infinity);
    const prev=new Int32Array(n+1),piece=new Int32Array(n+1);
    best[0]=0;
    for(let i=0;i<n;i++){
      if(best[i]===-Infinity)continue;
      const size=source.codePointAt(i)>65535?2:1;
      for(let j=i+size;j<=Math.min(n,i+longest);j++){
        const id=ids.get(source.slice(i,j));
        if(id===undefined && j!==i+size)continue;
        const value=best[i]+(id===undefined?-100:scores[id]);
        if(value>best[j]){
          best[j]=value;
          prev[j]=i;
          piece[j]=id??ids.get('<unk>');
        }
      }
    }
    const out=[eos];
    for(let i=n;i>0;i=prev[i])out.push(piece[i]);
    return out.reverse();
  };
}
async function vocabulary(path) {
  return (await (await download(path)).json()).model.vocab;
}
async function load(lang){
  if(!ort){
    ort=await import('./vendor/asr/ort.wasm.min.mjs');
    ort.env.wasm.numThreads=1;
    ort.env.wasm.wasmPaths=new URL('vendor/asr/',self.location.href).href;
  }
  const spec=specs[lang];
  const root='./models/'+spec.repo+'/';
  const graph={...spec};
  try {
    // Start with the largest graph and reuse its temporary WASM space.
    graph.decoder=await initializeGraph(root,'decoder_model_merged',spec.decoder);
    graph.encoder=await initializeGraph(root,'encoder_model',spec.encoder);
    const source=await vocabulary(root+(lang==='ja'?'source.json':'tokenizer.json'));
    graph.encode=tokenizer(source,spec.eos);
    const target=lang==='ja'?await vocabulary(root+'tokenizer.json'):source;
    graph.words=target.map(entry=>entry[0]);
    models[lang]=graph;
  }catch(e){
    await graph.decoder?.release?.();
    await graph.encoder?.release?.();
    throw e;
  }
}
function ids(data){
  return new ort.Tensor('int64',BigInt64Array.from(data,BigInt),[1,data.length]);
}
async function translate(lang,text){
  const {encoder,decoder,heads,encode,words,start,eos}=models[lang];
  const input=encode(text);
  const mask=ids(input.map(()=>1));
  const encoded=await encoder.run({input_ids:ids(input),attention_mask:mask});
  const empty=new ort.Tensor('float32',new Float32Array(0),[1,heads,0,64]);
  const feed={encoder_hidden_states:encoded.last_hidden_state,encoder_attention_mask:mask};
  const keys=decoder.inputNames.filter(name=>name.startsWith('past_key_values.'));
  for(const key of keys)feed[key]=empty;
  const output=[];
  let last=start;
  for(let step=0;step<Math.min(192,14+text.length*3);step++){
    feed.input_ids=ids([last]);
    feed.use_cache_branch=new ort.Tensor('bool',new Uint8Array([step?1:0]),[1]);
    const result=await decoder.run(feed);
    const scores=result.logits.data;
    scores[start]=-Infinity;
    if(step>=4){
      for(let i=0;i<=step-4;i++){
        if(output[i]===output[step-3] && output[i+1]===output[step-2] && output[i+2]===output[step-1]){
          scores[output[i+3]]=-Infinity;
        }
      }
    }
    last=0;
    for(let i=1;i<scores.length;i++)if(scores[i]>scores[last])last=i;
    if(last===eos)break;
    output.push(last);
    for(const key of keys){
      if(step && key.includes('.encoder.'))continue;
      feed[key]=result[key.replace('past_key_values.','present.')];
    }
  }
  return output.map(id=>words[id]).join('').replace(/▁/g,' ').replace(/<unk>/g,'').replace(/ +([,.?!])/g,'$1').trim();
}
let jobs=Promise.resolve();
self.onmessage=({data:{lang,text}})=>{
  jobs=jobs.then(async()=>{
    if(text===undefined){
      if(!models[lang])await load(lang);
      postMessage({lang,ready:true});
    }else postMessage({lang,text:await translate(lang,text)});
  }).catch(error=>postMessage({lang,error:error.message||String(error)}));
};
