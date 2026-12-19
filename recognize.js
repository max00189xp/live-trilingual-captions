'use strict';
// X-ASR streaming Zipformer. Audio stays inside this dedicated worker.
let ort, encoder, decoder, joiner, tokens, state, paths;
let pcm, frames, lastText, lastVoice, position, processed;

// Kaldi-compatible 16 kHz log mel filterbank: 25 ms Povey window, 10 ms shift.
const window400 = Float32Array.from({length:400},(_,i)=>
  (0.5-0.5*Math.cos(2*Math.PI*i/399))**0.85);
const cos = Float64Array.from({length:256},(_,i)=>Math.cos(Math.PI*i/256));
const sin = Float64Array.from({length:256},(_,i)=>-Math.sin(Math.PI*i/256));
const reversed = Uint16Array.from({length:512},(_,i)=>{
  let n=0;
  for(let j=0;j<9;j++,i>>=1) n=n*2+(i&1);
  return n;
});
const mel = f=>1127*Math.log1p(f/700);
const filters = Array.from({length:80},()=>[]);
for(let bin=1;bin<256;bin++) {
  const freq = mel(bin*16000/512);
  const m = 81*(freq-mel(20))/(mel(8000)-mel(20));
  for(let i=Math.floor(m)-1;i<=Math.floor(m);i++) {
    if(filters[i]) filters[i].push([bin,1-Math.abs(m-i-1)]);
  }
}
const real = new Float64Array(512), imag = new Float64Array(512);
function features(samples) {
  let mean=0;
  for(let i=0;i<400;i++) mean+=samples[i];
  mean/=400;
  real.fill(0);
  imag.fill(0);
  let prev=samples[0]-mean;
  for(let i=0;i<400;i++){
    const value=samples[i]-mean;
    real[reversed[i]]=(value-0.97*prev)*window400[i];
    prev=value;
  }
  for(let half=1;half<512;half*=2){
    const stride=256/half;
    for(let start=0;start<512;start+=2*half){
      for(let i=0;i<half;i++){
        const left=start+i,right=left+half,k=i*stride;
        const re=real[right]*cos[k]-imag[right]*sin[k];
        const im=real[right]*sin[k]+imag[right]*cos[k];
        real[right]=real[left]-re;
        imag[right]=imag[left]-im;
        real[left]+=re;
        imag[left]+=im;
      }
    }
  }
  for(let k=0;k<256;k++) real[k]=real[k]**2+imag[k]**2;
  const out=new Float32Array(80);
  for(let i=0;i<80;i++){
    let sum=0;
    for(const [k,w] of filters[i]) sum+=w*real[k];
    out[i]=Math.log(Math.max(sum,1.1920929e-7));
  }
  return out;
}

async function load({base,bundle,compact}){
  const locationOf = path=>bundle ? URL.createObjectURL(bundle[path]) : new URL(path,base).href;
  const read = async name=>{
    const path='models/x-asr/'+name;
    if(bundle) return bundle[path];
    const response=await fetch(locationOf(path));
    if(!response.ok) throw Error('Missing '+name);
    return response.blob();
  };
  ort=await import(locationOf('vendor/asr/ort.wasm.min.mjs'));
  ort.env.wasm.numThreads=1;
  ort.env.wasm.wasmPaths={
    wasm:locationOf('vendor/asr/ort-wasm-simd-threaded.wasm'),
    mjs:locationOf('vendor/asr/ort-wasm-simd-threaded.mjs')
  };
  const options={executionProviders:['wasm'],graphOptimizationLevel:'all',logSeverityLevel:3};
  if(compact)Object.assign(options,{
    graphOptimizationLevel:'basic',enableMemPattern:false,enableCpuMemArena:false,
    extra:{session:{disable_prepacking:'1'}}
  });
  async function session(blob) {
    const data=blob instanceof Uint8Array ? blob : new Uint8Array(await blob.arrayBuffer());
    return ort.InferenceSession.create(data,options);
  }
  if(compact){
    const {loadWeights,readSmall}=await import('./weights.js?v=2');
    let last=-1;
    const root=locationOf('models/x-asr/');
    const graph=(file,sizes,base)=>loadWeights(ort,options,root+file,sizes,n=>{
        const progress=Math.floor(100*(base+n)/169169147);
        if(progress!==last)postMessage({type:'progress',progress});
        last=progress;
      });
    encoder=await graph('encoder.int8.onnx',[48000000,48000000,48000000,11278641],0);
    decoder=await graph('decoder.onnx',[11309084],155278641);
    joiner=await graph('joiner.int8.onnx',[2581422],166587725);
    tokens=parseTokens(await readSmall(root+'tokens.txt','text'));
  }else{
    const [a,b,c,words]=await Promise.all([
      Promise.all([0,1,2,3].map(n=>read('encoder.int8.onnx.part'+n))),
      read('decoder.onnx'),read('joiner.int8.onnx'),read('tokens.txt')
    ]);
    tokens=parseTokens(await words.text());
    decoder=await session(b);
    joiner=await session(c);
    if(bundle){
      const weights=new Uint8Array(a.reduce((sum,part)=>sum+part.length,0));
      let offset=0;
      for(const part of a){
        weights.set(part,offset);
        offset+=part.length;
      }
      encoder=await session(weights);
    }else encoder=await session(new Blob(a));
  }
  // Warm up the first encoder pass before opening the microphone.
  await reset();
  await accept(new Float32Array(5000));
  postMessage({type:'ready'});
}
function parseTokens(text){
  const list=[];
  for(const line of text.trim().split(/\r?\n/)){
    const cut=line.lastIndexOf(' ');
    list[Number(line.slice(cut+1))]=line.slice(0,cut);
  }
  return list;
}
async function predict(list){
  const pending=list.filter(p=>!p.prediction);
  if(!pending.length)return;
  const y = new ort.Tensor('int64',BigInt64Array.from(pending.flatMap(p=>p.history),BigInt),[pending.length,2]);
  const out=(await decoder.run({y})).decoder_out.data;
  pending.forEach((path,i)=>path.prediction=out.slice(i*512,i*512+512));
}
async function reset(){
  state={};
  for(const meta of encoder.inputMetadata.slice(1)) {
    const dims=meta.shape.map(d=>typeof d==='number'?d:1);
    const BufferType=meta.type==='int64'?BigInt64Array:Float32Array;
    state[meta.name]=new ort.Tensor(meta.type,new BufferType(dims.reduce((a,b)=>a*b,1)),dims);
  }
  paths=[{history:[0,0],ids:'',phrase:'',score:0,blanks:0,length:0}];
  pcm=null;
  frames=[];
  lastText='';
  position=processed=0;
  lastVoice=-100;
  await predict(paths);
}

function publish(final){
  const best=paths[0];
  const text=best.phrase.replace(/▁/g,' ').trim().replace(/\s+(?=[^a-zA-Z0-9])/g,'').replace(/([^a-zA-Z0-9])\s+/g,'$1');
  if(text && /[\p{L}\p{N}]/u.test(text) && (final || text!==lastText)){
    postMessage({type:final?'final':'partial',text});
    lastText=text;
  }
  if(final){
    paths=[{...best,ids:'',phrase:'',score:0,blanks:0,length:0}];
    lastText='';
  }
}

// Modified transducer beam search. Keep alternative character sequences,
// merging alignments that spell the same thing at different acoustic frames.
// Rescore them with new audio instead of permanently accepting the first guess.
const beam=4;
async function advance(vector){
  const n=paths.length;
  const enc=new Float32Array(n*512),dec=new Float32Array(n*512);
  for(let i=0;i<n;i++) {
    enc.set(vector,i*512);
    dec.set(paths[i].prediction,i*512);
  }
  const tensor=data=>new ort.Tensor('float32',data,[n,512]);
  const logits=(await joiner.run({encoder_out:tensor(enc),decoder_out:tensor(dec)})).logit.data;
  const candidates=new Map();
  for(let b=0;b<n;b++){
    const path=paths[b];
    const scores=logits.subarray(b*tokens.length,(b+1)*tokens.length);
    let max=-Infinity;
    for(const score of scores)if(score>max)max=score;
    let total=0;
    for(let i=0;i<scores.length;i++)if(scores[i]>max-21)total+=Math.exp(scores[i]-max);
    const offset=path.score-max-Math.log(total);
    for(let i=0;i<scores.length;i++){
      if(scores[i]<max-7 || i===1 || !tokens[i])continue;
      const blank=i===0 || tokens[i].startsWith('<');
      if(!blank && !path.phrase && (position-lastVoice>95 || !/[\p{L}\p{N}]/u.test(tokens[i])))continue;
      const ids=blank?path.ids:path.ids+','+i;
      const score=offset+scores[i];
      const prev=candidates.get(ids);
      if(prev){
        prev.score=Math.max(prev.score,score)+Math.log1p(Math.exp(-Math.abs(prev.score-score)));
        if(!blank)prev.blanks=0;
      }else{
        candidates.set(ids,blank?{...path,score,blanks:path.blanks+1}:
          {ids,score,phrase:path.phrase+tokens[i],length:path.length+1,blanks:0,history:[path.history[1],i]});
      }
    }
  }
  if(!candidates.size)return;
  // A stale blank-only path must not erase an entire spoken clause.
  const floor=paths[0].length-2;
  paths=[...candidates.values()].filter(p=>p.length>=floor).sort((a,b)=>b.score-a.score).slice(0,beam);
  const top=paths[0].score;
  paths=paths.filter(p=>p.score>top-7);
  for(const p of paths)p.score-=top;
  await predict(paths);
  const best=paths[0];
  if(!best.phrase)return;
  const count=best.phrase.replace(/▁/g,'').length;
  // Keep short pauses and clauses provisional, including sentence punctuation.
  if(best.blanks>=33 || (count>=32 && (best.blanks>=8 || /[，。！？；,;!?]$/.test(best.phrase))) || count>=72) publish(true);
}

async function decode(){
  // 16 new frames (160 ms) and 13 frames of lookahead. Preserve the model
  // state at caption breaks so the acoustic context crosses those breaks.
  const x=new Float32Array(29*80);
  for(let i=0;i<29;i++) x.set(frames[i],i*80);
  frames.splice(0,16);
  state.x=new ort.Tensor('float32',x,[1,29,80]);
  const result=await encoder.run(state);
  for(let j=1;j<encoder.inputNames.length;j++) state[encoder.inputNames[j]]=result[encoder.outputNames[j]];
  const vectors=result.encoder_out.data;
  for(let i=0;i<vectors.length;i+=512){
    await advance(vectors.subarray(i,i+512));
  }
  publish(false);
}

async function accept(chunk){
  if(!pcm) pcm=chunk.slice(0,120).reverse();
  const input=new Float32Array(pcm.length+chunk.length);
  input.set(pcm);
  input.set(chunk,pcm.length);
  let offset=0;
  for(;offset+400<=input.length;offset+=160){
    const frame=input.subarray(offset,offset+400);
    let energy=0;
    for(let i=0;i<400;i++)energy+=frame[i]*frame[i];
    if(energy>0.0004)lastVoice=position;
    position++;
    frames.push(features(frame));
    if(frames.length===29)await decode();
  }
  pcm=input.slice(offset);
}

// Serialize input, including the final right context, before acknowledging stop.
let queue=Promise.resolve(), failed=false;
onmessage=({data})=>{
  queue=queue.then(async()=>{
    if(failed)return;
    if(data.type==='load') await load(data);
    if(data.type==='start') await reset();
    if(data.type==='pcm'){
      await accept(data.samples);
      processed+=data.samples.length;
      postMessage({type:'processed',samples:processed});
    }
    if(data.type==='stop'){
      if(pcm) await accept(new Float32Array(16000));
      publish(true);
      postMessage({type:'stopped'});
    }
  }).catch(e=>{
    failed=true;
    postMessage({type:'error',message:e?.message || String(e)});
  });
};
