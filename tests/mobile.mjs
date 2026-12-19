// Run from the project root with Node 24. No downloads or microphone required.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import {Readable} from 'node:stream';
import * as ort from '../vendor/asr/ort.wasm.min.mjs';

ort.env.wasm.wasmBinary=fs.readFileSync('vendor/asr/ort-wasm-simd-threaded.wasm');
globalThis.self=globalThis;
globalThis.location=new URL('../mobile.js',import.meta.url);

// Interrupt two different Japanese files at a non-tensor boundary. One
// server supports resumption and one ignores Range and sends a full body.
const attempts=new Map();
globalThis.fetch=async (path,{headers={}}={})=>{
  assert.match(path,/^\.\/models\//);
  let start=0,end,status=200;
  const responseHeaders={};
  if(path.endsWith('.part1')){
    const count=1+(attempts.get(path)||0);
    attempts.set(path,count);
    if(count===1)end=7654321;
    else{
      assert.equal(count,2);
      assert.equal(headers.Range,'bytes=7654322-');
      if(path.includes('decoder')){
        start=7654322;
        status=206;
        const size=fs.statSync(path).size;
        responseHeaders['Content-Range']='bytes '+start+'-'+(size-1)+'/'+size;
      }
    }
  }
  const stream=fs.createReadStream(path,{start,end});
  return new Response(Readable.toWeb(stream),{status,headers:responseHeaders});
};

await import('../mobile.js');
function request(lang,text){
  return new Promise((resolve,reject)=>{
    let last=-1;
    globalThis.postMessage=msg=>{
      assert.equal(msg.lang,lang);
      if(msg.error)return reject(Error(msg.error));
      if(msg.progress!==undefined){
        assert(msg.progress>last && msg.progress<=100);
        last=msg.progress;
      }else if(msg.ready){
        assert.equal(last,100);
        resolve();
      }else resolve(msg.text);
    };
    self.onmessage({data:{lang,text}});
  });
}

await request('ja');
assert.deepEqual([...attempts.values()],[2,2]);
await request('en');
for(const [text,ja,en] of [
  ['大家好，欢迎来到台湾。',/台湾/,/Taiwan/],
  ['今天我要去银行存钱。',/銀行.*貯金/,/bank.*deposit/]
]){
  assert.match(await request('ja',text),ja);
  assert.match(await request('en',text),en);
}
console.log('Mobile model loading, resumption, progress and translation passed.');
