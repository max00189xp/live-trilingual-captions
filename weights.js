// Mobile worker loader for the bundled ONNX files. Keep the graph small and
// give ORT the large initializers as external data. This avoids allocating
// another full serialized model in the WebAssembly heap during session creation.
const pause = ms => new Promise(resolve=>setTimeout(resolve,ms));

export async function readSmall(url,format){
  for(let attempt=0;attempt<3;attempt++){
    const controller=new AbortController();
    const timeout=setTimeout(()=>controller.abort(),45000);
    try{
      const response=await fetch(url,{signal:controller.signal,cache:attempt?'reload':'default'});
      if(!response.ok)throw Error('HTTP '+response.status);
      return await response[format]();
    }catch(error){
      if(attempt===2)throw Error('下載失敗 '+url.split('/').pop()+' ('+error.message+')');
    }finally{clearTimeout(timeout);}
    await pause(500*(attempt+1));
  }
}

// Retry a stalled body as well as a failed request. Servers without Range
// support can replay the prefix, which we discard without buffering it.
async function* part(url,size,report) {
  let received=0;
  for(let attempt=0;attempt<3;attempt++){
    const controller=new AbortController();
    let timeout,reader;
    function watch(){
      clearTimeout(timeout);
      timeout=setTimeout(()=>controller.abort(),45000);
    }
    try {
      watch();
      const response=await fetch(url,{
        signal:controller.signal, cache:attempt?'reload':'default',
        headers:received?{Range:'bytes='+received+'-'}:{}
      });
      if(!response.ok)throw Error('HTTP '+response.status);
      let skip=received;
      if(response.status===206){
        const range=response.headers.get('Content-Range');
        if(range!=='bytes '+received+'-'+(size-1)+'/'+size)throw Error('分段位置錯誤');
        skip=0;
      }
      reader=response.body?.getReader();
      for(;;){
        watch();
        const {done,value}=reader ? await reader.read() :
          {done:false,value:new Uint8Array(await response.arrayBuffer())};
        clearTimeout(timeout);
        if(done)break;
        const drop=Math.min(skip,value.length);
        skip-=drop;
        const chunk=value.subarray(drop);
        if(received+chunk.length>size)throw Error('檔案大小錯誤');
        if(chunk.length){
          received+=chunk.length;
          report(received);
          yield chunk;
        }
        if(!reader)break;
      }
      if(received!==size)throw Error('檔案不完整');
      return;
    }catch(error){
      if(attempt===2 || received===size || error instanceof RangeError)
        throw Error('下載失敗 '+url.split('/').pop()+' ('+error.message+')');
    }finally{
      clearTimeout(timeout);
      controller.abort();
      reader?.releaseLock();
    }
    await pause(500*(attempt+1));
  }
}

async function* chunks(url,sizes,report){
  let offset=0;
  for(let i=0;i<sizes.length;i++){
    const path=sizes.length===1?url:url+'.part'+i;
    yield* part(path,sizes[i],n=>report(offset+n));
    offset+=sizes[i];
  }
}

function join(parts){
  const bytes=new Uint8Array(parts.reduce((n,p)=>n+p.length,0));
  let at=0;
  for(const part of parts){
    bytes.set(part,at);
    at+=part.length;
  }
  return bytes;
}
function varint(n){
  const bytes=[];
  while(n>=128){bytes.push(128|(n&127));n>>>=7;}
  bytes.push(n);
  return bytes;
}
function field(tag,data){
  return join([[tag,...varint(data.length)],data]);
}

// Inspect individual protobuf messages without decoding the entire model.
function* fields(tensor){
  let pos=0;
  function number(){
    let n=0;
    for(let shift=0;shift<=28 && pos<tensor.length;shift+=7){
      const b=tensor[pos++];
      n+=(b&127)*2**shift;
      if(b<128)return n;
    }
    throw Error('模型權重格式錯誤');
  }
  while(pos<tensor.length){
    const start=pos,tag=number();
    let payload=pos;
    switch(tag&7){
      case 0: number();break;
      case 1: pos+=8;break;
      case 2: {const length=number();payload=pos;pos+=length;break;}
      case 5: pos+=4;break;
      default:throw Error('模型權重格式錯誤');
    }
    if(pos>tensor.length)throw Error('模型權重不完整');
    yield {tag,data:tensor.subarray(payload,pos),raw:tensor.subarray(start,pos)};
  }
}

const encode=s=>new TextEncoder().encode(s);
const stringField=(tag,s)=>field(tag,encode(s));
function externalTensor(tensor,externalData){
  const entries=[...fields(tensor)];
  const raw=entries.find(f=>f.tag===74); // TensorProto.raw_data
  if(!raw)return tensor;
  const path='w'+externalData.length;
  externalData.push({path,data:raw.data});
  const entry=(key,value)=>field(106,join([stringField(10,key),stringField(18,value)]));
  // Replace any explicit data_location=DEFAULT too.
  const keep=entries.filter(f=>f.tag!==74 && f.tag!==112).map(f=>f.raw);
  return join([...keep,entry('location',path),entry('offset','0'),
    entry('length',String(raw.data.length)),[112,1]]);
}

// The bundled English decoder (opset 11) expands its entire 65,001 x 512
// embedding table to float for each token. Project 1,383 vocabulary rows
// per iteration with the same scale, zero point, dot products and bias.
function projection(){
  const node=(op,inputs,output,attrs=[])=>field(10,join([
    ...inputs.map(s=>stringField(10,s)),stringField(18,output),stringField(34,op),...attrs
  ]));
  const constant=(name,values,scalar=false)=>{
    const tensor=join([scalar?[]:[8,values.length],[16,7],...values.map(n=>[56,...varint(n)])]);
    return node('Constant',[],name,[field(42,join([stringField(10,'value'),field(42,tensor),[160,1,4]]))]);
  };
  const info=(tag,name,type,dims=[])=>{
    const shape=join(dims.map(n=>field(10,[8,...varint(n)])));
    const tensor=join([[8,type],field(18,shape)]);
    return field(tag,join([stringField(10,name),field(18,field(10,tensor))]));
  };
  const w='model.shared.weight_merged_0';
  const hidden='/model/decoder/layers.5/final_layer_norm/Add_1_output_0';
  const body=join([
    node('Identity',['more'],'continue'),
    node('Mul',['iteration','width'],'begin'),
    node('Add',['begin','width'],'end'),
    node('Slice',[w+'_quantized','begin','end'],'rows'),
    node('Transpose',['rows'],'columns'),
    node('DequantizeLinear',['columns',w+'_scale',w+'_zero_point'],'block'),
    node('MatMul',[hidden,'block'],'scores'),
    stringField(18,'projection'),info(90,'iteration',7),info(90,'more',9),
    info(98,'continue',9),info(98,'scores',1,[1,1,1383])
  ]);
  const attr=field(42,join([stringField(10,'body'),field(50,body),[160,1,5]]));
  return join([
    constant('count',[47],true),constant('width',[1383]),
    node('Loop',['count',''],'blocks',[attr]),
    constant('full_shape',[1,1,65001]),
    node('Reshape',['blocks','full_shape'],'/lm_head/MatMul_output_0')
  ]);
}

export function compactEnglish(node){
  const decode=new TextDecoder();
  const items=[...fields(node)];
  if(decode.decode(items.find(f=>f.tag===34)?.data)!=='If')return node;
  function branch(graph){
    const entries=[...fields(graph)];
    const outputs=entries.map(f=>f.tag===10 ?
      decode.decode([...fields(f.data)].find(x=>x.tag===18)?.data) : '');
    const i=outputs.indexOf('model.shared.weight_transposed_quantized');
    if(i<0 || outputs[i+1]!=='model.shared.weight_transposed' || outputs[i+2]!=='/lm_head/MatMul_output_0')
      return graph;
    const parts=entries.map(f=>f.raw);
    parts.splice(i,3,projection());
    return join(parts);
  }
  // Both the first-token and cached branches use the same projection.
  return join(items.map(f=>f.tag!==42?f.raw:field(42,join([...fields(f.data)].map(
    a=>a.tag===50?field(50,branch(a.data)):a.raw
  )))));
}

async function unpack(stream,total,rewriteNode){
  let chunk=new Uint8Array(0),offset=0;
  const externalData=[];
  async function read(n){
    if(n>total-offset || n>34*1024*1024)throw Error('模型資料長度錯誤');
    const data=new Uint8Array(n);
    for(let i=0;i<n;){
      if(!chunk.length){
        const next=await stream.next();
        if(next.done)throw Error('模型下載不完整');
        chunk=next.value;
      }
      const count=Math.min(chunk.length,n-i);
      data.set(chunk.subarray(0,count),i);
      chunk=chunk.subarray(count);
      i+=count;
    }
    offset+=n;
    return data;
  }
  async function number(){
    let n=0;
    for(let shift=0;shift<=28;shift+=7){
      const b=(await read(1))[0];
      n+=(b&127)*2**shift;
      if(b<128)return n;
    }
    throw Error('模型資料格式錯誤');
  }
  async function message(end,graph){
    const parts=[];
    while(offset<end){
      const tag=await number();
      parts.push(varint(tag));
      if((tag&7)===0){parts.push(varint(await number()));continue;}
      if((tag&7)!==2)throw Error('模型結構格式錯誤');
      const size=await number();
      if(offset+size>end)throw Error('模型結構不完整');
      let data;
      if(!graph && tag===58)data=await message(offset+size,true);
      else {
        data=await read(size);
        if(graph && tag===42 && size>=16384)data=externalTensor(data,externalData);
        if(graph && tag===10 && rewriteNode)data=rewriteNode(data);
      }
      parts.push(varint(data.length),data);
    }
    return join(parts);
  }
  const model=await message(total,false);
  if(!(await stream.next()).done)throw Error('模型資料過長');
  return {model,externalData};
}

export async function loadWeights(ort,options,url,sizes,report,rewriteNode){
  const total=sizes.reduce((a,b)=>a+b,0);
  const stream=chunks(url,sizes,report);
  try{
    const {model,externalData}=await unpack(stream,total,rewriteNode);
    try{
      return await ort.InferenceSession.create(model,{...options,externalData});
    }finally{
      // The bundled WASM backend unmounts external data before create resolves.
      // Release the staging buffers before downloading the next graph.
      for(const {data} of externalData)data.buffer.transfer?.(0);
      externalData.length=0;
    }
  }finally{
    await stream.return();
  }
}
