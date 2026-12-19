'use strict';
const $ = id => document.getElementById(id);
const embedded = document.querySelector('script[data-file]') !== null;
const badOrigin = location.protocol === 'file:' && !embedded;
const compact = !embedded && (/iPhone|iPad|iPod|Android|Mobile/i.test(navigator.userAgent) ||
  (navigator.platform==='MacIntel' && navigator.maxTouchPoints>1));
const traditional = OpenCC.Converter({from:'cn', to:'tw'});
const simplified = OpenCC.Converter({from:'tw', to:'cn'});
const files = {};
const blobs = {};
const rows = [];
let active, listening = false, starting = false, elapsed = 0, clock, startedAt;
let model, stream, context, recorder, recognizer, editing, speechWorker, finishSpeech;
let speechEngine='x', termText='', correctTerms=text=>text;
let samplesSent=0, speechLag=0, lastProgress=0;
let scale = 1;
const bars = Array.from({length:19}, (_,i) => {
  const bar = document.createElement('span');
  $('meter').append(bar);
  return bar;
});

function meter(level = 0) {
  bars.forEach((b,i) => {
    const peak = Math.sin(Math.PI * (i+1)/20);
    b.style.height = (5 + peak * (level ? 35 * level * (.45 + Math.random()*.55) : (i%3 + 1) * 4)) + 'px';
  });
}
meter();
function status(label) { $('state').textContent = label; }
function notice(text) { $('notice').textContent = text; }
function timer() {
  const ms = elapsed + (listening ? performance.now()-startedAt : 0);
  return [Math.floor(ms/60000),Math.floor(ms/1000)%60].map(n=>String(n).padStart(2,'0')).join(':');
}

function asset(path) {
  if (!embedded) return new URL(path, document.baseURI).href;
  if (!files[path]) {
    const el = document.querySelector('script[data-file="'+path+'"]');
    const data = el.textContent;
    const parts = [];
    for(let i=0;i<data.length;i+=1048576) {
      if (Uint8Array.fromBase64) {
        parts.push(Uint8Array.fromBase64(data.slice(i,i+1048576)));
        continue;
      }
      const text = atob(data.slice(i,i+1048576));
      const bytes = new Uint8Array(text.length);
      for(let j=0;j<bytes.length;j++) bytes[j]=text.charCodeAt(j);
      parts.push(bytes);
    }
    blobs[path] = new Blob(parts,{type:el.dataset.mime});
    files[path] = URL.createObjectURL(blobs[path]);
    el.textContent = '';
  }
  return files[path];
}

// Transfer weights directly into the worker. Large object URLs exhaust the
// browser's blob quota when all three models start in an offline tab.
function bundleFile(bundle,el){
  const path=el.dataset.file;
  if(!path.includes('.onnx')){
    asset(path);
    bundle[path]=blobs[path];
    return;
  }
  const data=el.textContent;
  if(!data)throw Error('請重新開啟離線檔以載入模型。');
  const bytes=new Uint8Array(data.length/4*3-(data.endsWith('==')?2:data.endsWith('=')?1:0));
  if(bytes.setFromBase64)bytes.setFromBase64(data);
  else for(let i=0,offset=0;i<data.length;i+=1048576){
    const chars=atob(data.slice(i,i+1048576));
    for(let j=0;j<chars.length;j++)bytes[offset++]=chars.charCodeAt(j);
  }
  bundle[path]=bytes;
  el.textContent='';
}
function transferList(bundle){
  return Object.values(bundle).filter(x=>x instanceof Uint8Array).map(x=>x.buffer);
}

function newRow() {
  const row = {index:rows.length, time:timer(), zh:'', en:'', ja:'', raw:'', rev:0, edit:0, settled:false};
  rows.push(row);
  return row;
}
// Retain whole lines at utterance boundaries. Cutting at a character count
// would change wrapping, especially for proportional fonts and English.
function visibleTail(box, content) {
  const node = content.firstChild;
  if (!node || content.offsetHeight <= box.clientHeight) return content.textContent;
  const top = box.getBoundingClientRect().top;
  const range = document.createRange();
  let lo = 0, hi = node.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    range.setStart(node,mid);
    range.setEnd(node,mid+1);
    const rect = range.getBoundingClientRect();
    if (rect.top + rect.height/2 < top) lo = mid+1;
    else hi = mid;
  }
  return node.data.slice(lo).trimStart();
}

// Each track owns a decorative walker outside its text node. The caption
// history, exported text and visibleTail's character offsets stay unchanged.
const characters={zh:'竈門炭治郎', en:'我妻善逸', ja:'竈門禰豆子'};
function captionWalker(box,content,reduced){
  const walker=document.createElement('span');
  walker.className='walker';
  walker.setAttribute('aria-hidden','true');
  walker.style.setProperty('--portrait','url("'+asset('動圖/'+characters[box.id]+'.webp')+'")');
  const figure=document.createElement('span');
  figure.className='figure';
  for(const part of ['rear','front','torso']){
    const layer=document.createElement('span');
    layer.className=part;
    figure.append(layer);
  }
  walker.append(figure);
  const range=document.createRange();
  let move,mask,rest,previousRow=-1,previousX=0;
  function stop(){
    clearTimeout(rest);
    walker.classList.remove('walking');
  }
  function follow(text,instant){
    const length=text.trimEnd().length;
    walker.hidden=!length;
    if(!length){
      move?.cancel();
      mask?.cancel();
      previousRow=-1;
      return stop();
    }
    const bounds=box.getBoundingClientRect();
    const lineHeight=bounds.height/2;
    const priorX=move?.playState==='running' ?
      walker.getBoundingClientRect().left-bounds.left : previousX;
    move?.cancel();
    mask?.cancel();
    // Range measures the actual last glyph, including punctuation, variable
    // width English, and lines that have rolled above the two-line viewport.
    range.setStart(content.firstChild,length-1);
    range.setEnd(content.firstChild,length);
    const last=range.getBoundingClientRect();
    const line=last.top+last.height/2<bounds.top+lineHeight?0:1;
    const x=Math.max(0,Math.min(last.right-bounds.left,bounds.width-walker.getBoundingClientRect().width));
    const y=line*lineHeight;
    const top=Math.max(0,bounds.top+y-content.getBoundingClientRect().top);
    const row=Math.round(top/lineHeight);
    const position=at=>'translate('+at+'px,'+y+'px)';
    walker.style.transform=position(x);
    // A wrap starts at the new left margin. Never slide backwards over text
    // when a correction shortens a sentence or a resize reflows the lines.
    const start=row>previousRow ? 0 : priorX;
    previousRow=row;
    previousX=x;
    if(instant || reduced.matches || !walker.animate || x<=start+0.5)return stop();
    const clip=at=>'polygon(0 0,100% 0,100% '+top+'px,'+at+'px '+top+'px,'+at+'px 100%,0 100%)';
    const duration=Math.min(320,65+215*(x-start)/bounds.width);
    // Reveal only the advancing part of the final line under the character.
    mask=content.animate([{clipPath:clip(start)},{clipPath:clip(x+2)}],duration);
    move=walker.animate([{transform:position(start)},{transform:position(x)}],duration);
    walker.classList.add('walking');
    clearTimeout(rest);
    rest=setTimeout(stop,duration+220);
  }
  return {walker,follow};
}

function captionTrack(lang) {
  const box = $(lang);
  const content = document.createElement('span');
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  const {walker,follow}=captionWalker(box,content,reduced);
  const segmenter = new Intl.Segmenter(lang,{granularity:'grapheme'});
  let current = -1, prefix = '', shown = '', frame;
  function paint(value,instant=false) {
    shown = value;
    const text = prefix && value ? prefix+' '+value : prefix || value;
    if (!content.parentNode) box.replaceChildren(content,walker);
    content.textContent = text || (lanes[lang]?.failed ? '翻譯載入失敗' : '…');
    follow(text,instant);
  }
  function rebuild() {
    if (current < 0) return;
    cancelAnimationFrame(frame);
    prefix = rows.slice(0,current).map(row=>row[lang]).filter(Boolean).join(' ');
    if (prefix) {
      content.textContent = prefix;
      prefix = visibleTail(box,content);
    }
    paint(rows[current][lang],true);
  }
  function draw(row, animate) {
    if (row.index < current) return rebuild();
    cancelAnimationFrame(frame);
    if (row.index > current) {
      if (current >= 0) {
        paint(rows[current][lang],true);
        prefix = visibleTail(box,content);
      }
      current = row.index;
      shown = '';
    }
    const target = row[lang];
    // Reveal small batches promptly. Replacements and manual edits take
    // effect immediately, without replaying the part already displayed.
    if (!animate || reduced.matches || !target.startsWith(shown)) return paint(target);
    const next = [...segmenter.segment(target.slice(shown.length))].map(s=>s.segment);
    if (next.length < 2) return paint(target);
    const begin = performance.now();
    const delay = Math.min(32,150/next.length);
    const start = shown;
    function reveal() {
      const count = 1+Math.floor((performance.now()-begin)/delay);
      paint(start+next.slice(0,count).join(''));
      if (count < next.length) frame = requestAnimationFrame(reveal);
    }
    reveal();
  }
  new ResizeObserver(rebuild).observe(box);
  return {draw,rebuild};
}
const tracks = Object.fromEntries(['zh','en','ja'].map(lang=>[lang,captionTrack(lang)]));
function render(row, lang, animate = false) {
  tracks[lang].draw(row,animate);
  if ($('log').open) showHistory();
}

// Use a single, serialized CPU runtime for both translations on phones and
// tablets. The desktop and embedded builds retain their parallel workers.
// Mic start, manual corrections and retries can overlap. Serialize all heavy
// initializations, even across the separate speech and translation workers.
let mobileLoad=Promise.resolve();
function serializeLoad(load){
  const next=mobileLoad.then(load);
  mobileLoad=next.catch(()=>{});
  return next;
}
let mobileWorker;
const clients=new Map();
function mobileClient(lang){
  if(!mobileWorker){
    mobileWorker=new Worker(asset('mobile.js?v=2'));
    mobileWorker.onmessage=e=>clients.get(e.data.lang)?.onmessage(e);
    mobileWorker.onerror=e=>{
      mobileWorker?.terminate();
      mobileWorker=null;
      for(const client of [...clients.values()])client.onerror(e);
    };
  }
  const client={
    postMessage:data=>mobileWorker.postMessage({lang,text:data.text}),
    terminate:()=>{
      clients.delete(lang);
      if(!clients.size){
        mobileWorker?.terminate();
        mobileWorker=null;
      }
    }
  };
  clients.set(lang,client);
  return client;
}

// Coalesce changes for the same utterance. Keep completed lines in the queue.
// Older provisional translations can be shown while the next one runs, but
// corrections have their own generation and invalidate all older results.
function lane(lang, model) {
  const pending = new Map();
  let worker, ready, job, finishLoad;
  let lastRun=0, retry, loadTimer;
  const api = {
    failed:false,
    progress:0,
    get ready() { return !!ready; },
    start() {
      if (worker || finishLoad || badOrigin) return;
      api.failed = false;
      api.progress = 0;
      if(compact){
        const loaded=new Promise(resolve=>{finishLoad=resolve;});
        serializeLoad(()=>{
          heartbeat();
          initialize();
          return loaded;
        });
      }else initialize();
    },
    submit(row, text, rev) {
      if (!text) return;
      pending.set(row,{row,text,rev,edit:row.edit,source:row.zh});
      pump();
    }
  };
  function heartbeat(){
    clearTimeout(loadTimer);
    loadTimer=setTimeout(()=>mobileWorker?.onerror(Error('模型下載或啟動逾時')),180000);
  }
  function done(){
    clearTimeout(loadTimer);
    finishLoad?.();
    finishLoad=null;
  }
  function initialize(){
    try {
      const url = asset('translate.js');
      const bundle = {};
      if (embedded) {
        for (const el of document.querySelectorAll('script[data-file]')) {
          const path = el.dataset.file;
          if ((path.startsWith('vendor/') && !path.startsWith('vendor/asr/')) || path.startsWith('models/'+model+'/')) {
            bundleFile(bundle,el);
          }
        }
      }
      worker = compact ? mobileClient(lang) : new Worker(url);
      worker.onerror = fail;
      worker.onmessage = ({data}) => {
        if (data.error) return fail(data.error);
        if (data.progress!==undefined) {
          heartbeat();
          api.progress=data.progress;
          return translationStatus();
        }
        if (data.ready) {
          ready = true;
          done();
          translationStatus();
        }
        else {
          const {row, rev, edit, source} = job;
          job = null;
          // Do not publish translations of a hypothesis that has been
          // replaced. A partial result is still useful for continuations.
          if (edit === row.edit && row.zh.startsWith(source)) {
            row[lang] = data.text || '（無譯文）';
            row[lang+'Rev'] = rev;
            render(row,lang,!row.edit);
          }
        }
        pump();
      };
      worker.postMessage({model,base:document.baseURI,embedded:embedded ? bundle : null},transferList(bundle));
    } catch(e) { fail(e); }
  }
  function pump() {
    if (!ready || job || !pending.size) return;
    const key = pending.keys().next().value;
    // Prioritize microphone processing on a busy machine. While catching
    // up, merge provisional translations rather than queuing every prefix.
    clearTimeout(retry);
    const spacing=speechLag>1.5 ? 2400 : speechLag>0.55 ? 1200 : 0;
    const wait=lastRun+spacing-performance.now();
    if(wait>0 && !key.edit){
      retry=setTimeout(pump,wait);
      return;
    }
    job = pending.get(key);
    pending.delete(key);
    if (job.edit !== key.edit) { job = null; return pump(); }
    lastRun=performance.now();
    worker.postMessage({text:job.text});
  }
  function fail(err) {
    console.error('Translation worker',lang,err);
    api.failed = true;
    ready = false;
    done();
    translationStatus();
    worker?.terminate();
    worker = null;
    if (job) {
      if (!pending.has(job.row)) pending.set(job.row, job);
      job = null;
    }
    const description=String(err?.message||err);
    const name=lang==='en'?'英文':'日文';
    const problem=/memory|allocat|array buffer/i.test(description) ? '可用記憶體不足，請停止聆聽並在「辨識設定」切換輕量模型後重試。' :
      /下載|fetch|network|HTTP|Load failed/i.test(description) ? '模型下載中斷，請確認網路再重試。' :
      /WebAssembly|SIMD|unsupported/i.test(description) ? '瀏覽器無法啟動運算引擎，請更新瀏覽器或系統。' :
      '翻譯引擎未能完成，請重試。';
    notice(name+problem);
    $('retry').hidden=false;
    if (rows.length) render(rows.at(-1),lang);
  }
  return api;
}
const lanes = {en:lane('en','Xenova/opus-mt-zh-en'),ja:lane('ja','client-onnx-hub/opus-mt-tc-big-zh-ja')};
function translationStatus() {
  const waiting = ['ja','en'].filter(key=>!lanes[key].ready && !lanes[key].failed);
  const current=waiting.find(key=>clients.has(key)) || waiting[0];
  const progress=lanes[current]?.progress;
  $('loading').textContent = waiting.length ? (compact ?
    '正在準備'+(current==='ja'?'日文':'英文')+'翻譯 · '+(progress===100?'啟動中…':progress+'%') :
    '正在準備翻譯模型（'+(2-waiting.length)+'/2）…') : '';
}
function prepareTranslation() {
  if(!$('retry').hidden)notice('');
  $('retry').hidden=true;
  lanes.ja.start();
  lanes.en.start();
  translationStatus();
}
$('retry').onclick=prepareTranslation;
function update(row, text, manual = false) {
  if (!text || (text === row.zh && !manual)) return;
  if (manual) {
    row.edit++;
    row.en = row.ja = '';
  }
  row.zh = text;
  row.rev++;
  render(row,'zh',!manual && !row.settled);
  for (const lang of ['en','ja']) {
    if (manual || !$(lang).firstChild) tracks[lang].draw(row,false);
  }
  const source = simplified(text);
  lanes.en.submit(row, source, row.rev);
  lanes.ja.submit(row, source, row.rev);
}

const speechKey='listen-translate:recognition-v1';
function termRules(text) {
  const pairs=new Map();
  for(const line of text.split(/\r?\n/)){
    if(!line.trim())continue;
    const [from,to,...rest]=line.split(/[=＝]/).map(s=>s.trim());
    if(!from || !to || rest.length)throw Error('請每行填一組「誤聽的詞=正確寫法」。');
    pairs.set(traditional(from),to);
  }
  if(!pairs.size)return value=>value;
  // Match literal phrases only, longest first. Do not recursively replace.
  const names=[...pairs.keys()].sort((a,b)=>b.length-a.length);
  const pattern=new RegExp(names.map(name=>name.replace(/[.*+?^${}()|[\]\\]/g,'\\$&')).join('|'),'gu');
  return value=>value.replace(pattern,match=>pairs.get(match));
}
try {
  const saved=JSON.parse(localStorage.getItem(speechKey));
  if(saved){
    correctTerms=termRules(saved.terms);
    termText=saved.terms;
    speechEngine=saved.model==='vosk'?'vosk':'x';
    $('remember').checked=true;
  }
} catch { /* Local preferences are optional on file URLs. */ }
let rememberSpeech=$('remember').checked;
$('settings').onclick=()=>{
  $('engine').value=speechEngine;
  $('engine').disabled=!!(starting || recognizer || $('listen').disabled);
  $('terms').value=termText;
  $('remember').checked=rememberSpeech;
  $('speechError').textContent='';
  $('speech').showModal();
};
$('speechForm').onsubmit=e=>{
  e.preventDefault();
  const terms=$('terms').value.trim();
  try { correctTerms=termRules(terms); }
  catch(err){ $('speechError').textContent=err.message;return; }
  termText=terms;
  if(!$('engine').disabled && speechEngine!==$('engine').value) {
    speechEngine=$('engine').value;
    // Mobile needs the old heap back before starting the next engine.
    if(compact){
      speechWorker?.terminate();
      speechWorker=null;
      model?.terminate();
      model=null;
    }
    status('待機中');
  }
  rememberSpeech=$('remember').checked;
  try {
    if(rememberSpeech)localStorage.setItem(speechKey,JSON.stringify({terms,model:speechEngine}));
    else localStorage.removeItem(speechKey);
  }catch{ if(rememberSpeech)notice('無法儲存設定，這次開啟期間仍會套用。'); }
  if(active) applySpeech(active);
  $('speech').close();
};
function applySpeech(row){
  const fix=row.fix;
  update(row,fix ? fix.text+correctTerms(row.raw.slice(fix.length)) : correctTerms(row.raw));
}
function received(text, final) {
  const cleaned=text.replace(/\[unk\]/g,'').trim();
  const raw = traditional(speechEngine==='vosk' ? cleaned.replace(/\s+/g,'') : cleaned);
  if (raw) {
    active ||= newRow();
    active.raw = raw;
    applySpeech(active);
    if (speechEngine==='vosk' && !final && raw.length >= 38 && !active.flushing) {
      active.flushing = true;
      recognizer.retrieveFinalResult();
    }
  }
  if (final && active) {
    active.settled = true;
    active = null;
  }
}

function edit(row) {
  editing = {row, original:row?.zh || '', length:row?.raw.length || 0};
  $('input').value = editing.original;
  $('editor').showModal();
  $('input').focus();
}
$('correct').onclick = () => edit(rows.at(-1));
$('editForm').onsubmit = e => {
  e.preventDefault();
  const text = traditional($('input').value.trim());
  if (!text) return $('input').focus();
  const row = editing.row || newRow();
  if (!editing.row) row.settled = true;
  if (!row.settled) row.fix = {length:editing.length, text};
  $('editor').close();
  prepareTranslation();
  update(row,text + correctTerms(row.raw.slice(editing.length)),true);
};

async function loadStreamingModel() {
  if(speechWorker)return;
  const bundle={};
  if(embedded){
    for(const el of document.querySelectorAll('script[data-file]')){
      const path=el.dataset.file;
      if(path.startsWith('models/x-asr/') || path.startsWith('vendor/asr/')){
        bundleFile(bundle,el);
      }
    }
  }
  const w=new Worker(asset(compact?'recognize.js?v=2':'recognize.js'));
  await new Promise((resolve,reject)=>{
    let timer;
    function heartbeat(){
      clearTimeout(timer);
      timer=setTimeout(()=>fail('模型載入逾時'),180000);
    }
    heartbeat();
    function fail(message){
      clearTimeout(timer);
      w.terminate();
      speechWorker=null;
      console.error('X-ASR',message);
      const msg='X-ASR 無法執行，請確認記憶體與網路，或從「辨識設定」改用 Vosk。';
      if(listening)stop();
      finishSpeech?.();
      notice(msg);
      reject(Error(msg));
    }
    w.onerror=e=>fail(e.message);
    w.onmessage=({data})=>{
      if(data.type==='error')return fail(data.message);
      if(data.type==='progress'){
        heartbeat();
        status(data.progress===100?'啟動語音模型':'載入語音 '+data.progress+'%');
        return;
      }
      if(data.type==='ready'){
        clearTimeout(timer);
        speechWorker=w;
        resolve();
      }else if(data.type==='processed'){
        lastProgress=performance.now();
        speechLag=Math.max(0,(samplesSent-data.samples)/16000);
      }else if(data.type==='stopped'){
        speechLag=0;
        finishSpeech?.();
      }else if(recognizer===w){
        received(data.text,data.type==='final');
      }
    };
    w.postMessage({type:'load',base:document.baseURI,compact,bundle:embedded?bundle:null},transferList(bundle));
  });
}
async function getModel() {
  if(speechEngine==='x')return loadStreamingModel();
  if (model?.ready) return;
  const path = 'models/vosk-cn.tar.gz';
  const url = asset(path);
  const m = new Vosk.Model(embedded ? blobs[path] : url,-1);
  await new Promise((resolve,reject)=>{
    const timeout = setTimeout(()=>reject(Error('語音模型載入逾時')),180000);
    m.on('load',msg=>{
      clearTimeout(timeout);
      if (msg.result) resolve();
      else reject(Error('語音模型無法載入'));
    });
    m.on('error',msg=>{
      clearTimeout(timeout);
      console.error('Vosk', msg.error);
      if (!m.ready) reject(Error('語音模型無法載入'));
      else if (listening) { stop(); notice('語音辨識中斷，請重新開始。'); }
    });
  });
  model = m;
}

// Batch about 64 ms of mono PCM per message. The worklet never plays audio.
const captureCode = `class Capture extends AudioWorkletProcessor {
  constructor(){
    super();
    this.buffer = new Float32Array(1024);
    this.pos = 0;
    this.port.onmessage = () => {
      if (this.pos) this.port.postMessage(this.buffer.slice(0,this.pos));
      this.port.postMessage(null);
    };
  }
  process(inputs) {
    const input = inputs[0][0];
    if (input) for (const sample of input) {
      this.buffer[this.pos++] = sample;
      if (this.pos === this.buffer.length) {
        this.port.postMessage(this.buffer,[this.buffer.buffer]);
        this.buffer = new Float32Array(1024);
        this.pos = 0;
      }
    }
    return true;
  }
}
registerProcessor('capture',Capture);`;

async function start() {
  if (starting) return;
  starting = true;
  notice('');
  document.body.classList.add('busy');
  $('listen').disabled = true;
  status('準備麥克風');
  try {
    if (!navigator.mediaDevices?.getUserMedia) throw Error('請使用支援麥克風的 HTTPS 或離線頁面');
    context = new AudioContext({sampleRate:16000});
    await context.resume();
    status('載入語音模型');
    const loading = compact ? serializeLoad(getModel) : getModel();
    if(!compact)prepareTranslation();
    await loading;
    if(compact)prepareTranslation();
    await context.audioWorklet.addModule('data:text/javascript;charset=utf-8,'+encodeURIComponent(captureCode));
    status('等待授權');
    stream = await navigator.mediaDevices.getUserMedia({audio:{channelCount:1,echoCancellation:true,noiseSuppression:true}});
    if (!stream.active) throw Error('麥克風已中斷');
    if(speechEngine==='x'){
      recognizer=speechWorker;
      samplesSent=speechLag=0;
      recognizer.postMessage({type:'start'});
    }else{
      recognizer = new model.KaldiRecognizer(context.sampleRate);
      recognizer.on('partialresult',m=>received(m.result.partial,false));
      recognizer.on('result',m=>received(m.result.text,true));
    }
    recorder = new AudioWorkletNode(context,'capture');
    recorder.port.onmessage = ({data})=>{
      if (!data) return;
      let energy = 0;
      for (const sample of data) energy += sample*sample;
      meter(Math.min(1,Math.sqrt(energy/data.length)*14));
      if(speechEngine==='x'){
        samplesSent+=data.length;
        recognizer.postMessage({type:'pcm',samples:data},[data.buffer]);
      }
      else recognizer.acceptWaveformFloat(data,context.sampleRate);
    };
    context.createMediaStreamSource(stream).connect(recorder).connect(context.destination);
    stream.getAudioTracks()[0].onended = ()=>{ if (listening) stop(); };
    startedAt = performance.now();
    listening = true;
    clock = setInterval(()=>$('timer').textContent = timer(),250);
    document.body.classList.add('live');
    status('聆聽中');
    $('listen').querySelector('span').textContent = '停止聆聽';
    $('listen').querySelector('use').setAttribute('href','#stop');
    if (!rows.length) $('zh').dataset.hint = '正在聆聽，請說中文…';
  } catch (e) {
    console.error(e);
    release();
    status('尚未啟動');
    notice(({NotAllowedError:'請允許麥克風權限，再按一次「開始聆聽」。',NotFoundError:'找不到麥克風，請檢查裝置。',NotReadableError:'麥克風無法使用，請檢查是否被其他程式占用。'})[e.name] || e.message || '無法啟動，請使用最新版 Chrome 或 Edge。');
  } finally {
    starting = false;
    $('listen').disabled = false;
    document.body.classList.remove('busy');
  }
}
function release() {
  stream?.getTracks().forEach(track=>track.stop());
  recorder?.disconnect();
  recorder?.port.close();
  recognizer?.remove?.();
  context?.close();
  speechLag=0;
  stream = recorder = recognizer = context = null;
}
async function stop() {
  if (!listening) return;
  $('listen').disabled = true;
  clearInterval(clock);
  elapsed += performance.now()-startedAt;
  listening = false;
  status('整理字幕');
  stream.getTracks().forEach(track=>track.stop());
  await new Promise(resolve=>{
    recorder.port.addEventListener('message', e=>{ if (!e.data) resolve(); });
    recorder.port.postMessage('flush');
    setTimeout(resolve,250);
  });
  await new Promise(resolve=>{
    if(speechEngine==='x'){
      if(!speechWorker)return resolve();
      lastProgress=performance.now();
      const timer=setInterval(()=>{
        if(performance.now()-lastProgress<20000)return;
        clearInterval(timer);
        speechWorker?.terminate();
        speechWorker=null;
        notice('辨識無回應，已保留目前字幕。請重新開啟頁面或切換為輕量模型。');
        resolve();
      },1000);
      finishSpeech=()=>{clearInterval(timer);resolve();};
      speechWorker.postMessage({type:'stop'});
      return;
    }
    recognizer.on('result',resolve);
    recognizer.retrieveFinalResult();
    setTimeout(resolve,6000);
  });
  finishSpeech=null;
  received('',true);
  release();
  meter();
  status('已停止');
  document.body.classList.remove('live');
  $('listen').querySelector('span').textContent = '開始聆聽';
  $('listen').querySelector('use').setAttribute('href','#mic');
  $('listen').disabled = false;
  $('zh').dataset.hint = '按下「開始聆聽」後，請說中文。';
}

$('listen').onclick = ()=>listening ? stop() : start();
function showHistory() {
  const list = $('entries');
  const scroll = list.scrollTop;
  list.replaceChildren();
  if (!rows.length) list.textContent = '尚無字幕紀錄';
  for (const row of [...rows].reverse()) {
    const section = document.createElement('section');
    const button = document.createElement('button');
    button.textContent = row.time+'　'+row.zh;
    button.onclick = ()=>edit(row);
    section.append(button);
    for (const lang of ['en','ja']) {
      const p = document.createElement('p');
      p.lang = lang;
      p.textContent = row[lang] || '…';
      section.append(p);
    }
    list.append(section);
  }
  list.scrollTop = scroll;
  $('save').disabled = !rows.length;
}
$('save').onclick = ()=>{
  const text = rows.map(r=>[r.time,r.zh,r.en,r.ja].join('\r\n')).join('\r\n\r\n');
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob(['\ufeff',text],{type:'text/plain;charset=utf-8'}));
  a.download = '聽譯字幕.txt';
  a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),5000);
};
$('records').onclick = ()=>{ showHistory(); $('log').showModal(); };
$('help').onclick = ()=>$('guide').showModal();
for (const btn of document.querySelectorAll('[data-close]')) btn.onclick = ()=>btn.closest('dialog').close();
$('screen').onclick = ()=> document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen();
$('screen').hidden = !document.fullscreenEnabled;
document.addEventListener('fullscreenchange',()=>{
  $('screen').querySelector('span').textContent = document.fullscreenElement ? '退出全螢幕' : '全螢幕';
});
function resize(step) {
  scale = Math.max(.65,Math.min(2.3,scale+step));
  $('zoom').value = Math.round(scale*100)+'%';
  document.documentElement.style.setProperty('--scale',scale);
}
$('smaller').onclick = ()=>resize(-.15);
$('larger').onclick = ()=>resize(.15);
if (badOrigin) {
  $('listen').disabled = $('correct').disabled = true;
  notice('請直接開啟同資料夾中的「聽譯.offline.html」，或按照 README 啟動本機網站。');
} else if (embedded) {
  // Start preparing local models before the user needs the microphone.
  $('listen').disabled = true;
  status('載入語音模型');
  document.body.classList.add('busy');
  setTimeout(async ()=>{
    try {
      const loading = getModel();
      prepareTranslation();
      await loading;
      status('已就緒');
    } catch {
      status('尚未啟動');
      notice('模型初始化失敗，請按「開始聆聽」重試。');
    } finally {
      $('listen').disabled = false;
      document.body.classList.remove('busy');
    }
  },50);
}
