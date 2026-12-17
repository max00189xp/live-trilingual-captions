'use strict';
const $ = id => document.getElementById(id);
const embedded = document.querySelector('script[data-file]') !== null;
const badOrigin = location.protocol === 'file:' && !embedded;
const traditional = OpenCC.Converter({from:'cn', to:'tw'});
const simplified = OpenCC.Converter({from:'tw', to:'cn'});
const files = {};
const blobs = {};
const rows = [];
let active, listening = false, starting = false, elapsed = 0, clock, startedAt;
let model, stream, context, recorder, recognizer, editing;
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

function captionTrack(lang) {
  const box = $(lang);
  const content = document.createElement('span');
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  const segmenter = new Intl.Segmenter(lang,{granularity:'grapheme'});
  let current = -1, prefix = '', shown = '', frame;
  function paint(value) {
    shown = value;
    const text = prefix && value ? prefix+' '+value : prefix || value;
    if (!content.parentNode) box.replaceChildren(content);
    content.textContent = text || (lanes[lang]?.failed ? '翻譯載入失敗' : '…');
  }
  function rebuild() {
    if (current < 0) return;
    cancelAnimationFrame(frame);
    prefix = rows.slice(0,current).map(row=>row[lang]).filter(Boolean).join(' ');
    if (prefix) {
      content.textContent = prefix;
      prefix = visibleTail(box,content);
    }
    paint(rows[current][lang]);
  }
  function draw(row, animate) {
    if (row.index < current) return rebuild();
    cancelAnimationFrame(frame);
    if (row.index > current) {
      if (current >= 0) {
        paint(rows[current][lang]);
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

// Coalesce changes for the same utterance. Keep completed lines in the queue.
// Older provisional translations can be shown while the next one runs, but
// corrections have their own generation and invalidate all older results.
function lane(lang, model) {
  const pending = new Map();
  let worker, ready, job;
  const api = {
    failed:false,
    get ready() { return !!ready; },
    start() {
      if (worker || badOrigin) return;
      api.failed = false;
      try {
        const url = asset('translate.js');
        const bundle = {};
        if (embedded) {
          for (const el of document.querySelectorAll('script[data-file]')) {
            const path = el.dataset.file;
            if (path.startsWith('vendor/') || path.startsWith('models/'+model+'/')) {
              asset(path);
              bundle[path] = blobs[path];
            }
          }
        }
        worker = new Worker(url);
        worker.onerror = fail;
        worker.onmessage = ({data}) => {
          if (data.error) return fail(data.error);
          if (data.ready) {
            ready = true;
            translationStatus();
          }
          else {
            const {row, rev, edit} = job;
            job = null;
            if (edit === row.edit) {
              row[lang] = data.text || '（無譯文）';
              row[lang+'Rev'] = rev;
              render(row,lang,!row.edit);
            }
          }
          pump();
        };
        worker.postMessage({model,base:document.baseURI,embedded:embedded ? bundle : null});
      } catch(e) { fail(e); }
    },
    submit(row, text, rev) {
      if (!text) return;
      pending.set(row,{row,text,rev,edit:row.edit});
      pump();
    }
  };
  function pump() {
    if (!ready || job || !pending.size) return;
    const key = pending.keys().next().value;
    job = pending.get(key);
    pending.delete(key);
    if (job.edit !== key.edit) { job = null; return pump(); }
    worker.postMessage({text:job.text});
  }
  function fail(err) {
    console.error('Translation worker',lang,err);
    api.failed = true;
    ready = false;
    translationStatus();
    worker?.terminate();
    worker = null;
    if (job) {
      if (!pending.has(job.row)) pending.set(job.row, job);
      job = null;
    }
    notice((lang === 'en' ? '英文' : '日文')+'翻譯未能完成。請確認模型完整、記憶體足夠，再重新開啟。');
    if (rows.length) render(rows.at(-1),lang);
  }
  return api;
}
const lanes = {en:lane('en','Xenova/opus-mt-zh-en'),ja:lane('ja','client-onnx-hub/opus-mt-tc-big-zh-ja')};
function translationStatus() {
  const waiting = Object.values(lanes).filter(l=>!l.ready && !l.failed).length;
  $('loading').textContent = waiting ? '正在準備翻譯模型（'+(2-waiting)+'/2）…' : '';
}
function prepareTranslation() {
  translationStatus();
  lanes.en.start();
  lanes.ja.start();
}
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

function received(text, final) {
  const raw = traditional(text.replace(/\[unk\]/g,'').replace(/\s+/g,''));
  if (raw) {
    active ||= newRow();
    active.raw = raw;
    const fix = active.fix;
    update(active, fix ? fix.text + raw.slice(fix.length) : raw);
    if (!final && raw.length >= 38 && !active.flushing) {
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
  update(row,text + row.raw.slice(editing.length),true);
};

async function getModel() {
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
    const loading = getModel();
    prepareTranslation();
    await loading;
    await context.audioWorklet.addModule('data:text/javascript;charset=utf-8,'+encodeURIComponent(captureCode));
    status('等待授權');
    stream = await navigator.mediaDevices.getUserMedia({audio:{channelCount:1,echoCancellation:true,noiseSuppression:true}});
    if (!stream.active) throw Error('麥克風已中斷');
    recognizer = new model.KaldiRecognizer(context.sampleRate);
    recognizer.on('partialresult',m=>received(m.result.partial,false));
    recognizer.on('result',m=>received(m.result.text,true));
    recorder = new AudioWorkletNode(context,'capture');
    recorder.port.onmessage = ({data})=>{
      if (!data) return;
      recognizer.acceptWaveformFloat(data,context.sampleRate);
      let energy = 0;
      for (const sample of data) energy += sample*sample;
      meter(Math.min(1,Math.sqrt(energy/data.length)*14));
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
  recognizer?.remove();
  context?.close();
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
    recognizer.on('result',resolve);
    recognizer.retrieveFinalResult();
    setTimeout(resolve,6000);
  });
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
$('credits').onclick = async ()=>{
  $('about').showModal();
  if ($('licenses').children.length) return;
  for (const file of ['CREDITS.md','vosk-notice.txt','opencc-js.txt','opencc-third-party.md','apache-2.0.txt','transformers.txt','onnxruntime.txt','onnx-notices.txt']) {
    const details = document.createElement('details');
    const title = document.createElement('summary');
    const body = document.createElement('pre');
    title.textContent = file;
    details.append(title,body);
    $('licenses').append(details);
    try { body.textContent = await (await fetch(asset('licenses/'+file))).text(); }
    catch { body.textContent = '請參閱專案 licenses 資料夾。'; }
  }
};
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
