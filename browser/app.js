const get = id => document.getElementById(id);
const file = get('audioFile'), lyrics = get('lyrics'), run = get('run');
const statusLine = get('status'), result = get('result'), downloads = get('downloads');
const audio = document.querySelector('audio'), canvas = document.querySelector('canvas');
const ctx = canvas.getContext('2d');
let slots = [], urls = [], animation;
function localURL(blob) {
  const url = URL.createObjectURL(blob);
  urls.push(url);
  return url;
}
function clearResult() {
  get('voice').pause();
  get('voice').removeAttribute('src');
  get('voice').load();
  audio.pause();
  audio.removeAttribute('src');
  audio.load();
  slots = [];
  urls.forEach(url => URL.revokeObjectURL(url));
  urls = [];
  downloads.replaceChildren();
  result.hidden = true;
  get('stem').hidden = true;
  get('transcript').textContent = '';
  canvas.hidden = true;
  get('summary').textContent = '';
}
const fast = get('fast');
const split = get('split'), auto = get('auto'), prepare = get('prepare');
const settings = get('settings'), controls = get('controls');
function ready(message) {
  settings.disabled = controls.disabled = false;
  run.disabled = !file.files.length;
  statusLine.textContent = message;
}
let fileId = 0;
file.onchange = () => {
  fileId++;
  worker.postMessage({reset:true});
  clearResult();
  ready('');
};
lyrics.oninput = () => { clearResult(); ready(''); };
const game = get('game'), forget = get('forget');
game.onchange = () => {
  forget.disabled = !game.files.length;
  worker.postMessage({reset:true});
  configure();
};
forget.onclick = () => {
  game.value = '';
  game.onchange();
};
const ctc = get('ctc');
ctc.onchange = () => {
  get('clearCtc').disabled = !ctc.files.length;
  worker.postMessage({reset:true});
  configure();
};
get('clearCtc').onclick = () => {
  ctc.value = '';
  ctc.onchange();
};
const asr = get('asr');
asr.onchange = configure;
const refine = get('refine');
refine.onchange = configure;
function configure() {
  get('asrOption').hidden = !auto.checked;
  get('smallHelp').hidden = !auto.checked || asr.value !== 'small';
  get('chibiHelp').hidden = !auto.checked || asr.value !== 'chibi';
  refine.disabled = !auto.checked || asr.value !== 'small' || !split.checked || !fast.checked || !ctc.files.length;
  get('refineOption').hidden = refine.disabled;
  get('alignment').hidden = !auto.checked;
  fast.disabled = !split.checked;
  clearResult();
  controls.disabled = true;
  settings.disabled = false;
  prepare.hidden = false;
  statusLine.textContent = '設定を選び、解析の準備をしてください。';
}
split.onchange = auto.onchange = configure;
fast.onchange = configure;
const parallel = get('parallel');
const parallelAvailable = self.crossOriginIsolated && navigator.hardwareConcurrency >= 12;
get('parallelOption').hidden = !parallelAvailable;
let worker, bootFailed = false, retryPrepare = false;
function startWorker() {
  // ONNX Runtime sets up its WASM thread pool once per worker.
  worker?.terminate();
  bootFailed = false;
  get('parallelHelp').hidden = !parallelAvailable;
  settings.disabled = controls.disabled = true;
  clearResult();
  statusLine.textContent = '起動中…';
  worker = new Worker(parallelAvailable && parallel.checked ? 'worker.js?parallel=1' : 'worker.js');
  worker.onerror = () => {
    bootFailed = true;
    retryPrepare = false;
    configure();
    statusLine.textContent = '起動に失敗しました。接続を確認し、もう一度準備してください。';
  };
  worker.onmessage = receive;
}
parallel.onchange = startWorker;
startWorker();
prepare.onclick = () => {
  if (bootFailed) {
    retryPrepare = true;
    return startWorker();
  }
  settings.disabled = true;
  statusLine.textContent = '準備中…';
  worker.postMessage({prepare:true, fast:fast.checked, asr:!refine.disabled && refine.checked ? 'hybrid' : asr.value, ctc:auto.checked && ctc.files[0], models:Array.from(game.files), split:split.checked, auto:auto.checked});
};

// A mono 16 kHz preview of the same separated audio passed to speech recognition.
function wav(samples) {
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);
  function tag(offset, text) {
    for (let i=0; i<text.length; i++) view.setUint8(offset+i, text.charCodeAt(i));
  }
  tag(0,'RIFF');
  view.setUint32(4,buffer.byteLength-8,true);
  tag(8,'WAVEfmt ');
  view.setUint32(16,16,true);
  view.setUint16(20,1,true);
  view.setUint16(22,1,true);
  view.setUint32(24,16000,true);
  view.setUint32(28,32000,true);
  view.setUint16(32,2,true);
  view.setUint16(34,16,true);
  tag(36,'data');
  view.setUint32(40,samples.length*2,true);
  for (let i=0; i<samples.length; i++) {
    view.setInt16(44+i*2, Math.max(-1, Math.min(1, samples[i])) * 32767,true);
  }
  return new Blob([buffer], {type:'audio/wav'});
}
function download(url, filename, label) {
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  a.textContent = label;
  downloads.append(a);
}

function receive({data}) {
  if (data.failed) return worker.onerror();
  if (data.booted) {
    if (!retryPrepare) return configure();
    retryPrepare = false;
    return prepare.onclick();
  }
  if (data.progress) {
    statusLine.textContent = data.progress;
    return;
  }
  if (data.retry) {
    configure();
    statusLine.textContent = data.modelError ? 'GAME の4ファイルを確認するか、標準に戻してください。' : 'モデルを読み込めません。接続を確認して再試行してください。';
    return;
  }
  if (data.ready) {
    prepare.hidden = true;
    return ready('準備できました。音源を選んでください。');
  }
  if (data.error) return ready(data.error);
  // Preserve each completed stage even if pitch tracking finds no notes.
  if (result.hidden) {
    result.hidden = false;
    audio.src = localURL(file.files[0]);
  }
  if (data.vocals) {
    const url = localURL(wav(data.vocals));
    get('voice').src = url;
    get('stem').hidden = false;
    download(url, 'vocals.wav', 'ボーカル WAV');
    return;
  }
  if (data.transcript) {
    if (data.transcript.length) {
      get('transcript').textContent = data.transcript.map(line => line.text + '\n' + line.kana).join('\n\n');
      const text = data.transcript.map(line => line.text).join('\n');
      download(localURL(new Blob([text], {type:'text/plain'})), 'lyrics.txt', '認識歌詞 TXT');
    }
    return;
  }
  const score = JSON.parse(new TextDecoder().decode(data.files.json)).score;
  slots = score.synthesis_plan;
  for (const [ext, name] of Object.entries({json:'Score JSON', mid:'MIDI', musicxml:'MusicXML', srt:'SRT', lrc:'LRC'})) {
    download(localURL(new Blob([data.files[ext]])), 'score.' + ext, name);
  }
  canvas.hidden = false;
  const placeholder = !lyrics.value.trim() && !data.hasReading;
  const detector = {'browser-swiftf0':'SwiftF0', 'browser-game':'GAME'}[data.detector] || 'YIN';
  get('summary').textContent = slots.length + ' 音 · ' + detector +
    (data.verified ? ' · 歌詞を' + data.verified + '区間再確認' : '') +
    (data.aligned ? ' · カナ時刻推定' : '') + (data.reused ? ' · 分離音を再利用' : '') + (placeholder ? ' · 仮歌詞「ラ」' : '');
  draw();
  if (data.skippedTiming) ready('カナの時刻を推定できなかったため、歌詞の区間で割り当てました。');
  else ready(placeholder && auto.checked ? '読みを取得できなかったため仮歌詞を使いました。' : '解析が完了しました');
  result.scrollIntoView({block:'nearest'});
}
run.onclick = async () => {
  clearResult();
  const source = file.files[0];
  if (source.size > 64000000) return ready('64 MB以内の音源を選んでください。');
  controls.disabled = settings.disabled = true;
  statusLine.textContent = '音源を読み込み中…';
  try {
    const rate = split.checked || auto.checked || game.files.length ? 44100 : 8000;
    const decoder = new OfflineAudioContext(1, 1, rate);
    const buffer = await decoder.decodeAudioData(await source.arrayBuffer());
    if (buffer.duration > 360) return ready('6分以内の音源を選んでください。');
    const count = split.checked ? Math.min(2,buffer.numberOfChannels) : 1;
    // The decoded buffer is disposable. Transfer its channels directly
    // for mono/stereo input and only allocate a mix when reducing channels.
    const channels = Array.from({length:count}, (_, i) => {
      if (buffer.numberOfChannels === count) return buffer.getChannelData(i);
      const output = new Float32Array(buffer.length);
      const scale = Math.ceil((buffer.numberOfChannels - i) / count);
      for (let ch = i; ch < buffer.numberOfChannels; ch += count) {
        const channel = buffer.getChannelData(ch);
        for (let j = 0; j < output.length; j++) output[j] += channel[j] / scale;
      }
      return output;
    });
    statusLine.textContent = '端末のCPUで解析中…';
    const job = {
      fileId, split:split.checked, fast:fast.checked, auto:auto.checked, lyrics:lyrics.value,
    };
    const send = inputs => worker.postMessage({...job, channels:inputs}, inputs.map(c => c.buffer));
    try {
      send(channels);
    } catch (error) {
      // Some implementations may retain ownership of AudioBuffer storage.
      if (error.name !== 'DataCloneError') throw error;
      send(channels.map(c => c.slice()));
    }
  } catch {
    ready('音源を読み込めません。WAVなど再生可能なファイルを選んでください。');
  }
};
function draw() {
  cancelAnimationFrame(animation);
  if (!slots.length) return;
  const now = audio.currentTime;
  const visible = slots.filter(s => s.end_sec >= now - 2 && s.start_sec < now + 6);
  const pitches = visible.map(s => s.midi_pitch);
  const low = pitches.length ? Math.min(...pitches) : 60;
  const high = pitches.length ? Math.max(...pitches) : 72;
  const step = Math.min(30, 260 / Math.max(1, high - low));
  const y = pitch => 175 - step * (pitch - (low + high) / 2);
  const x = time => (time - now + 2) * 150;
  ctx.clearRect(0,0,1200,350);
  ctx.font = '23px system-ui';
  for (let p = low - 6; p <= high + 6; p++) {
    ctx.fillStyle = '#255052';
    ctx.fillRect(0,y(p),1200,1);
    if (p % 12 === 0) {
      ctx.fillStyle = '#a2c5be';
      ctx.fillText('C' + (p/12-1),8,y(p)+8);
    }
  }
  for (const s of visible) {
    const active = s.start_sec <= now && now < s.end_sec;
    ctx.fillStyle = active ? '#ffdc81' : '#66d9c6';
    const width = Math.max(3, x(s.end_sec) - x(s.start_sec) - 2);
    ctx.fillRect(x(s.start_sec),y(s.midi_pitch)-7,width,14);
    ctx.fillText(s.kana,x(s.start_sec),y(s.midi_pitch)-12,width);
  }
  ctx.fillStyle = '#ffdc81';
  ctx.fillRect(300,0,2,350);
  if (!audio.paused) animation = requestAnimationFrame(draw);
}
audio.onplay = audio.onpause = audio.onseeked = draw;
