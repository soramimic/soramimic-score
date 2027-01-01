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
  audio.pause();
  audio.removeAttribute('src');
  audio.load();
  slots = [];
  urls.forEach(url => URL.revokeObjectURL(url));
  urls = [];
  downloads.replaceChildren();
  result.hidden = true;
}
function ready(message) {
  file.disabled = lyrics.disabled = false;
  run.disabled = !file.files.length;
  statusLine.textContent = message;
}
file.onchange = lyrics.oninput = () => { clearResult(); ready(''); };
lyrics.disabled = true;
const worker = new Worker('worker.js');
worker.onerror = () => { statusLine.textContent = '起動に失敗しました。ページを再読み込みしてください。'; };
worker.onmessage = ({data}) => {
  if (data.failed) return worker.onerror();
  if (data.ready) return ready('準備できました。音源を選んでください。');
  if (data.error) return ready(data.error);
  const score = JSON.parse(new TextDecoder().decode(data.files.json)).score;
  slots = score.synthesis_plan;
  for (const [ext, name] of Object.entries({json:'Score JSON', mid:'MIDI', musicxml:'MusicXML', srt:'SRT', lrc:'LRC'})) {
    const a = document.createElement('a');
    a.href = localURL(new Blob([data.files[ext]]));
    a.download = 'score.' + ext;
    a.textContent = name;
    downloads.append(a);
  }
  audio.src = localURL(file.files[0]);
  get('summary').textContent = slots.length + ' 音' + (lyrics.value.trim() ? '' : ' · 仮歌詞「ラ」');
  result.hidden = false;
  draw();
  ready('解析が完了しました');
  result.scrollIntoView({block:'nearest'});
};
run.onclick = async () => {
  clearResult();
  const source = file.files[0];
  if (source.size > 50000000) return ready('50 MB以内の音源を選んでください。');
  run.disabled = file.disabled = lyrics.disabled = true;
  statusLine.textContent = '音源を読み込み中…';
  try {
    const decoder = new OfflineAudioContext(1, 1, 8000);
    const buffer = await decoder.decodeAudioData(await source.arrayBuffer());
    if (buffer.duration > 300) return ready('5分以内の音源を選んでください。');
    const samples = new Float32Array(buffer.length);
    for (let ch = 0; ch < buffer.numberOfChannels; ch++) {
      const channel = buffer.getChannelData(ch);
      for (let i = 0; i < samples.length; i++) samples[i] += channel[i] / buffer.numberOfChannels;
    }
    statusLine.textContent = '端末のCPUで解析中…';
    worker.postMessage({samples, lyrics:lyrics.value}, [samples.buffer]);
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
