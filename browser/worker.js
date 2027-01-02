importScripts('pitch.js', 'pyodide.js');

async function boot() {
  const [py, archive] = await Promise.all([loadPyodide(), fetch('score.zip')]);
  py.unpackArchive(await archive.arrayBuffer(), 'zip');
  const render = py.runPython('from adapter import render\nrender');
  let inference, cache, ctc, useGame = false, asr = 'base';
  self.onmessage = async ({data}) => {
    const {split, auto, channels, lyrics} = data;
    if (data.reset) {
      cache = undefined;
      return;
    }
    if (data.prepare) {
      try {
        const selected = Boolean(data.models?.length);
        if (selected || useGame || split || auto) {
          inference ??= await import('./inference.js');
          if (auto && !self.kuromoji) importScripts('kuromoji.js');
          await inference.prepare(split, auto, data.models, data.asr, data.fast);
          if (auto && asr !== data.asr) {
            asr = data.asr;
            if (cache) {
              delete cache.lines;
              delete cache.times;
            }
          }
          useGame = selected;
          ctc = data.ctc;
        }
        postMessage({ready:true});
      } catch (error) {
        console.error(error);
        postMessage({retry:true, modelError:error.game});
      }
      return;
    }
    try {
      let lines = [], reused = false, melody, times = null;
      if (split || auto || useGame) {
        // Only the most recent input is kept in memory. Transcript and
        // melody remain independent of the user's manually supplied kana.
        const key = JSON.stringify([data.fileId, split, split && data.fast]);
        reused = cache?.key === key;
        if (!reused) {
          cache = undefined;
          const {voice, original} = await inference.vocals(channels, split, data.fast);
          cache = {key, voice, original};
        }
        if (split) {
          const vocals = cache.voice.slice();
          postMessage({vocals}, [vocals.buffer]);
        }
        cache.melody ??= await inference.melody(cache.voice, detectNotes, cache.original);
        cache.original = undefined;
        melody = cache.melody;
        if (auto && !lyrics.trim()) {
          if (asr === 'hybrid' && !cache.lines) {
            Object.assign(cache, await inference.verifyLyrics(cache.voice, ctc));
          }
          cache.lines ??= await inference.recognize(cache.voice);
          postMessage({transcript:cache.lines});
          lines = cache.lines.filter(line => line.kana);
          if (ctc && lines.length) {
            if (cache.times === undefined) {
              cache.times = await inference.align(ctc, cache.voice, lines.map(l => l.alignmentKana ?? l.kana).join(''));
            }
            times = cache.times;
          }
        }
      } else {
        cache = undefined;
        melody = {source:'browser-yin', notes:detectNotes(channels[0])};
      }
      postMessage({progress:'楽譜を作成中…'});
      const checkPitch = split && times && melody.source === 'browser-game';
      const result = render(JSON.stringify(melody.notes), lyrics, JSON.stringify(lines),
                            split, melody.source, JSON.stringify(times),
                            asr === 'hybrid' && !cache?.verified ? 'small' : asr,
                            checkPitch ? inference.splitPitch.bind(null, cache.voice) : undefined,
                            checkPitch ? (rows, rate) =>
                              inference.phrasePitches(cache.voice, rows.toJs(), rate) : undefined);
      try {
        const files = result.toJs({dict_converter: Object.fromEntries});
        postMessage({files, hasReading:lines.length > 0, detector:melody.source, reused:reused && split,
                     verified:times && cache.verified, aligned:!!times,
                     skippedTiming:!!ctc && lines.length > 0 && !times});
      } finally {
        result.destroy();
      }
    } catch (error) {
      // A failed GAME stage may already have taken ownership of the PCM.
      if (cache && !cache.melody) cache = undefined;
      console.error(error);
      const reason = error.message.match(/ValueError: ([^\n]+)/);
      postMessage({error: reason?.[1] || '解析に失敗しました。短い音源や別の設定でお試しください。'});
    }
  };
  postMessage({booted:true});
}
boot().catch(error => {
  console.error(error);
  postMessage({failed: true});
});
