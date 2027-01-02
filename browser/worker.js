importScripts('pitch.js', 'pyodide.js');

async function boot() {
  const [py, archive] = await Promise.all([loadPyodide(), fetch('score.zip')]);
  py.unpackArchive(await archive.arrayBuffer(), 'zip');
  const render = py.runPython('from adapter import render\nrender');
  let inference, cache, useGame = false;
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
          await inference.prepare(split, auto, data.models);
          useGame = selected;
        }
        postMessage({ready:true});
      } catch (error) {
        console.error(error);
        postMessage({retry:true, modelError:error.game});
      }
      return;
    }
    try {
      let lines = [], reused = false, melody;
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
        if (auto && !lyrics.trim()) {
          cache.lines ??= await inference.recognize(cache.voice);
          postMessage({transcript:cache.lines});
          lines = cache.lines.filter(line => line.kana);
        }
        cache.melody ??= await inference.melody(cache.voice, detectNotes, cache.original);
        cache.original = undefined;
        melody = cache.melody;
      } else {
        cache = undefined;
        melody = {source:'browser-yin', notes:detectNotes(channels[0])};
      }
      postMessage({progress:'楽譜を作成中…'});
      const result = render(JSON.stringify(melody.notes), lyrics, JSON.stringify(lines),
                            split, melody.source);
      try {
        const files = result.toJs({dict_converter: Object.fromEntries});
        postMessage({files, hasReading:lines.length > 0, detector:melody.source, reused:reused && split});
      } finally {
        result.destroy();
      }
    } catch (error) {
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
