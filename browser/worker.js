importScripts('pitch.js', 'pyodide.js');

async function boot() {
  const [py, archive] = await Promise.all([loadPyodide(), fetch('score.zip')]);
  py.unpackArchive(await archive.arrayBuffer(), 'zip');
  const render = py.runPython('from adapter import render\nrender');
  let inference;
  self.onmessage = async ({data}) => {
    const {split, auto, channels, lyrics} = data;
    if (data.prepare) {
      try {
        if (split || auto) {
          inference ??= await import('./inference.js');
          if (auto && !self.kuromoji) importScripts('kuromoji.js');
          await inference.prepare(split, auto);
        }
        postMessage({ready:true});
      } catch (error) {
        console.error(error);
        postMessage({retry:true});
      }
      return;
    }
    try {
      const {samples, lines} = split || auto
        ? await inference.analyze(channels, split, auto, data.fast)
        : {samples:channels[0], lines:[]};
      postMessage({progress:'楽譜を作成中…'});
      const notes = detectNotes(samples);
      const result = render(JSON.stringify(notes), lyrics, JSON.stringify(lines), split);
      try {
        const files = result.toJs({dict_converter: Object.fromEntries});
        postMessage({files, hasReading:lines.length > 0});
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
