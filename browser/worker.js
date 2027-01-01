importScripts('pitch.js', 'pyodide.js');

async function boot() {
  const [py, archive] = await Promise.all([loadPyodide(), fetch('score.zip')]);
  py.unpackArchive(await archive.arrayBuffer(), 'zip');
  const render = py.runPython('from adapter import render\nrender');
  self.onmessage = ({data}) => {
    try {
      const notes = detectNotes(data.samples);
      const result = render(JSON.stringify(notes), data.lyrics);
      try {
        const files = result.toJs({dict_converter: Object.fromEntries});
        postMessage({files});
      } finally {
        result.destroy();
      }
    } catch (error) {
      console.error(error);
      const reason = error.message.match(/ValueError: ([^\n]+)/);
      postMessage({error: reason?.[1] || '楽譜を作成できませんでした。歌詞や音源を確認してください。'});
    }
  };
  postMessage({ready: true});
}
boot().catch(error => {
  console.error(error);
  postMessage({failed: true});
});
