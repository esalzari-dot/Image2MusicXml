// Worker con Python: esegue lo stesso codice della versione per computer.
import { loadPyodide } from "./lib/pyodide/pyodide.mjs";

let python, engine;
let buffer = new SharedArrayBuffer(1 << 20);
const signal = new Int32Array(new SharedArrayBuffer(8)); // [stato, byte della risposta]
const DONE = 1, TOO_BIG = 2, FAILED = 3;

// Python è sincrono, il motore no: questo worker si ferma finché il motore non ha scritto la risposta.
function ask(message, transfer = []) {
  Atomics.store(signal, 0, 0);
  engine.postMessage({ ...message, signal, buffer }, transfer);
  Atomics.wait(signal, 0, 0);
  const state = Atomics.load(signal, 0), size = Atomics.load(signal, 1);
  if (state === TOO_BIG) {
    buffer = new SharedArrayBuffer(Math.ceil(size * 1.1));
    return ask({ operation: "resend" });
  }
  const text = (from, to) => new TextDecoder().decode(new Uint8Array(buffer, from, to - from).slice());
  if (state === FAILED) throw new Error(text(0, size));
  const length = new DataView(buffer).getUint32(0, true);
  // data è una vista, non una copia: Python la copia subito, prima della richiesta successiva
  return { header: text(4, 4 + length), data: new Uint8Array(buffer, 4 + length, size - 4 - length) };
}

let staves = 0, booked = 0;
self.askEngine = (request, payload) => {
  const parsed = JSON.parse(request);
  const parts = [...payload];
  const reply = ask({ ...parsed, payload: parts }, parts.map(p => p.buffer));
  return reply;
};
// Prenota un lavoro senza aspettarlo; si ritira con collectEngine
const kinds = new Map();
self.bookEngine = (request, payload) => {
  const parsed = JSON.parse(request), parts = [...payload];
  engine.postMessage({ ...parsed, ticket: ++booked, payload: parts }, parts.map(p => p.buffer));
  kinds.set(booked, parsed.operation);
  return booked;
};
self.collectEngine = ticket => {
  const reply = ask({ operation: "collect", ticket });
  if (kinds.get(ticket) === "staff") postMessage({ progress: ++staves });
  kinds.delete(ticket);
  return reply;
};

async function start({ port, models, frugal }) {
  engine = port;
  self.frugal = frugal;
  self.modelNames = JSON.stringify(models);
  python = await loadPyodide({ indexURL: new URL("./lib/pyodide/", import.meta.url).href, stdout: console.debug, stderr: console.debug });
  await python.loadPackage(["numpy", "opencv-python", "pillow", "shapely", "pyclipper", "pyyaml", "six"], { messageCallback: () => {} });
  const code = await fetch("./app.zip");
  if (!code.ok) throw new Error("Non riesco a caricare il programma");
  python.unpackArchive(await code.arrayBuffer(), "zip", { extractDir: python.runPython("import site; site.getsitepackages()[0]") });
  python.FS.mkdirTree("/lavoro/risultato");
  python.runPython("import browser");
}

const commands = {
  start,
  read({ number, page, words }) {
    staves = 0;
    python.FS.writeFile(`/lavoro/pagina-${number}.png`, page);
    const text = `/lavoro/pagina-${number}.testo.json`; // può essere rimasto dalla lettura precedente
    if (words) python.FS.writeFile(text, words);
    else if (python.FS.analyzePath(text).exists) python.FS.unlink(text);
    return python.runPython(`browser.read(${number})`);
  },
  open({ pages }) { python.globals.set("pages", pages); python.runPython("browser.open_pages(pages)"); },
  overview: () => python.runPython("browser.overview()"),
  reading: () => python.runPython("browser.reading()"),
  generate: ({ body }) => { python.globals.set("body", body); return python.runPython("browser.generate(body)"); },
  file: ({ kind }) => python.FS.readFile(`/lavoro/risultato/spartito.${kind}`),
};

onmessage = async ({ data }) => {
  try {
    postMessage({ id: data.id, result: await commands[data.command](data) });
  } catch (error) {
    console.error(error);
    postMessage({ id: data.id, error: String(error.message || error).trim().split("\n").pop() });
  }
};
