// Worker con i modelli (ONNX Runtime). Risponde a lettore.js scrivendo in memoria condivisa.
// Il primo worker fa solo da portiere: per ogni fase (pagina, note, testo) ne crea un altro e chiude
// il precedente, perché la memoria di WebAssembly si libera solo chiudendo il worker.
import * as ort from "./lib/onnxruntime/ort.wasm.min.mjs";

const DONE = 1, TOO_BIG = 2, FAILED = 3;
const ARRAYS = { float32: Float32Array, float64: Float64Array, int64: BigInt64Array, int32: Int32Array, uint8: Uint8Array, bool: Uint8Array };
const sessions = new Map();
let models, last;

ort.env.wasm.wasmPaths = new URL("./lib/onnxruntime/", import.meta.url).href;
ort.env.wasm.numThreads = Math.min(4, navigator.hardwareConcurrency || 1);
ort.env.logLevel = "error";

async function session(name) {
  if (sessions.has(name)) return sessions.get(name);
  const model = models[name];
  if (!model) throw new Error(`Modello sconosciuto: ${name}`);
  const bytes = new Uint8Array(model.size);
  let at = 0;
  for (const part of model.parts) {
    const response = await fetch(part);
    if (!response.ok) throw new Error("Un modello non è disponibile: controlla la connessione e riprova");
    const chunk = new Uint8Array(await response.arrayBuffer());
    bytes.set(chunk, at);
    at += chunk.length;
  }
  if (at !== model.size) throw new Error("Un modello è arrivato incompleto: riprova");
  const created = await ort.InferenceSession.create(bytes, {
    executionProviders: ["wasm"],
    enableCpuMemArena: false, // più lento di poco, ma il picco di memoria decide se un telefono ce la fa
    enableMemPattern: false,
  });
  sessions.set(name, created);
  return created;
}

function tensors({ arrays, payload }) {
  const feeds = {};
  arrays.forEach(({ name, type, dims }, i) => {
    const bytes = payload[i];
    feeds[name] = new ort.Tensor(type, new ARRAYS[type](bytes.buffer, bytes.byteOffset, bytes.byteLength / ARRAYS[type].BYTES_PER_ELEMENT), dims);
  });
  return feeds;
}

function best(tensor) {
  const width = tensor.dims.at(-1), data = tensor.data, from = data.length - width;
  let winner = 0;
  for (let i = 1; i < width; i++) if (data[from + i] > data[from + winner]) winner = i;
  return winner;
}

// Stesso ciclo di homr (ScoreDecoder.generate). Le cache dell'attenzione sulla pagina, 40 MB,
// non cambiano dopo il primo passo: si tengono qui e non si richiedono più al modello.
async function decode(net, { start, nonote, context }, { end, longest }) {
  const one = v => new ort.Tensor("int64", BigInt64Array.of(BigInt(v)), [1, 1]);
  const heads = ["out_rhythms", "out_pitchs", "out_lifts", "out_articulations", "out_slurs", "out_positions"];
  const inputs = ["rhythms", "pitchs", "lifts", "articulations", "slurs"];
  const count = net.inputNames.filter(n => n.startsWith("cache_in")).length;
  const width = context.dims[2];
  const reduced = new ort.Tensor("float32", context.data.slice(0, width), [1, 1, width]);
  const feeds = {};
  for (let i = 0; i < count; i++) feeds[`cache_in${i}`] = new ort.Tensor("float32", new Float32Array(0), [1, 8, 0, 64]);
  let last = [start.data[0], ...Array(4).fill(nonote.data[0])], wanted = net.outputNames;
  const tokens = [], attention = [];
  for (let step = 0; step < longest; step++) {
    inputs.forEach((name, i) => (feeds[name] = one(last[i])));
    feeds.context = step ? reduced : context;
    feeds.cache_len = new ort.Tensor("int64", BigInt64Array.of(BigInt(step)), [1]);
    const out = await net.run(feeds, wanted);
    for (let i = 0; i < count; i++) if (out[`cache_out${i}`]) feeds[`cache_in${i}`] = out[`cache_out${i}`];
    if (step === 0) wanted = wanted.filter(n => !n.startsWith("cache_out") || out[n].dims[2] === 1);
    const row = heads.map(name => best(out[name]));
    if (row[0] === end) break;
    tokens.push(...row);
    attention.push(...out.attention.data);
    last = row.slice(0, 5);
  }
  const rows = tokens.length / 6;
  return {
    tokens: new ort.Tensor("int32", Int32Array.from(tokens), [rows, 6]),
    attention: new ort.Tensor("float32", Float32Array.from(attention), [rows, 2]),
  };
}

async function answer(request) {
  const net = await session(request.model);
  if (request.operation === "load") return pack({ inputs: net.inputNames, outputs: net.outputNames, meta: models[request.model].meta }, {});
  const feeds = tensors(request);
  const results = request.operation === "decode" ? await decode(net, feeds, request.options) : await net.run(feeds, request.options.outputs);
  return pack({}, results);
}

function pack(info, results) {
  const entries = Object.entries(results);
  const header = new TextEncoder().encode(JSON.stringify({ info, arrays: entries.map(([name, t]) => ({ name, type: t.type, dims: t.dims })) }));
  const parts = [new Uint8Array(Uint32Array.of(header.length).buffer), header, ...entries.map(([, t]) => new Uint8Array(t.data.buffer, t.data.byteOffset, t.data.byteLength))];
  return parts;
}

function reply(signal, buffer, state, parts) {
  const size = parts.reduce((sum, p) => sum + p.length, 0);
  Atomics.store(signal, 1, size);
  if (size > buffer.byteLength) {
    last = parts;
    state = TOO_BIG;
  } else {
    last = null;
    const target = new Uint8Array(buffer);
    let at = 0;
    for (const part of parts) { target.set(part, at); at += part.length; }
  }
  Atomics.store(signal, 0, state);
  Atomics.notify(signal, 0);
}

async function handle({ data }) {
  const { signal, buffer } = data;
  try {
    reply(signal, buffer, DONE, data.operation === "resend" ? last : await answer(data));
  } catch (error) {
    console.error(error);
    reply(signal, buffer, FAILED, [new TextEncoder().encode(String(error.message || error)).subarray(0, 4000)]);
  }
}

function calculator() {
  onmessage = event => {
    if (event.data.models) models = event.data.models;
    else handle(event);
  };
}

function doorkeeper() {
  let child, stage;
  onmessage = ({ data }) => {
    models = data.models;
    data.port.onmessage = ({ data: request }) => {
      const wanted = models[request.model]?.stage || stage || "pagina";
      if (wanted !== stage) {
        child?.terminate();
        stage = wanted;
        child = new Worker(import.meta.url, { type: "module", name: "calcolo" });
        child.onerror = event => { throw new Error(event.message || "motore interrotto"); }; // lo vede app.js
        child.postMessage({ models });
      }
      child.postMessage(request, request.payload?.map(p => p.buffer) ?? []);
    };
  };
}

self.name === "calcolo" ? calculator() : doorkeeper();
