// Worker con i modelli (ONNX Runtime). Risponde a lettore.js scrivendo in memoria condivisa.
// Il primo worker fa solo da portiere: per ogni fase (pagina, note, testo) ne crea un altro e chiude
// il precedente, perché la memoria di WebAssembly si libera solo chiudendo il worker.
// Sui computer un altro worker prova la scheda grafica: vedi doorkeeper.
import * as ort from "./lib/onnxruntime/ort.wasm.min.mjs";

const DONE = 1, TOO_BIG = 2, FAILED = 3;
const ARRAYS = { float32: Float32Array, float64: Float64Array, int64: BigInt64Array, int32: Int32Array, uint8: Uint8Array, bool: Uint8Array };
const sessions = new Map();
let models, last, runtime = ort, provider = "wasm";

ort.env.wasm.wasmPaths = new URL("./lib/onnxruntime/", import.meta.url).href;
const cores = navigator.hardwareConcurrency || 1; // conta anche i core virtuali, che qui non aiutano
ort.env.wasm.numThreads = Math.min(cores, Math.max(4, Math.min(8, cores >> 1)));
ort.env.logLevel = "error";

async function download(model) {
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
  return bytes;
}

async function session(name) {
  if (sessions.has(name)) return sessions.get(name);
  const model = models[name];
  if (!model) throw new Error(`Modello sconosciuto: ${name}`);
  const bytes = await download(model);
  const created = await runtime.InferenceSession.create(bytes, {
    executionProviders: [provider],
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
    feeds[name] = new runtime.Tensor(type, new ARRAYS[type](bytes.buffer, bytes.byteOffset, bytes.byteLength / ARRAYS[type].BYTES_PER_ELEMENT), dims);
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

const copyOf = request => ({ ...request, payload: request.payload.map(p => p.slice()) });
const buffers = request => request.payload?.map(p => p.buffer) ?? [];
const firstOutput = results => Object.values(results)[0].data;

async function rehearse(request, times) {
  const net = await session(request.model);
  let results, time;
  for (let i = 0; i < times; i++) {
    const feeds = tensors(request), start = performance.now();
    results = await net.run(feeds, request.options.outputs);
    time = performance.now() - start;
  }
  return { model: request.model, time, output: firstOutput(results).slice() };
}

function calculator() {
  onmessage = async event => {
    const { data } = event;
    if (data.models) models = data.models;
    else if (data.compare) {
      const start = performance.now(), copy = copyOf(data.compare);
      await handle({ data: data.compare });
      const time = performance.now() - start;
      // Il risultato per il confronto si ricalcola qui, mentre Python lavora già su quello consegnato
      rehearse(copy, 1).then(r => postMessage({ reference: { ...r, time: Math.min(r.time, time) } }), () => {});
    } else handle(event);
  };
}

function graphics() {
  let queue = Promise.resolve();
  const later = task => (queue = queue.then(task));
  onmessage = ({ data }) => {
    if (data.models) later(async () => {
      models = data.models;
      runtime = await import("./lib/onnxruntime/ort.webgpu.min.mjs");
      provider = "webgpu";
      runtime.env.wasm.numThreads = 1;
      runtime.env.wasm.wasmPaths = { mjs: new URL("./lib/onnxruntime/ort-wasm-simd-threaded.asyncify.mjs", import.meta.url).href };
      runtime.env.wasm.wasmBinary = (await download(data.gpu)).buffer;
      runtime.env.logLevel = "error";
      for (const [model, { gpu }] of Object.entries(models)) {
        if (!gpu) continue;
        const net = await session(model);
        if (gpu.dims) {
          const zeros = new runtime.Tensor("float32", new Float32Array(gpu.dims.reduce((a, b) => a * b)), gpu.dims);
          await net.run({ [net.inputNames[0]]: zeros }); // compila i programmi della scheda
        }
        postMessage({ ready: model });
      }
    }).catch(error => postMessage({ broken: String(error.message || error) }));
    else if (data.rehearse) later(async () => postMessage({ trial: await rehearse(data.rehearse, 2) })).catch(error => postMessage({ broken: String(error.message || error) }));
    else if (data.operation === "resend") handle({ data });
    else later(async () => {
      let parts;
      try { parts = await answer({ ...data, payload: data.payload.map(p => p.slice()) }); }
      catch (error) { return postMessage({ broken: String(error.message || error), request: data }, buffers(data)); }
      reply(data.signal, data.buffer, DONE, parts);
      postMessage({ served: true });
    });
  };
}

// La scheda grafica entra in gioco un modello alla volta, solo dopo che su un pezzo vero della pagina
// ha dato gli stessi numeri del processore in meno tempo. Finché non è pronta lavora il processore;
// se si guasta o si blocca, la richiesta in corso torna al processore.
function doorkeeper() {
  const PATIENCE = 20000;
  const verdict = {}, trials = {}, times = {}; // verdict: pronto, in prova, sì, no
  let child, stage, card, answering, pending, timer, force;

  const toProcessor = (request, wrap) => {
    const wanted = models[request.model]?.stage || stage || "pagina";
    if (wanted !== stage) {
      child?.terminate();
      stage = wanted;
      child = new Worker(import.meta.url, { type: "module", name: "calcolo" });
      child.onerror = event => { throw new Error(event.message || "motore interrotto"); }; // lo vede app.js
      child.onmessage = ({ data }) => compare("reference", data.reference);
      child.postMessage({ models });
    }
    answering = child;
    child.postMessage(wrap ? { compare: request } : request, buffers(request));
  };
  const dismiss = (reason, request = pending) => {
    clearTimeout(timer);
    console.debug("Scheda grafica non usata:", reason);
    card?.terminate();
    card = pending = null;
    if (request) toProcessor(request);
    report();
  };
  const report = () => postMessage({ graphics: card ? Object.keys(verdict).filter(m => verdict[m] === "sì") : [], times });
  const compare = (kind, result) => {
    if (!card) return;
    const trial = (trials[result.model] ??= {});
    trial[kind] = result;
    if (!trial.reference || !trial.trial) return;
    const a = trial.reference.output, b = trial.trial.output;
    let largest = 0, difference = 0;
    for (let i = 0; i < a.length; i++) {
      largest = Math.max(largest, Math.abs(a[i]));
      const d = Math.abs(a[i] - b[i]);
      if (!(d <= difference)) difference = d; // così anche NaN conta come differenza
    }
    const same = a.length === b.length && difference <= 1e-3 * Math.max(1, largest);
    times[result.model] = { processor: Math.round(trial.reference.time), graphics: Math.round(trial.trial.time), difference };
    verdict[result.model] = same && (force || trial.trial.time < 0.8 * trial.reference.time) ? "sì" : "no";
    delete trials[result.model];
    report();
  };

  onmessage = ({ data }) => {
    models = data.models;
    if (data.gpu) {
      force = data.force;
      card = new Worker(import.meta.url, { type: "module", name: "scheda" });
      card.onerror = event => dismiss(event.message);
      timer = setTimeout(() => dismiss("troppo lenta ad avviarsi"), PATIENCE);
      card.onmessage = ({ data }) => {
        if (data.broken) dismiss(data.broken, data.request ?? pending);
        else if (data.trial) compare("trial", data.trial);
        else if (data.served) { clearTimeout(timer); pending = null; }
        else if (data.ready) { clearTimeout(timer); verdict[data.ready] = "pronto"; }
      };
      card.postMessage({ models, gpu: data.gpu });
    }
    data.port.onmessage = ({ data: request }) => {
      if (request.operation === "resend") return answering.postMessage(request);
      if (request.operation !== "run" || !card) return toProcessor(request);
      if (verdict[request.model] === "sì") {
        clearTimeout(timer);
        pending = request; // postMessage copia i dati: questi restano per il processore, se servisse
        timer = setTimeout(() => dismiss("non risponde"), PATIENCE);
        answering = card;
        return card.postMessage(request);
      }
      if (verdict[request.model] !== "pronto") return toProcessor(request);
      verdict[request.model] = "in prova";
      card.postMessage({ rehearse: request });
      toProcessor(request, true);
    };
  };
}

({ calcolo: calculator, scheda: graphics }[self.name] ?? doorkeeper)();
