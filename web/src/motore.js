// Worker con i modelli (ONNX Runtime). Risponde a lettore.js scrivendo in memoria condivisa.
// Il primo worker è il portiere: tiene la coda delle richieste e le divide fra alcuni calcolatori,
// altri worker che eseguono i modelli. Più calcolatori con pochi thread rendono più di uno con molti.
// Sui computer un altro worker ancora prova la scheda grafica: vedi doorkeeper.
import * as ort from "./lib/onnxruntime/ort.wasm.kept.mjs";

const DONE = 1, TOO_BIG = 2, FAILED = 3;
const ARRAYS = { float32: Float32Array, float64: Float64Array, int64: BigInt64Array, int32: Int32Array, uint8: Uint8Array, bool: Uint8Array };
const sessions = new Map();
let models, frugal, runtime = ort, provider = "wasm";

ort.env.wasm.wasmPaths = new URL("./lib/onnxruntime/", import.meta.url).href;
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

// Una promessa per modello: così una seconda richiesta aspetta la prima invece di ricaricarlo
function session(name) {
  if (!sessions.has(name)) sessions.set(name, create(name));
  return sessions.get(name);
}

async function create(name) {
  const model = models[name];
  if (!model) throw new Error(`Modello sconosciuto: ${name}`);
  // La ricerca del testo va molto più in fretta se riusa la memoria, ma il picco decide se un telefono ce la fa
  const reuse = !frugal && model.stage === "testo";
  return runtime.InferenceSession.create(await download(model), {
    executionProviders: [provider],
    enableCpuMemArena: reuse,
    enableMemPattern: reuse,
  });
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
// non cambiano dopo il primo passo: non si richiedono più al modello, e grazie a kept (una modifica
// di build.py a ONNX Runtime) si copiano nella sua memoria una volta sola invece che a ogni simbolo.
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
  const tokens = [], attention = [], kept = [];
  try {
    for (let step = 0; step < longest; step++) {
      inputs.forEach((name, i) => (feeds[name] = one(last[i])));
      feeds.context = step ? reduced : context;
      feeds.cache_len = new ort.Tensor("int64", BigInt64Array.of(BigInt(step)), [1]);
      const out = await net.run(feeds, wanted);
      for (let i = 0; i < count; i++) if (out[`cache_out${i}`]) feeds[`cache_in${i}`] = out[`cache_out${i}`];
      if (step === 0) {
        wanted = wanted.filter(n => !n.startsWith("cache_out") || out[n].dims[2] === 1);
        for (let i = 0; i < count; i++) if (!wanted.includes(`cache_out${i}`)) kept.push(feeds[`cache_in${i}`].data.kept = {});
      }
      const row = heads.map(name => best(out[name]));
      if (row[0] === end) break;
      tokens.push(...row);
      attention.push(...out.attention.data);
      last = row.slice(0, 5);
    }
  } finally {
    kept.forEach(k => k.free?.());
  }
  const rows = tokens.length / 6;
  return {
    tokens: new ort.Tensor("int32", Int32Array.from(tokens), [rows, 6]),
    attention: new ort.Tensor("float32", Float32Array.from(attention), [rows, 2]),
  };
}

// Riduce la risposta dove Python guarda solo il valore più alto: sono decine di MB da non spostare
const reductions = {
  // Per ogni punto dell'immagine la classe vincente: [n, classi, h, w] -> [n, h, w]
  classes({ data, dims: [n, kinds, h, w] }) {
    const size = h * w, winners = new Uint8Array(n * size);
    for (let i = 0; i < n; i++) {
      const at = i * kinds * size;
      for (let p = 0; p < size; p++) {
        let top = data[at + p], winner = 0;
        for (let k = 1; k < kinds; k++) if (data[at + k * size + p] > top) { top = data[at + k * size + p]; winner = k; }
        winners[i * size + p] = winner;
      }
    }
    return { winner: { type: "uint8", dims: [n, h, w], data: winners } };
  },
  // Per ogni riga il valore più alto e la sua posizione: [n, righe, simboli] -> due volte [n, righe]
  last({ data, dims }) {
    const width = dims.at(-1), rows = data.length / width, winner = new Int32Array(rows), top = new Float32Array(rows);
    for (let r = 0, at = 0; r < rows; r++, at += width) {
      let k = 0;
      for (let i = 1; i < width; i++) if (data[at + i] > data[at + k]) k = i;
      winner[r] = k;
      top[r] = data[at + k];
    }
    return { winner: { type: "int32", dims: dims.slice(0, -1), data: winner }, top: { type: "float32", dims: dims.slice(0, -1), data: top } };
  },
};

async function answer({ operation, model, arrays, payload, options, trial }) {
  const net = await session(model);
  if (operation === "load") return { info: { inputs: net.inputNames, outputs: net.outputNames, meta: models[model].meta }, arrays: {} };
  const feeds = tensors({ arrays, payload }), start = performance.now();
  let results = operation === "decode" ? await decode(net, feeds, options) : await net.run(feeds, options.outputs ?? net.outputNames);
  const time = performance.now() - start, first = Object.values(results)[0];
  const raw = trial && first.data.slice();
  if (options.reduce) results = reductions[options.reduce](first);
  // Copie: così i dati si possono cedere al portiere senza ricopiarli
  return { time, raw, arrays: Object.fromEntries(Object.entries(results).map(([name, t]) => [name, { type: t.type, dims: [...t.dims], data: t.data.slice() }])) };
}

const transfers = ({ raw, arrays }) => [...Object.values(arrays).map(a => a.data.buffer), ...(raw ? [raw.buffer] : [])];

function calculator() {
  onmessage = async ({ data }) => {
    if (data.models) {
      ({ models, frugal } = data);
      ort.env.wasm.numThreads = data.threads;
      return;
    }
    try {
      const result = await answer(data);
      postMessage({ result }, transfers(result));
    } catch (error) {
      console.error(error);
      postMessage({ failed: String(error.message || error) });
    }
  };
}

function graphics() {
  let queue = Promise.resolve();
  const later = task => (queue = queue.then(task).catch(error => postMessage({ broken: String(error.message || error) })));
  onmessage = ({ data }) => later(async () => {
    if (!data.models) {
      if (data.trial) await answer(data); // la prima volta la scheda compila i programmi: non fa testo
      const result = await answer(data);
      return postMessage({ [data.trial ? "trial" : "result"]: result }, transfers(result));
    }
    models = data.models;
    runtime = await import("./lib/onnxruntime/ort.webgpu.min.mjs");
    provider = "webgpu";
    frugal = true;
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
  });
}

// La scheda grafica entra in gioco un modello alla volta, solo dopo che su un pezzo vero della pagina
// ha dato gli stessi numeri dei calcolatori in meno tempo. Finché non è pronta lavorano loro;
// se si guasta o si blocca, la richiesta in corso torna a loro.
function doorkeeper() {
  const PATIENCE = 20000;
  const verdict = {}, times = {}; // verdict: pronto, in prova, sì, no
  const waiting = []; // la coda: { request, urgent, resolve, reject }
  const calculators = [];
  let card, trial, force;

  function schedule() {
    const next = fits => {
      const possible = waiting.filter(job => fits(job.request));
      const job = possible.find(j => j.urgent) ?? possible[0];
      if (job) waiting.splice(waiting.indexOf(job), 1);
      return job;
    };
    const forCard = r => card && r.operation === "run" && verdict[r.model] === "sì";
    if (card?.ready && !card.job) {
      const job = next(forCard);
      if (job) {
        card.job = job;
        card.timer = setTimeout(() => dismiss("non risponde"), PATIENCE);
        card.worker.postMessage(job.request); // copia i dati: questi restano per i calcolatori, se servissero
      }
    }
    for (const one of calculators) {
      if (one.job) continue;
      const job = next(r => !forCard(r));
      if (!job) return;
      one.job = job;
      assign(one, job.request);
    }
  }

  function assign(one, request) {
    const { stage } = models[request.model] ?? {};
    // La memoria di WebAssembly si libera solo chiudendo il worker: dove è poca lo si fa a ogni fase
    if (one.frugal && stage && one.stage && stage !== one.stage) {
      one.worker.terminate();
      one.worker = null;
    }
    one.stage = stage || one.stage;
    one.worker ??= hire(one);
    const tried = card && !card.job && !trial && verdict[request.model] === "pronto" && request.operation === "run";
    if (tried) {
      verdict[request.model] = "in prova";
      trial = { model: request.model };
      card.worker.postMessage({ ...request, trial: true });
    }
    one.worker.postMessage({ ...request, trial: tried }, request.payload.map(p => p.buffer));
  }

  function hire(one) {
    const worker = new Worker(import.meta.url, { type: "module", name: "calcolo" });
    worker.onerror = event => { throw new Error(event.message || "motore interrotto"); }; // lo vede app.js
    worker.onmessage = ({ data: { result, failed } }) => {
      const { job } = one;
      one.job = null;
      if (failed) job.reject(new Error(failed));
      else {
        if (result.raw) compare("reference", result);
        job.resolve(result);
      }
      schedule();
    };
    worker.postMessage({ models, threads: one.threads, frugal: one.frugal });
    return worker;
  }

  const report = () => postMessage({ graphics: card ? Object.keys(verdict).filter(m => verdict[m] === "sì") : [], times });

  function dismiss(reason) {
    if (!card) return;
    clearTimeout(card.timer);
    console.debug("Scheda grafica non usata:", reason);
    card.worker.terminate();
    if (card.job) waiting.unshift(card.job);
    card = trial = null;
    report();
    schedule();
  }

  function compare(kind, result) {
    if (!card || !trial) return;
    trial[kind] = result;
    if (!trial.reference || !trial.trial) return;
    const { model } = trial, a = trial.reference.raw, b = trial.trial.raw;
    let largest = 0, difference = 0;
    for (let i = 0; i < a.length; i++) {
      largest = Math.max(largest, Math.abs(a[i]));
      const d = Math.abs(a[i] - b[i]);
      if (!(d <= difference)) difference = d; // così anche NaN conta come differenza
    }
    const same = a.length === b.length && difference <= 1e-3 * Math.max(1, largest);
    // I calcolatori lavorano insieme: la scheda deve battere il loro ritmo complessivo
    const processor = trial.reference.time / calculators.length, graphics = trial.trial.time;
    times[model] = { processor: Math.round(processor), graphics: Math.round(graphics), difference };
    verdict[model] = same && (force || graphics < 0.8 * processor) ? "sì" : "no";
    trial = null;
    report();
    schedule();
  }

  function startCard(gpu) {
    card = { worker: new Worker(import.meta.url, { type: "module", name: "scheda" }) };
    card.worker.onerror = event => dismiss(event.message);
    card.timer = setTimeout(() => dismiss("troppo lenta ad avviarsi"), 3 * PATIENCE); // intanto si lavora lo stesso
    card.worker.onmessage = ({ data }) => {
      if (!card) return;
      if (data.broken) return dismiss(data.broken);
      if (data.trial) return compare("trial", data.trial);
      clearTimeout(card.timer);
      if (data.ready) {
        card.ready = true;
        verdict[data.ready] = "pronto";
      } else {
        const { job } = card;
        card.job = null;
        job.resolve(data.result);
      }
      schedule();
    };
    card.worker.postMessage({ models, gpu });
  }

  const enqueue = (request, urgent, jobs) => new Promise((resolve, reject) => {
    const job = { request, urgent, resolve, reject };
    waiting.push(job);
    jobs.push(job);
  });

  // Un gruppo di immagini si divide: ogni pezzo va al primo che si libera
  async function divided(request, urgent, jobs) {
    const [{ name, type, dims }] = request.arrays, [bytes] = request.payload, total = dims[0];
    const count = request.options.each ? total : Math.min(total, calculators.length), size = bytes.length / total;
    const parts = await Promise.all(Array.from({ length: count }, (_, i) => {
      const from = Math.floor(i * total / count), to = Math.floor((i + 1) * total / count);
      return enqueue({ ...request, arrays: [{ name, type, dims: [to - from, ...dims.slice(1)] }], payload: [bytes.slice(from * size, to * size)] }, urgent, jobs);
    }));
    if (count === 1) return parts[0];
    return { arrays: Object.fromEntries(Object.entries(parts[0].arrays).map(([key, first]) => {
      const pieces = parts.map(p => p.arrays[key].data), data = new first.data.constructor(pieces.reduce((sum, p) => sum + p.length, 0));
      let at = 0;
      for (const piece of pieces) { data.set(piece, at); at += piece.length; }
      return [key, { type: first.type, dims: [total, ...first.dims.slice(1)], data }];
    })) };
  }

  // Un pentagramma: prima l'immagine, che può andare sulla scheda, poi i simboli uno per uno
  async function staff(request, urgent, jobs) {
    const { decoder, start, nonote, ...options } = request.options;
    const { arrays } = await enqueue({ ...request, operation: "run", options: {} }, urgent, jobs);
    const [context] = Object.values(arrays), one = v => new Uint8Array(BigInt64Array.of(BigInt(v)).buffer);
    const promise = enqueue({
      operation: "decode", model: decoder, options,
      arrays: [{ name: "start", type: "int64", dims: [1, 1] }, { name: "nonote", type: "int64", dims: [1, 1] }, { name: "context", type: context.type, dims: context.dims }],
      payload: [one(start), one(nonote), new Uint8Array(context.data.buffer)],
    }, true, jobs); // finire un pentagramma cominciato viene prima di cominciarne un altro
    schedule();
    return promise;
  }

  // Un lettore: chiede una cosa e aspetta (urgente), oppure la prenota e la ritira più tardi
  function serve(port) {
    const booked = new Map();
    let last;
    const submit = (request, urgent) => {
      const jobs = [];
      const result = request.operation === "staff" ? staff(request, urgent, jobs)
        : request.operation === "run" && request.options.divide ? divided(request, urgent, jobs)
        : enqueue(request, urgent, jobs);
      result.catch(() => {}); // l'errore si legge quando si ritira
      schedule();
      return { result, jobs };
    };
    port.onmessage = async ({ data: { signal, buffer, ...request } }) => {
      if (!signal) return booked.set(request.ticket, submit(request, false));
      let state = DONE;
      try {
        if (request.operation !== "resend") {
          const entry = request.operation === "collect" ? booked.get(request.ticket) : submit(request, true);
          booked.delete(request.ticket);
          entry.jobs.forEach(job => { job.urgent = true; });
          last = pack(await entry.result);
        }
      } catch (error) {
        console.error(error);
        state = FAILED;
        last = [new TextEncoder().encode(String(error.message || error)).subarray(0, 4000)];
      }
      if (reply(signal, buffer, state, last)) last = null;
    };
  }

  onmessage = ({ data }) => {
    if (data.models) {
      ({ models, force } = data);
      const cores = navigator.hardwareConcurrency || 1; // conta anche i core virtuali, che qui aiutano poco
      const threads = Math.min(cores, Math.max(4, Math.min(8, cores >> 1)));
      // Ognuno tiene la sua copia dei modelli, da mezzo GB a un GB
      const count = data.frugal ? 1 : Math.max(1, Math.min(threads >> 1, data.memory < 8 ? 2 : 4));
      for (let i = 0; i < count; i++) calculators.push({ threads: Math.max(1, Math.floor(threads / count)), frugal: data.frugal });
      if (data.gpu) startCard(data.gpu);
      // Intanto che si avvia Python ogni calcolatore prepara il primo modello che servirà
      const model = Object.keys(models).find(name => models[name].stage === "pagina");
      for (const one of calculators) {
        const request = { operation: "load", model, arrays: [], payload: [], options: {} };
        one.job = { request, resolve() {}, reject() {} };
        assign(one, request);
      }
    }
    if (data.port) serve(data.port);
  };
}

function pack({ info = {}, arrays }) {
  const entries = Object.entries(arrays);
  const header = new TextEncoder().encode(JSON.stringify({ info, arrays: entries.map(([name, t]) => ({ name, type: t.type, dims: t.dims })) }));
  return [new Uint8Array(Uint32Array.of(header.length).buffer), header, ...entries.map(([, t]) => new Uint8Array(t.data.buffer, t.data.byteOffset, t.data.byteLength))];
}

// Scrive la risposta e sveglia il lettore; falso se non ci sta, e allora la richiederà con più spazio
function reply(signal, buffer, state, parts) {
  const size = parts.reduce((sum, p) => sum + p.length, 0), fits = size <= buffer.byteLength;
  Atomics.store(signal, 1, size);
  if (fits) {
    const target = new Uint8Array(buffer);
    let at = 0;
    for (const part of parts) { target.set(part, at); at += part.length; }
  }
  Atomics.store(signal, 0, fits ? state : TOO_BIG);
  Atomics.notify(signal, 0);
  return fits;
}

({ calcolo: calculator, scheda: graphics }[self.name] ?? doorkeeper)();
