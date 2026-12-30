// Versione PWA: tutto il lavoro avviene nel dispositivo, dentro alcuni worker.
(() => {
  const LIBRARY = "libreria"; // stesso nome in sw.js
  const MAX_PIXELS = 12e6; // le foto da 48 megapixel non aiutano la lettura e riempiono la memoria
  const PDF_DPI = 250;
  let state = { status: "preparazione" }, pages = [], engine, readers = [], preview, booted, reading = [], assets, begun, used = false, graphics = [];

  const phone = /iPhone|iPad|Android/.test(navigator.userAgent) || (navigator.platform === "MacIntel" && navigator.maxTouchPoints > 1);
  const wish = new URLSearchParams(location.search).get("gpu"); // ?gpu=0 la esclude, ?gpu=1 la impone

  // Ogni lettore è un Python a sé, da circa 300 MB: due o tre pagine alla volta solo dove c'è posto
  const cores = navigator.hardwareConcurrency || 1, memory = navigator.deviceMemory ?? 8;
  const mostReaders = phone || cores < 4 || memory < 8 ? 1 : cores < 8 ? 2 : 3;

  // Sui telefoni no: la memoria è già al limite
  const card = (async () => {
    if (wish === "0" || phone || !navigator.gpu) return false;
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
    const emulated = adapter?.info?.isFallbackAdapter || /swiftshader|llvmpipe|basic render/i.test(`${adapter?.info?.architecture} ${adapter?.info?.description}`);
    return !!adapter && (wish === "1" || !emulated);
  })().catch(() => false);

  function caller(worker, onProgress) {
    const waiting = new Map();
    let next = 0, dead = false;
    worker.addEventListener("message", ({ data }) => {
      if (data.progress) return onProgress(data.progress);
      const { resolve, reject } = waiting.get(data.id);
      waiting.delete(data.id);
      data.error ? reject(new Error(data.error)) : resolve(data.result);
    });
    const broken = () => {
      dead = true;
      for (const { reject } of waiting.values()) reject(new Error("Il dispositivo non ha abbastanza memoria per continuare. Chiudi le altre app e riprova."));
      waiting.clear();
    };
    worker.addEventListener("error", broken);
    return { broken, ask: (message, transfer = []) => new Promise((resolve, reject) => {
      if (dead) return reject(new Error("Il programma si è fermato: ricarica i file."));
      waiting.set(++next, { resolve, reject });
      worker.postMessage({ ...message, id: next }, transfer);
    }) };
  }

  // reading: per ogni pagina i pentagrammi letti finora, "finita" oppure niente se non è cominciata
  function showProgress() {
    const total = reading.length, active = reading.flatMap((staves, i) => typeof staves === "number" ? [i + 1] : []);
    const which = total === 1 ? "la pagina" : active.length > 1 ? `le pagine ${active.slice(0, -1).join(", ")} e ${active.at(-1)} di ${total}` : `la pagina ${active[0] ?? total} di ${total}`;
    const staves = active.reduce((sum, page) => sum + reading[page - 1], 0);
    const done = reading.reduce((sum, staves) => sum + (staves === "finita" ? 1 : staves ? 0.95 * (1 - 0.88 ** staves) : 0), 0);
    state = {
      status: "lettura",
      label: !staves ? `Cerco i pentagrammi: leggo ${which}…` : active.length > 1 ? `Leggo ${which}…` : `Leggo ${which}: pentagramma ${staves}…`,
      progress: Math.min(0.99, done / total),
    };
  }

  async function missing() {
    assets ??= await (await fetch("./assets.json")).json();
    const useful = (await card) ? assets.library : assets.library.filter(f => !f.gpu);
    if (!self.caches) return [];
    const kept = new Set((await (await caches.open(LIBRARY)).keys()).map(r => new URL(r.url).pathname));
    return useful.filter(f => !kept.has(new URL(f.url, location).pathname));
  }

  // Scarica una volta sola modelli e librerie, e li conserva per l'uso offline
  async function fetchLibrary() {
    const todo = await missing(), total = todo.reduce((s, f) => s + f.size, 0);
    if (!total) return;
    await navigator.storage?.persist?.().catch(() => {});
    const cache = await caches.open(LIBRARY);
    let done = 0;
    const next = async () => {
      for (let file; (file = todo.shift()); ) {
        const response = await fetch(file.url).catch(() => null);
        if (!response?.ok) throw new Error("Download interrotto: controlla la connessione e riprova. Quello già scaricato resta.");
        await cache.put(file.url, response).catch(error => {
          throw new Error(error.name === "QuotaExceededError" ? "Non c'è abbastanza spazio libero sul dispositivo." : String(error.message));
        });
        done += file.size;
        state = { status: "scarico", label: `Scarico il programma (solo la prima volta): ${Math.round(done / 1e6)} di ${Math.round(total / 1e6)} MB`, progress: done / total };
      }
    };
    await Promise.all([next(), next(), next(), next()]);
  }

  async function boot() {
    engine = new Worker("./motore.js", { type: "module" });
    engine.onmessage = ({ data }) => { graphics = data.graphics; console.debug("Scheda grafica:", JSON.stringify(data)); };
    // Se il motore cade, i lettori resterebbero ad aspettarlo per sempre
    engine.addEventListener("error", stop);
    engine.postMessage({ models: assets.models, gpu: (await card) && assets.gpu, force: wish === "1", frugal: phone, memory });
    await addReader();
  }

  function addReader() {
    const channel = new MessageChannel();
    engine.postMessage({ port: channel.port2 }, [channel.port2]);
    const worker = new Worker("./lettore.js", { type: "module" }), reader = caller(worker, staves => { reading[reader.page] = staves; showProgress(); });
    reader.worker = worker;
    readers.push(reader);
    return (reader.ready = reader.ask({ command: "start", port: channel.port1, models: Object.keys(assets.models), frugal: phone }, [channel.port1]));
  }

  function stop() {
    for (const reader of readers) {
      reader.broken();
      reader.worker.terminate();
    }
    engine?.terminate();
    readers = [];
    booted = null;
  }

  // Ogni lettore prende la prima pagina che resta; quelli in più si avviano mentre il primo lavora
  async function readPages(sheets) {
    const found = [];
    let next = 0;
    reading = sheets.map(() => null);
    const work = async reader => {
      await reader.ready;
      while (next < sheets.length) {
        const number = (reader.page = next++), sheet = sheets[number];
        reading[number] = 0;
        showProgress();
        const bytes = new Uint8Array(await sheet.arrayBuffer());
        const answer = await reader.ask({ command: "read", number: number + 1, page: bytes, words: sheet.words ? JSON.stringify(sheet.words) : null }, [bytes.buffer]);
        const { page, error } = JSON.parse(answer);
        if (error) throw new Error(sheets.length > 1 ? `Pagina ${number + 1}: ${error}` : error);
        found[number] = page;
        reading[number] = "finita";
        if (reading.some(staves => staves !== "finita")) showProgress();
      }
    };
    while (readers.length < Math.min(sheets.length, mostReaders)) addReader().catch(() => {}); // l'errore lo riceve work
    await Promise.all(readers.map(work));
    await readers[0].ask({ command: "open", pages: JSON.stringify(found) });
  }

  async function toPng(width, height, draw) {
    const scale = Math.min(1, Math.sqrt(MAX_PIXELS / (width * height)));
    const canvas = document.createElement("canvas");
    canvas.width = Math.round(width * scale);
    canvas.height = Math.round(height * scale);
    const context = canvas.getContext("2d");
    context.fillStyle = "#fff";
    context.fillRect(0, 0, canvas.width, canvas.height);
    await draw(context, scale);
    const blob = await new Promise(resolve => canvas.toBlob(resolve, "image/png"));
    canvas.width = canvas.height = 0; // Safari libera la memoria solo così
    if (!blob) throw new Error("memoria insufficiente");
    return blob;
  }

  // Le parole scritte come testo nel PDF, nello stesso formato di _pdf_words in reader.py
  async function wordsOf(pdf, page, viewport) {
    const words = [];
    for (const item of (await page.getTextContent({ disableNormalization: true })).items) {
      if (!item.str?.trim()) continue;
      const [a, b, , , x, y] = pdf.Util.transform(viewport.transform, item.transform);
      if (Math.abs(b) > 0.05 * Math.abs(a)) continue; // testo inclinato
      const size = Math.hypot(item.transform[2], item.transform[3]) * viewport.scale;
      const font = page.commonObjs.has(item.fontName) ? page.commonObjs.get(item.fontName).name ?? "" : "";
      const step = item.width * viewport.scale / item.str.length;
      for (const { 0: text, index } of item.str.matchAll(/\S+/g)) {
        words.push([text, x + step * index, y - 0.8 * size, x + step * (index + text.length), y + 0.2 * size, font]);
      }
    }
    return words;
  }

  async function pagesOf(file) {
    if (file.type === "application/pdf" || /\.pdf$/i.test(file.name)) {
      const pdf = await import("./lib/pdfjs/pdf.min.mjs");
      const base = new URL("./lib/pdfjs/", location).href;
      pdf.GlobalWorkerOptions.workerSrc = base + "pdf.worker.min.mjs";
      const task = pdf.getDocument({ data: await file.arrayBuffer(), fontExtraProperties: true, wasmUrl: base + "wasm/", standardFontDataUrl: base + "standard_fonts/" });
      const sheets = [], document = await task.promise;
      for (let i = 1; i <= document.numPages; i++) {
        const page = await document.getPage(i), size = page.getViewport({ scale: PDF_DPI / 72 });
        let words;
        const sheet = await toPng(size.width, size.height, async (canvasContext, scale) => {
          const viewport = page.getViewport({ scale: scale * PDF_DPI / 72 });
          await page.render({ canvasContext, viewport }).promise;
          words = await wordsOf(pdf, page, viewport).catch(error => { console.debug("Testo del PDF non leggibile:", error); return []; });
        });
        sheets.push(Object.assign(sheet, { words }));
      }
      await task.destroy();
      return sheets;
    }
    // Il browser applica da solo la rotazione scritta nella foto
    const image = await createImageBitmap(file);
    const sheet = await toPng(image.width, image.height, (context, scale) => context.drawImage(image, 0, 0, image.width * scale, image.height * scale));
    image.close();
    return [sheet];
  }

  async function work(files) {
    state = { status: "preparazione", label: "Preparo le pagine…" };
    const sheets = [];
    for (const file of files) {
      try {
        sheets.push(...await pagesOf(file));
      } catch (error) {
        console.error(error);
        throw new Error(`Non riesco ad aprire ${file.name}. Usa una foto, un'immagine o un PDF senza password.`);
      }
    }
    pages.forEach(URL.revokeObjectURL);
    pages = sheets.map(sheet => URL.createObjectURL(sheet));
    await navigator.serviceWorker?.ready;
    await fetchLibrary();
    begun = performance.now();
    state = { status: "avvio", label: "Avvio il programma…" };
    booted ??= boot();
    await booted;
    await readPages(sheets);
    begun = Math.round((performance.now() - begun) / 1000);
    state = { status: "pronto" };
  }

  window.backend = {
    remembers: false,
    async start(files) {
      if (!self.crossOriginIsolated) throw new Error("Questo browser non offre le funzioni necessarie. Aggiornalo, oppure usa Safari, Chrome o Edge recenti.");
      used = true;
      work(files).catch(error => {
        console.error(error);
        stop();
        state = { status: "errore", message: error.message };
      });
      return "locale";
    },
    status: async () => state,
    score: async () => ({
      ...JSON.parse(await readers[0].ask({ command: "overview" })),
      note: `Letto in ${begun} secondi ${graphics.length ? "con la scheda grafica" : "con il solo processore"}. `,
    }),
    page: (_, number) => pages[number - 1],
    async generate(_, body) {
      const result = JSON.parse(await readers[0].ask({ command: "generate", body: JSON.stringify(body) }));
      if (result.error) throw new Error(result.error);
      preview ??= caller(new Worker("./anteprima.js", { type: "module" }));
      return { warnings: result.warnings, preview: await preview.ask({ musicxml: result.musicxml }) };
    },
    async download(_, kind, title) {
      const name = `${title.replace(/[\\/:*?"<>|\p{C}\s]+/gu, " ").replace(/^[. ]+/, "").slice(0, 100).trim() || "spartito"}.${kind}`;
      const file = new File([await readers[0].ask({ command: "file", kind })], name, { type: { mid: "audio/midi", mscz: "application/octet-stream", musicxml: "application/xml" }[kind] });
      // Un'app installata su iPhone non ha la cartella dei download: si passa dalla condivisione
      if (phone && navigator.canShare?.({ files: [file] })) {
        try { return await navigator.share({ files: [file] }); }
        catch (error) { if (error.name === "AbortError") return; }
      }
      const link = Object.assign(document.createElement("a"), { href: URL.createObjectURL(file), download: name });
      link.click();
      setTimeout(() => URL.revokeObjectURL(link.href), 60000);
    },
    reading: () => readers[0].ask({ command: "reading" }), // per i controlli automatici
  };

  // Una versione nuova si attiva da sola, ricaricando la pagina, finché non si è cominciato a lavorare
  async function update() {
    const service = navigator.serviceWorker;
    if (!service) return;
    for (const kind of ["change", "drop"]) addEventListener(kind, () => { used = true; }, { capture: true, once: true }); // pagine già scelte
    if (service.controller) service.addEventListener("controllerchange", () => { if (!used) location.reload(); }, { once: true });
    const registration = await service.register("./sw.js");
    const replace = () => { if (!used && service.controller) registration.waiting?.postMessage("subentra"); };
    replace();
    registration.addEventListener("updatefound", () => registration.installing?.addEventListener("statechange", replace));
  }
  update().catch(error => console.debug("Aggiornamento non riuscito:", error));
  addEventListener("DOMContentLoaded", async () => {
    document.getElementById("waitHint").textContent = "Tieni aperta questa pagina. Lo spartito resta sul tuo dispositivo.";
    const notice = document.getElementById("notice"), link = Object.assign(document.createElement("a"), { href: "./licenze.html", textContent: "Licenze e codice sorgente" });
    link.style.color = "inherit";
    const size = (await missing().catch(() => [])).reduce((s, f) => s + f.size, 0);
    // Se è già tutto scaricato l'avvio si fa adesso, mentre si sceglie il file
    if (assets && !size && !phone && self.crossOriginIsolated) {
      await navigator.serviceWorker?.ready;
      if (!booted) (booted = boot()).catch(error => { console.debug("Avvio anticipato non riuscito:", error); stop(); });
    }
    notice.append("Lo spartito resta sul tuo dispositivo. ", size ? `Alla prima lettura l'app scarica circa ${Math.round(size / 1e6)} MB: meglio con il Wi-Fi. ` : "L'app è pronta anche senza connessione. ", link, assets?.version ? ` · Versione ${assets.version}` : "");
  });
})();
