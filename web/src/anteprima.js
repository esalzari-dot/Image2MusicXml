// Worker che disegna l'anteprima con Verovio.
import createModule from "./lib/verovio/verovio-module.mjs";
import { VerovioToolkit } from "./lib/verovio/verovio.mjs";

const ready = createModule().then(module => {
  const toolkit = new VerovioToolkit(module);
  toolkit.setOptions({
    scale: 38, pageWidth: 2300, pageHeight: 3200, adjustPageHeight: true, breaks: "line",
    header: "none", footer: "none", svgViewBox: true,
  });
  return toolkit;
});

onmessage = async ({ data }) => {
  try {
    const toolkit = await ready;
    toolkit.loadData(data.musicxml);
    postMessage({ id: data.id, result: Array.from({ length: toolkit.getPageCount() }, (_, i) => toolkit.renderToSVG(i + 1)) });
  } catch (error) {
    postMessage({ id: data.id, error: String(error.message || error) });
  }
};
