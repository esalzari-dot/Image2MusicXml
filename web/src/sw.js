// Fa funzionare l'app senza connessione. BUILD e SHELL li scrive build.py.
const BUILD = "%BUILD%", SHELL = %SHELL%;
const APP = "app-" + BUILD, LIBRARY = "libreria"; // stesso nome in app.js

self.addEventListener("install", event => {
  event.waitUntil(caches.open(APP).then(cache => cache.addAll(SHELL.map(url => new Request(url, { cache: "reload" })))));
});

self.addEventListener("activate", event => {
  event.waitUntil((async () => {
    for (const name of await caches.keys()) if (name.startsWith("app-") && name !== APP) await caches.delete(name);
    // Toglie modelli e librerie di versioni passate
    const { library } = await (await caches.match("./assets.json")).json();
    const wanted = new Set(library.map(f => new URL(f.url, self.registration.scope).href));
    const cache = await caches.open(LIBRARY);
    for (const request of await cache.keys()) if (!wanted.has(request.url)) await cache.delete(request);
    await self.clients.claim();
  })());
});

self.addEventListener("fetch", event => {
  const url = new URL(event.request.url);
  if (event.request.method !== "GET" || url.origin !== location.origin) return;
  event.respondWith((async () => {
    const target = event.request.mode === "navigate" && url.pathname === new URL(self.registration.scope).pathname ? "./" : url.href;
    const app = await (await caches.open(APP)).match(target);
    return app ?? (await (await caches.open(LIBRARY)).match(url.href)) ?? fetch(event.request);
  })());
});
