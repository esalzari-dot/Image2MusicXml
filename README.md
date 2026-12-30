# Image2MusicXml

Trasforma foto, immagini e PDF di spartiti stampati in:

- **MuseScore** (`.mscz`): note, testo, accordi e diagrammi per chitarra così come sono stampati
- **MIDI**: una traccia per pentagramma, con testo e nomi degli accordi
- **MusicXML**: per gli altri programmi di notazione
- **tablatura** per chitarra o basso del pentagramma che scegli

Gli spartiti restano sul tuo computer. Internet serve solo per l'installazione e, alla prima
lettura, per scaricare i modelli.

## Installazione

Serve [uv](https://docs.astral.sh/uv/getting-started/installation/), che installa anche Python. Dalla cartella del progetto:

```bash
uv tool install --python 3.12 .
```

## Uso

```bash
image2musicxml
```

Si apre una pagina nel browser: carica le pagine, scegli il pentagramma per la tablatura,
controlla le battute segnalate, correggi testo e accordi, scarica i file. Il titolo scritto in cima
alla prima pagina diventa il titolo dello spartito e il nome dei file; si può correggere.

Senza interfaccia:

```bash
image2musicxml pagina1.jpg pagina2.jpg --titolo "Il mio brano" --tab 2 -o risultati
```

`image2musicxml --help` elenca le altre opzioni (tempo, accordatura, capotasto).

## Versione web (PWA)

La cartella `web/` costruisce una versione che gira nel browser, senza installare nulla: lo
spartito resta sul dispositivo e, dopo il primo avvio (da 260 a 290 MB da scaricare), funziona anche
senza connessione. Usa lo stesso codice Python della versione per computer, tramite Pyodide.

Per provarla sul computer servono Node.js e Python:

```bash
cd web && npm ci && python3 build.py && python3 serve.py
```

Su un computer con scheda grafica, anche integrata, i modelli pesanti passano a WebGPU dopo una
verifica automatica: stessi numeri del processore e meno tempo. Per confrontare si può aggiungere
`?gpu=0` all'indirizzo, che la esclude. Finita la lettura, l'app scrive quanto ha impiegato e come.

Il lavoro si divide fra più calcolatori (worker con una copia dei modelli) e, con più pagine, fra due
o tre lettori Python; quanti, dipende dai core e dalla memoria. Sui telefoni ce n'è uno solo. Quando i
modelli sono già scaricati, su un computer il programma si avvia all'apertura della pagina.

### Pubblicarla su Cloudflare

Collega il repository da *Workers & Pages* e imposta:

| Campo | Valore |
|---|---|
| Root directory (o *Path*) | `web` |
| Build command | `python3 build.py` |
| Build output directory (solo Pages) | `dist` |
| Deploy command (solo Worker) | `npx wrangler deploy` |

Senza `web` come cartella di partenza la costruzione fallisce con `pip install .`: Cloudflare
prova a installare la versione per computer.

Il ramo di produzione è `main`: ogni unione avvia una nuova pubblicazione. Se in *Deployments* non
compare nulla, controlla in *Settings → Build* che Cloudflare abbia ancora accesso al repository su
GitHub; una volta ricollegato, la pubblicazione riparte dal commit successivo.

Le librerie di `package.json` le installa Cloudflare da solo. Le intestazioni necessarie sono in
`web/src/_headers`; i modelli vengono divisi in pezzi per stare nel limite di 25 MB a file.

A ogni pubblicazione l'app si aggiorna da sola alla prima apertura con la connessione, se è aperta in
una scheda sola. In fondo alla pagina iniziale c'è la versione, cioè il commit pubblicato.

Versioni e impronte di ciò che viene scaricato sono in `web/sources.json` e `web/package-lock.json`.

| File in `web/src` | Compito |
|---|---|
| `app.js` | prepara le pagine, scarica e conserva i modelli, coordina i worker |
| `lettore.js` | worker con Python |
| `motore.js` | worker con i modelli (ONNX Runtime) |
| `anteprima.js` | worker che disegna l'anteprima (Verovio) |
| `py/` | sostituti di `onnxruntime` e altri moduli per il browser |
| `sw.js` | funzionamento offline |

L'interfaccia è la stessa del programma: `image2musicxml/static/index.html`.

## Come fotografare

Pagina intera, a fuoco, luce uniforme, telefono parallelo al foglio. Una pagina un po' curva va bene.

## Ritorni e testo dei PDF

Segno, coda, D.S., D.C. e Fine vengono riconosciuti e seguiti nel MIDI, in MuseScore e nel MusicXML;
si correggono nel riquadro «Segno e coda». Se il PDF esce da un programma di notazione, testo e nomi
degli accordi si leggono direttamente dal file; per foto e scansioni si usa l'OCR.

## Partiture con molti strumenti

I nomi a sinistra dei pentagrammi («Soprano», «S.», «Cl.») danno il nome alle parti e servono a riconoscerle nei
sistemi che ne mostrano solo alcune. Clarinetti, corni e altri strumenti traspositori vengono riportati in suoni
reali. Se nello stesso PDF c'è un secondo brano, conviene convertirlo da solo.

## Limiti

- Solo spartiti stampati: non legge manoscritti né tablature già esistenti.
- Le note dei PDF vengono lette come immagini, anche se il testo si prende dal file.
- Dinamiche, articolazioni e legature di frase non vengono riportate.
- Diagrammi di accordi a sei corde.
- La diteggiatura della tablatura è una proposta: segue i diagrammi quando ci sono.
- Le battute che non tornano vengono segnalate; una nota sbagliata ma della durata giusta no.

## Come funziona

| File | Compito |
|---|---|
| `reader.py` | note con [homr](https://github.com/liebharc/homr), testo con RapidOCR |
| `diagrams.py` | trova e legge i diagrammi degli accordi |
| `score.py` | ricostruisce parti, battute, voci, legature, testo e accordi |
| `signs.py` | trova i simboli di segno e coda |
| `tab.py` | sceglie corde e tasti |
| `faster.py` | versioni più rapide di funzioni di homr |
| `mscz.py`, `midi.py`, `musicxml.py` | scrivono i file |
| `web.py`, `static/` | interfaccia locale |

Test: `uv run --python 3.12 --extra dev pytest`

## Licenze di terze parti

Uses homr (https://github.com/liebharc/homr), licensed under AGPL-3.0. I modelli di homr sono CC BY-SA 4.0.
Verovio è LGPL-3.0. Prima di distribuire il programma leggi la
[FAQ di homr sulle licenze](https://github.com/liebharc/homr/blob/main/LICENSE_FAQ.md).
