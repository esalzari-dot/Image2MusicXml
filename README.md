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
controlla le battute segnalate, correggi testo e accordi, scarica i file.

Senza interfaccia:

```bash
image2musicxml pagina1.jpg pagina2.jpg --titolo "Il mio brano" --tab 2 -o risultati
```

`image2musicxml --help` elenca le altre opzioni (tempo, accordatura, capotasto).

## Come fotografare

Pagina intera, a fuoco, luce uniforme, telefono parallelo al foglio. Una pagina un po' curva va bene.

## Limiti

- Solo spartiti stampati: non legge manoscritti né tablature già esistenti.
- I PDF vengono letti come immagini.
- Dinamiche, articolazioni e legature di frase non vengono riportate.
- Diagrammi di accordi a sei corde; un eventuale numero di tasto accanto al riquadro ("5fr") non viene letto.
- La diteggiatura della tablatura è una proposta: segue i diagrammi quando ci sono.
- Le battute che non tornano vengono segnalate; una nota sbagliata ma della durata giusta no.

## Come funziona

| File | Compito |
|---|---|
| `reader.py` | note con [homr](https://github.com/liebharc/homr), testo con RapidOCR |
| `diagrams.py` | trova e legge i diagrammi degli accordi |
| `score.py` | ricostruisce parti, battute, voci, legature, testo e accordi |
| `tab.py` | sceglie corde e tasti |
| `mscz.py`, `midi.py`, `musicxml.py` | scrivono i file |
| `web.py`, `static/` | interfaccia locale |

Test: `uv run --python 3.12 --extra dev pytest`

## Licenze di terze parti

Uses homr (https://github.com/liebharc/homr), licensed under AGPL-3.0. I modelli di homr sono CC BY-SA 4.0.
Verovio è LGPL-3.0. Prima di distribuire il programma leggi la
[FAQ di homr sulle licenze](https://github.com/liebharc/homr/blob/main/LICENSE_FAQ.md).
