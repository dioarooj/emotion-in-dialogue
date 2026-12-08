# Emotion in Dialogue: web demo

**Live:** [huggingface.co/spaces/Aro231/emotion-in-dialogue](https://huggingface.co/spaces/Aro231/emotion-in-dialogue)

A React + TypeScript web app for the emotion-in-dialogue model.
Type a sentence from a conversation (and, optionally, what the other person said just before) and see which of seven
emotions the model predicts. The model runs entirely in the browser with
[Transformers.js](https://huggingface.co/docs/transformers.js), so there is no server and nothing you type leaves your device.

## Run it on your computer

You need [Node.js](https://nodejs.org) 20 or newer.

```bash
npm install      # download the libraries (once)
npm run dev      # start the app, then open the link it prints (http://localhost:5173)
```

The first visit downloads the quantised model (about 80 MB) from the Hugging Face Hub; the browser caches it after that.

## Build it for the web

```bash
npm run build    # writes a static website to dist/
```

Upload the contents of `dist/` (index.html and the assets folder) to the Hugging Face Space, which uses `sdk: static`.
Any static host works too, for example GitHub Pages or Netlify.

## How the code is organised

| File | What it does |
|---|---|
| `src/config.ts` | Settings: the model id on the Hub, the seven emotions with their colours, and the example sentences |
| `src/model/worker.ts` | Loads the model and runs predictions in a background thread, so the page never freezes |
| `src/model/useClassifier.ts` | A React hook that talks to the worker and gives the page the model status and the latest prediction |
| `src/model/types.ts` | TypeScript types for the messages between the page and the worker |
| `src/App.tsx` | The page: the two text boxes, the button and the examples |
| `src/components/EmotionBars.tsx` | The result: top emotion plus a bar for each label |
| `src/components/ModelStatus.tsx` | The download progress bar and "model loaded" message |

The input format matches training: when a previous turn is given it is the first segment and the utterance is the second
(`tokenizer(previous, { text_pair: utterance })`).
