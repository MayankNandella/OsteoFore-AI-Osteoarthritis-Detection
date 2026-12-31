# Osteofore web app

Offline-first osteoarthritis risk screening for community health workers in
Northeast India. Static site with no build step and no npm dependencies.

## Structure

```
apps/web/
├── index.html                 # Minimal shell (loads partials + scripts)
├── partials/
│   ├── page-bg.html
│   ├── header.html
│   ├── progress.html
│   ├── footer.html
│   └── steps/
│       ├── welcome.html
│       ├── patient-info.html
│       ├── questionnaire.html
│       ├── sensors.html
│       ├── xray.html
│       └── results.html
├── css/
│   ├── main.css               # Imports all CSS modules
│   ├── tokens.css
│   ├── base.css
│   ├── layout.css
│   ├── motion.css
│   ├── hero.css
│   ├── print.css
│   └── components/
│       ├── panels.css
│       ├── forms.css
│       ├── xray.css
│       └── results.css
└── js/
    ├── load-layout.js         # Fetches and assembles HTML partials
    ├── config.js              # Constants and API_BASE
    ├── state.js               # Shared runtime state
    ├── utils.js               # DOM helpers
    ├── model.js               # X-ray API adapter
    ├── theme.js
    ├── language.js
    ├── questionnaire.js
    ├── forms.js
    ├── navigation.js
    ├── import-report.js
    ├── dropzone.js
    ├── xray.js
    ├── scoring.js
    ├── app-init.js            # Entry point
    └── i18n/
        ├── translations.js    # All UI strings (5 languages)
        └── step-names.js
```

## Run locally

Serve the folder (required so partials can load via fetch):

```bash
cd apps/web
python -m http.server 3000
```

Open [http://localhost:3000](http://localhost:3000). Opening `index.html` directly from disk will not work because partials are loaded with `fetch`.

## Screening flow

1. Welcome, worker and patient identifiers
2. Patient background and risk factors
3. WOMAC-lite questionnaire (10 items)
4. Gait and wearable sensor scores, or JSON import from the screening kit
5. Knee X-ray upload and **on-device** KL-grade analysis (optional; ResNet + quantum SVM)
6. Weighted risk score, contributing factors and referral guidance

## Scoring

With an X-ray result: questionnaire 30%, sensors 30%, X-ray 25%, background 15%.
Without one: questionnaire 40%, sensors 40%, background 20%.

## Languages

English, Hindi, Assamese, Bengali and Nepali. Strings live in the `T` object in
`js/i18n/translations.js`; add a language by adding one entry there plus one in
`js/i18n/step-names.js`.

## Connecting the model

`API_BASE` in `js/config.js` points at localhost during local API use.
X-ray analysis runs **in the browser** from `models/xray_hqnn_features.onnx` and
`models/xray_qsvm.json` (same pipeline as `xray/knee-oa-portal`). The optional
API `POST /predict` is a fallback when `XrayLocal` is unavailable.

## Accessibility

WCAG AA contrast in both themes, keyboard-navigable radio groups, visible focus
rings, `prefers-reduced-motion` and `prefers-color-scheme` support.
