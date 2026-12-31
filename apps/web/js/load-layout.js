/* Load HTML partials into the page before app init runs. */
window.Osteofore = window.Osteofore || {};

async function loadPartial(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Failed to load ${url}`);
  return res.text();
}

Osteofore.layoutReady = (async () => {
  const root = document.getElementById("app-root");
  const [
    pageBg,
    header,
    progress,
    welcome,
    patientInfo,
    questionnaire,
    sensors,
    gait,
    xray,
    results,
    footer,
  ] = await Promise.all([
    loadPartial("partials/page-bg.html"),
    loadPartial("partials/header.html"),
    loadPartial("partials/progress.html"),
    loadPartial("partials/steps/welcome.html"),
    loadPartial("partials/steps/patient-info.html"),
    loadPartial("partials/steps/questionnaire.html"),
    loadPartial("partials/steps/sensors.html"),
    loadPartial("partials/steps/gait.html"),
    loadPartial("partials/steps/xray.html"),
    loadPartial("partials/steps/results.html"),
    loadPartial("partials/footer.html"),
  ]);

  root.innerHTML = [
    pageBg,
    header,
    progress,
    '<main class="app" id="main">',
    welcome,
    patientInfo,
    questionnaire,
    sensors,
    gait,
    xray,
    results,
    "</main>",
    footer,
  ].join("\n");
})();
