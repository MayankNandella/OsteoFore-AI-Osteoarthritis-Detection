/* ===================== WALKING GAIT ASSESSMENT ===================== */
const GAIT_EXT = /\.(mp4|mov|webm|avi)$/i;
const GAIT_CODES = ["EL", "MD", "SV", "NL"];

let gaitObjectUrl = null;
let gaitFile = null;
let gaitResult = null;
let gaitStream = null;
let gaitRecorder = null;
let gaitRecordingTimer = null;

function gaitClassMeta(code){
  const d = dict();
  const labels = (d.gaitClass && d.gaitClass[code]) || code;
  return labels;
}

function setGaitStatus(key){
  const chip = $("gaitStatus");
  if(!chip) return;
  chip.textContent = dict().status[key];
  chip.classList.toggle("working", key === "working");
  chip.classList.toggle("ok", key === "done");
  chip.classList.toggle("warn", key === "error");
}

function setGaitMetric(id, value){
  const box = $(id);
  if(!box) return;
  const val = box.querySelector(".metric-value");
  const empty = value === null || value === undefined || value === "";
  val.textContent = empty ? "--" : value;
  box.classList.toggle("pending", empty);
}

function renderGaitAnalysis(){
  const probsEl = $("gaitProbs");
  if(!probsEl) return;
  if(gaitResult){
    setGaitStatus("done");
    setGaitMetric("gaitMetricClass", gaitResult.predicted_class);
    setGaitMetric("gaitMetricLabel", gaitResult.predicted_label);
    setGaitMetric("gaitMetricConf", Math.round(gaitResult.confidence * 100) + "%");
    $("gaitMetricClass").classList.remove("nl","el","md","sv");
    $("gaitMetricClass").classList.add((gaitResult.predicted_class || "").toLowerCase());
    probsEl.innerHTML = "";
    GAIT_CODES.forEach(code=>{
      const p = (gaitResult.probabilities && gaitResult.probabilities[code]) || 0;
      const row = document.createElement("div");
      row.className = "gait-prob" + (code === gaitResult.predicted_class ? " is-winner" : "");
      row.innerHTML =
        '<span class="gait-prob-code">'+code+'</span>'+
        '<span class="gait-prob-name">'+gaitClassMeta(code)+'</span>'+
        '<div class="gait-prob-track"><i style="--v:'+p+'"></i></div>'+
        '<span class="gait-prob-val">'+Math.round(p*100)+'%</span>';
      probsEl.appendChild(row);
    });
    $("gaitMsg").textContent = "";
    $("gaitMsg").classList.remove("error");
  }else{
    setGaitStatus("idle");
    setGaitMetric("gaitMetricClass", null);
    setGaitMetric("gaitMetricLabel", null);
    setGaitMetric("gaitMetricConf", null);
    $("gaitMetricClass").classList.remove("nl","el","md","sv");
    probsEl.innerHTML = "";
  }
}

function showGaitError(text){
  const msg = $("gaitMsg");
  msg.textContent = text;
  msg.classList.add("error");
  setGaitStatus("error");
}

function clearGaitVideo(){
  if(gaitObjectUrl){ URL.revokeObjectURL(gaitObjectUrl); gaitObjectUrl = null; }
  gaitFile = null;
  gaitResult = null;
  const preview = $("gaitPreview");
  if(preview) preview.removeAttribute("src");
  $("gaitPreviewWrap").hidden = true;
  renderGaitAnalysis();
  $("gaitMsg").textContent = "";
  $("gaitMsg").classList.remove("error");
}

function loadGaitFile(file){
  if(!file) return;
  const msg = $("gaitMsg");
  msg.classList.remove("error");
  const typeOk = file.type ? /video\/(mp4|quicktime|webm|x-msvideo|avi)/.test(file.type) : GAIT_EXT.test(file.name);
  const nameOk = GAIT_EXT.test(file.name || "");
  if(!typeOk && !nameOk){
    showGaitError(dict().msg.gaitBadType);
    return;
  }
  if(file.size > MAX_GAIT_VIDEO_BYTES){
    showGaitError(dict().msg.gaitTooBig);
    return;
  }
  if(gaitObjectUrl) URL.revokeObjectURL(gaitObjectUrl);
  gaitObjectUrl = URL.createObjectURL(file);
  gaitFile = file;
  $("gaitPreview").src = gaitObjectUrl;
  $("gaitPreviewWrap").hidden = false;
  $("gaitDrop").hidden = true;
  gaitResult = null;
  renderGaitAnalysis();
  msg.textContent = "";
}

function setWalkMode(mode){
  document.querySelectorAll(".walk-mode").forEach(btn=>{
    btn.classList.toggle("is-active", btn.dataset.walkMode === mode);
  });
  $("walkUploadPane").hidden = mode !== "upload";
  $("walkLivePane").hidden = mode !== "live";
  if(mode === "upload"){
    stopGaitCamera();
    $("gaitDrop").hidden = !!gaitFile;
  }else{
    $("gaitDrop").hidden = false;
  }
}

async function startGaitCamera(){
  const msg = $("gaitMsg");
  msg.classList.remove("error");
  try{
    gaitStream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: { facingMode: "user", width: { ideal: 1280 }, height: { ideal: 720 } }
    });
  }catch(err){
    showGaitError(dict().msg.gaitCamDenied);
    return;
  }
  const live = $("gaitLive");
  live.srcObject = gaitStream;
  $("t-walk-cam-start").hidden = true;
  $("t-walk-cam-stop").hidden = false;
  $("t-walk-record").disabled = false;
  $("gaitLiveHud").querySelector("span").textContent = dict()["walk-live-hint"];
}

function stopGaitCamera(){
  if(gaitRecordingTimer){ clearInterval(gaitRecordingTimer); gaitRecordingTimer = null; }
  if(gaitRecorder && gaitRecorder.state === "recording"){
    try{ gaitRecorder.stop(); }catch(err){}
  }
  gaitRecorder = null;
  if(gaitStream){
    gaitStream.getTracks().forEach(t=> t.stop());
    gaitStream = null;
  }
  const live = $("gaitLive");
  if(live) live.srcObject = null;
  const startBtn = $("t-walk-cam-start");
  const stopBtn = $("t-walk-cam-stop");
  const recBtn = $("t-walk-record");
  if(startBtn) startBtn.hidden = false;
  if(stopBtn) stopBtn.hidden = true;
  if(recBtn) recBtn.disabled = true;
  const bar = $("gaitLiveProgress");
  if(bar){ bar.hidden = true; bar.querySelector("i").style.width = "0%"; }
}

function pickRecorderMime(){
  const types = [
    "video/webm;codecs=vp8",
    "video/webm",
    "video/mp4"
  ];
  if(!window.MediaRecorder) return "";
  return types.find(t=> MediaRecorder.isTypeSupported(t)) || "";
}

function recordGaitWalk(){
  if(!gaitStream) return;
  const mime = pickRecorderMime();
  const chunks = [];
  try{
    gaitRecorder = mime ? new MediaRecorder(gaitStream, { mimeType: mime }) : new MediaRecorder(gaitStream);
  }catch(err){
    showGaitError(dict().msg.gaitFailed);
    return;
  }
  $("t-walk-record").disabled = true;
  $("gaitLiveProgress").hidden = false;
  $("gaitLiveHud").querySelector("span").textContent = dict().msg.gaitRecording;
  const started = performance.now();
  gaitRecordingTimer = setInterval(()=>{
    const p = Math.min(1, (performance.now() - started) / (GAIT_LIVE_SECONDS * 1000));
    $("gaitLiveProgress").querySelector("i").style.width = (p * 100) + "%";
  }, 80);

  gaitRecorder.ondataavailable = e=>{ if(e.data && e.data.size) chunks.push(e.data); };
  gaitRecorder.onstop = ()=>{
    if(gaitRecordingTimer){ clearInterval(gaitRecordingTimer); gaitRecordingTimer = null; }
    $("gaitLiveProgress").hidden = true;
    $("t-walk-record").disabled = !gaitStream;
    const type = (gaitRecorder && gaitRecorder.mimeType) || "video/webm";
    const blob = new Blob(chunks, { type });
    const ext = type.includes("mp4") ? "mp4" : "webm";
    const file = new File([blob], "live-walk." + ext, { type });
    loadGaitFile(file);
    $("gaitDrop").hidden = true;
    analyzeGait();
  };
  gaitRecorder.start();
  setTimeout(()=>{
    if(gaitRecorder && gaitRecorder.state === "recording") gaitRecorder.stop();
  }, GAIT_LIVE_SECONDS * 1000);
}

async function analyzeGait(){
  const msg = $("gaitMsg");
  const btn = $("t-walk-analyze");
  if(!gaitFile){
    showGaitError(dict().msg.gaitBadType);
    return;
  }
  btn.disabled = true;
  setGaitStatus("working");
  msg.classList.remove("error");
  msg.innerHTML = '<span class="spinner" aria-hidden="true"></span>' + dict().msg.gaitAnalyzing;
  try{
    const local = window.GaitLocal;
    if(!local) throw new Error("ORT_MISSING");
    const out = await local.predictFromVideo($("gaitPreview"));
    gaitResult = out;
    renderGaitAnalysis();
  }catch(err){
    gaitResult = null;
    renderGaitAnalysis();
    const key = err && (err.message === "MODEL_NOT_CONNECTED" || err.message === "ORT_MISSING")
      ? "gaitNoModel"
      : (err && err.message === "NOT_ENOUGH_POSE" ? "gaitFailed" : "gaitFailed");
    msg.textContent = dict().msg[key];
    if(key === "gaitFailed"){ msg.classList.add("error"); setGaitStatus("error"); }
    else setGaitStatus("idle");
  }finally{
    btn.disabled = false;
  }
}

function initGaitUI(){
  initDropzone($("gaitDrop"), $("gaitInput"), loadGaitFile);

  document.querySelectorAll(".walk-mode").forEach(btn=>{
    btn.addEventListener("click", ()=> setWalkMode(btn.dataset.walkMode));
  });

  $("t-walk-replace").addEventListener("click", ()=>{
    clearGaitVideo();
    $("gaitDrop").hidden = $("walkUploadPane").hidden;
    if(!$("gaitDrop").hidden) $("gaitDrop").focus();
  });
  $("t-walk-analyze").addEventListener("click", analyzeGait);
  $("t-walk-cam-start").addEventListener("click", startGaitCamera);
  $("t-walk-cam-stop").addEventListener("click", stopGaitCamera);
  $("t-walk-record").addEventListener("click", recordGaitWalk);
}
