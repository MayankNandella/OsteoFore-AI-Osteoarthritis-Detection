/* ===================== X-RAY ===================== */
function setAnalysisStatus(key){
  const chip = $("analysisStatus");
  chip.textContent = dict().status[key];
  chip.classList.toggle("working", key === "working");
  chip.classList.toggle("ok", key === "done");
  chip.classList.toggle("warn", key === "error");
}

function setMetric(id, value){
  const box = $(id);
  const val = box.querySelector(".metric-value");
  const empty = value === null || value === undefined;
  val.textContent = empty ? "--" : value;
  box.classList.toggle("pending", empty);
}

function renderAnalysis(){
  if(xrayResult){
    setAnalysisStatus("done");
    setMetric("metricProb", Math.round(xrayResult.probability * 100) + "%");
    setMetric("metricGrade", xrayResult.klGrade === null ? null : String(xrayResult.klGrade));
    setMetric("metricConf", xrayResult.confidence === null || xrayResult.confidence === undefined
      ? null : Math.round(xrayResult.confidence * 100) + "%");
    $("analysisMsg").textContent = "";
    $("analysisMsg").classList.remove("error");
  }else{
    setAnalysisStatus("idle");
    setMetric("metricProb", null);
    setMetric("metricGrade", null);
    setMetric("metricConf", null);
  }
}

function showXrayError(text){
  const msg = $("analysisMsg");
  msg.textContent = text;
  msg.classList.add("error");
  setAnalysisStatus("error");
}

function loadXrayFile(file){
  if(!file) return;
  const msg = $("analysisMsg");
  msg.classList.remove("error");
  if(!/^image\/(png|jpeg|webp)$/.test(file.type)){
    showXrayError(dict().msg.badType);
    return;
  }
  if(file.size > MAX_XRAY_BYTES){
    showXrayError(dict().msg.tooBig);
    return;
  }
  if(xrayObjectUrl) URL.revokeObjectURL(xrayObjectUrl);
  xrayObjectUrl = URL.createObjectURL(file);
  xrayFile = file;
  $("xrayPreview").src = xrayObjectUrl;
  $("xrayPreviewWrap").hidden = false;
  $("xrayDrop").hidden = true;
  xrayResult = null;
  renderAnalysis();
  msg.textContent = "";
}

async function analyzeXray(){
  const msg = $("analysisMsg");
  const btn = $("t-xray-analyze");
  btn.disabled = true;
  setAnalysisStatus("working");
  msg.classList.remove("error");
  msg.innerHTML = '<span class="spinner" aria-hidden="true"></span>' + dict().msg.analyzing;
  try{
    let out;
    if(window.XrayLocal){
      out = await window.XrayLocal.predictFromImage($("xrayPreview"));
    }else{
      out = await OAModel.predict($("xrayPreview"));
    }
    xrayResult = { confidence: null, klGrade: null, ...out, source:"model" };
    renderAnalysis();
  }catch(err){
    xrayResult = null;
    renderAnalysis();
    const key = err && (err.message === "MODEL_NOT_CONNECTED" || err.message === "ORT_MISSING")
      ? "noModel" : "failed";
    msg.textContent = dict().msg[key];
    if(key === "failed"){ msg.classList.add("error"); setAnalysisStatus("error"); }
    else setAnalysisStatus("idle");
  }finally{
    btn.disabled = false;
  }
}
