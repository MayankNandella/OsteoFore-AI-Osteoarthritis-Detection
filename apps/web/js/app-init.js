/* ===================== INIT ===================== */
function init(){
  initTheme();
  initRadioGroups();

  document.querySelectorAll("[data-go]").forEach(btn=>
    btn.addEventListener("click", ()=> goStep(Number(btn.dataset.go))));

  initDropzone($("jsonDrop"), $("fileImport"), handleReportFile);
  initDropzone($("xrayDrop"), $("xrayInput"), loadXrayFile);
  initGaitUI();

  $("t-xray-replace").addEventListener("click", ()=>{
    $("xrayPreviewWrap").hidden = true;
    $("xrayDrop").hidden = false;
    if(xrayObjectUrl){ URL.revokeObjectURL(xrayObjectUrl); xrayObjectUrl = null; }
    xrayFile = null;
    $("xrayPreview").removeAttribute("src");
    xrayResult = null;
    renderAnalysis();
    $("analysisMsg").textContent = "";
    $("xrayDrop").focus();
  });
  $("t-xray-analyze").addEventListener("click", analyzeXray);
  $("t-next-5").addEventListener("click", ()=> calculateAndShow(false));
  $("t-print").addEventListener("click", ()=> window.print());
  $("t-restart").addEventListener("click", ()=> location.reload());

  $("langSwitch").addEventListener("change", e=> applyLang(e.target.value));

  applyLang("en");
  document.querySelector('.step[data-step="0"]').classList.add("is-entering");
  OAModel.load().then(ok=>{ OAModel.connected = !!ok; });
  GaitModel.load().then(ok=>{ GaitModel.connected = !!ok; });
  if(window.XrayLocal){
    XrayLocal.load().catch(()=>{});
  }
  if(window.GaitLocal){
    GaitLocal.load().catch(()=>{});
  }else{
    document.addEventListener("DOMContentLoaded", ()=>{
      if(window.GaitLocal) GaitLocal.load().catch(()=>{});
    });
  }
}

document.addEventListener("DOMContentLoaded", () => {
  if (window.Osteofore && Osteofore.layoutReady) {
    Osteofore.layoutReady.then(init);
  } else {
    init();
  }
});

