/* ===================== LANGUAGE ===================== */
const LANG_TAGS = { en:"en", hi:"hi", as:"as", bn:"bn", ne:"ne" };

function applyLang(lang){
  currentLang = lang;
  const d = dict();
  document.documentElement.lang = LANG_TAGS[lang] || "en";
  document.querySelectorAll("[id^='t-']").forEach(el=>{
    const key = el.id.replace("t-","");
    if(d[key] !== undefined) el.textContent = d[key];
  });
  $("t-brand").textContent = d.brand;
  const brandFooter = $("t-brand-footer");
  if(brandFooter && d["brand-footer"]) brandFooter.textContent = d["brand-footer"];
  buildQuestionnaire();
  updateStepLabel();
  renderAnalysis();
  if(typeof renderGaitAnalysis === "function") renderGaitAnalysis();
  if(currentStep === RESULTS_STEP) calculateAndShow(true);
}
