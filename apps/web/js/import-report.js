/* ===================== DEVICE REPORT IMPORT ===================== */
function showImportMsg(text, isError){
  const el = $("importMsg");
  el.textContent = text;
  el.classList.toggle("error", !!isError);
  el.hidden = false;
}

function handleReportFile(file){
  if(!file) return;
  const reader = new FileReader();
  reader.onload = evt=>{
    try{
      const data = JSON.parse(evt.target.result);
      if(data.gaitScore !== undefined) $("gaitScore").value = data.gaitScore;
      if(data.romScore !== undefined) $("romScore").value = data.romScore;
      if(data.klGrade !== undefined){
        xrayResult = {
          probability: Math.min(4, Math.max(0, Number(data.klGrade))) / 4,
          klGrade: Number(data.klGrade),
          confidence: null,
          source: "device"
        };
        renderAnalysis();
      }
      showImportMsg(dict().msg.imported, false);
    }catch(err){
      showImportMsg(dict().msg.importFailed, true);
    }
  };
  reader.onerror = ()=> showImportMsg(dict().msg.importFailed, true);
  reader.readAsText(file);
}
