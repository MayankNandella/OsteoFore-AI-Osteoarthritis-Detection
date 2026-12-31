/* ===================== NAVIGATION ===================== */
function buildProgress(){
  const track = $("progressTrack");
  const steps = $("progressSteps");
  if(track.children.length !== TOTAL_STEPS){
    track.innerHTML = "";
    for(let i=0;i<TOTAL_STEPS;i++){
      const seg = document.createElement("div");
      seg.className = "progress-seg";
      seg.appendChild(document.createElement("i"));
      track.appendChild(seg);
    }
  }
  if(steps && steps.children.length !== TOTAL_STEPS){
    steps.innerHTML = "";
    for(let i=0;i<TOTAL_STEPS;i++){
      const dot = document.createElement("div");
      dot.className = "progress-dot";
      const icon = document.createElement("i");
      icon.textContent = String(i + 1);
      const label = document.createElement("span");
      dot.append(icon, label);
      steps.appendChild(dot);
    }
  }
  [...track.children].forEach((seg,i)=> seg.classList.toggle("done", i <= currentStep));
  if(steps){
    [...steps.children].forEach((dot,i)=>{
      dot.classList.toggle("done", i < currentStep);
      dot.classList.toggle("active", i === currentStep);
      const label = dot.querySelector("span");
      if(label) label.textContent = stepNames[currentLang][i] || "";
    });
  }
}

function updateStepLabel(){
  $("stepName").textContent = stepNames[currentLang][currentStep];
  $("stepCount").textContent = (currentStep+1) + " / " + TOTAL_STEPS;
  buildProgress();
}

function goStep(n){
  if(typeof stopGaitCamera === "function" && n !== GAIT_STEP) stopGaitCamera();
  const next = document.querySelector(`.step[data-step="${n}"]`);
  if(!next) return;
  document.querySelectorAll(".step").forEach(s=> s.hidden = true);
  next.hidden = false;
  next.classList.remove("is-entering");
  void next.offsetWidth;
  next.classList.add("is-entering");
  currentStep = n;
  updateStepLabel();
  window.scrollTo({ top:0, behavior: reduceMotion() ? "auto" : "smooth" });
}
