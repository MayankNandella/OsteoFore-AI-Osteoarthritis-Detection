/* ===================== SCORING ===================== */
function countUp(el, target){
  if(reduceMotion()){ el.textContent = target; return; }
  const dur = 750, start = performance.now();
  const tick = now=>{
    const p = Math.min(1, (now - start) / dur);
    el.textContent = Math.round(target * (1 - Math.pow(1 - p, 3)));
    if(p < 1) requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}

function calculateAndShow(silent){
  const d = dict();

  const totalQ = Object.values(answers).reduce((a,b)=>a+b,0);
  const maxQ = d.questions.length * 4;
  const qScore = maxQ ? Math.round((totalQ/maxQ)*100) : 0;

  const age = parseInt($("age").value) || 0;
  const ageScore = age >= 65 ? 100 : age >= 50 ? 65 : age >= 35 ? 30 : 10;
  const bmi = parseInt(radioState["bmi"] || 0);
  const occ = parseInt(radioState["occupation"] || 0);
  const injury = parseInt(radioState["injury"] || 0);
  const family = parseInt(radioState["family"] || 0);
  const riskFactorScore = Math.round(
    (ageScore*0.4) + (bmi/2*100*0.2) + (occ/2*100*0.2) + (injury*100*0.1) + (family*100*0.1)
  );

  const gait = Math.min(100, Math.max(0, parseInt($("gaitScore").value) || 0));
  const rom = Math.min(100, Math.max(0, parseInt($("romScore").value) || 0));
  const sensorScore = Math.round((gait + rom)/2);

  const hasImaging = !!xrayResult;
  const imagingScore = hasImaging ? Math.round(xrayResult.probability * 100) : null;
  const hasGait = !!gaitResult;
  const gaitSeverity = { NL: 8, EL: 38, MD: 68, SV: 95 };
  const gaitScoreAI = hasGait
    ? (gaitSeverity[gaitResult.predicted_class] ?? Math.round((1 - (gaitResult.probabilities.NL || 0)) * 100))
    : null;

  let composite;
  const rows = [];
  if(hasImaging && hasGait){
    composite = qScore*0.25 + sensorScore*0.20 + gaitScoreAI*0.25 + imagingScore*0.20 + riskFactorScore*0.10;
    rows.push([d.breakdown.questionnaire, qScore, "25%"]);
    rows.push([d.breakdown.sensors, sensorScore, "20%"]);
    rows.push([d.breakdown.gait, gaitScoreAI, "25%"]);
    rows.push([d.breakdown.imaging, imagingScore, "20%"]);
    rows.push([d.breakdown.risk, riskFactorScore, "10%"]);
  }else if(hasGait){
    composite = qScore*0.30 + sensorScore*0.25 + gaitScoreAI*0.30 + riskFactorScore*0.15;
    rows.push([d.breakdown.questionnaire, qScore, "30%"]);
    rows.push([d.breakdown.sensors, sensorScore, "25%"]);
    rows.push([d.breakdown.gait, gaitScoreAI, "30%"]);
    rows.push([d.breakdown.risk, riskFactorScore, "15%"]);
  }else if(hasImaging){
    composite = qScore*0.30 + sensorScore*0.30 + imagingScore*0.25 + riskFactorScore*0.15;
    rows.push([d.breakdown.questionnaire, qScore, "30%"]);
    rows.push([d.breakdown.sensors, sensorScore, "30%"]);
    rows.push([d.breakdown.imaging, imagingScore, "25%"]);
    rows.push([d.breakdown.risk, riskFactorScore, "15%"]);
  }else{
    composite = qScore*0.40 + sensorScore*0.40 + riskFactorScore*0.20;
    rows.push([d.breakdown.questionnaire, qScore, "40%"]);
    rows.push([d.breakdown.sensors, sensorScore, "40%"]);
    rows.push([d.breakdown.risk, riskFactorScore, "20%"]);
  }
  composite = Math.round(composite);

  let bandKey;
  if(composite < 30) bandKey = "low";
  else if(composite < 55) bandKey = "moderate";
  else if(composite < 75) bandKey = "high";
  else bandKey = "veryhigh";

  $("scoreCard").className = "score-card " + bandKey;
  $("finalBand").textContent = d.bands[bandKey];
  if(silent) $("finalScore").textContent = composite;
  else countUp($("finalScore"), composite);

  const bd = $("breakdown");
  bd.innerHTML = "";
  rows.forEach(([label,val,weight], i)=>{
    const row = document.createElement("div");
    row.className = "bar-row";

    const lab = document.createElement("div");
    lab.className = "bar-label";
    lab.textContent = label;
    const tag = document.createElement("span");
    tag.className = "tag";
    tag.textContent = weight;
    lab.appendChild(tag);

    const track = document.createElement("div");
    track.className = "bar-track";
    const fill = document.createElement("div");
    fill.className = "bar-fill";
    fill.style.setProperty("--v", val/100);
    fill.style.animationDelay = (i*70 + 120) + "ms";
    track.appendChild(fill);

    const num = document.createElement("div");
    num.className = "bar-val";
    num.textContent = val;

    row.append(lab, track, num);
    bd.appendChild(row);
  });

  $("guidanceText").textContent = d.guidance[bandKey].text;
  const gl = $("guidanceList");
  gl.innerHTML = "";
  d.guidance[bandKey].list.forEach(item=>{
    const li = document.createElement("li");
    li.textContent = item;
    gl.appendChild(li);
  });

  if(!silent) goStep(RESULTS_STEP);
}
