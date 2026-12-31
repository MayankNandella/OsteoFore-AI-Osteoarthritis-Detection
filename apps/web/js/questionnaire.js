/* ===================== QUESTIONNAIRE ===================== */
function buildQuestionnaire(){
  const d = dict();
  const container = $("questionnaireList");
  container.innerHTML = "";
  d.questions.forEach((q,i)=>{
    const block = document.createElement("div");
    block.className = "q-block";
    block.style.setProperty("--i", i);

    const label = document.createElement("div");
    label.className = "q-text";
    label.id = "q-label-" + i;
    const num = document.createElement("span");
    num.className = "q-num";
    num.textContent = (i+1) + ".";
    const txt = document.createElement("span");
    txt.textContent = q;
    label.append(num, txt);
    block.appendChild(label);

    const likert = document.createElement("div");
    likert.className = "likert";
    likert.setAttribute("role","radiogroup");
    likert.setAttribute("aria-labelledby", label.id);

    const buttons = d.likert.map((opt,val)=>{
      const b = document.createElement("button");
      b.type = "button";
      b.className = "likert-opt";
      b.setAttribute("role","radio");
      b.textContent = opt;
      const checked = answers[i] === val;
      b.setAttribute("aria-checked", checked ? "true" : "false");
      b.tabIndex = checked || (answers[i] === undefined && val === 0) ? 0 : -1;
      b.addEventListener("click", ()=>{
        answers[i] = val;
        syncLikert(likert, val);
        checkQuestionnaireComplete();
      });
      likert.appendChild(b);
      return b;
    });

    buttons.forEach((b, idx)=>{
      b.addEventListener("keydown", e=>{
        let target = null;
        if(e.key === "ArrowRight" || e.key === "ArrowDown") target = buttons[(idx+1) % buttons.length];
        else if(e.key === "ArrowLeft" || e.key === "ArrowUp") target = buttons[(idx-1+buttons.length) % buttons.length];
        if(!target) return;
        e.preventDefault();
        target.focus();
        target.click();
      });
    });

    block.appendChild(likert);
    container.appendChild(block);
  });
  checkQuestionnaireComplete();
}

function syncLikert(group, selectedVal){
  [...group.children].forEach((b,idx)=>{
    const on = idx === selectedVal;
    b.setAttribute("aria-checked", on ? "true" : "false");
    b.tabIndex = on ? 0 : -1;
  });
}

function checkQuestionnaireComplete(){
  const done = dict().questions.every((_,i)=> answers[i] !== undefined);
  $("t-next-2").disabled = !done;
}
