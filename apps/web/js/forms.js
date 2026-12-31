/* ===================== RADIO GROUPS ===================== */
function selectPill(row, pill){
  const pills = [...row.querySelectorAll(".radio-pill")];
  pills.forEach(p=>{ p.setAttribute("aria-checked","false"); p.tabIndex = -1; });
  pill.setAttribute("aria-checked","true");
  pill.tabIndex = 0;
  radioState[row.dataset.group] = pill.dataset.value;
}

function initRadioGroups(){
  document.querySelectorAll('.radio-row[role="radiogroup"]').forEach(row=>{
    const pills = [...row.querySelectorAll(".radio-pill")];
    pills.forEach((pill, idx)=>{
      pill.tabIndex = idx === 0 ? 0 : -1;
      pill.addEventListener("click", ()=> selectPill(row, pill));
      pill.addEventListener("keydown", e=>{
        let target = null;
        if(e.key === "ArrowRight" || e.key === "ArrowDown") target = pills[(idx+1) % pills.length];
        else if(e.key === "ArrowLeft" || e.key === "ArrowUp") target = pills[(idx-1+pills.length) % pills.length];
        if(!target) return;
        e.preventDefault();
        target.focus();
        selectPill(row, target);
      });
    });
  });
}
