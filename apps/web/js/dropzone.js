function initDropzone(zone, input, onFile){
  zone.addEventListener("click", ()=> input.click());
  zone.addEventListener("keydown", e=>{
    if(e.key === "Enter" || e.key === " "){ e.preventDefault(); input.click(); }
  });
  ["dragenter","dragover"].forEach(ev=>
    zone.addEventListener(ev, e=>{ e.preventDefault(); zone.classList.add("dragover"); }));
  ["dragleave","drop"].forEach(ev=>
    zone.addEventListener(ev, e=>{ e.preventDefault(); zone.classList.remove("dragover"); }));
  zone.addEventListener("drop", e=>{
    const file = e.dataTransfer && e.dataTransfer.files[0];
    if(file) onFile(file);
  });
  input.addEventListener("change", e=>{
    const file = e.target.files[0];
    if(file) onFile(file);
    e.target.value = "";
  });
}
