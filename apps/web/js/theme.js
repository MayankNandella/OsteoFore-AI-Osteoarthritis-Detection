/* ===================== THEME ===================== */
const THEME_KEY = "osteofore-theme";

function systemPrefersDark(){
  return window.matchMedia("(prefers-color-scheme: dark)").matches;
}
function themeIsDark(){
  const forced = document.documentElement.getAttribute("data-theme");
  return forced ? forced === "dark" : systemPrefersDark();
}
function applyTheme(mode){
  if(mode) document.documentElement.setAttribute("data-theme", mode);
  else document.documentElement.removeAttribute("data-theme");
  const meta = document.querySelector('meta[name="theme-color"]:not([media])');
  if(meta) meta.setAttribute("content", themeIsDark() ? "#0D1513" : "#F7F9F8");
}
function initTheme(){
  let saved = null;
  try{ saved = localStorage.getItem(THEME_KEY); }catch(e){}
  if(saved === "light" || saved === "dark") applyTheme(saved);
  $("themeToggle").addEventListener("click", ()=>{
    const next = themeIsDark() ? "light" : "dark";
    applyTheme(next);
    try{ localStorage.setItem(THEME_KEY, next); }catch(e){}
  });
}
