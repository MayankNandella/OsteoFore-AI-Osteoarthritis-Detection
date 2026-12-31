/* DOM helpers */
const $ = id => document.getElementById(id);
const reduceMotion = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches;
const dict = () => T[currentLang];
