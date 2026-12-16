/* Restore the persisted appearance (theme + glass mode) before first
   paint, so a reload never flashes the wrong palette or glass mode. */
(function(){try{
  var lang = localStorage.getItem('falcon-language');
  if(lang === 'ar' || lang === 'fr' || lang === 'en'){
    document.documentElement.setAttribute('lang', lang);
    document.documentElement.setAttribute('dir', lang === 'ar' ? 'rtl' : 'ltr');
  }
  var t = localStorage.getItem('falcon-theme');
  if(t === 'dark' || t === 'light') document.documentElement.setAttribute('data-theme', t);
  var gv = localStorage.getItem('falcon-glass-value');
  var gnum = (gv !== null && gv !== '') ? parseFloat(gv) : NaN;
  if(isNaN(gnum)){
    var g = localStorage.getItem('falcon-glass-mode');
    gnum = (g === 'blurry') ? 50 : (g === 'minimal') ? 100 : 0;
  }
  gnum = Math.max(0, Math.min(100, gnum));
  document.documentElement.setAttribute('data-glass-value', String(gnum));
  document.documentElement.setAttribute('data-glass', gnum < 25 ? 'liquid' : gnum > 75 ? 'minimal' : gnum < 50 ? 'liquid' : 'blurry');
  // interpolated params before first paint
  var t1, amp, blur, cop;
  if(gnum <= 50){ t1 = gnum/50; amp = 34*(1-t1); blur = 1+15*t1; cop = 1-t1; }
  else { t1 = (gnum-50)/50; amp = 0; blur = 16*(1-t1); cop = 0; }
  document.documentElement.style.setProperty('--glass-blur', blur.toFixed(2)+'px');
  document.documentElement.style.setProperty('--glass-canvas-opacity', cop.toFixed(3));
  document.documentElement.style.setProperty('--glass-amp', amp.toFixed(2));
  document.documentElement.style.setProperty('--lens-milk', (gnum <= 50 ? gnum/50 : 1).toFixed(3));
}catch(e){}})();
