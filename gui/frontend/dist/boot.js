/* Restore the persisted appearance (theme and language) before first
   paint, so a reload never flashes the wrong palette. Surfaces are
   always blurry glass; there is no glass mode to restore. */
(function(){try{
  var lang = localStorage.getItem('falcon-language');
  if(lang === 'ar' || lang === 'fr' || lang === 'en'){
    document.documentElement.setAttribute('lang', lang);
    document.documentElement.setAttribute('dir', lang === 'ar' ? 'rtl' : 'ltr');
  }
  var t = localStorage.getItem('falcon-theme');
  if(t === 'dark' || t === 'light') document.documentElement.setAttribute('data-theme', t);
}catch(e){}})();
