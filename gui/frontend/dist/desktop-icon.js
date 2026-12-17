/* Desktop icon picker (Tauri only). In a plain browser the tiles still
   render, but picking only previews: the real change needs the app. */
(function(){
  var grid = document.getElementById('iconPickGrid');
  var status = document.getElementById('iconPickStatus');
  if(!grid || !status) return;
  var core = window.__TAURI__ && window.__TAURI__.core;
  function invoke(cmd, args){
    if(!core || typeof core.invoke !== 'function') return null;
    return core.invoke(cmd, args || {});
  }
  function tr(key, params){
    return window.FalconI18n ? window.FalconI18n.t(key, params) : key;
  }
  /* Last status as key plus params, so a language switch can
     repaint it; icon names resolve from the translated tiles. */
  var lastStatus = null;
  function setStatus(key, params, suffixKey){
    lastStatus = { key: key, params: params || {}, suffixKey: suffixKey || null };
    paintStatus();
  }
  function paintStatus(){
    if(!lastStatus) return;
    var params = {};
    Object.keys(lastStatus.params).forEach(function(k){
      params[k] = k === 'iconId' ? labelOf(lastStatus.params[k]) : lastStatus.params[k];
    });
    if(params.iconId !== undefined){ params.name = params.iconId; delete params.iconId; }
    status.textContent = tr(lastStatus.key, params) +
      (lastStatus.suffixKey ? tr(lastStatus.suffixKey) : '');
  }
  function report(level, message){
    var p = invoke('report_frontend_event', {level: level, message: message});
    if(p && p.catch) p.catch(function(){});
  }
  function mark(id){
    grid.querySelectorAll('.icon-pick').forEach(function(b){
      var on = b.getAttribute('data-icon-style') === id;
      b.classList.toggle('selected', on);
      b.setAttribute('aria-pressed', on ? 'true' : 'false');
    });
  }
  function labelOf(id){
    var el = grid.querySelector('[data-icon-style="' + id + '"] .icon-pick-name');
    return el ? el.textContent : id;
  }
  function init(){
    var p = invoke('get_desktop_icon');
    if(!p){
      setStatus('settings.iconPickerDesktopOnly');
      mark('falcon-glass-dark');
      return;
    }
    p.then(function(state){
      mark(state.current);
      setStatus('settings.iconCurrent', { iconId: state.current });
      report('info', 'desktop icon picker ready: ' + state.styles.length + ' styles, current ' + state.current);
    }).catch(function(err){
      /* Signed out at the lock screen is expected, not an error:
         the picker reads again when Settings is first opened. */
      if(String(err).indexOf('signed out') !== -1) return;
      setStatus('settings.iconReadFailed', { error: String(err) });
      report('error', 'get_desktop_icon failed: ' + err);
    });
  }
  grid.addEventListener('click', function(e){
    var b = e.target.closest ? e.target.closest('.icon-pick') : null;
    if(!b) return;
    var id = b.getAttribute('data-icon-style');
    var p = invoke('set_desktop_icon', {style: id});
    if(!p){
      mark(id);
      setStatus('settings.iconPreviewOnly', { iconId: id });
      return;
    }
    p.then(function(rep){
      mark(rep.style);
      setStatus('settings.iconSetTo', { iconId: rep.style },
        rep.cache_refreshed ? null : 'settings.iconLogoutNote');
      if(typeof toast === 'function') toast(tr('settings.iconUpdated'),
        tr('settings.iconNowApp', { name: labelOf(rep.style) }), 'check_circle');
      report('info', 'desktop icon set: ' + rep.style + ' -> ' + rep.desktop_path);
    }).catch(function(err){
      setStatus('settings.iconSetFailed', { error: String(err) });
      report('error', 'set_desktop_icon failed: ' + err);
    });
  });
  var settingsNav = document.querySelector('[data-page="settings"]');
  if(settingsNav) settingsNav.addEventListener('click', init);
  if(window.FalconI18n) window.FalconI18n.onChange(paintStatus);
  if(document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
})();
