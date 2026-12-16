(function(){
  "use strict";
  var toasts = document.getElementById('toasts');
  /* i18n shortcut: falls back to the key when i18n.js is absent,
     and to English inside i18n.js when a locale lacks the key. */
  function tr(key, params){
    return window.FalconI18n ? window.FalconI18n.t(key, params) : key;
  }
  function trPlural(key, count, params){
    return window.FalconI18n ? window.FalconI18n.plural(key, count, params) : key;
  }
  /* Backend status words are a closed set in practice; known
     values translate, anything new passes through as reported
     instead of being hidden or guessed at. */
  function statusLabel(raw){
    var key = 'status.' + String(raw || '').toLowerCase().replace(/[^a-z]/g, '');
    var known = ['running', 'stopped', 'idle', 'disabled', 'unavailable', 'loaded', 'active'];
    return known.indexOf(String(raw || '').toLowerCase()) !== -1 ? tr(key) : String(raw || '');
  }
  function toast(title, body, icon){
    var t = document.createElement('div'); t.className = 'toast';
    var iconName = /^[a-z_]+$/.test(icon || '') ? icon : 'check_circle';
    t.innerHTML = '<span class="ms">' + iconName + '</span><div style="flex:1"><b></b><p></p></div>';
    t.querySelector('b').textContent = title;
    t.querySelector('p').textContent = body || '';
    if(!body) t.querySelector('p').remove();
    toasts.appendChild(t);
    if(icon === 'error'){
      var alertBox = document.getElementById('toastAlert');
      if(alertBox) alertBox.textContent = title + (body ? '. ' + body : '');
    }
    setTimeout(function(){ t.style.opacity = '0'; t.style.transition = 'opacity .3s'; setTimeout(function(){ t.remove(); }, 320); }, 3400);
  }
  function protoToast(){ toast(tr('common.notImplemented'), tr('common.notImplementedBody'), 'science'); }
  function copyToast(){ toast(tr('common.copied'), '', 'check_circle'); }
  function copyText(txt){
    if(navigator.clipboard && navigator.clipboard.writeText){ navigator.clipboard.writeText(txt).then(copyToast, copyToast); }
    else { copyToast(); }
  }

  /* Page switching */
  var navItems = document.querySelectorAll('.nav-item');
  /* Page data loads lazily: only the visible page's backend calls run
     at load (sidebar status, model pill, rail). The rest fire once, on
     first show of their page, so a cold start does not pay for ten
     hidden pages. */
  var pageDataDone = {};
  /* Account epoch: bumped by clearAccountState() on sign-out and on
     sign-in. Every async loader captures it and drops its result if
     it changed, so a slow fetch for account A cannot repaint account
     B's pages after a switch. */
  var accountEpoch = 0;
  /* Snapshot of the static controls as shipped in the markup (search
     boxes, selects, segs, tabs, drawer picks). clearAccountState()
     restores them, so typed text and picked options from the old
     account do not carry over. Theme seg and glass slider are
     appearance, per-install, and are left alone. */
  var initialControls = [];
  document.querySelectorAll('#app input, #app textarea, #app select, .backdrop input, .backdrop textarea, .backdrop select, .drawer-wrap input, .drawer-wrap textarea, .drawer-wrap select').forEach(function(el){
    if(el.id === 'glassSlider') return;
    initialControls.push({ el: el, value: el.value, checked: el.checked, index: el.selectedIndex });
  });
  var initialActive = [];
  document.querySelectorAll('.seg, .tabs').forEach(function(group){
    if(group.id === 'themeSeg' || group.id === 'languageSeg') return;
    var btns = group.querySelectorAll('button');
    var on = -1;
    btns.forEach(function(b, i){ if(b.classList.contains('active')) on = i; });
    initialActive.push({ btns: btns, on: on });
  });
  var initialPicks = [];
  document.querySelectorAll('.app-pick, .radio-row, .c-tab').forEach(function(el){
    initialPicks.push({ el: el, on: el.classList.contains('active') || el.classList.contains('sel') });
  });
  var initialSelects = [];
  document.querySelectorAll('.glass-select').forEach(function(wrap){
    var label = wrap.querySelector('.glass-select-value');
    var opts = wrap.querySelectorAll('.glass-option');
    var on = -1;
    opts.forEach(function(o, i){ if(o.getAttribute('aria-selected') === 'true') on = i; });
    initialSelects.push({ label: label, text: label ? label.textContent : '', opts: opts, on: on });
  });
  function loadPageData(id){
    if(id === 'vault'){ if(window.FalconVault) window.FalconVault.onShow(); return; }
    if(pageDataDone[id]) return;
    pageDataDone[id] = true;
    if(id === 'activity' && window.__falconPageData) window.__falconPageData.activity();
    if((id === 'models' || id === 'settings') && window.__falconPageData) window.__falconPageData.storage();
    if(id === 'models'){ loadModels(); loadSuggestion(); loadRuntimeBudget(); }
    else if(id === 'settings') loadAccountSettings();
    else if(id === 'engines') loadEngines();
    else if(id === 'mcp') loadMcp();
    else if(id === 'api') loadApiKeys();
    else if(id === 'conversations') loadConversations();
    else if(id === 'projects') loadProjects();
    else if(id === 'agents') loadMissions();
    else if(id === 'terminal' && window.FalconTerminal) window.FalconTerminal.onShow();
  }
  function showPage(id){
    document.querySelectorAll('.page').forEach(function(p){ p.classList.toggle('visible', p.id === 'page-' + id); });
    navItems.forEach(function(n){
      var on = n.getAttribute('data-page') === id;
      n.classList.toggle('active', on);
      if(on) n.setAttribute('aria-current', 'page'); else n.removeAttribute('aria-current');
    });
    document.getElementById('pages').scrollTop = 0;
    loadPageData(id);
    glideNavLens(false);
  }

  /* Nav lens glide: a real glass element springs from the old nav item
     to the new one (easeOutBack, ~540ms), and the canvas engine
     re-renders its refraction on every animation frame, so the warp is
     live mid-slide like the reference video - not a jump cut. Under
     prefers-reduced-motion (or outside Liquid mode, where CSS hides
     the element) the switch is instant via the ::after bubble. */
  var reduceMotion = !!(window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches);
  var sbNavEl = document.getElementById('sbNav');
  var navGlide = document.createElement('span');
  navGlide.className = 'nav-glide'; navGlide.setAttribute('aria-hidden', 'true');
  if(sbNavEl) sbNavEl.appendChild(navGlide);
  var glidePos = null, glideRaf = null;
  function glideGeom(item){
    /* the sidebar lens is a FULL-ROW glass bar: exactly the option's
       own size (full row width and height), not a compact bubble */
    return { left: item.offsetLeft, top: item.offsetTop, width: item.offsetWidth, height: item.offsetHeight };
  }
  function setGlide(g){
    navGlide.style.left = g.left + 'px';
    navGlide.style.top = g.top + 'px';
    navGlide.style.width = g.width + 'px';
    navGlide.style.height = g.height + 'px';
    glidePos = { left: g.left, top: g.top, width: g.width, height: g.height };
  }
  function glideNavLens(instant){
    var item = document.querySelector('.nav-item.active');
    if(!item || !sbNavEl) return;
    var to = glideGeom(item);
    if(instant || reduceMotion || !glidePos || document.documentElement.getAttribute('data-glass') !== 'liquid'){
      if(glideRaf) cancelAnimationFrame(glideRaf);
      glideRaf = null;
      setGlide(to);
      if(window.__lg && window.__lg.renderAll) window.__lg.renderAll();
      return;
    }
    if(Math.abs(to.left - glidePos.left) < 0.5 && Math.abs(to.top - glidePos.top) < 0.5 && Math.abs(to.width - glidePos.width) < 0.5) return;
    if(glideRaf) cancelAnimationFrame(glideRaf);
    var from = { left: glidePos.left, top: glidePos.top, width: glidePos.width, height: glidePos.height };
    var start = null, DUR = 540;
    function frame(now){
      if(!start) start = now;
      var t = Math.min(1, (now - start) / DUR);
      var c1 = 1.15, c3 = c1 + 1; /* easeOutBack: slight overshoot = spring settle */
      var e = 1 + c3 * Math.pow(t - 1, 3) + c1 * Math.pow(t - 1, 2);
      setGlide({ left: from.left + (to.left - from.left) * e, top: from.top + (to.top - from.top) * e, width: from.width + (to.width - from.width) * e, height: from.height + (to.height - from.height) * e });
      if(window.__lg && window.__lg.renderAll) window.__lg.renderAll(); /* live refraction mid-slide */
      if(t < 1) glideRaf = requestAnimationFrame(frame);
      else { glideRaf = null; setGlide(to); if(window.__lg && window.__lg.renderAll) window.__lg.renderAll(); }
    }
    glideRaf = requestAnimationFrame(frame);
  }
  window.addEventListener('resize', function(){ glideNavLens(true); });
  setTimeout(function(){ glideNavLens(true); }, 650);
  navItems.forEach(function(n){ n.addEventListener('click', function(){ showPage(n.getAttribute('data-page')); }); });
  if(sbNavEl) sbNavEl.addEventListener('keydown', function(e){
    if(e.key !== 'ArrowDown' && e.key !== 'ArrowUp' && e.key !== 'Home' && e.key !== 'End') return;
    var items = Array.prototype.slice.call(navItems);
    var idx = items.indexOf(document.activeElement);
    if(idx === -1) return;
    e.preventDefault();
    var next = e.key === 'Home' ? 0
      : e.key === 'End' ? items.length - 1
      : (idx + (e.key === 'ArrowDown' ? 1 : -1) + items.length) % items.length;
    items[next].focus();
  });
  document.querySelectorAll('[data-goto]').forEach(function(b){ b.addEventListener('click', function(){ showPage(b.getAttribute('data-goto')); }); });

  /* Sidebar collapse */
  document.getElementById('collapseBtn').addEventListener('click', function(){
    document.getElementById('app').classList.toggle('collapsed');
    setTimeout(function(){ glideNavLens(true); }, 290);
  });

  /* Generic prototype feedback */
  document.querySelectorAll('[data-proto]').forEach(function(b){ b.addEventListener('click', function(e){ e.preventDefault(); protoToast(); }); });

  /* Segmented controls and tabs: local active state */
  document.querySelectorAll('.seg').forEach(function(seg){
    seg.querySelectorAll('button').forEach(function(b){
      b.addEventListener('click', function(){
        if(b.hasAttribute('data-proto')) return;
        seg.querySelectorAll('button').forEach(function(x){ x.classList.remove('active'); });
        b.classList.add('active');
      });
    });
  });
  document.querySelectorAll('.tabs').forEach(function(tabs){
    tabs.querySelectorAll('.tab').forEach(function(t){
      t.addEventListener('click', function(){
        tabs.querySelectorAll('.tab').forEach(function(x){ x.classList.remove('active'); });
        t.classList.add('active');
      });
    });
  });
  document.querySelectorAll('.c-tab').forEach(function(t){
    t.addEventListener('click', function(){
      document.querySelectorAll('.c-tab').forEach(function(x){ x.classList.remove('active'); });
      t.classList.add('active');
    });
  });
  document.querySelectorAll('.rail-item').forEach(function(r){
    r.addEventListener('click', function(){
      document.querySelectorAll('.rail-item').forEach(function(x){ x.classList.remove('active'); });
      r.classList.add('active');
      glideRailLens(false);
    });
  });
  document.querySelectorAll('.star').forEach(function(s){
    s.addEventListener('click', function(){
      var ic = s.querySelector('.ms');
      ic.classList.toggle('fill');
      ic.style.color = ic.classList.contains('fill') ? '#b7791f' : '';
    });
  });

  /* No generic switch handler: a switch only exists when it controls
     something real (the terminal auto-run switch wires itself in
     terminal.js). A bare aria-checked flip would lie about state. */

  /* Radio rows in download modal */
  document.querySelectorAll('.radio-row').forEach(function(r){
    r.addEventListener('click', function(){
      document.querySelectorAll('.radio-row').forEach(function(x){ x.classList.remove('sel'); });
      r.classList.add('sel');
    });
  });

  /* App picker in drawer */
  document.querySelectorAll('.app-grid .app-pick').forEach(function(p){
    p.addEventListener('click', function(){
      document.querySelectorAll('.app-grid .app-pick').forEach(function(x){ x.classList.remove('active'); var c = x.querySelector('.ck'); if(c) c.remove(); });
      p.classList.add('active');
      var ck = document.createElement('span'); ck.className = 'ms ck'; ck.textContent = 'check_circle'; p.appendChild(ck);
    });
  });

  /* Modals: focus moves in on open (safe action first for the
     destructive confirm, handled by openConfirm), Tab is trapped
     inside the topmost open dialog, Escape closes it, and focus
     returns to the opener on close. */
  var modalReturnFocus = {};
  var FOCUSABLE = 'button:not([disabled]), [href], input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])';
  function focusablesIn(root){
    return Array.prototype.slice.call(root.querySelectorAll(FOCUSABLE)).filter(function(el){
      return el.offsetParent !== null || el === document.activeElement;
    });
  }
  function topmostDialog(){
    var open = document.querySelectorAll('.backdrop.open');
    if(open.length) return open[open.length - 1];
    var drawerWrap = document.getElementById('mcpDrawer');
    if(drawerWrap && drawerWrap.classList.contains('open')) return drawerWrap;
    return null;
  }
  function openModal(id, focusEl){
    var m = document.getElementById(id);
    if(!m) return;
    if(document.activeElement && document.activeElement !== document.body){
      modalReturnFocus[id] = document.activeElement;
    }
    m.classList.add('open');
    var target = focusEl || m.querySelector('[data-autofocus]') || focusablesIn(m)[0];
    if(target) target.focus();
  }
  function closeModal(m){
    if(!m || !m.classList.contains('open')) return;
    m.classList.remove('open');
    var back = m.id ? modalReturnFocus[m.id] : null;
    if(m.id) delete modalReturnFocus[m.id];
    if(back && document.contains(back)) back.focus();
  }
  document.addEventListener('keydown', function(e){
    var dialog = topmostDialog();
    if(!dialog) return;
    if(dialog.classList.contains('vault-dialog')) return;
    if(e.key === 'Escape'){
      e.preventDefault();
      if(dialog.id === 'mcpDrawer') closeDrawer(); else closeModal(dialog);
      return;
    }
    if(e.key !== 'Tab') return;
    var items = focusablesIn(dialog);
    if(!items.length){ e.preventDefault(); return; }
    var first = items[0], last = items[items.length - 1];
    if(e.shiftKey && document.activeElement === first){ e.preventDefault(); last.focus(); }
    else if(!e.shiftKey && document.activeElement === last){ e.preventDefault(); first.focus(); }
    else if(!dialog.contains(document.activeElement)){ e.preventDefault(); first.focus(); }
  }, true);
  document.querySelectorAll('[data-open-modal]').forEach(function(b){ b.addEventListener('click', function(){ openModal(b.getAttribute('data-open-modal')); }); });
  document.querySelectorAll('.backdrop').forEach(function(bd){
    bd.addEventListener('click', function(e){ if(e.target === bd) closeModal(bd); });
    bd.querySelectorAll('[data-close]').forEach(function(b){ b.addEventListener('click', function(){ closeModal(bd); }); });
  });

  /* Destructive confirm dialog (macOS pattern): every destructive
     trigger opens one glass dialog instead of firing a toast.
     Cancel closes it; the solid red button runs the action, and
     Delete also removes the row or card from its list. */
  /* Titles, button labels and messages are i18n keys, resolved
     when the dialog opens so a language switch is honoured.
     Names inside messages are user data (model, key, argument
     names) and pass through as the {name} param. */
  var CONFIRM_ACTIONS = {
    'delete-conv': { title: 'confirm.deleteConversation', ok: 'common.delete', icon: 'delete',
      msg: function(n){ return tr('confirm.deleteConvMsg', { name: n }); },
      toast: function(n){ return [tr('toast.conversationDeleted'), tr('toast.removedFromHistory', { name: n })]; } },
    'delete-conv-bulk': { title: 'confirm.deleteConversations', ok: 'common.delete', icon: 'delete_sweep',
      msg: function(n){ return trPlural('confirm.deleteBulkMsg', +n); },
      toast: function(n){ return [tr('toast.conversationsDeleted'), trPlural('toast.selectedRemoved', +n)]; } },
    'clear-history': { title: 'confirm.clearHistory', ok: 'common.clear', icon: 'delete_sweep',
      msg: function(){ return tr('confirm.clearHistoryMsg'); },
      toast: function(){ return [tr('toast.historyCleared'), tr('toast.allRemovedFromRail')]; } },
    'delete-model': { title: 'confirm.deleteModel', ok: 'common.delete', icon: 'delete',
      msg: function(n){ return tr('confirm.deleteModelMsg', { name: n }); },
      toast: function(n){ return [tr('toast.modelDeleted'), tr('toast.removedFromStorage', { name: n })]; } },
    'unload-model': { title: 'confirm.unloadModel', ok: 'common.unload', icon: 'eject',
      msg: function(n){ return tr('confirm.unloadModelMsg', { name: n }); },
      toast: function(n){ return [tr('toast.modelUnloaded'), tr('toast.unloadedFromVram', { name: n })]; } },
    'stop-engine': { title: 'confirm.stopEngine', ok: 'common.stop', icon: 'stop_circle',
      msg: function(n){ return tr('confirm.stopEngineMsg', { name: n }); },
      toast: function(n){ return [tr('toast.notStopped'), tr('toast.stillRunning', { name: n })]; } },
    'revoke-key': { title: 'confirm.revokeKey', ok: 'common.revoke', icon: 'block',
      msg: function(n){ return tr('confirm.revokeKeyMsg', { name: n }); },
      toast: function(n){ return [tr('toast.apiKeyRevoked'), tr('toast.keyRevokedNamed', { name: n })]; } },
    'remove-arg': { title: 'confirm.removeArg', ok: 'common.remove', icon: 'close',
      msg: function(n){ return tr('confirm.removeArgMsg', { name: n }); },
      toast: function(n){ return [tr('toast.argumentRemoved'), tr('toast.removedFromCommand', { name: n })]; } },
    'delete-env-var': { title: 'confirm.deleteEnvVar', ok: 'common.delete', icon: 'delete',
      msg: function(n){ return tr('confirm.deleteEnvMsg', { name: n }); },
      toast: function(n){ return [tr('toast.envDeleted'), tr('toast.removedNamed', { name: n })]; } }
  };
  var confirmModal = document.getElementById('confirmModal');
  var confirmState = null;
  function itemNameFor(btn){
    var tr = btn.closest('tr'); if(tr){ var b = tr.querySelector('b'); if(b) return b.textContent.trim(); }
    var card = btn.closest('.card'); if(card){ var cb = card.querySelector('b'); if(cb) return cb.textContent.trim(); }
    var chip = btn.closest('.chip'); if(chip){ return chip.textContent.replace(/\s*close\s*$/, '').trim(); }
    var row = btn.closest('.row'); if(row){ var mono = row.querySelector('.mono'); if(mono) return mono.textContent.split('=')[0].trim(); }
    return tr('common.thisItem');
  }
  function openConfirm(kind, btn){
    var a = CONFIRM_ACTIONS[kind]; if(!a || !confirmModal) return;
    var name = itemNameFor(btn);
    var n = name;
    if(kind === 'delete-conv-bulk'){ n = String(document.querySelectorAll('.conv-chk:checked').length); }
    document.getElementById('confirmTitle').textContent = tr(a.title);
    document.getElementById('confirmMsg').textContent = a.msg(n);
    document.getElementById('confirmIcon').textContent = a.icon;
    var okBtn = document.getElementById('confirmOk');
    okBtn.querySelector('.ok-label').textContent = tr(a.ok);
    okBtn.querySelector('.ms').textContent = a.icon;
    confirmState = { kind: kind, btn: btn, name: name };
    /* Destructive confirm: initial focus stays on Cancel, the
       safe action, never on the red button. */
    openModal('confirmModal', document.getElementById('confirmCancel'));
  }
  function updateConvCounts(){
    var rows = document.querySelectorAll('#convTable tbody tr').length;
    var sel = document.querySelectorAll('.conv-chk:checked').length;
    var sc = document.getElementById('convSessionCount'); if(sc) sc.textContent = trPlural('conversations.sessions', rows);
    var cc = document.getElementById('convSelectedCount'); if(cc) cc.textContent = trPlural('conversations.selected', sel);
    var ac = document.getElementById('convArchivedChip'); if(ac) ac.textContent = tr('conversations.archived', { count: rows });
    var bd = document.getElementById('convBulkDeleteLabel'); if(bd) bd.textContent = tr('conversations.deleteCount', { count: sel });
    var be = document.getElementById('convBulkExportLabel'); if(be) be.textContent = tr('conversations.exportCount', { count: sel });
    var sh = document.getElementById('convShowing'); if(sh) sh.textContent = rows === 0 ? tr('conversations.showingEmpty') : tr('conversations.showing', { from: 1, to: Math.min(10, rows), total: rows });
  }
  function runConfirm(){
    if(!confirmState) return;
    var kind = confirmState.kind, btn = confirmState.btn, name = confirmState.name;
    var a = CONFIRM_ACTIONS[kind];
    var bulkCount = document.querySelectorAll('.conv-chk:checked').length;
    var ep = accountEpoch;
    closeModal(confirmModal);
    if(kind === 'delete-conv'){
      var tr = btn.closest('tr');
      var cid = tr ? tr.getAttribute('data-conv-id') : '';
      if(!cid || !window.FalconData || !window.FalconData.conversations || typeof window.FalconData.conversations.delete !== 'function'){
        toast(tr('toast.deleteFailed'), tr('toast.convDeleteUnavailable'), 'error');
        confirmState = null;
        return;
      }
      window.FalconData.conversations.delete([cid]).then(function(deleted){
        if(ep !== accountEpoch) return;
        if(deleted && deleted.indexOf(cid) !== -1){
          delete sessionConvCache[cid];
          if(tr) tr.remove();
          updateConvCounts();
          if(window.FalconRefresh) window.FalconRefresh();
          toast(tr('toast.conversationDeleted'), tr('toast.removedFromHistory', { name: name }), 'check_circle');
        } else {
          toast(tr('toast.deleteFailed'), tr('toast.stillOnDisk', { name: name }), 'error');
        }
      }).catch(function(err){
        if(ep === accountEpoch) toast(tr('toast.deleteFailed'), err && err.message ? err.message : String(err), 'error');
      });
      confirmState = null;
      return;
    } else if(kind === 'delete-conv-bulk'){
      var ids = [];
      document.querySelectorAll('.conv-chk:checked').forEach(function(c){ var r = c.closest('tr'); var id = r ? r.getAttribute('data-conv-id') : ''; if(id) ids.push(id); });
      if(!ids.length || !window.FalconData || !window.FalconData.conversations || typeof window.FalconData.conversations.delete !== 'function'){
        toast(tr('toast.deleteFailed'), tr('toast.convDeleteUnavailable'), 'error');
        confirmState = null;
        return;
      }
      window.FalconData.conversations.delete(ids).then(function(deleted){
        if(ep !== accountEpoch) return;
        deleted = deleted || [];
        deleted.forEach(function(id){ delete sessionConvCache[id]; });
        document.querySelectorAll('.conv-chk:checked').forEach(function(c){ var r = c.closest('tr'); var id = r ? r.getAttribute('data-conv-id') : ''; if(r && id && deleted.indexOf(id) !== -1) r.remove(); });
        updateConvCounts();
        if(window.FalconRefresh) window.FalconRefresh();
        if(deleted.length === ids.length) toast(tr('toast.conversationsDeleted'), trPlural('toast.selectedRemoved', deleted.length), 'check_circle');
        else toast(tr('toast.deleteIncomplete'), tr('toast.deletePartial', { done: deleted.length, total: ids.length }), 'error');
      }).catch(function(err){
        if(ep === accountEpoch) toast(tr('toast.deleteFailed'), err && err.message ? err.message : String(err), 'error');
      });
      confirmState = null;
      return;
    } else if(kind === 'clear-history'){
      if(!window.FalconData || !window.FalconData.conversations || typeof window.FalconData.conversations.clearAll !== 'function'){
        toast(tr('toast.clearFailed'), tr('toast.historyClearUnavailable'), 'error');
        confirmState = null;
        return;
      }
      window.FalconData.conversations.clearAll().then(function(deleted){
        if(ep !== accountEpoch) return;
        var n = (deleted || []).length;
        sessionConvCache = {};
        document.querySelectorAll('#convTable tbody tr').forEach(function(r){ r.remove(); });
        updateConvCounts();
        if(window.FalconRefresh) window.FalconRefresh();
        toast(tr('toast.historyCleared'), trPlural('toast.conversationsRemoved', n), 'check_circle');
      }).catch(function(err){
        if(ep === accountEpoch) toast(tr('toast.clearFailed'), err && err.message ? err.message : String(err), 'error');
      });
      confirmState = null;
      return;
    } else if(kind === 'delete-model'){
      var card = btn.closest('.card');
      if(!window.FalconData || !window.FalconData.models || typeof window.FalconData.models.delete !== 'function'){
        toast(tr('toast.deleteFailed'), tr('toast.modelDeleteUnavailable'), 'error');
        confirmState = null;
        return;
      }
      window.FalconData.models.delete(name).then(function(){
        if(ep !== accountEpoch) return;
        if(card) card.remove();
        loadModels();
        if(window.FalconRefresh) window.FalconRefresh();
        toast(tr('toast.modelDeleted'), tr('toast.removedFromStorage', { name: name }), 'check_circle');
      }).catch(function(err){
        if(ep === accountEpoch) toast(tr('toast.deleteFailed'), err && err.message ? err.message : String(err), 'error');
      });
      confirmState = null;
      return;
    } else if(kind === 'unload-model'){
      var mcard = btn.closest('.card');
      var mname = '';
      if(mcard){
        var nm = mcard.querySelector('b');
        if(nm) mname = nm.textContent || '';
      }
      if(!window.FalconData || !window.FalconData.models || typeof window.FalconData.models.unload !== 'function'){
        toast(tr('common.notConnected'), tr('toast.modelUnloadUnavailable'), 'science');
        confirmState = null;
        return;
      }
      window.FalconData.models.unload(mname).then(function(){
        if(ep !== accountEpoch) return;
        toast(tr('toast.modelUnloaded'), tr('toast.unloadedNamed', { name: mname }), 'check_circle');
        loadModels();
        if(window.FalconRefresh) window.FalconRefresh();
      }).catch(function(err){
        if(ep === accountEpoch) toast(tr('toast.unloadFailed'), err && err.message ? err.message : String(err), 'error');
      });
      confirmState = null;
      return;
    } else if(kind === 'stop-engine'){
      /* No backend stop command in this build: say so, change nothing. */
      toast(tr('toast.notStopped'), tr('toast.stopEngineUnavailable'), 'science');
      confirmState = null;
      return;
    } else if(kind === 'revoke-key'){
      var kcard = btn.closest('.card');
      var kid = kcard ? (kcard.getAttribute('data-key-id') || '') : '';
      if(!window.FalconData || !window.FalconData.apiKeys || typeof window.FalconData.apiKeys.revoke !== 'function'){
        toast(tr('common.notConnected'), tr('toast.keyRevokeUnavailable'), 'science');
        confirmState = null;
        return;
      }
      window.FalconData.apiKeys.revoke(kid).then(function(){
        if(ep !== accountEpoch) return;
        toast(tr('toast.keyRevoked'), tr('toast.keyNoLongerWorks'), 'check_circle');
        loadApiKeys();
      }).catch(function(err){
        if(ep === accountEpoch) toast(tr('toast.revokeFailed'), err && err.message ? err.message : String(err), 'error');
      });
      confirmState = null;
      return;
    } else if(kind === 'remove-arg'){
      var argChip = btn.closest('.chip'); if(argChip) argChip.remove();
    } else if(kind === 'delete-env-var'){
      var envRow = btn.closest('.row');
      if(envRow){
        var envHead = envRow.previousElementSibling;
        envRow.remove();
        if(envHead){
          var envCnt = envHead.querySelector('.chip');
          if(envCnt) envCnt.textContent = tr('mcpDrawer.envSet', { count: 0 });
        }
      }
    }
    var t = a.toast(kind === 'delete-conv-bulk' ? String(bulkCount) : name);
    toast(t[0], t[1], 'check_circle');
    confirmState = null;
  }
  document.querySelectorAll('[data-confirm]').forEach(function(b){
    b.addEventListener('click', function(e){ e.preventDefault(); openConfirm(b.getAttribute('data-confirm'), b); });
  });
  var confirmOkBtn = document.getElementById('confirmOk');
  if(confirmOkBtn) confirmOkBtn.addEventListener('click', runConfirm);

  /* Drawer */
  var drawer = document.getElementById('mcpDrawer');
  var drawerReturnFocus = null;
  function openDrawer(){
    if(document.activeElement && document.activeElement !== document.body) drawerReturnFocus = document.activeElement;
    drawer.classList.add('open'); drawer.setAttribute('aria-hidden','false');
    var first = focusablesIn(drawer)[0];
    if(first) first.focus();
  }
  function closeDrawer(){
    if(!drawer.classList.contains('open')) return;
    drawer.classList.remove('open'); drawer.setAttribute('aria-hidden','true');
    if(drawerReturnFocus && document.contains(drawerReturnFocus)) drawerReturnFocus.focus();
    drawerReturnFocus = null;
  }
  var addBtn = document.getElementById('addServerBtn');
  if(addBtn) addBtn.addEventListener('click', openDrawer);
  drawer.querySelectorAll('[data-close-drawer]').forEach(function(b){ b.addEventListener('click', closeDrawer); });

  document.addEventListener('keydown', function(e){
    if((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'n'){ e.preventDefault(); showPage('chat'); var ci = document.getElementById('composerInput'); if(ci) ci.focus(); }
  });

  /* Copy buttons */
  document.querySelectorAll('[data-copy]').forEach(function(b){
    b.addEventListener('click', function(){
      var kind = b.getAttribute('data-copy');
      if(kind === 'ring'){ var el = document.getElementById('ringCode'); copyText(el ? el.innerText : ''); }
      else if(kind === 'json'){ var j = document.getElementById('mcpJson'); copyText(j ? j.value : ''); }
    });
  });
  document.querySelectorAll('[data-copy-key]').forEach(function(b){
    b.addEventListener('click', function(){
      var row = b.closest('.card'); var tok = row ? row.querySelector('.mono') : null;
      copyText(tok ? tok.textContent : '');
    });
  });
  document.querySelectorAll('[data-copy-key-text]').forEach(function(b){
    b.addEventListener('click', function(){ copyText(b.getAttribute('data-copy-key-text')); });
  });

  /* API page: revoke card dismiss */
  var rd = document.getElementById('revokeDismiss');
  if(rd) rd.addEventListener('click', function(){ var c = document.getElementById('revokeCard'); if(c) c.remove(); });

  /* No Save button on this page: theme, glass and the desktop icon
     apply and persist the moment they change, and nothing else here
     has a setting to save. */

  /* Appearance: theme (Light / Tokyo Night dark) + glass mode slider.
     Both persist in localStorage; the <head> bootstrap restores them
     before first paint, this code keeps the controls in sync and applies
     changes live (the canvas engine is told via window.__lg). */
  function storePref(k, v){ try{ localStorage.setItem(k, v); }catch(e){} }
  var GLASS_MAX_AMP = 34;
  function glassMix(v){
    v = Math.max(0, Math.min(100, +v||0));
    if(v <= 0) return {label:tr('settings.glassPercentLiquid', { percent: 100 }), parts:[['Liquid',100]]};
    if(v < 50){ var b = Math.round(v*2); return {label:tr('settings.glassPercentLiquid', { percent: 100-b }) + ' \u00b7 ' + tr('settings.glassPercentBlurry', { percent: b }), parts:[['Liquid',100-b],['Blurry',b]]}; }
    if(v === 50) return {label:tr('settings.glassPercentBlurry', { percent: 100 }), parts:[['Blurry',100]]};
    if(v < 100){ var m = Math.round((v-50)*2); return {label:tr('settings.glassPercentBlurry', { percent: 100-m }) + ' \u00b7 ' + tr('settings.glassPercentMinimal', { percent: m }), parts:[['Blurry',100-m],['Minimal',m]]}; }
    return {label:tr('settings.glassPercentMinimal', { percent: 100 }), parts:[['Minimal',100]]};
  }
  function glassParamsFor(v){
    v = Math.max(0, Math.min(100, +v||0));
    if(v <= 50){ var t=v/50; return {amp: GLASS_MAX_AMP*(1-t), blur: 1+15*t, canvas: 1-t, tint: 0.34+0.18*t, solid:0, t:t, seg:0}; }
    var t2=(v-50)/50; return {amp:0, blur:16*(1-t2), canvas:0, tint:0.52+0.48*t2, solid:t2, t:t2, seg:1};
  }
  function glassDescFor(v){
    if(v===0) return tr('settings.glassDescLiquid');
    if(v===50) return tr('settings.glassDescBlurry');
    if(v===100) return tr('settings.glassDescMinimal');
    return tr('settings.glassDescBlended', { mix: glassMix(v).label });
  }
  var themeSeg = document.getElementById('themeSeg');
  function switchFade(){
    if(reduceMotion) return;
    document.documentElement.classList.add('lg-switching');
    setTimeout(function(){ document.documentElement.classList.remove('lg-switching'); }, 1000);
  }
  function applyTheme(t, save){
    if(save) switchFade();
    document.documentElement.setAttribute('data-theme', t);
    if(save) storePref('falcon-theme', t);
    if(themeSeg) themeSeg.querySelectorAll('[data-theme-set]').forEach(function(b){
      b.classList.toggle('active', b.getAttribute('data-theme-set') === t);
    });
    var tt = document.getElementById('themeToggle');
    if(tt) tt.querySelector('.ms').textContent = (t === 'dark') ? 'light_mode' : 'dark_mode';
    /* Crossfade, not snap: the .lg-switching class dips the canvas first
       (see the CSS rule) and the chrome crossfades over 500 ms. The scene
       repaint is a ~0.5 s synchronous pass, so it runs only after the
       crossfade (540 ms in) instead of blocking its paints; the dip holds
       until ~1 s, then the new wallpaper fades back up. Load-time calls
       (save=false) repaint now. */
    if(window.__lg && window.__lg.repaint){
      if(save) setTimeout(function(){ window.__lg.repaint(); }, 540);
      else window.__lg.repaint();
    }
    // re-apply glass solid bg for new theme if near minimal
    var cur = parseFloat(document.documentElement.getAttribute('data-glass-value'));
    if(!isNaN(cur) && cur > 50) applyGlassValue(cur, false);
  }
  function applyGlassValue(v, save){
    v = Math.max(0, Math.min(100, Math.round(+v||0)));
    var pr = glassParamsFor(v);
    var mix = glassMix(v);
    var root = document.documentElement;
    root.setAttribute('data-glass-value', String(v));
    root.setAttribute('data-glass', v < 25 ? 'liquid' : v > 75 ? 'minimal' : v <= 50 ? 'liquid' : 'blurry');
    root.style.setProperty('--glass-blur', pr.blur.toFixed(2)+'px');
    root.style.setProperty('--glass-canvas-opacity', pr.canvas.toFixed(3));
    root.style.setProperty('--glass-amp', pr.amp.toFixed(2));
    root.style.setProperty('--glass-solid', pr.solid.toFixed(3));
    root.style.setProperty('--lens-milk', (pr.seg === 0 ? pr.t : 1).toFixed(3));
    if(pr.solid > 0.02){
      var dark = root.getAttribute('data-theme')==='dark';
      var bg = dark ? 'rgba(36,40,59,'+(0.25+0.75*pr.solid).toFixed(3)+')' : 'rgba(248,251,255,'+(0.25+0.75*pr.solid).toFixed(3)+')';
      root.style.setProperty('--glass-solid-bg', bg);
    } else {
      root.style.setProperty('--glass-solid-bg', 'transparent');
    }
    if(save){ storePref('falcon-glass-value', String(v)); storePref('falcon-glass-mode', v<25?'liquid':v>75?'minimal':'blurry'); }
    var sl = document.getElementById('glassSlider');
    if(sl && +sl.value !== v) sl.value = v;
    var nm = document.getElementById('glassModeName');
    if(nm) nm.textContent = mix.label;
    var ds = document.getElementById('glassModeDesc');
    if(ds) ds.textContent = glassDescFor(v);
    var gp = document.getElementById('glassParams');
    if(gp) gp.textContent = tr('settings.glassParams', { refraction: pr.amp.toFixed(1), blur: pr.blur.toFixed(1), canvas: Math.round(pr.canvas*100), tint: Math.round(pr.tint*100), value: v });
    document.querySelectorAll('.glass-stops span').forEach(function(sp){
      var stop = +sp.getAttribute('data-stop');
      sp.classList.toggle('on', (v<25 && stop===0) || (v>=25 && v<=75 && stop===50) || (v>75 && stop===100));
    });
    if(window.__lg && window.__lg.setGlassParams) window.__lg.setGlassParams({value:v, amp:pr.amp, canvasOpacity:pr.canvas, blur:pr.blur, tint:pr.tint});
    positionGlassLens();
  }
  /* Glass jumps (mode buttons, track click) interpolate instead of
     snapping: the value animates to its target over ~260 ms, so blur,
     tint, canvas opacity and refraction move together. Slider drags
     stream values directly and cancel a running animation. */
  var glassAnim = null;
  function animateGlassValue(to){
    to = Math.max(0, Math.min(100, Math.round(+to || 0)));
    var from = +(document.documentElement.getAttribute('data-glass-value') || 0);
    if(glassAnim) cancelAnimationFrame(glassAnim);
    glassAnim = null;
    if(reduceMotion || Math.abs(to - from) < 6){ applyGlassValue(to, true); return; }
    var start = null, DUR = 260;
    function frame(now){
      if(!start) start = now;
      var t = Math.min(1, (now - start) / DUR);
      var e = 1 - Math.pow(1 - t, 3);
      applyGlassValue(Math.round(from + (to - from) * e), false);
      if(t < 1) glassAnim = requestAnimationFrame(frame);
      else { glassAnim = null; applyGlassValue(to, true); }
    }
    glassAnim = requestAnimationFrame(frame);
  }
  function applyGlass(m, save){
    var v = m === 'blurry' ? 50 : m === 'minimal' ? 100 : 0;
    if(save) animateGlassValue(v);
    else applyGlassValue(v, false);
  }
  if(themeSeg) themeSeg.querySelectorAll('[data-theme-set]').forEach(function(b){
    b.addEventListener('click', function(){ applyTheme(b.getAttribute('data-theme-set'), true); });
  });
  window.__glass = { getValue: function(){ return +(document.documentElement.getAttribute('data-glass-value')||0); }, setValue: function(v){ applyGlassValue(v,true); }, mix: glassMix, params: glassParamsFor };
  var themeToggleBtn = document.getElementById('themeToggle');
  if(themeToggleBtn) themeToggleBtn.addEventListener('click', function(){
    applyTheme(document.documentElement.getAttribute('data-theme') === 'dark' ? 'light' : 'dark', true);
  });
  var glassSlider = document.getElementById('glassSlider');
  if(glassSlider){
    var glassRaf = null, glassPending = null;
    /* Drag vs track click: a drag streams values live (the thumb follows
       the pointer), but a track click must interpolate via the change
       handler below. The input event fires for both, so track whether the
       pointer actually moved while down; without that, the input path
       applies the target at once and the animation never runs. */
    var sliderDragging = false, sliderDownX = 0;
    glassSlider.addEventListener('pointerdown', function(e){ sliderDragging = false; sliderDownX = e.clientX; });
    glassSlider.addEventListener('pointermove', function(e){ if(e.buttons && Math.abs(e.clientX - sliderDownX) > 4) sliderDragging = true; });
    glassSlider.addEventListener('pointerup', function(){ sliderDragging = false; });
    glassSlider.addEventListener('pointercancel', function(){ sliderDragging = false; });
    glassSlider.addEventListener('input', function(){
      /* rAF-throttled: a fast drag fires dozens of input events, each
         used to re-render every glass surface. Coalesce to one apply
         per frame; the value is saved live so a reload keeps it. */
      if(glassAnim){ cancelAnimationFrame(glassAnim); glassAnim = null; }
      glassPending = +glassSlider.value;
      storePref('falcon-glass-value', String(glassPending));
      if(!sliderDragging) return;
      if(glassRaf) return;
      glassRaf = requestAnimationFrame(function(){
        glassRaf = null;
        if(glassPending === null) return;
        applyGlassValue(glassPending, false);
        glassPending = null;
      });
    });
    glassSlider.addEventListener('change', function(){ animateGlassValue(+glassSlider.value); });
  }
  /* The slider thumb is a glass lens: an overlay circle carrying a
     magnified copy of the track gradient, aligned so the segment of
     track under the thumb appears enlarged (1.7x) inside the lens. The
     lens is pointer-events:none - the native input underneath keeps
     drag, track-click and keyboard behaviour exactly as before. In
     Blurry mode the lens is frosted (strip hidden by CSS); in Minimal
     it is hidden and the plain native thumb returns. */
  var glassLens = document.getElementById('glassLens');
  var glassLensStrip = document.getElementById('glassLensStrip');
  var LENS_ZOOM = 2.2, LENS_R = 20;
  function positionGlassLens(){
    if(!glassSlider || !glassLens) return;
    var r = glassSlider.getBoundingClientRect();
    if(r.width < 20) return; /* settings page hidden: rect is 0, retry on show */
    var frac = (+glassSlider.value || 0) / 100;
    var cx = 11 + frac * (r.width - 22); /* native thumb centre: 22px thumb */
    glassLens.style.left = cx + 'px';
    if(glassLensStrip){
      glassLensStrip.style.width = Math.round(r.width * LENS_ZOOM) + 'px';
      glassLensStrip.style.left = Math.round(LENS_R - cx * LENS_ZOOM) + 'px';
    }
  }
  document.addEventListener('click', function(){ setTimeout(positionGlassLens, 90); }, true);
  window.addEventListener('resize', positionGlassLens);
  applyTheme(document.documentElement.getAttribute('data-theme') || 'light', false);
  (function(){ var initV = parseFloat(document.documentElement.getAttribute('data-glass-value')); if(isNaN(initV)){ try{ initV = parseFloat(localStorage.getItem('falcon-glass-value')); }catch(e){} } if(isNaN(initV)) initV = 0; applyGlassValue(initV, false); })();


  /* Chat rail: the selected row's glass is a full-row bar (same rule
     as the sidebar), and in Liquid mode a real element springs
     between rows instead of the static ::after bubble. */
  var railEl = document.querySelector('.rail');
  var railGlide = document.createElement('span');
  railGlide.className = 'rail-glide'; railGlide.setAttribute('aria-hidden', 'true');
  if(railEl) railEl.appendChild(railGlide);
  var railPos = null, railRaf = null;
  function railGeom(item){ return { left: item.offsetLeft, top: item.offsetTop, width: item.offsetWidth, height: item.offsetHeight }; }
  function setRailGlide(g){
    railGlide.style.left = g.left + 'px'; railGlide.style.top = g.top + 'px';
    railGlide.style.width = g.width + 'px'; railGlide.style.height = g.height + 'px';
    railGlide.style.opacity = '1';
    railPos = { left: g.left, top: g.top, width: g.width, height: g.height };
  }
  function glideRailLens(instant){
    var item = document.querySelector('.rail-item.active');
    if(!item || !railEl) return;
    var to = railGeom(item);
    if(instant || reduceMotion || !railPos || document.documentElement.getAttribute('data-glass') !== 'liquid'){
      if(railRaf) cancelAnimationFrame(railRaf);
      railRaf = null; setRailGlide(to);
      if(window.__lg && window.__lg.renderAll) window.__lg.renderAll();
      return;
    }
    if(Math.abs(to.left - railPos.left) < 0.5 && Math.abs(to.top - railPos.top) < 0.5 && Math.abs(to.width - railPos.width) < 0.5) return;
    if(railRaf) cancelAnimationFrame(railRaf);
    var from = { left: railPos.left, top: railPos.top, width: railPos.width, height: railPos.height };
    var start = null, DUR = 540;
    function frame(now){
      if(!start) start = now;
      var t = Math.min(1, (now - start) / DUR);
      var c1 = 1.15, c3 = c1 + 1;
      var e = 1 + c3 * Math.pow(t - 1, 3) + c1 * Math.pow(t - 1, 2);
      setRailGlide({ left: from.left + (to.left - from.left) * e, top: from.top + (to.top - from.top) * e, width: from.width + (to.width - from.width) * e, height: from.height + (to.height - from.height) * e });
      if(window.__lg && window.__lg.renderAll) window.__lg.renderAll();
      if(t < 1) railRaf = requestAnimationFrame(frame);
      else { railRaf = null; setRailGlide(to); if(window.__lg && window.__lg.renderAll) window.__lg.renderAll(); }
    }
    railRaf = requestAnimationFrame(frame);
  }
  window.addEventListener('resize', function(){ glideRailLens(true); });
  setTimeout(function(){ glideRailLens(true); }, 650);

  /* Segmented controls: one glass lens pill per track glides between
     segments with the same spring as the sidebar lens,
     live refraction each frame. Works for every .seg on the page
     (Theme, Memory Allocation, Expiration, drawer segs). */
  var segLenses = [];
  function segGeom(seg, btn){ return { left: btn.offsetLeft, top: btn.offsetTop, width: btn.offsetWidth, height: btn.offsetHeight }; }
  function positionSegLens(entry, instant){
    var seg = entry.seg, lens = entry.lens;
    var btn = seg.querySelector('button.active');
    if(!btn){ lens.style.opacity = '0'; entry.pos = null; return; }
    if(seg.offsetWidth < 20){ return; } /* hidden page: retry on next click */
    var to = segGeom(seg, btn);
    lens.style.opacity = '1';
    if(instant || reduceMotion || !entry.pos || document.documentElement.getAttribute('data-glass') !== 'liquid'){
      if(entry.raf) cancelAnimationFrame(entry.raf);
      entry.raf = null;
      lens.style.left = to.left + 'px'; lens.style.top = to.top + 'px';
      lens.style.width = to.width + 'px'; lens.style.height = to.height + 'px';
      entry.pos = { left: to.left, top: to.top, width: to.width, height: to.height };
      if(window.__lg && window.__lg.renderAll) window.__lg.renderAll();
      return;
    }
    if(Math.abs(to.left - entry.pos.left) < 0.5 && Math.abs(to.width - entry.pos.width) < 0.5) return;
    if(entry.raf) cancelAnimationFrame(entry.raf);
    var from = { left: entry.pos.left, top: entry.pos.top, width: entry.pos.width, height: entry.pos.height };
    var start = null, DUR = 540;
    function frame(now){
      if(!start) start = now;
      var t = Math.min(1, (now - start) / DUR);
      var c1 = 1.15, c3 = c1 + 1;
      var e = 1 + c3 * Math.pow(t - 1, 3) + c1 * Math.pow(t - 1, 2);
      var g = { left: from.left + (to.left - from.left) * e, top: from.top + (to.top - from.top) * e, width: from.width + (to.width - from.width) * e, height: from.height + (to.height - from.height) * e };
      lens.style.left = g.left + 'px'; lens.style.top = g.top + 'px';
      lens.style.width = g.width + 'px'; lens.style.height = g.height + 'px';
      entry.pos = { left: g.left, top: g.top, width: g.width, height: g.height };
      if(window.__lg && window.__lg.renderAll) window.__lg.renderAll();
      if(t < 1) entry.raf = requestAnimationFrame(frame);
      else { entry.raf = null; lens.style.left = to.left + 'px'; lens.style.top = to.top + 'px'; lens.style.width = to.width + 'px'; lens.style.height = to.height + 'px'; entry.pos = { left: to.left, top: to.top, width: to.width, height: to.height }; if(window.__lg && window.__lg.renderAll) window.__lg.renderAll(); }
    }
    entry.raf = requestAnimationFrame(frame);
  }
  function positionAllSegLenses(instant){ segLenses.forEach(function(en){ positionSegLens(en, instant); }); }
  document.querySelectorAll('.seg').forEach(function(seg){
    var lens = document.createElement('span');
    lens.className = 'seg-lens'; lens.setAttribute('aria-hidden', 'true');
    seg.appendChild(lens);
    var entry = { seg: seg, lens: lens, pos: null, raf: null };
    segLenses.push(entry);
    seg.querySelectorAll('button').forEach(function(b){
      b.addEventListener('click', function(){ setTimeout(function(){ positionSegLens(entry, false); }, 0); });
    });
  });
  window.addEventListener('resize', function(){ positionAllSegLenses(true); });
  document.addEventListener('click', function(){ setTimeout(function(){ positionAllSegLenses(true); }, 90); }, true);
  setTimeout(function(){ positionAllSegLenses(true); }, 650);

  /* Glass dropdowns: custom trigger plus menu. The native <select>
     stays hidden inside and is kept in sync, so any code reading
     its value keeps working. The menu is portalled to <body> while
     open so no card's overflow can clip it. */
  var openGlassMenu = null;
  function closeGlassMenu(){
    if(!openGlassMenu) return;
    var m = openGlassMenu.menu, wrap = openGlassMenu.wrap;
    m.hidden = true; m.style.position = ''; m.style.left = ''; m.style.top = ''; m.style.width = ''; m.style.minWidth = '';
    if(wrap) wrap.appendChild(m);
    if(openGlassMenu.trigger) openGlassMenu.trigger.setAttribute('aria-expanded', 'false');
    if(openGlassMenu.wrap) openGlassMenu.wrap.classList.remove('open');
    openGlassMenu = null;
  }
  document.querySelectorAll('.glass-select').forEach(function(wrap){
    var trigger = wrap.querySelector('.glass-select-trigger');
    var menu = wrap.querySelector('.glass-menu');
    var native = wrap.querySelector('select');
    if(!trigger || !menu) return;
    trigger.addEventListener('click', function(e){
      e.preventDefault(); e.stopPropagation();
      if(openGlassMenu && openGlassMenu.wrap === wrap){ closeGlassMenu(); return; }
      closeGlassMenu();
      var r = trigger.getBoundingClientRect();
      document.body.appendChild(menu);
      menu.hidden = false;
      var w = Math.max(220, r.width);
      menu.style.position = 'fixed';
      menu.style.left = Math.max(8, Math.min(r.left, window.innerWidth - 8 - w)) + 'px';
      menu.style.top = (r.bottom + 6) + 'px';
      menu.style.width = w + 'px';
      menu.style.minWidth = w + 'px';
      trigger.setAttribute('aria-expanded', 'true');
      wrap.classList.add('open');
      openGlassMenu = { wrap: wrap, trigger: trigger, menu: menu };
      if(window.__lg && window.__lg.renderAll) window.__lg.renderAll();
    });
    menu.querySelectorAll('.glass-option').forEach(function(opt){
      opt.addEventListener('click', function(){
        menu.querySelectorAll('.glass-option').forEach(function(o){ o.setAttribute('aria-selected', 'false'); });
        opt.setAttribute('aria-selected', 'true');
        var val = opt.getAttribute('data-value');
        var label = wrap.querySelector('.glass-select-value');
        if(label){
          var labelKey = opt.getAttribute('data-label-key');
          if(labelKey){ label.setAttribute('data-i18n', labelKey); label.textContent = tr(labelKey); }
          else { label.removeAttribute('data-i18n'); label.textContent = val; }
        }
        if(native) native.value = val;
        closeGlassMenu();
      });
    });
  });
  document.addEventListener('click', function(e){
    if(openGlassMenu && !e.target.closest('.glass-menu') && !e.target.closest('.glass-select')) closeGlassMenu();
  });
  document.addEventListener('keydown', function(e){
    if(e.key === 'Escape' && openGlassMenu) closeGlassMenu();
  });
  window.addEventListener('resize', function(){ closeGlassMenu(); });
  document.addEventListener('scroll', function(){ if(openGlassMenu) closeGlassMenu(); }, true);

  /* Account backup and restore. The backend is bound to the
     signed-in account; the frontend only supplies a file path.
     Restore always inspects first and asks before overwrite. */
  (function wireBackup(){
    var input = document.getElementById('backupPathInput');
    var status = document.getElementById('backupStatus');
    var exportBtn = document.getElementById('backupExportBtn');
    var inspectBtn = document.getElementById('backupInspectBtn');
    var restoreBtn = document.getElementById('backupRestoreBtn');
    if(!input || !exportBtn || !inspectBtn || !restoreBtn) return;
    function path(){ return input.value.trim(); }
    function setStatus(text){ if(status) status.textContent = text; }
    function fail(err){
      var msg = err && err.message ? err.message : String(err);
      setStatus(tr('settings.backupFailed', { error: msg }));
      toast(tr('settings.backupFailedTitle'), msg, 'error');
    }
    function needPath(){
      if(path()) return false;
      setStatus(tr('settings.backupNeedPath'));
      input.focus();
      return true;
    }
    exportBtn.addEventListener('click', function(){
      if(needPath()) return;
      exportBtn.disabled = true;
      window.FalconData.backup.exportAccount(path(), false).then(function(res){
        setStatus(tr('settings.backupExported', { count: res.file_count }));
        toast(tr('settings.backupExportedTitle'), tr('settings.backupExported', { count: res.file_count }), 'check_circle');
      }).catch(fail).then(function(){ exportBtn.disabled = false; });
    });
    inspectBtn.addEventListener('click', function(){
      if(needPath()) return;
      inspectBtn.disabled = true;
      window.FalconData.backup.inspect(path()).then(function(res){
        setStatus(tr('settings.backupInspected', { count: res.files.length }));
      }).catch(fail).then(function(){ inspectBtn.disabled = false; });
    });
    restoreBtn.addEventListener('click', function(){
      if(needPath()) return;
      restoreBtn.disabled = true;
      window.FalconData.backup.inspect(path()).then(function(info){
        var replace = info.would_replace && info.would_replace.length;
        var message = replace
          ? tr('settings.backupConfirmReplace', { categories: info.would_replace.join(', ') })
          : tr('settings.backupConfirmRestore');
        if(!window.confirm(message)) return null;
        return window.FalconData.backup.restore(path(), !!replace);
      }).then(function(res){
        if(!res) return;
        setStatus(tr('settings.backupRestored', { count: res.file_count }));
        toast(tr('settings.backupRestoredTitle'), tr('settings.backupRestored', { count: res.file_count }), 'check_circle');
      }).catch(fail).then(function(){ restoreBtn.disabled = false; });
    });
  })();

  /* Per-account settings: default context, memory preset and
     acceleration backend. They persist in localStorage keyed by the
     signed-in username (accounts.js shows it in the sidebar; there
     is no account API exposed to this page). Before sign-in, and in
     a plain browser, the key falls back to a shared default bucket.
     Context is passed on the next model load, the other two apply
     on the next backend start, and the notes under each control
     say so instead of pretending they apply live. */
  var settings = { contextTokens: 8192, memoryPreset: 'recommended', acceleration: 'auto', language: 'en' };
  /* Preset and mode labels are i18n keys; the stored values stay
     the short ids, so a language switch never changes a setting. */
  var MEMORY_PRESETS = { conservative: 'settings.memoryValueConservative', recommended: 'settings.memoryValueRecommended', maximum: 'settings.memoryValueMaximum' };
  var ACCEL_LABELS = { auto: 'settings.accelAuto', cpu: 'settings.accelCpu', vulkan: 'settings.accelVulkan' };
  var ACCEL_VALUES = { auto: 'Auto (recommended)', cpu: 'CPU only', vulkan: 'Vulkan' };
  function accountPrefKey(name){
    var who = 'default';
    var meta = document.querySelector('.sb-foot .user-meta span');
    if(meta && meta.textContent.trim().charAt(0) === '@') who = meta.textContent.trim().slice(1) || 'default';
    return 'falcon-pref:' + who + ':' + name;
  }
  function readPref(name){
    try{ return localStorage.getItem(accountPrefKey(name)); }catch(e){ return null; }
  }
  function writePref(name, value){
    try{ localStorage.setItem(accountPrefKey(name), value); }catch(e){}
  }
  /* label is the option data-value (stable across languages);
     the trigger shows its translated label key when it has one. */
  function setGlassSelect(id, label){
    var wrap = document.getElementById(id);
    if(!wrap || !label) return;
    var valueEl = wrap.querySelector('.glass-select-value');
    var labelKey = null;
    wrap.querySelectorAll('.glass-option').forEach(function(o){
      var on = o.getAttribute('data-value') === label;
      o.setAttribute('aria-selected', on ? 'true' : 'false');
      if(on) labelKey = o.getAttribute('data-label-key');
    });
    if(valueEl){
      if(labelKey){ valueEl.setAttribute('data-i18n', labelKey); valueEl.textContent = tr(labelKey); }
      else { valueEl.removeAttribute('data-i18n'); valueEl.textContent = label; }
    }
    var native = wrap.querySelector('select');
    if(native) native.value = label;
  }
  function contextLabel(tokens){
    var wrap = document.getElementById('contextSelect');
    var found = null;
    if(wrap) wrap.querySelectorAll('.glass-option').forEach(function(o){
      var v = o.getAttribute('data-value') || '';
      if(parseInt(v.replace(/[^0-9]/g, ''), 10) === tokens) found = v;
    });
    return found;
  }
  /* Language: per account like the other settings, beside theme
     in the appearance card. The global falcon-language key mirrors
     it so the head bootstrap and the sign-in screen start in the
     same language and direction before any account is known. */
  function applyLanguage(loc, save){
    if(['en', 'ar', 'fr'].indexOf(loc) === -1) loc = 'en';
    settings.language = loc;
    if(save){
      writePref('language', loc);
      try{ localStorage.setItem('falcon-language', loc); }catch(e){}
    }
    var seg = document.getElementById('languageSeg');
    if(seg) seg.querySelectorAll('[data-lang-set]').forEach(function(b){
      var on = b.getAttribute('data-lang-set') === loc;
      b.classList.toggle('active', on);
      b.setAttribute('aria-pressed', on ? 'true' : 'false');
    });
    if(window.FalconI18n) window.FalconI18n.setLocale(loc);
    /* Direction flip moves every lens: reposition instantly. */
    glideNavLens(true);
    if(typeof glideRailLens === 'function') glideRailLens(true);
    positionAllSegLenses(true);
    updateConvCounts();
    if(typeof refreshDynamicLabels === 'function') refreshDynamicLabels();
    if(typeof convData !== 'undefined' && convData && convData.length) renderConversations();
    if(typeof updateSidebarStatus === 'function') updateSidebarStatus();
    if(typeof updateModelPill === 'function') updateModelPill();
    if(typeof renderRailConversations === 'function') renderRailConversations();
    var cur = parseFloat(document.documentElement.getAttribute('data-glass-value'));
    if(!isNaN(cur)) applyGlassValue(cur, false);
  }
  function applySettingsToUI(){
    setGlassSelect('contextSelect', contextLabel(settings.contextTokens));
    setGlassSelect('accelerationSelect', ACCEL_VALUES[settings.acceleration]);
    var seg = document.getElementById('memoryPresetSeg');
    if(seg) seg.querySelectorAll('button').forEach(function(b){
      b.classList.toggle('active', b.getAttribute('data-memory-preset') === settings.memoryPreset);
    });
    var lbl = document.getElementById('memoryPresetLabel');
    if(lbl) lbl.textContent = MEMORY_PRESETS[settings.memoryPreset] ? tr(MEMORY_PRESETS[settings.memoryPreset]) : '';
    positionAllSegLenses(true);
  }
  function loadAccountSettings(){
    var ctx = parseInt(readPref('contextTokens') || '', 10);
    if(ctx > 0) settings.contextTokens = ctx;
    var mem = readPref('memoryPreset');
    if(mem && MEMORY_PRESETS[mem]) settings.memoryPreset = mem;
    var acc = readPref('acceleration');
    if(acc && ACCEL_LABELS[acc]) settings.acceleration = acc;
    var lang = readPref('language');
    if(!lang){
      try{ lang = localStorage.getItem('falcon-language'); }catch(e){}
    }
    if(!lang && window.FalconI18n) lang = window.FalconI18n.getLocale();
    applyLanguage(lang || 'en', false);
    applySettingsToUI();
    /* The backend copy wins when it answers: it is what the next
       backend start will actually use. */
    var fd = window.FalconData;
    if(!fd || !fd.acceleration || typeof fd.acceleration.get !== 'function') return;
    var ep = accountEpoch;
    fd.acceleration.get().then(function(res){
      if(ep !== accountEpoch || !res) return;
      var mode = typeof res === 'string' ? res : (res.mode || (res.acceleration && res.acceleration.mode));
      if(mode && ACCEL_LABELS[mode]){
        settings.acceleration = mode;
        writePref('acceleration', mode);
        applySettingsToUI();
      }
    }).catch(function(){ /* keep the saved local choice */ });
  }
  (function wireSettings(){
    var langSeg = document.getElementById('languageSeg');
    if(langSeg) langSeg.querySelectorAll('[data-lang-set]').forEach(function(b){
      b.addEventListener('click', function(){ applyLanguage(b.getAttribute('data-lang-set'), true); });
    });
    var ctxWrap = document.getElementById('contextSelect');
    if(ctxWrap) ctxWrap.querySelectorAll('.glass-option').forEach(function(opt){
      opt.addEventListener('click', function(){
        var tokens = parseInt((opt.getAttribute('data-value') || '').replace(/[^0-9]/g, ''), 10);
        if(!(tokens > 0)) return;
        settings.contextTokens = tokens;
        writePref('contextTokens', String(tokens));
        toast(tr('settings.contextSaved'), tr('settings.contextSavedBody', { count: window.FalconI18n ? window.FalconI18n.formatNumber(tokens) : tokens }), 'check_circle');
      });
    });
    var seg = document.getElementById('memoryPresetSeg');
    if(seg) seg.querySelectorAll('button').forEach(function(b){
      b.addEventListener('click', function(){
        var preset = b.getAttribute('data-memory-preset');
        if(!preset || !MEMORY_PRESETS[preset]) return;
        settings.memoryPreset = preset;
        writePref('memoryPreset', preset);
        var lbl = document.getElementById('memoryPresetLabel');
        if(lbl) lbl.textContent = tr(MEMORY_PRESETS[preset]);
        toast(tr('settings.memorySaved'), tr('settings.appliesNextStart', { label: tr(MEMORY_PRESETS[preset]) }), 'check_circle');
      });
    });
    var accWrap = document.getElementById('accelerationSelect');
    if(accWrap) accWrap.querySelectorAll('.glass-option').forEach(function(opt){
      opt.addEventListener('click', function(){
        var mode = opt.getAttribute('data-mode');
        if(!mode || !ACCEL_LABELS[mode] || mode === settings.acceleration) return;
        var prev = settings.acceleration;
        settings.acceleration = mode;
        writePref('acceleration', mode);
        var note = document.getElementById('accelerationNote');
        var fd = window.FalconData;
        if(!fd || !fd.acceleration || typeof fd.acceleration.set !== 'function'){
          if(note) note.textContent = tr('settings.savedBackendUnreachable');
          return;
        }
        var ep = accountEpoch;
        fd.acceleration.set(mode).then(function(){
          if(ep !== accountEpoch) return;
          if(note) note.textContent = tr('settings.savedNextStart');
          toast(tr('settings.accelSaved'), tr('settings.appliesNextStart', { label: tr(ACCEL_LABELS[mode]) }), 'check_circle');
        }).catch(function(err){
          if(ep !== accountEpoch) return;
          var msg = err && err.message ? err.message : String(err);
          /* The backend reports this in English; the stub layer
             reports it translated. Accept both spellings. */
          if(msg === 'Backend not connected.' || msg === tr('errors.backendNotConnected')){
            if(note) note.textContent = tr('settings.savedBackendUnreachable');
            return;
          }
          /* The backend rejected the mode: put the old choice back. */
          settings.acceleration = prev;
          writePref('acceleration', prev);
          applySettingsToUI();
          toast(tr('settings.accelNotSaved'), msg, 'error');
        });
      });
    });
  })();
  loadAccountSettings();

  /* Clean up: Conversations, Projects and Missions render from FalconData
     when it exists, else the honest empty state. */
  /* Snake_case from Rust, camelCase accepted too (same pick pattern
     as the Activity renderers), and unix seconds shown as a date. */
  function pickField(o, snake, camel){ if(!o) return null; return o[snake] != null ? o[snake] : o[camel]; }
  function fmtUnix(s){ if(s == null || s === '' || +s === 0) return '-'; var d = new Date((+s) * 1000); if(isNaN(d.getTime())) return '-'; return window.FalconI18n ? window.FalconI18n.formatDate(d) : d.toLocaleDateString(); }
  var convData = [], projData = [], missionData = [];
  var convError = null, missionError = null;
  function updateConvEmpty(){
    var empty = document.getElementById('convEmpty'); if(!empty) return;
    var visible = 0;
    document.querySelectorAll('#convTable tbody tr').forEach(function(tr){ if(tr.style.display !== 'none') visible++; });
    if(convError && convData.length === 0){
      empty.innerHTML = '';
      var msg = document.createElement('span');
      msg.textContent = tr('conversations.loadFailed', { error: convError }) + ' ';
      var retry = document.createElement('button');
      retry.type = 'button'; retry.className = 'btn sm'; retry.textContent = tr('common.retry');
      retry.addEventListener('click', function(){ loadConversations(); });
      empty.appendChild(msg); empty.appendChild(retry);
      empty.style.display = '';
    }
    else if(convData.length === 0){ empty.textContent = tr('conversations.empty'); empty.style.display = ''; }
    else if(visible === 0){ empty.textContent = tr('conversations.noMatch'); empty.style.display = ''; }
    else empty.style.display = 'none';
  }
  function renderConversations(){
    var body = document.getElementById('convTableBody'); if(!body) return;
    var html = '';
    convData.forEach(function(c){
      var star = c.starred ? ' fill' : '';
      var tokens = (c.tokens != null) ? tr('conversations.tokenCount', { count: window.FalconI18n ? window.FalconI18n.formatNumber(c.tokens) : c.tokens }) : '-';
      var model = c.model ? esc(c.model) : '-';
      var when = fmtUnix(pickField(c, "updated_at", "updatedAt"));
      html += '<tr data-conv-id="' + esc(c.id || '') + '"><td><label class="chk" style="padding:0;min-height:0"><input type="checkbox" class="conv-chk" aria-label="' + esc(tr('conversations.selectOne')) + '"></label></td><td><div class="row" style="gap:6px"><button class="icon-btn star" style="width:26px;height:26px;min-height:26px" aria-label="' + esc(tr('common.star')) + '"><span class="ms sm' + star + '">star</span></button><b><bdi>' + esc(c.title || tr('common.untitled')) + '</bdi></b></div></td><td><span class="chip"><bdi>' + model + '</bdi></span></td><td><span class="mono">' + esc(tokens) + '</span></td><td class="meta">' + when + '</td><td><button class="icon-btn conv-open" aria-label="' + esc(tr('common.open')) + '"><span class="ms sm">open_in_new</span></button><button class="icon-btn" data-proto aria-label="' + esc(tr('common.download')) + '"><span class="ms sm">download</span></button><button class="icon-btn danger-icon" data-confirm="delete-conv" aria-label="' + esc(tr('common.delete')) + '"><span class="ms sm">delete</span></button></td></tr>';
    });
    body.innerHTML = html;
    updateConvCounts();
    updateConvEmpty();
  }
  function loadConversations(){
    var ep = accountEpoch;
    if(window.FalconData && window.FalconData.conversations && window.FalconData.conversations.list){
      window.FalconData.conversations.list().then(function(res){
        if(ep !== accountEpoch) return;
        if(res && res.connected === false) throw new Error(res.error || tr('errors.backendNotConnected'));
        convError = null;
        convData = (res && res.conversations) || [];
        renderConversations();
      }, function(err){
        if(ep !== accountEpoch) return;
        convError = err && err.message ? err.message : String(err);
        renderConversations();
      });
    } else { convError = tr('errors.backendWiringMissing'); renderConversations(); }
  }
  /* Rendered rows are added after load, so their star, delete and
     prototype buttons are handled here by delegation, not by the
     load-time bindings above. */
  var convBody = document.getElementById('convTableBody');
  if(convBody){
    convBody.addEventListener('click', function(e){
      var star = e.target.closest('.star');
      if(star){ var ic = star.querySelector('.ms'); ic.classList.toggle('fill'); ic.style.color = ic.classList.contains('fill') ? '#b7791f' : ''; return; }
      var del = e.target.closest('[data-confirm]');
      if(del){ e.preventDefault(); openConfirm(del.getAttribute('data-confirm'), del); return; }
      var open = e.target.closest('.conv-open');
      if(open){
        e.preventDefault();
        var row = open.closest('tr');
        var cid = row ? row.getAttribute('data-conv-id') : '';
        var found = convData.filter(function(c){ return c.id === cid; })[0];
        reopenConversation(cid, found ? found.title : '');
        return;
      }
      var proto = e.target.closest('[data-proto]');
      if(proto){ e.preventDefault(); protoToast(); }
    });
    convBody.addEventListener('change', function(){ updateConvCounts(); });
  }
  function updateProjEmpty(){
    var empty = document.getElementById('projEmpty'); if(!empty) return;
    var q = ((document.getElementById('projSearch') || {}).value || '').trim().toLowerCase();
    var visible = 0;
    document.querySelectorAll('#projGrid .card').forEach(function(card){ if(card.style.display !== 'none') visible++; });
    if(projData.length === 0){ empty.textContent = tr('projects.empty'); empty.style.display = ''; }
    else if(visible === 0){ empty.textContent = tr('projects.noMatch'); empty.style.display = ''; }
    else empty.style.display = 'none';
  }
  function renderProjects(){
    var grid = document.getElementById('projGrid'); if(!grid) return;
    var html = '';
    projData.forEach(function(p){
      html += '<div class="glass-sm card"><h3 class="mt"><bdi>' + esc(p.name || tr('common.untitled')) + '</bdi></h3><div class="row mt"><span style="flex:1"></span><button class="btn primary sm" data-proto>' + esc(tr('common.open')) + '</button></div></div>';
    });
    grid.innerHTML = html;
    var n = projData.length;
    var chip = document.getElementById('projCountChip'); if(chip) chip.textContent = trPlural('projects.repos', n);
    var total = document.getElementById('projFooterTotal'); if(total) total.textContent = tr('projects.total', { count: n });
    var all = document.getElementById('projTabAll'); if(all) all.textContent = tr('projects.tabAll', { count: n });
    /* Active/Archived stay 0: the stub shape carries no status yet. */
    var act = document.getElementById('projTabActive'); if(act) act.textContent = tr('projects.tabActive', { count: 0 });
    var arc = document.getElementById('projTabArchived'); if(arc) arc.textContent = tr('projects.tabArchived', { count: 0 });
    updateProjEmpty();
  }
  function loadProjects(){
    var ep = accountEpoch;
    if(window.FalconData && window.FalconData.projects && window.FalconData.projects.list){
      window.FalconData.projects.list().then(function(res){
        if(ep !== accountEpoch) return;
        projData = (res && res.projects) || [];
        renderProjects();
      }, function(){ if(ep === accountEpoch) renderProjects(); });
    } else renderProjects();
  }
  function missionEngineLabel(m){
    var eid = m.engineId || m.engine_id || m.engine;
    if(eid && typeof engineState !== 'undefined' && engineState.engines){
      for(var i = 0; i < engineState.engines.length; i++){
        if(engineState.engines[i].id === eid) return engineState.engines[i].name || eid;
      }
      return eid;
    }
    return m.model || tr('agents.noEngineAssigned');
  }

  /* ---- v0.0.6 runtime: loaded models, missions, memory budget ----
     GET /runtime (through FalconData.runtime) may carry
     loaded_models[], missions[{name,model,role,state,
     can_delegate_to}], queue_depth and ram{reserved_bytes,
     usable_bytes}. Every field is optional: older backends and
     the headless preview simply do not send them, and the UI
     says so instead of inventing numbers. */
  var runtimeState = { loadedModels: [], missions: [], queueDepth: null, ram: null, error: null, loaded: false };
  function pickField(o, names){
    if(!o) return null;
    for(var i = 0; i < names.length; i++){ if(o[names[i]] != null) return o[names[i]]; }
    return null;
  }
  function loadedModelList(s){
    var list = pickField(s, ['loaded_models', 'loadedModels']);
    var out = [];
    if(Array.isArray(list)){
      list.forEach(function(m){
        if(typeof m === 'string' && m) out.push({ name: m });
        else if(m && (m.name || m.model)) out.push({
          name: m.name || m.model,
          reservedBytes: pickField(m, ['reserved_bytes', 'reservedBytes', 'bytes', 'size_bytes', 'sizeBytes']),
          state: m.state || null
        });
      });
      return out;
    }
    var single = pickField(s, ['loaded_model', 'loadedModel']);
    if(typeof single === 'string' && single) out.push({ name: single });
    else if(single && single.name) out.push({ name: single.name });
    return out;
  }
  function normalizeRuntime(s){
    runtimeState.loadedModels = loadedModelList(s);
    var missions = pickField(s, ['missions']);
    runtimeState.missions = Array.isArray(missions) ? missions : [];
    runtimeState.queueDepth = pickField(s, ['queue_depth', 'queueDepth']);
    runtimeState.ram = pickField(s, ['ram', 'memory']);
    runtimeState.loaded = true;
  }
  function fetchRuntime(){
    if(!window.FalconData || !window.FalconData.runtime) return Promise.resolve(null);
    var ep = accountEpoch;
    return window.FalconData.runtime.getStatus().then(function(s){
      if(ep !== accountEpoch) return null;
      if(!s || s.connected === false){
        runtimeState.error = (s && s.error) || tr('errors.backendNotConnected');
        runtimeState.loaded = true;
        renderRuntimeBudget();
        return s;
      }
      runtimeState.error = null;
      normalizeRuntime(s);
      renderRuntimeBudget();
      populateMissionPicker();
      if(typeof modelState !== 'undefined' && modelState.models) renderModels();
      return s;
    }).catch(function(err){
      if(ep !== accountEpoch) return null;
      runtimeState.error = err && err.message ? err.message : String(err);
      runtimeState.loaded = true;
      renderRuntimeBudget();
      return null;
    });
  }
  function loadRuntimeBudget(){ fetchRuntime(); }
  function missionRuntimeFor(m){
    var key = m && (m.name || m.id);
    for(var i = 0; i < runtimeState.missions.length; i++){
      var r = runtimeState.missions[i];
      if(r && (r.name === key || r.id === key)) return r;
    }
    return null;
  }
  function missionStateChip(rawState){
    var st = String(rawState || '').toLowerCase();
    var chip = document.createElement('span');
    if(st === 'resident' || st === 'loaded' || st === 'running' || st === 'active'){
      chip.className = 'chip green'; chip.textContent = tr('agents.stateResident');
    } else if(st === 'queued' || st === 'waiting' || st === 'queue'){
      chip.className = 'chip amber'; chip.textContent = tr('agents.stateQueued');
    } else if(st === 'swapping' || st === 'loading' || st === 'evicting' || st === 'switching'){
      chip.className = 'chip blue'; chip.textContent = tr('agents.stateSwapping');
    } else if(st === 'idle' || st === 'not_loaded' || st === 'unloaded' || st === 'stopped'){
      chip.className = 'chip'; chip.textContent = tr('agents.stateNotResident');
    } else if(st){
      chip.className = 'chip'; chip.textContent = rawState;
    } else {
      return null;
    }
    return chip;
  }
  function fmtDurationMs(ms){
    if(ms == null || isNaN(ms)) return '';
    if(ms < 1000) return tr('common.durationMs', { count: Math.round(ms) });
    return tr('common.durationSec', { count: window.FalconI18n ? window.FalconI18n.formatNumber(ms / 1000, { minimumFractionDigits: 1, maximumFractionDigits: 1 }) : (ms / 1000).toFixed(1) });
  }
  function lastDelegationText(m){
    var d = pickField(m, ['last_delegation', 'lastDelegation']);
    var ms = null, tokens = null, when = null;
    if(d && typeof d === 'object'){
      ms = pickField(d, ['duration_ms', 'durationMs']);
      if(ms == null && pickField(d, ['duration_secs', 'durationSecs']) != null) ms = pickField(d, ['duration_secs', 'durationSecs']) * 1000;
      tokens = pickField(d, ['tokens', 'total_tokens', 'totalTokens']);
      when = pickField(d, ['at', 'finished_at', 'finishedAt', 'when']);
    }
    if(ms == null) ms = pickField(m, ['last_delegation_ms', 'lastDelegationMs']);
    if(tokens == null) tokens = pickField(m, ['last_delegation_tokens', 'lastDelegationTokens']);
    if(ms == null && tokens == null && !when) return '';
    var bits = [];
    if(tokens != null) bits.push(tr('conversations.tokenCount', { count: window.FalconI18n ? window.FalconI18n.formatNumber(tokens) : tokens }));
    if(ms != null) bits.push(fmtDurationMs(ms));
    if(when) bits.push(String(when));
    return tr('agents.lastDelegation', { details: bits.join(', ') });
  }
  function renderMissionRuntimeStrip(){
    var strip = document.getElementById('missionRuntimeStrip');
    if(!strip) return;
    strip.innerHTML = '';
    if(runtimeState.error){
      var note = document.createElement('div');
      note.className = 'meta';
      note.textContent = tr('agents.liveUnavailable', { error: runtimeState.error });
      strip.appendChild(note);
      return;
    }
    if(!runtimeState.loaded) return;
    var bits = [];
    if(runtimeState.loadedModels.length){
      bits.push(trPlural('agents.residentCount', runtimeState.loadedModels.length,
        { names: runtimeState.loadedModels.map(function(m){ return m.name; }).join(', ') }));
    } else {
      bits.push(tr('agents.noneResident'));
    }
    if(runtimeState.queueDepth != null) bits.push(tr('agents.queueDepth', { count: runtimeState.queueDepth }));
    var note2 = document.createElement('div');
    note2.className = 'meta';
    note2.textContent = bits.join('  ');
    strip.appendChild(note2);
  }
  function populateMissionPicker(){
    var picker = document.getElementById('missionPicker');
    if(!picker) return;
    var missions = runtimeState.missions.length ? runtimeState.missions
      : (typeof missionData !== 'undefined' ? missionData : []);
    var current = picker.value;
    picker.innerHTML = '';
    var def = document.createElement('option');
    def.value = '';
    def.textContent = tr('chat.defaultMission');
    picker.appendChild(def);
    var seen = {};
    missions.forEach(function(m){
      var name = m && (m.name || m.id);
      if(!name || seen[name]) return;
      seen[name] = true;
      var opt = document.createElement('option');
      opt.value = name;
      opt.textContent = m.role ? (name + ' (' + m.role + ')') : name;
      picker.appendChild(opt);
    });
    picker.value = seen[current] ? current : '';
    picker.title = missions.length ? tr('agents.pickerTitle') : tr('agents.pickerEmptyTitle');
  }
  function renderRuntimeBudget(){
    var body = document.getElementById('runtimeBudgetBody');
    var chip = document.getElementById('runtimeBudgetChip');
    if(!body) return;
    body.innerHTML = '';
    function para(text){
      var p = document.createElement('p');
      p.className = 'sub'; p.style.margin = '0'; p.textContent = text;
      body.appendChild(p);
      return p;
    }
    if(runtimeState.error){
      if(chip) chip.textContent = tr('common.notConnected');
      para(tr('models.budgetUnavailable', { error: runtimeState.error }));
      var retry = document.createElement('button');
      retry.type = 'button'; retry.className = 'btn sm mt'; retry.textContent = tr('common.retry');
      retry.addEventListener('click', loadRuntimeBudget);
      body.appendChild(retry);
      return;
    }
    if(!runtimeState.loaded){
      if(chip) chip.textContent = tr('common.noDataYet');
      para(tr('models.budgetLoading'));
      return;
    }
    var ram = runtimeState.ram;
    var reserved = ram ? pickField(ram, ['reserved_bytes', 'reservedBytes']) : null;
    var usable = ram ? pickField(ram, ['usable_bytes', 'usableBytes']) : null;
    var loaded = runtimeState.loadedModels;
    if(chip){
      chip.textContent = loaded.length ? trPlural('models.loadedCount', loaded.length) : tr('chat.noModelLoaded');
      chip.className = 'chip' + (loaded.length ? ' green' : '');
    }
    if(reserved == null || usable == null || usable <= 0){
      para(loaded.length
        ? tr('models.loadedNowNoReport', { names: loaded.map(function(m){ return m.name; }).join(', ') })
        : tr('models.noneLoadedNoReport'));
      return;
    }
    var pct = Math.min(100, Math.round(reserved / usable * 100));
    var bar = document.createElement('div');
    bar.className = 'budget-bar';
    bar.setAttribute('role', 'img');
    bar.setAttribute('aria-label', tr('models.budgetBarLabel', { reserved: fmtSize(reserved), usable: fmtSize(usable), percent: pct }));
    var withBytes = loaded.filter(function(m){ return m.reservedBytes != null && m.reservedBytes > 0; });
    var legend = document.createElement('div');
    legend.className = 'budget-legend meta';
    function legendItem(cls, text){
      var item = document.createElement('span');
      var sw = document.createElement('span');
      sw.className = 'sw ' + cls;
      item.appendChild(sw);
      item.appendChild(document.createTextNode(text));
      legend.appendChild(item);
    }
    if(withBytes.length && withBytes.length === loaded.length){
      loaded.forEach(function(m, i){
        var seg = document.createElement('i');
        seg.className = 'budget-seg s' + (i % 5);
        seg.style.width = Math.max(0.5, m.reservedBytes / usable * 100) + '%';
        seg.title = m.name + ': ' + fmtSize(m.reservedBytes);
        bar.appendChild(seg);
        legendItem('s' + (i % 5), m.name + ' ' + fmtSize(m.reservedBytes));
      });
      var accounted = loaded.reduce(function(sum, m){ return sum + m.reservedBytes; }, 0);
      if(reserved > accounted){
        var rest = document.createElement('i');
        rest.className = 'budget-seg rest';
        rest.style.width = Math.max(0.5, (reserved - accounted) / usable * 100) + '%';
        bar.appendChild(rest);
        legendItem('rest', tr('models.otherReservations', { size: fmtSize(reserved - accounted) }));
      }
    } else if(reserved > 0){
      var seg2 = document.createElement('i');
      seg2.className = 'budget-seg s0';
      seg2.style.width = Math.max(0.5, reserved / usable * 100) + '%';
      bar.appendChild(seg2);
      legendItem('s0', (loaded.length ? loaded.map(function(m){ return m.name; }).join(', ') : tr('models.reserved')) + ' ' + fmtSize(reserved));
    }
    body.appendChild(bar);
    body.appendChild(legend);
    var free = Math.max(0, usable - reserved);
    var guidance;
    if(!loaded.length) guidance = tr('models.budgetFree', { size: fmtSize(usable) });
    else if(pct >= 90) guidance = tr('models.budgetNearlyFull');
    else if(pct >= 65) guidance = tr('models.budgetMostUsed');
    else guidance = tr('models.budgetRoom');
    para(tr('models.budgetSummary', { reserved: fmtSize(reserved), usable: fmtSize(usable), percent: pct, free: fmtSize(free), guidance: guidance }) +
      (runtimeState.queueDepth ? ' ' + tr('models.budgetQueue', { count: runtimeState.queueDepth }) : ''));
  }

  function renderMissions(){
    var grid = document.getElementById('missionGrid'); if(!grid) return;
    grid.innerHTML = '';
    missionData.forEach(function(m){
      var card = document.createElement('div');
      card.className = 'glass-sm card';
      var top = document.createElement('div'); top.className = 'top';
      var ico = document.createElement('div'); ico.className = 'icobox';
      var ic = document.createElement('span'); ic.className = 'ms'; ic.textContent = 'smart_toy';
      ico.appendChild(ic);
      var head = document.createElement('div'); head.style.flex = '1';
      var name = document.createElement('b'); name.textContent = m.name || tr('common.untitled');
      head.appendChild(name);
      top.appendChild(ico); top.appendChild(head);
      card.appendChild(top);
      /* Role, live state and delegation targets come from the
         mission config merged with /runtime. Absent fields stay
         absent: no role is guessed and no state is faked. */
      var rt = missionRuntimeFor(m) || {};
      var role = m.role || rt.role;
      var stateChip = missionStateChip(rt.state || m.state);
      if(role || stateChip){
        var metaRow = document.createElement('div');
        metaRow.className = 'mission-meta';
        if(role){
          var roleChip = document.createElement('span');
          roleChip.className = 'chip blue';
          roleChip.textContent = tr('agents.role', { role: role });
          metaRow.appendChild(roleChip);
        }
        if(stateChip) metaRow.appendChild(stateChip);
        card.appendChild(metaRow);
      }
      var detail = document.createElement('div');
      detail.className = 'meta mission-detail';
      var detailBits = [];
      var modelName = m.model || rt.model;
      if(modelName) detailBits.push(tr('agents.model', { name: modelName }));
      var targets = pickField(m, ['can_delegate_to', 'canDelegateTo']) ||
        pickField(rt, ['can_delegate_to', 'canDelegateTo']);
      if(Array.isArray(targets) && targets.length){
        detailBits.push(tr('agents.canDelegateTo', { names: targets.join(', ') }));
      } else if(Array.isArray(targets)){
        detailBits.push(tr('agents.delegationOff'));
      }
      var lastDel = lastDelegationText(rt) || lastDelegationText(m);
      if(lastDel) detailBits.push(lastDel);
      if(detailBits.length){
        detail.textContent = detailBits.join('  ');
        card.appendChild(detail);
      }
      var row = document.createElement('div'); row.className = 'row mt';
      var lbl = document.createElement('span'); lbl.className = 'meta'; lbl.textContent = tr('agents.engine');
      row.appendChild(lbl);
      var pill = document.createElement('button');
      pill.type = 'button'; pill.className = 'pill-model mission-engine-pill';
      pill.setAttribute('data-mission-id', m.id || m.name || '');
      pill.setAttribute('aria-haspopup', 'listbox');
      pill.setAttribute('aria-expanded', 'false');
      var pic = document.createElement('span'); pic.className = 'ms sm'; pic.textContent = 'memory';
      pill.appendChild(pic);
      pill.appendChild(document.createTextNode(' ' + missionEngineLabel(m) + ' '));
      var chev = document.createElement('span'); chev.className = 'ms sm'; chev.textContent = 'arrow_drop_down';
      pill.appendChild(chev);
      row.appendChild(pill);
      var sp = document.createElement('span'); sp.style.flex = '1'; row.appendChild(sp);
      var test = document.createElement('button');
      test.type = 'button'; test.className = 'btn sm'; test.textContent = tr('agents.testPrompt');
      test.addEventListener('click', function(e){ e.preventDefault(); protoToast(); });
      row.appendChild(test);
      card.appendChild(row);
      grid.appendChild(card);
    });
    var n = missionData.length;
    var chip = document.getElementById('missionCountChip'); if(chip) chip.textContent = trPlural('agents.missionsMapped', n);
    var cfg = document.getElementById('missionConfiguredChip'); if(cfg) cfg.textContent = trPlural('agents.configured', n);
    var empty = document.getElementById('missionEmpty');
    if(empty){
      if(missionError && n === 0){
        empty.innerHTML = '';
        var msg = document.createElement('span');
        msg.textContent = tr('agents.loadFailed', { error: missionError }) + ' ';
        var retry = document.createElement('button');
        retry.type = 'button'; retry.className = 'btn sm'; retry.textContent = tr('common.retry');
        retry.addEventListener('click', function(){ loadMissions(); });
        empty.appendChild(msg); empty.appendChild(retry);
        empty.style.display = '';
      } else {
        empty.textContent = tr('agents.empty');
        empty.style.display = n === 0 ? '' : 'none';
      }
    }
    renderMissionRuntimeStrip();
  }
  function loadMissions(){
    var ep = accountEpoch;
    /* Config missions and live runtime state load together. If the
       config list is empty but /runtime reports missions, those
       are shown: they are real backend state, not placeholders. */
    fetchRuntime().then(function(){
      if(ep !== accountEpoch) return;
      if(!missionData.length && runtimeState.missions.length){
        missionData = runtimeState.missions.slice();
        missionError = null;
      }
      populateMissionPicker();
      renderMissions();
    });
    if(window.FalconData && window.FalconData.missions && window.FalconData.missions.list){
      window.FalconData.missions.list().then(function(res){
        if(ep !== accountEpoch) return;
        if(res && res.connected === false) throw new Error(res.error || tr('errors.backendNotConnected'));
        missionError = null;
        missionData = (res && res.missions) || [];
        if(!missionData.length && runtimeState.missions.length) missionData = runtimeState.missions.slice();
        populateMissionPicker();
        renderMissions();
      }, function(err){
        if(ep !== accountEpoch) return;
        missionError = err && err.message ? err.message : String(err);
        if(!missionData.length && runtimeState.missions.length){
          missionData = runtimeState.missions.slice();
          missionError = null;
        }
        renderMissions();
      });
    } else { missionError = tr('errors.backendWiringMissing'); renderMissions(); }
  }
  /* Mission engine chooser: a small glass menu under the pill listing
     the engines the backend reports as available. Picking one calls
     assignMission and the pill updates from the response. */
  function closeMissionChooser(){
    document.querySelectorAll('.mission-engine-menu').forEach(function(m){ m.remove(); });
    document.querySelectorAll('.mission-engine-pill').forEach(function(p){ p.setAttribute('aria-expanded', 'false'); });
  }
  function openMissionChooser(pill){
    var card = pill.closest('.card');
    if(!card) return;
    var wasOpen = !!card.querySelector('.mission-engine-menu');
    closeMissionChooser();
    if(wasOpen) return;
    var missionId = pill.getAttribute('data-mission-id') || '';
    var menu = document.createElement('div');
    menu.className = 'glass-sm card mission-engine-menu';
    menu.style.marginTop = '10px'; menu.style.padding = '10px 12px';
    menu.setAttribute('role', 'listbox');
    menu.setAttribute('aria-label', tr('agents.chooseEngine'));
    var available = (typeof engineState !== 'undefined' ? engineState.engines : []).filter(function(e){ return e.available !== false; });
    if(!available.length){
      var none = document.createElement('p');
      none.className = 'sub'; none.style.margin = '0';
      none.textContent = engineState && engineState.error
        ? tr('agents.enginesLoadFailed', { error: engineState.error })
        : tr('agents.noEnginesReported');
      menu.appendChild(none);
    }
    available.forEach(function(e){
      var opt = document.createElement('button');
      opt.type = 'button'; opt.className = 'btn sm'; opt.style.margin = '0 6px 6px 0';
      opt.setAttribute('role', 'option');
      opt.textContent = (e.active || e.id === engineState.activeEngineId) ? tr('agents.activeSuffix', { name: e.name || e.id }) : (e.name || e.id);
      opt.addEventListener('click', function(){
        var fd = window.FalconData;
        if(!fd || !fd.engines || typeof fd.engines.assignMission !== 'function'){
          toast(tr('common.notConnected'), tr('agents.assignUnavailable'), 'science');
          return;
        }
        opt.disabled = true;
        var ep = accountEpoch;
        fd.engines.assignMission(missionId, e.id).then(function(res){
          if(ep !== accountEpoch) return;
          closeMissionChooser();
          if(res && res.missions){ missionData = res.missions; }
          else {
            missionData.forEach(function(m){
              if((m.id || m.name) === missionId){ m.engineId = e.id; m.engine = e.id; }
            });
          }
          renderMissions();
          toast(tr('agents.reassigned'), tr('agents.reassignedBody', { name: e.name || e.id }), 'check_circle');
        }).catch(function(err){
          if(ep !== accountEpoch) return;
          opt.disabled = false;
          toast(tr('agents.assignFailed'), err && err.message ? err.message : String(err), 'error');
        });
      });
      menu.appendChild(opt);
    });
    card.appendChild(menu);
    pill.setAttribute('aria-expanded', 'true');
  }
  /* Rendered project buttons are added after load, so their prototype
     clicks are handled here by delegation. Mission pills get the
     engine chooser; engines load first if they are not known yet. */
  var projGridEl = document.getElementById('projGrid');
  if(projGridEl) projGridEl.addEventListener('click', function(e){
    var proto = e.target.closest('[data-proto]');
    if(proto){ e.preventDefault(); protoToast(); }
  });
  var missionGridEl = document.getElementById('missionGrid');
  if(missionGridEl) missionGridEl.addEventListener('click', function(e){
    var pill = e.target.closest('.mission-engine-pill');
    if(pill){
      e.preventDefault();
      if(typeof engineState !== 'undefined' && !engineState.loaded && !engineState.error){
        loadEngines();
        /* Give the list a beat to land, then open with real data. */
        setTimeout(function(){ if(document.body.contains(pill)) openMissionChooser(pill); }, 350);
      } else openMissionChooser(pill);
      return;
    }
    var proto = e.target.closest('[data-proto]');
    if(proto){ e.preventDefault(); protoToast(); }
  });
  /* Empty states render now from the empty arrays, without invoking:
     the data loads on first show of each page (loadPageData). */
  renderConversations();
  renderProjects();
  renderMissions();

  /* Conversations live search + select all */
  var cs = document.getElementById('convSearch');
  if(cs){
    cs.addEventListener('input', function(){
      var q = cs.value.trim().toLowerCase();
      document.querySelectorAll('#convTable tbody tr').forEach(function(tr){
        tr.style.display = (!q || tr.textContent.toLowerCase().indexOf(q) !== -1) ? '' : 'none';
      });
      updateConvEmpty();
    });
    document.getElementById('convSearchClear').addEventListener('click', function(){ cs.value = ''; cs.dispatchEvent(new Event('input')); cs.focus(); });
    document.getElementById('convSelectAll').addEventListener('change', function(e){
      document.querySelectorAll('.conv-chk').forEach(function(c){ c.checked = e.target.checked; });
      updateConvCounts();
    });
  }

  /* Projects live search */
  var ps = document.getElementById('projSearch');
  if(ps){
    ps.addEventListener('input', function(){
      var q = ps.value.trim().toLowerCase();
      document.querySelectorAll('#projGrid .card').forEach(function(card){
        card.style.display = (!q || card.textContent.toLowerCase().indexOf(q) !== -1) ? '' : 'none';
      });
      updateProjEmpty();
    });
  }

  /* Chat composer */
  var loadedModelName = null;
  var chatConvId = null;
  var chatHistory = [];
  var input = document.getElementById('composerInput');
  var msgList = document.getElementById('msgList');
  var chatScroll = document.getElementById('chatScroll');
  function esc(s){ return String(s == null ? '' : s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;').replace(/'/g,'&#39;'); }

  /* Delegation trace rendering. A card is built only from fields
     the backend actually sent (status event or final trace). No
     trace, no card: delegation is never faked in the UI. */
  function normalizeDelegations(payload){
    if(!payload) return [];
    var list = null;
    if(Array.isArray(payload)) list = payload;
    else if(Array.isArray(payload.delegations)) list = payload.delegations;
    else if(Array.isArray(payload.trace)) list = payload.trace;
    else if(payload.delegation && typeof payload.delegation === 'object') list = [payload.delegation];
    else if(payload.trace && typeof payload.trace === 'object') list = [payload.trace];
    else if(payload.mission || payload.to_mission || payload.toMission || payload.specialist) list = [payload];
    if(!list) return [];
    return list.map(function(d){
      if(!d || typeof d !== 'object') return null;
      var ms = pickField(d, ['duration_ms', 'durationMs', 'elapsed_ms', 'elapsedMs']);
      if(ms == null && pickField(d, ['duration_secs', 'durationSecs', 'duration_s']) != null){
        ms = pickField(d, ['duration_secs', 'durationSecs', 'duration_s']) * 1000;
      }
      return {
        from: pickField(d, ['from_mission', 'fromMission', 'primary', 'from']),
        to: pickField(d, ['to_mission', 'toMission', 'mission', 'specialist', 'target']),
        model: pickField(d, ['model', 'model_name', 'modelName']),
        tokens: pickField(d, ['tokens', 'total_tokens', 'totalTokens', 'completion_tokens', 'completionTokens']),
        durationMs: ms,
        output: pickField(d, ['output', 'result', 'text', 'specialist_output', 'specialistOutput', 'content']),
        state: pickField(d, ['state', 'status'])
      };
    }).filter(function(d){ return d && (d.to || d.model || d.output); });
  }
  function delegationCard(d){
    var card = document.createElement('div');
    card.className = 'delegation-card';
    var head = document.createElement('div');
    head.className = 'dc-head';
    var ic = document.createElement('span');
    ic.className = 'ms'; ic.setAttribute('aria-hidden', 'true'); ic.textContent = 'hub';
    head.appendChild(ic);
    var title = document.createElement('span');
    title.className = 'dc-title';
    title.textContent = d.from && d.to
      ? tr('chat.delegatedFromTo', { from: d.from, to: d.to })
      : tr('chat.delegatedTo', { to: d.to || tr('chat.specialistMission') });
    head.appendChild(title);
    var metaBits = [];
    if(d.model) metaBits.push(d.model);
    if(d.tokens != null) metaBits.push(tr('conversations.tokenCount', { count: window.FalconI18n ? window.FalconI18n.formatNumber(d.tokens) : d.tokens }));
    if(d.durationMs != null) metaBits.push(fmtDurationMs(d.durationMs));
    if(d.state && String(d.state).toLowerCase() !== 'done' && String(d.state).toLowerCase() !== 'completed'){
      metaBits.push(String(d.state));
    }
    if(metaBits.length){
      var meta = document.createElement('span');
      meta.className = 'dc-meta';
      meta.textContent = metaBits.join(', ');
      head.appendChild(meta);
    }
    card.appendChild(head);
    if(d.output){
      var toggle = document.createElement('button');
      toggle.type = 'button';
      toggle.className = 'btn sm mt';
      toggle.setAttribute('aria-expanded', 'false');
      toggle.innerHTML = '<span class="ms sm">expand_more</span> ' + esc(tr('chat.specialistOutput'));
      var bodyEl = document.createElement('div');
      bodyEl.className = 'dc-body';
      bodyEl.hidden = true;
      bodyEl.textContent = d.output;
      toggle.addEventListener('click', function(){
        var open = bodyEl.hidden;
        bodyEl.hidden = !open;
        toggle.setAttribute('aria-expanded', open ? 'true' : 'false');
        toggle.innerHTML = open
          ? '<span class="ms sm">expand_less</span> ' + esc(tr('chat.hideSpecialistOutput'))
          : '<span class="ms sm">expand_more</span> ' + esc(tr('chat.specialistOutput'));
      });
      card.appendChild(toggle);
      card.appendChild(bodyEl);
    }
    return card;
  }

  /* Stop / retry / reopen state. chatActive is the in-flight
     reply token: stopping marks it, deltas after that are dropped,
     and the partial text is kept and marked. The backend cancel
     seam (FalconData.chat.cancel) is best effort until a real
     Tauri cancel command exists, and the UI says so. */
  var chatActive = null;
  var lastUserText = '';
  var sessionConvCache = {};
  function setChatStatus(msg){
    var el = document.getElementById('chatStatus');
    if(el) el.textContent = msg || '';
  }
  function setStreamingUI(on){
    var stop = document.getElementById('chatStopBtn');
    var send = document.getElementById('sendBtn');
    if(stop) stop.hidden = !on;
    if(send) send.disabled = !!on;
    if(on) setChatStatus(tr('chat.generating'));
  }
  function showRetry(on){
    var btn = document.getElementById('chatRetryBtn');
    if(btn) btn.hidden = !on;
  }
  function cacheCurrentConversation(){
    if(!chatConvId || !chatHistory.length) return;
    var firstUser = chatHistory.filter(function(m){ return m.role === 'user'; })[0];
    sessionConvCache[chatConvId] = {
      id: chatConvId,
      title: firstUser ? firstUser.content.slice(0, 60) : tr('common.untitledConversation'),
      messages: chatHistory.map(function(m){ return { role: m.role, content: m.content }; })
    };
  }
  function renderHistoryMessage(m){
    var isUser = m.role === 'user';
    var el = document.createElement('div');
    el.className = 'msg' + (isUser ? ' user' : '');
    el.innerHTML = '<div class="avatar"></div><div class="body"><div class="who"><b></b><span></span></div><div class="bubble"><p></p></div></div>';
    var who = isUser ? tr('common.you') : 'Falcon';
    el.querySelector('.avatar').textContent = who.charAt(0).toUpperCase();
    el.querySelector('.who b').textContent = who;
    el.querySelector('.who span').textContent = tr('common.now');
    var pEl = el.querySelector('p');
    var bdi = document.createElement('bdi');
    bdi.textContent = m.content || '';
    pEl.appendChild(bdi);
    if(m.incomplete){
      var meta = document.createElement('div');
      meta.className = 'meta'; meta.style.marginTop = '6px';
      meta.textContent = m.incomplete_reason || tr('chat.replyCutOff');
      el.querySelector('.body').appendChild(meta);
    }
    msgList.appendChild(el);
    return el;
  }
  function reopenConversation(id, title){
    if(!id) return;
    if(chatActive) stopChat();
    var ep = accountEpoch;
    function apply(conv){
      if(ep !== accountEpoch) return;
      var messages = (conv.messages || []).filter(function(m){
        return m && (m.role === 'user' || m.role === 'assistant');
      });
      chatConvId = id;
      chatHistory = messages.map(function(m){ return { role: m.role, content: m.content || '' }; });
      var lastUser = messages.filter(function(m){ return m.role === 'user'; }).pop();
      lastUserText = lastUser ? lastUser.content : '';
      msgList.innerHTML = '';
      if(!messages.length){
        msgList.innerHTML = '<div class="meta" id="emptyChatState" style="padding:18px 4px"></div>';
        document.getElementById('emptyChatState').textContent = tr('chat.empty');
      } else {
        messages.forEach(renderHistoryMessage);
      }
      sessionConvCache[id] = { id: id, title: conv.title || title || '', messages: chatHistory.slice() };
      showRetry(!!lastUserText && messages.length && messages[messages.length - 1].role === 'user');
      showPage('chat');
      setChatStatus(tr('chat.reopened'));
      chatScroll.scrollTop = chatScroll.scrollHeight;
      if(input) input.focus();
    }
    function fallback(){
      if(ep !== accountEpoch) return;
      var cached = sessionConvCache[id];
      if(cached){ apply(cached); return; }
      toast(tr('chat.reopenFailed'), tr('chat.reopenUnavailable'), 'science');
    }
    var fd = window.FalconData;
    if(fd && fd.conversations && typeof fd.conversations.get === 'function'){
      fd.conversations.get(id).then(function(conv){
        if(conv && Array.isArray(conv.messages)) apply(conv);
        else fallback();
      }).catch(fallback);
    } else fallback();
  }
  function stopChat(){
    if(!chatActive || chatActive.stopped) return;
    chatActive.stopped = true;
    var finish = chatActive.finishStopped;
    var fd = window.FalconData;
    if(fd && fd.chat && typeof fd.chat.cancel === 'function'){
      fd.chat.cancel(chatConvId).then(function(res){
        if(res && !res.cancelled) setChatStatus(tr('chat.stopBackendNote'));
      }).catch(function(){});
    }
    if(finish) finish();
  }
  function sendMessage(opts){
    var isRetry = !!(opts && opts.retry);
    var text = isRetry ? lastUserText : input.value.trim();
    if(!text || chatActive) return;
    if(!window.FalconData || !window.FalconData.chat || !window.FalconData.runtime){
      toast(tr('common.notConnected'), tr('chat.backendMissing'), 'science');
      showRetry(true);
      return;
    }
    var ep = accountEpoch;
    window.FalconData.runtime.getStatus().then(function(s){
      if(ep !== accountEpoch) return;
      if(s && s.connected !== false){ normalizeRuntime(s); populateMissionPicker(); }
      var loaded = loadedModelList(s);
      var name = loaded.length ? loaded[0].name : null;
      loadedModelName = name;
      var pill = document.getElementById('modelPill');
      if(pill) pill.innerHTML = '<bdi>' + esc(name
        ? (loaded.length > 1 ? tr('chat.moreLoaded', { name: name, count: loaded.length - 1 }) : name)
        : tr('chat.noModelLoaded')) + '</bdi>';
      var picker = document.getElementById('missionPicker');
      var mission = picker && picker.value ? picker.value : null;
      var delegateBox = document.getElementById('delegateToggle');
      if(!name && !mission){
        toast(tr('chat.noModelTitle'), tr('chat.noModelBody'), 'science');
        showRetry(true);
        return;
      }
      if(!chatConvId) chatConvId = 'c' + Date.now().toString(36) + Math.floor(Math.random() * 1296).toString(36);
      var empty = document.getElementById('emptyChatState');
      if(empty) empty.remove();
      lastUserText = text;
      showRetry(false);
      if(isRetry){
        /* Drop the failed or partial assistant turn so the resend
           does not stack two answers on one question. */
        if(chatHistory.length && chatHistory[chatHistory.length - 1].role === 'assistant'){
          chatHistory.pop();
        }
        var lastMsg = msgList.querySelector('.msg:last-child');
        if(lastMsg && !lastMsg.classList.contains('user')) lastMsg.remove();
      } else {
        var u = document.createElement('div'); u.className = 'msg user';
        u.innerHTML = '<div class="avatar"></div><div class="body"><div class="who"><b></b><span></span></div><div class="bubble"><p></p></div></div>';
        u.querySelector('.avatar').textContent = tr('common.you').charAt(0).toUpperCase();
        u.querySelector('.who b').textContent = tr('common.you');
        u.querySelector('.who span').textContent = tr('common.now');
        var ubdi = document.createElement('bdi');
        ubdi.textContent = text;
        u.querySelector('p').appendChild(ubdi);
        msgList.appendChild(u);
        chatHistory.push({ role: 'user', content: text });
        input.value = '';
        if(u.scrollIntoView) u.scrollIntoView({ block: 'end' });
      }
      chatScroll.scrollTop = chatScroll.scrollHeight;
      var a = document.createElement('div'); a.className = 'msg';
      a.innerHTML = '<div class="avatar">F</div><div class="body"><div class="who"><b></b><span></span></div><div class="bubble"><p></p></div></div>';
      a.querySelector('.who b').textContent = 'Falcon';
      a.querySelector('.who span').textContent = tr('common.now');
      var replyP = a.querySelector('p');
      msgList.appendChild(a);
      chatScroll.scrollTop = chatScroll.scrollHeight;
      var req = { model: loadedModelName || '', messages: chatHistory.slice(), conversationId: chatConvId };
      if(mission){
        req.mission = mission;
        req.delegate = !!(delegateBox && delegateBox.checked);
        var missionInfo = missionRuntimeFor({ name: mission });
        if(missionInfo && missionInfo.model) req.model = missionInfo.model;
      }
      /* Delegation status line and cards for this reply. The
         status line names the specialist while it runs; finished
         delegations become cards from the trace fields. */
      var delegationSlot = document.createElement('div');
      a.querySelector('.body').appendChild(delegationSlot);
      var delegationStatus = null;
      var shownDelegations = {};
      function showDelegations(payload){
        normalizeDelegations(payload).forEach(function(d){
          var key = [d.from, d.to, d.model, d.tokens, d.durationMs].join('|');
          if(shownDelegations[key]) return;
          shownDelegations[key] = true;
          delegationSlot.appendChild(delegationCard(d));
        });
        if(delegationStatus){ delegationStatus.remove(); delegationStatus = null; }
        chatScroll.scrollTop = chatScroll.scrollHeight;
      }
      function onDelegationStatus(ev){
        if(ep !== accountEpoch) return;
        var list = normalizeDelegations(ev);
        var finished = list.filter(function(d){
          return d.output || d.tokens != null || d.durationMs != null ||
            /done|completed|finished|end/i.test(String(d.state || ev.type || ''));
        });
        if(finished.length){ showDelegations(finished); return; }
        var d = list[0];
        var label = d && d.to
          ? (d.model ? tr('chat.delegatingToModel', { name: d.to, model: d.model }) : tr('chat.delegatingTo', { name: d.to }))
          : tr('chat.specialistWorking');
        if(!delegationStatus){
          delegationStatus = document.createElement('div');
          delegationStatus.className = 'delegation-status';
          delegationStatus.setAttribute('role', 'status');
          delegationStatus.innerHTML = '<span class="ms">hub</span><span></span>';
          delegationSlot.appendChild(delegationStatus);
        }
        delegationStatus.querySelector('span:last-child').textContent = label;
        chatScroll.scrollTop = chatScroll.scrollHeight;
      }
      function clearDelegationStatus(){
        if(delegationStatus){ delegationStatus.remove(); delegationStatus = null; }
      }
      var token = { stopped: false, done: false, finishStopped: null };
      chatActive = token;
      setStreamingUI(true);
      function finishToken(){
        if(token.done) return false;
        token.done = true;
        if(chatActive === token) chatActive = null;
        setStreamingUI(false);
        return true;
      }
      token.finishStopped = function(){
        if(!finishToken()) return;
        clearDelegationStatus();
        if(ep !== accountEpoch) return;
        if(replyP.textContent){
          chatHistory.push({ role: 'assistant', content: replyP.textContent });
        }
        var meta = document.createElement('div');
        meta.className = 'meta'; meta.style.marginTop = '6px';
        meta.textContent = tr('chat.stopped');
        a.querySelector('.body').appendChild(meta);
        setChatStatus(tr('chat.stopped'));
        showRetry(true);
        cacheCurrentConversation();
        renderRailConversations();
      };
      function fail(err){
        clearDelegationStatus();
        if(!finishToken()) return;
        if(ep !== accountEpoch) return;
        var meta = document.createElement('div');
        meta.className = 'meta'; meta.style.marginTop = '6px';
        meta.textContent = tr('chat.notSent', { error: err || tr('chat.backendError') });
        a.querySelector('.body').appendChild(meta);
        toast(tr('chat.sendFailed'), err || tr('chat.backendUnreachable'), 'error');
        showRetry(true);
      }
      if(typeof window.FalconData.chat.sendStream === 'function'){
        req.onDelta = function(chunk){ if(ep !== accountEpoch || token.stopped || token.done) return; var stick = chatScroll.scrollHeight - chatScroll.scrollTop - chatScroll.clientHeight < 40; replyP.textContent += chunk; if(stick) chatScroll.scrollTop = chatScroll.scrollHeight; };
        req.onStatus = onDelegationStatus;
        window.FalconData.chat.sendStream(req).then(function(result){
          if(token.done) return;
          if(ep !== accountEpoch){ finishToken(); return; }
          if(result) showDelegations(result);
          clearDelegationStatus();
          finishToken();
          chatHistory.push({ role: 'assistant', content: replyP.textContent });
          setChatStatus(tr('chat.replyReady'));
          cacheCurrentConversation();
          renderRailConversations();
        }).catch(function(e){
          if(token.done) return;
          if(ep !== accountEpoch){ finishToken(); return; }
          clearDelegationStatus();
          if(e && e.incomplete){
            finishToken();
            chatHistory.push({ role: 'assistant', content: replyP.textContent });
            var meta = document.createElement('div');
            meta.className = 'meta'; meta.style.marginTop = '6px';
            meta.textContent = e.message || tr('chat.replyCutOff');
            a.querySelector('.body').appendChild(meta);
            toast(tr('chat.replyCutOff'), e.message || tr('chat.replyCutOff'), 'error');
            showRetry(true);
            cacheCurrentConversation();
            renderRailConversations();
            return;
          }
          fail(e && e.message ? e.message : String(e));
        });
      } else {
        window.FalconData.chat.send(req).then(function(res){
          if(token.done) return;
          if(ep !== accountEpoch){ finishToken(); return; }
          if(!res || !res.connected){ fail(res && res.error ? res.error : tr('common.notConnected')); return; }
          showDelegations(res);
          replyP.textContent = res.reply || '';
          finishToken();
          if(res.incomplete){ toast(tr('chat.replyCutOff'), res.error || tr('chat.replyCutOff'), 'error'); showRetry(true); }
          else setChatStatus(tr('chat.replyReady'));
          chatHistory.push({ role: 'assistant', content: replyP.textContent });
          cacheCurrentConversation();
          renderRailConversations();
          chatScroll.scrollTop = chatScroll.scrollHeight;
        }).catch(function(e){ if(!token.done) fail(e && e.message ? e.message : String(e)); });
      }
    }).catch(function(){
      if(ep === accountEpoch){ toast(tr('common.notConnected'), tr('chat.backendUnreachable'), 'science'); showRetry(true); }
    });
  }
  document.getElementById('sendBtn').addEventListener('click', function(){ sendMessage(); });
  var stopBtn = document.getElementById('chatStopBtn');
  if(stopBtn) stopBtn.addEventListener('click', stopChat);
  var retryBtn = document.getElementById('chatRetryBtn');
  if(retryBtn) retryBtn.addEventListener('click', function(){ sendMessage({ retry: true }); });
  input.addEventListener('keydown', function(e){
    if(e.key === 'Enter' && !e.shiftKey){ e.preventDefault(); sendMessage(); }
    else if(e.key === 'Escape' && chatActive){ e.preventDefault(); stopChat(); }
  });
  document.querySelectorAll('.suggest').forEach(function(ch){
    ch.addEventListener('click', function(){ input.value = ch.textContent.trim(); input.focus(); });
  });
  var rnc = document.getElementById('railNewChat');
  if(rnc) rnc.addEventListener('click', function(){
    cacheCurrentConversation();
    if(chatActive) stopChat();
    chatConvId = null; chatHistory = []; lastUserText = '';
    showRetry(false);
    msgList.innerHTML = '<div class="meta" id="emptyChatState" style="padding:18px 4px" data-i18n="chat.empty"></div>';
    document.getElementById('emptyChatState').textContent = tr('chat.empty');
    document.querySelectorAll('.rail-item').forEach(function(x){ x.classList.remove('active'); });
    input.focus();
  });

  /* Honest backend state: every FalconData call is guarded, so the page
     keeps its static empty state when the data layer is absent. */
  function updateSidebarStatus(){
    var txt = document.getElementById('sbStatusText');
    var dot = document.getElementById('sbStatusDot');
    if(!window.FalconData || !window.FalconData.connection) return;
    var ep = accountEpoch;
    window.FalconData.connection.getStatus().then(function(s){
      if(ep !== accountEpoch || !s) return;
      if(txt) txt.textContent = s.connected ? tr('common.connected') : tr('common.notConnected');
      if(dot){
        dot.style.background = s.connected ? 'var(--green)' : '#9aa7b4';
        dot.style.boxShadow = s.connected ? '0 0 0 3px rgba(34,160,107,0.15)' : '0 0 0 3px rgba(154,167,180,0.18)';
      }
      var badge = document.getElementById('topConnBadge');
      var badgeTxt = document.getElementById('topConnBadgeText');
      if(badge) badge.className = s.connected ? 'badge-ok' : 'badge-proto';
      if(badgeTxt) badgeTxt.textContent = s.connected ? tr('common.connected') : tr('common.notConnected');
    }).catch(function(){});
  }
  function updateModelPill(){
    var pill = document.getElementById('modelPill');
    if(!pill || !window.FalconData || !window.FalconData.runtime) return;
    var ep = accountEpoch;
    window.FalconData.runtime.getStatus().then(function(s){
      if(ep !== accountEpoch || !s) return;
      if(s.connected === false){
        runtimeState.error = s.error || tr('errors.backendNotConnected');
        runtimeState.loaded = true;
      } else {
        runtimeState.error = null;
        normalizeRuntime(s);
      }
      renderRuntimeBudget();
      populateMissionPicker();
      var loaded = loadedModelList(s);
      loadedModelName = loaded.length ? loaded[0].name : null;
      pill.innerHTML = '<bdi>' + esc(loadedModelName
        ? (loaded.length > 1 ? tr('chat.moreLoaded', { name: loadedModelName, count: loaded.length - 1 }) : loadedModelName)
        : tr('chat.noModelLoaded')) + '</bdi>';
      var stat = document.getElementById('statEngineText');
      if(stat) stat.textContent = loaded.length
        ? (tr('chat.loadedModels', { names: loaded.map(function(m){ return m.name; }).join(', ') }) +
           (runtimeState.queueDepth ? '  ' + tr('chat.queueSuffix', { count: runtimeState.queueDepth }) : ''))
        : (s.connected ? tr('chat.connectedNoModel') : tr('chat.noEngine'));
    }).catch(function(){});
  }
  function renderRailConversations(){
    var list = document.getElementById('railConvList');
    if(!list || !window.FalconData || !window.FalconData.conversations) return;
    var ep = accountEpoch;
    window.FalconData.conversations.list().then(function(res){
      if(ep !== accountEpoch) return;
      if(res && res.connected === false) throw new Error(res.error || tr('errors.backendNotConnected'));
      var convs = (res && res.conversations) || [];
      list.innerHTML = '';
      if(!convs.length){
        var empty = document.createElement('div');
        empty.className = 'meta'; empty.id = 'railEmptyState'; empty.style.padding = '10px 4px';
        empty.textContent = tr('chat.noConversationsYet');
        list.appendChild(empty);
        return;
      }
      convs.forEach(function(c){
        var b = document.createElement('button');
        b.type = 'button';
        b.className = 'rail-item' + (c.id && c.id === chatConvId ? ' active' : '');
        b.setAttribute('data-conv-id', c.id || '');
        var ic = document.createElement('span'); ic.className = 'ms'; ic.textContent = 'chat_bubble';
        b.appendChild(ic);
        var titleEl = document.createElement('bdi');
        titleEl.textContent = c.title || c.name || tr('common.untitledConversation');
        b.appendChild(titleEl);
        b.addEventListener('click', function(){
          document.querySelectorAll('.rail-item').forEach(function(x){ x.classList.remove('active'); });
          b.classList.add('active');
          glideRailLens(false);
          reopenConversation(c.id, c.title || c.name || '');
        });
        list.appendChild(b);
      });
      glideRailLens(true);
    }).catch(function(err){
      if(ep !== accountEpoch) return;
      list.innerHTML = '';
      var bad = document.createElement('div');
      bad.className = 'meta'; bad.style.padding = '10px 4px';
      bad.textContent = tr('conversations.loadFailed', { error: err && err.message ? err.message : String(err) });
      list.appendChild(bad);
    });
  }
  var railSearch = document.getElementById('railSearch');
  if(railSearch) railSearch.addEventListener('input', function(){
    var q = railSearch.value.trim().toLowerCase();
    document.querySelectorAll('#railConvList .rail-item').forEach(function(item){
      item.style.display = (!q || item.textContent.toLowerCase().indexOf(q) !== -1) ? '' : 'none';
    });
  });
  var clearBtn = document.getElementById('clearHistoryBtn');
  if(clearBtn) clearBtn.addEventListener('click', function(e){ e.preventDefault(); openConfirm('clear-history', clearBtn); });
  /* Refresh after sign-in: the page load ran before the backend
     started, so the badge, pill, rail and current page still show
     the pre-sign-in state until this runs. */
  window.FalconRefresh = function(){
    loadAccountSettings();
    updateSidebarStatus();
    updateModelPill();
    renderRailConversations();
    var vis = document.querySelector('.page.visible');
    if(vis){
      var id = vis.id.replace('page-', '');
      pageDataDone[id] = false;
      loadPageData(id);
    }
  };
  updateSidebarStatus();
  updateModelPill();
  renderRailConversations();

  /* Liquid glass: dynamic specular light follows the pointer per surface.
     Cheap: one rAF-throttled listener, only writes CSS variables. */
  var glassSel = '.glass,.glass-sm,.sidebar,.topbar,.rail,.modal-card,.drawer,.toast,.gd-pill,.btn,.input,.icon-btn,.pill-model,.model-pill,.send-btn,.nav-glide,.rail-glide,.seg,.seg-lens,.glass-select-trigger,.glass-menu,.glass-input,.glass-pill-btn,.composer';
  var lightQueued = false, lastEvt = null;
  document.addEventListener('pointermove', function(e){
    lastEvt = e;
    if(lightQueued) return;
    lightQueued = true;
    requestAnimationFrame(function(){
      lightQueued = false;
      if(!lastEvt) return;
      var t = lastEvt.target;
      var el = (t && t.closest) ? t.closest(glassSel) : null;
      if(el){
        var r = el.getBoundingClientRect();
        el.style.setProperty('--mx', (lastEvt.clientX - r.left) + 'px');
        el.style.setProperty('--my', (lastEvt.clientY - r.top) + 'px');
      }
    });
  }, { passive: true });

  /* Liquid glass demo: drag the lens pill over the striped pattern */
  var stage = document.getElementById('gdStage');
  var pill = document.getElementById('gdPill');
  if(stage && pill){
    var clonePattern = pill.querySelector('.gd-clone .gd-pattern');
    /* The clone pattern must be exactly stage-sized: it is the striped
       pattern as seen through the pill, positioned by the drag offset. A
       fixed 900px width overflows the viewport on narrow screens. */
    function sizeClonePattern(){
      if(!clonePattern || !stage.clientWidth) return;
      clonePattern.style.width = stage.clientWidth + 'px';
      clonePattern.style.height = stage.clientHeight + 'px';
    }
    sizeClonePattern();
    window.addEventListener('resize', sizeClonePattern);
    /* Circular lens bubbles: each bubble clones the landscape stage-sized
       and scales it 1.55x about the bubble centre, so the scene inside
       the circle is visibly magnified like the mockup's Home bubbles. */
    var bStage = document.getElementById('bubbleStage');
    function sizeBubbleClones(){
      if(!bStage || !bStage.clientWidth) return;
      bStage.querySelectorAll('.lens-bubble').forEach(function(b){
        var inner = b.querySelector('.lb-clone .lscape');
        if(!inner) return;
        var bl = b.offsetLeft, bt = b.offsetTop;
        inner.style.width = bStage.clientWidth + 'px';
        inner.style.height = bStage.clientHeight + 'px';
        inner.style.left = (-bl) + 'px';
        inner.style.top = (-bt) + 'px';
        inner.style.transformOrigin = (bl + b.offsetWidth / 2) + 'px ' + (bt + b.offsetHeight / 2) + 'px';
        inner.style.transform = 'scale(1.55)';
      });
    }
    sizeBubbleClones();
    window.addEventListener('resize', sizeBubbleClones);
    document.addEventListener('click', function(){ setTimeout(sizeBubbleClones, 90); }, true);
    setTimeout(sizeBubbleClones, 400);
    document.addEventListener('click', function(){ setTimeout(sizeClonePattern, 90); }, true);
    var drag = null, pillX = 26, pillY = 38, dragRaf = null, dragEvt = null;
    pill.addEventListener('pointerdown', function(e){
      var pr = pill.getBoundingClientRect();
      var sr = stage.getBoundingClientRect();
      drag = { dx: e.clientX - pr.left, dy: e.clientY - pr.top,
               minX: 6, minY: 6,
               maxX: sr.width - pr.width - 6, maxY: sr.height - pr.height - 6 };
      pill.classList.add('dragging');
      pill.setPointerCapture(e.pointerId);
      e.preventDefault();
    });
    /* Drag is rAF-throttled and moves the pill with transform, not
       left/top: no layout per pointermove. The SVG filter is off while
       dragging (see .gd-pill.dragging .gd-clone), back on release. */
    function movePill(){
      dragRaf = null;
      if(!drag || !dragEvt) return;
      var e = dragEvt;
      var sr = stage.getBoundingClientRect();
      var x = Math.max(drag.minX, Math.min(drag.maxX, e.clientX - sr.left - drag.dx));
      var y = Math.max(drag.minY, Math.min(drag.maxY, e.clientY - sr.top - drag.dy));
      pillX = x; pillY = y;
      pill.style.transform = 'translate(' + (x - 26) + 'px,' + (y - 38) + 'px)';
      if(clonePattern) clonePattern.style.transform = 'translate(' + (-x) + 'px,' + (-y) + 'px)';
    }
    pill.addEventListener('pointermove', function(e){
      if(!drag) return;
      dragEvt = e;
      if(dragRaf) return;
      dragRaf = requestAnimationFrame(movePill);
    });
    function endDrag(){
      var wasDragging = !!drag;
      drag = null; pill.classList.remove('dragging');
      /* smooth settle: a small spring scale as the lens lands; the
         keyframes keep the drag offset so the pill does not jump back
         to its base position while settling */
      if(wasDragging && !reduceMotion && pill.animate){
        var tx = (pillX - 26) + 'px', ty = (pillY - 38) + 'px';
        pill.animate([
          { transform: 'translate(' + tx + ',' + ty + ') scale(1.045)' },
          { transform: 'translate(' + tx + ',' + ty + ') scale(0.995)' },
          { transform: 'translate(' + tx + ',' + ty + ') scale(1)' }
        ], { duration: 380, easing: 'cubic-bezier(.34,1.4,.64,1)' });
      }
    }
    pill.addEventListener('pointerup', endDrag);
    pill.addEventListener('pointercancel', endDrag);
  }

  /* Models page: rendered from FalconData, empty until the data loads.
     Cards are built after load, so their buttons are wired here directly
     (the load-time data-proto / data-confirm pass cannot see them). */
  var modelState = { models: [], query: '', tab: 'all', typeFilter: 'all', quantFilter: 'all', error: null };
  function setText(id, txt){ var el = document.getElementById(id); if(el) el.textContent = txt; }
  function fmtSize(bytes){
    if(!bytes || bytes <= 0) return '';
    if(window.FalconI18n) return window.FalconI18n.formatBytes(bytes);
    var units = ['B', 'KB', 'MB', 'GB'];
    var i = 0, v = bytes;
    while(v >= 1024 && i < units.length - 1){ v /= 1024; i++; }
    return v.toFixed(1) + ' ' + units[i];
  }
  function modelIsLoaded(m){
    if(m.state === 'loaded') return true;
    return runtimeState.loadedModels.some(function(l){ return l.name === m.name; });
  }
  function modelCounts(){
    var total = modelState.models.length, loaded = 0, disk = 0;
    modelState.models.forEach(function(m){ if(modelIsLoaded(m)) loaded++; else disk++; });
    return { total: total, loaded: loaded, disk: disk, updates: 0 };
  }
  function modelCard(m){
    var card = document.createElement('div');
    card.className = 'glass-sm card';
    var top = document.createElement('div'); top.className = 'top';
    var ico = document.createElement('div'); ico.className = 'icobox';
    var ic = document.createElement('span'); ic.className = 'ms'; ic.textContent = 'layers';
    ico.appendChild(ic);
    var head = document.createElement('div'); head.style.flex = '1';
    var name = document.createElement('b'); var nameBdi = document.createElement('bdi'); nameBdi.textContent = m.name || tr('models.unnamed'); name.appendChild(nameBdi);
    head.appendChild(name);
    var chip = document.createElement('span');
    if(modelIsLoaded(m)){ chip.className = 'chip green'; chip.textContent = runtimeState.loadedModels.length > 1 ? tr('models.loadedResident') : tr('models.loaded'); }
    else { chip.className = 'chip'; chip.textContent = tr('models.onDisk'); }
    chip.style.marginTop = '4px';
    var chipWrap = document.createElement('div'); chipWrap.appendChild(chip);
    head.appendChild(chipWrap);
    top.appendChild(ico); top.appendChild(head);
    card.appendChild(top);
    var meta = document.createElement('div'); meta.className = 'meta mt';
    var bits = [];
    if(m.format) bits.push(m.format);
    if(m.quant) bits.push(m.quant);
    if(m.context) bits.push(tr('models.contextShort', { count: window.FalconI18n ? window.FalconI18n.formatNumber(m.context) : m.context }));
    var size = (m.size_bytes != null) ? m.size_bytes : m.sizeBytes; if(size) bits.push(fmtSize(size));
    meta.textContent = bits.join('  ');
    card.appendChild(meta);
    var row = document.createElement('div'); row.className = 'row mt';
    function protoBtn(label, icon, cls){
      var b = document.createElement('button');
      b.type = 'button'; b.className = cls || 'btn sm';
      var s = document.createElement('span'); s.className = 'ms sm'; s.textContent = icon;
      b.appendChild(s);
      if(label) b.appendChild(document.createTextNode(' ' + label));
      b.addEventListener('click', function(e){ e.preventDefault(); protoToast(); });
      return b;
    }
    function confirmBtn(label, icon, kind){
      var b = document.createElement('button');
      b.type = 'button'; b.className = 'btn sm danger';
      var s = document.createElement('span'); s.className = 'ms sm'; s.textContent = icon;
      b.appendChild(s); b.appendChild(document.createTextNode(' ' + label));
      b.addEventListener('click', function(e){ e.preventDefault(); openConfirm(kind, b); });
      return b;
    }
    if(modelIsLoaded(m)) row.appendChild(confirmBtn(tr('common.unload'), 'eject', 'unload-model'));
    else {
      var loadBtn = document.createElement('button');
      loadBtn.type = 'button'; loadBtn.className = 'btn sm primary';
      loadBtn.innerHTML = '<span class="ms sm">bolt</span> ' + esc(tr('models.loadVram'));
      loadBtn.addEventListener('click', function(e){
        e.preventDefault();
        if(!window.FalconData || !window.FalconData.models || typeof window.FalconData.models.load !== 'function'){
          toast(tr('common.notConnected'), tr('models.loadUnavailable'), 'science');
          return;
        }
        loadBtn.disabled = true;
        loadBtn.innerHTML = '<span class="ms sm">bolt</span> ' + esc(tr('models.loading'));
        var ep = accountEpoch;
        window.FalconData.models.load(m.name, settings.contextTokens).then(function(){
          if(ep !== accountEpoch) return;
          toast(tr('models.loadedToast'), tr('models.ready', { name: m.name }), 'check_circle');
          loadModels();
          if(window.FalconRefresh) window.FalconRefresh();
        }).catch(function(err){
          if(ep !== accountEpoch) return;
          toast(tr('models.loadFailed'), err && err.message ? err.message : String(err), 'error');
          loadBtn.disabled = false;
          loadBtn.innerHTML = '<span class="ms sm">bolt</span> ' + esc(tr('models.loadVram'));
        });
      });
      row.appendChild(loadBtn);
    }
    row.appendChild(protoBtn(tr('models.benchmark'), 'speed'));
    row.appendChild(protoBtn(tr('models.quantize'), 'transform'));
    row.appendChild(protoBtn(tr('models.parameters'), 'tune'));
    var setBtn = protoBtn('', 'settings', 'icon-btn bordered');
    setBtn.setAttribute('aria-label', tr('settings.title'));
    row.appendChild(setBtn);
    var delBtn = document.createElement('button');
    delBtn.type = 'button'; delBtn.className = 'icon-btn bordered danger-icon';
    delBtn.setAttribute('aria-label', tr('confirm.deleteModel'));
    var delIc = document.createElement('span'); delIc.className = 'ms sm'; delIc.textContent = 'delete';
    delBtn.appendChild(delIc);
    delBtn.addEventListener('click', function(e){ e.preventDefault(); openConfirm('delete-model', delBtn); });
    row.appendChild(delBtn);
    card.appendChild(row);
    return card;
  }
  function renderModels(){
    var grid = document.getElementById('modelGrid');
    if(!grid) return;
    var c = modelCounts();
    setText('modelCountChip', trPlural('models.count', c.total));
    setText('modelRegistryCount', trPlural('models.registryCount', c.total));
    setText('modelTabAll', String(c.total));
    setText('modelTabLoaded', String(c.loaded));
    setText('modelTabDisk', String(c.disk));
    setText('modelTabUpdates', String(c.updates));
    grid.innerHTML = '';
    var q = modelState.query.trim().toLowerCase();
    var list = modelState.models.filter(function(m){
      if(modelState.tab === 'loaded' && !modelIsLoaded(m)) return false;
      if(modelState.tab === 'disk' && modelIsLoaded(m)) return false;
      if(modelState.tab === 'updates') return false;
      if(q && (m.name || '').toLowerCase().indexOf(q) === -1 && (m.format || '').toLowerCase().indexOf(q) === -1) return false;
      if(modelState.typeFilter !== 'all' && (m.format || '').toLowerCase() !== modelState.typeFilter) return false;
      if(modelState.quantFilter !== 'all' && (m.quant || '').toLowerCase() !== modelState.quantFilter) return false;
      return true;
    });
    if(!list.length){
      var empty = document.createElement('div');
      empty.className = 'glass-sm card';
      var p = document.createElement('p');
      p.className = 'sub'; p.style.margin = '0';
      if(modelState.error && !modelState.models.length){
        p.textContent = tr('models.loadFailedBody', { error: modelState.error });
        empty.appendChild(p);
        var retry = document.createElement('button');
        retry.type = 'button'; retry.className = 'btn sm mt'; retry.textContent = tr('common.retry');
        retry.addEventListener('click', function(){ loadModels(); });
        empty.appendChild(retry);
      } else {
        p.textContent = modelState.tab === 'updates'
          ? tr('models.noUpdates')
          : (modelState.models.length ? tr('models.noMatch') : tr('models.emptyRegistry'));
        empty.appendChild(p);
      }
      grid.appendChild(empty);
      return;
    }
    list.forEach(function(m){ grid.appendChild(modelCard(m)); });
  }
  function loadModels(){
    fetchRuntime();
    var ep = accountEpoch;
    var done = function(models){ if(ep !== accountEpoch) return; modelState.error = null; modelState.models = models || []; renderModels(); };
    var fail = function(err){ if(ep !== accountEpoch) return; modelState.error = err && err.message ? err.message : String(err); renderModels(); };
    if(window.FalconData && window.FalconData.models && typeof window.FalconData.models.list === 'function'){
      var p = window.FalconData.models.list();
      if(p && typeof p.then === 'function') p.then(function(res){
        if(res && res.connected === false){ fail(new Error(res.error || tr('errors.backendNotConnected'))); return; }
        done(res && res.models ? res.models : []);
      }).catch(fail);
      else fail(new Error(tr('errors.backendWiringMissing')));
    } else { fail(new Error(tr('errors.backendWiringMissing'))); }
  }

  /* Suggested for this PC: read only card on the Models page. It
     shows the pull command with a copy button and never downloads
     anything by itself. */
  function suggestField(o, camel, snake){ if(!o) return null; return o[camel] != null ? o[camel] : o[snake]; }
  function renderSuggestionError(msg){
    var body = document.getElementById('suggestBody');
    if(!body) return;
    body.innerHTML = '';
    var p = document.createElement('p');
    p.className = 'sub'; p.style.margin = '0';
    p.textContent = tr('models.suggestFailed', { error: msg });
    body.appendChild(p);
  }
  var lastSuggestion = null;
  function loadSuggestion(){
    var body = document.getElementById('suggestBody');
    if(!body) return;
    var fd = window.FalconData;
    if(!fd || typeof fd.suggest !== 'function'){
      renderSuggestionError(tr('models.suggestUnavailable'));
      return;
    }
    body.innerHTML = '';
    var loading = document.createElement('p');
    loading.className = 'sub'; loading.style.margin = '0';
    loading.textContent = tr('models.checkingPc');
    body.appendChild(loading);
    var ep = accountEpoch;
    fd.suggest().then(function(res){
      if(ep !== accountEpoch) return;
      if(!res || res.connected === false || !res.recommendation){
        renderSuggestionError((res && res.error) || tr('models.noRecommendation'));
        return;
      }
      lastSuggestion = res;
      renderSuggestion(res);
    }).catch(function(err){
      if(ep !== accountEpoch) return;
      renderSuggestionError(err && err.message ? err.message : String(err));
    });
  }
  function renderSuggestion(res){
      var body = document.getElementById('suggestBody');
      if(!body) return;
      var rec = res.recommendation;
      body.innerHTML = '';
      var hw = [];
      if(res.tier) hw.push(tr('models.tier', { tier: res.tier }));
      var ram = suggestField(res, 'ramGb', 'ram_gb');
      if(ram) hw.push(tr('models.ramGb', { count: ram }));
      if(res.cpu) hw.push(res.cpu);
      if(hw.length){
        var hwEl = document.createElement('div');
        hwEl.className = 'meta';
        hwEl.textContent = hw.join('  ');
        body.appendChild(hwEl);
      }
      var nameRow = document.createElement('div');
      nameRow.className = 'row mt';
      var name = document.createElement('b');
      var recBdi = document.createElement('bdi'); recBdi.textContent = rec.name || tr('models.recommendedModel'); name.appendChild(recBdi);
      nameRow.appendChild(name);
      var bits = [];
      if(rec.quant) bits.push(rec.quant);
      var sizeGb = suggestField(rec, 'sizeGb', 'size_gb');
      if(sizeGb) bits.push(tr('models.sizeGb', { count: sizeGb }));
      if(bits.length){
        var chip = document.createElement('span');
        chip.className = 'chip'; chip.textContent = bits.join('  ');
        nameRow.appendChild(chip);
      }
      body.appendChild(nameRow);
      var where = [rec.repo, rec.file].filter(Boolean).join('  ');
      if(where){
        var whereEl = document.createElement('div');
        whereEl.className = 'meta mt'; whereEl.textContent = where;
        body.appendChild(whereEl);
      }
      if(rec.reason){
        var reason = document.createElement('p');
        reason.className = 'sub'; reason.textContent = rec.reason;
        body.appendChild(reason);
      }
      var pull = suggestField(rec, 'pullCommand', 'pull_command');
      if(pull){
        var pullRow = document.createElement('div');
        pullRow.className = 'row mt';
        var code = document.createElement('span');
        code.className = 'mono'; code.style.flex = '1'; code.style.wordBreak = 'break-all';
        var pullBdi = document.createElement('bdi'); pullBdi.textContent = pull; code.appendChild(pullBdi);
        pullRow.appendChild(code);
        var copy = document.createElement('button');
        copy.type = 'button'; copy.className = 'btn sm';
        copy.innerHTML = '<span class="ms sm">content_copy</span> ' + esc(tr('common.copy'));
        copy.addEventListener('click', function(){ copyText(pull); });
        pullRow.appendChild(copy);
        body.appendChild(pullRow);
        var note = document.createElement('div');
        note.className = 'meta mt';
        note.textContent = tr('models.runPullYourself');
        body.appendChild(note);
      }
      var alts = res.alternatives || [];
      if(alts.length){
        var altTitle = document.createElement('div');
        altTitle.className = 'meta mt'; altTitle.textContent = tr('models.alternatives');
        body.appendChild(altTitle);
        alts.forEach(function(a){
          var line = document.createElement('div');
          line.className = 'meta';
          var aBits = [a.name || tr('activity.colModel')];
          if(a.quant) aBits.push(a.quant);
          var aSize = suggestField(a, 'sizeGb', 'size_gb');
          if(aSize) aBits.push(tr('models.sizeGb', { count: aSize }));
          line.textContent = aBits.join('  ');
          body.appendChild(line);
        });
      }
      var floor = suggestField(res, 'floorNote', 'floor_note');
      if(floor){
        var floorEl = document.createElement('p');
        floorEl.className = 'sub'; floorEl.textContent = floor;
        body.appendChild(floorEl);
      }
  }
  var suggestRetry = document.getElementById('suggestRetry');
  if(suggestRetry) suggestRetry.addEventListener('click', function(){ loadSuggestion(); });

  /* Engines page: built-in engines reported by the backend
     (FalconData.engines). Status text renders exactly what the
     backend reports, so an unverified or unavailable engine never
     looks ready. A load failure is an error card with Retry, not
     the empty state. */
  var engineState = { engines: [], query: '', tab: 'all', error: null, activeEngineId: null, acceleration: null, loaded: false };
  function engineIsActive(e){
    return !!(e && (e.active || (engineState.activeEngineId && e.id === engineState.activeEngineId) || e.status === 'running' || e.status === 'active'));
  }
  function engineIsDisabled(e){
    return !!(e && (e.available === false || e.status === 'disabled' || e.status === 'unavailable' || e.status === 'not_available'));
  }
  function engineCounts(){
    var total = engineState.engines.length, active = 0, idle = 0, disabled = 0;
    engineState.engines.forEach(function(e){
      if(engineIsActive(e)) active++;
      else if(engineIsDisabled(e)) disabled++;
      else idle++;
    });
    return { total: total, active: active, idle: idle, disabled: disabled };
  }
  function applyEngineResponse(res){
    if(!res || res.connected === false) throw new Error((res && res.error) || tr('errors.backendNotConnected'));
    if(res.engines) engineState.engines = res.engines;
    var activeId = res.activeEngineId != null ? res.activeEngineId : res.active_engine_id;
    if(activeId != null) engineState.activeEngineId = activeId;
    if(res.acceleration != null){
      engineState.acceleration = res.acceleration;
      var mode = typeof res.acceleration === 'string' ? res.acceleration : res.acceleration.mode;
      if(mode && ACCEL_LABELS[mode] && mode !== settings.acceleration){
        settings.acceleration = mode;
        writePref('acceleration', mode);
        applySettingsToUI();
      }
    }
    engineState.error = null;
    engineState.loaded = true;
    renderEngines();
    renderMissions();
  }
  function switchToEngine(e, btn){
    var fd = window.FalconData;
    if(!fd || !fd.engines || typeof fd.engines.switchEngine !== 'function'){
      toast(tr('common.notConnected'), tr('engines.switchUnavailable'), 'science');
      return;
    }
    if(btn) btn.disabled = true;
    var ep = accountEpoch;
    fd.engines.switchEngine(e.id).then(function(res){
      if(ep !== accountEpoch) return;
      if(res && res.engines){
        applyEngineResponse(res);
        toast(tr('engines.switched'), tr('engines.switchedBody', { name: e.name || e.id }), 'check_circle');
      } else {
        /* {ok:true} shape: reload the list for the real state. */
        loadEngines();
        toast(tr('engines.switched'), tr('engines.switchedBody', { name: e.name || e.id }), 'check_circle');
      }
    }).catch(function(err){
      if(ep !== accountEpoch) return;
      if(btn) btn.disabled = false;
      toast(tr('engines.switchFailed'), err && err.message ? err.message : String(err), 'error');
    });
  }
  function engineCard(e){
    var card = document.createElement('div');
    card.className = 'glass-sm card';
    var top = document.createElement('div'); top.className = 'top';
    var ico = document.createElement('div'); ico.className = 'icobox';
    var ic = document.createElement('span'); ic.className = 'ms'; ic.textContent = 'memory';
    ico.appendChild(ic);
    var head = document.createElement('div'); head.style.flex = '1';
    var name = document.createElement('b'); var engBdi = document.createElement('bdi'); engBdi.textContent = e.name || tr('engines.unnamed'); name.appendChild(engBdi);
    head.appendChild(name);
    var sub = document.createElement('div'); sub.className = 'meta';
    var subBits = [];
    if(e.kind) subBits.push(e.kind);
    if(e.status) subBits.push(statusLabel(e.status));
    if(e.port) subBits.push(tr('engines.port', { port: e.port }));
    sub.textContent = subBits.join('  ');
    head.appendChild(sub);
    top.appendChild(ico); top.appendChild(head);
    var chip = document.createElement('span');
    if(engineIsActive(e)){ chip.className = 'chip green'; chip.textContent = tr('engines.active'); }
    else if(engineIsDisabled(e)){ chip.className = 'chip red'; chip.textContent = tr('engines.notAvailable'); }
    else { chip.className = 'chip'; chip.textContent = e.status ? statusLabel(e.status) : tr('engines.standby'); }
    top.appendChild(chip);
    card.appendChild(top);
    if(e.detail){
      var meta = document.createElement('div'); meta.className = 'meta mt';
      meta.textContent = e.detail;
      card.appendChild(meta);
    }
    var row = document.createElement('div'); row.className = 'row mt';
    function actionBtn(label, icon, cls, fn){
      var b = document.createElement('button');
      b.type = 'button'; b.className = cls || 'btn sm';
      var s = document.createElement('span'); s.className = 'ms sm'; s.textContent = icon;
      b.appendChild(s); b.appendChild(document.createTextNode(' ' + label));
      if(fn) b.addEventListener('click', function(ev){ ev.preventDefault(); fn(b); });
      return b;
    }
    if(engineIsDisabled(e)){
      var off = actionBtn(tr('engines.notAvailableYet'), 'block', 'btn sm', null);
      off.disabled = true;
      row.appendChild(off);
    } else if(engineIsActive(e)){
      row.appendChild(actionBtn(tr('engines.restart'), 'refresh', 'btn sm', function(b){ switchToEngine(e, b); }));
      var stopBtn = actionBtn(tr('confirm.stopEngine'), 'stop_circle', 'btn sm danger', function(b){ openConfirm('stop-engine', b); });
      row.appendChild(stopBtn);
    } else {
      row.appendChild(actionBtn(tr('engines.useThis'), 'play_arrow', 'btn sm primary', function(b){ switchToEngine(e, b); }));
    }
    card.appendChild(row);
    return card;
  }
  function renderEngines(){
    var grid = document.getElementById('engineGrid');
    if(!grid) return;
    var c = engineCounts();
    setText('engineCountChip', trPlural('engines.registered', c.total));
    setText('engineActiveLabel', tr('engines.runningConfigured', { running: c.active, configured: c.total }));
    setText('engineTabAll', String(c.total));
    setText('engineTabActive', String(c.active));
    setText('engineTabIdle', String(c.idle));
    setText('engineTabDisabled', String(c.disabled));
    grid.innerHTML = '';
    if(engineState.error && !engineState.engines.length){
      var errCard = document.createElement('div');
      errCard.className = 'glass-sm card';
      var ep2 = document.createElement('p');
      ep2.className = 'sub'; ep2.style.margin = '0';
      ep2.textContent = tr('engines.loadFailed', { error: engineState.error });
      errCard.appendChild(ep2);
      var retry = document.createElement('button');
      retry.type = 'button'; retry.className = 'btn sm mt'; retry.textContent = tr('common.retry');
      retry.addEventListener('click', function(){ loadEngines(); });
      errCard.appendChild(retry);
      grid.appendChild(errCard);
      return;
    }
    var q = engineState.query.trim().toLowerCase();
    var list = engineState.engines.filter(function(e){
      if(engineState.tab === 'active' && !engineIsActive(e)) return false;
      if(engineState.tab === 'idle' && (engineIsActive(e) || engineIsDisabled(e))) return false;
      if(engineState.tab === 'disabled' && !engineIsDisabled(e)) return false;
      if(q){
        var hay = ((e.name || '') + ' ' + (e.kind || '') + ' ' + (e.status || '') + ' ' + (e.detail || '') + ' ' + (e.port || '')).toLowerCase();
        if(hay.indexOf(q) === -1) return false;
      }
      return true;
    });
    if(!list.length){
      var empty = document.createElement('div');
      empty.className = 'glass-sm card';
      var p = document.createElement('p');
      p.className = 'sub'; p.style.margin = '0';
      p.textContent = engineState.engines.length ? tr('engines.noMatch') : tr('engines.noneReported');
      empty.appendChild(p);
      grid.appendChild(empty);
      return;
    }
    list.forEach(function(e){ grid.appendChild(engineCard(e)); });
  }
  function loadEngines(){
    var ep = accountEpoch;
    var fd = window.FalconData;
    if(!fd || !fd.engines || typeof fd.engines.list !== 'function'){
      engineState.error = tr('engines.listUnavailable');
      renderEngines();
      return;
    }
    fd.engines.list().then(function(res){
      if(ep !== accountEpoch) return;
      applyEngineResponse(res);
    }).catch(function(err){
      if(ep !== accountEpoch) return;
      engineState.error = err && err.message ? err.message : String(err);
      renderEngines();
    });
  }
  var engineRestartBtn = document.getElementById('engineRestartBtn');
  if(engineRestartBtn) engineRestartBtn.addEventListener('click', function(){
    var active = null;
    engineState.engines.forEach(function(e){ if(engineIsActive(e)) active = e; });
    if(active){ switchToEngine(active, engineRestartBtn); return; }
    if(engineState.error){
      toast(tr('engines.cannotRestart'), tr('engines.loadFailedShort', { error: engineState.error }), 'error');
      return;
    }
    toast(tr('engines.nothingToRestart'), tr('engines.noActiveYet'), 'science');
    loadEngines();
  });
  var engineAddBtn = document.getElementById('engineAddBtn');
  if(engineAddBtn) engineAddBtn.addEventListener('click', function(){
    toast(tr('engines.builtinOnly'), tr('engines.builtinOnlyBody'), 'science');
  });
  var modelSearch = document.getElementById('modelSearchInput');
  if(modelSearch) modelSearch.addEventListener('input', function(){ modelState.query = modelSearch.value; renderModels(); });
  document.querySelectorAll('#modelTabs .tab').forEach(function(t){
    t.addEventListener('click', function(){ modelState.tab = t.getAttribute('data-model-tab') || 'all'; renderModels(); });
  });
  var modelTypeFilter = document.getElementById('modelTypeFilter');
  if(modelTypeFilter) modelTypeFilter.addEventListener('click', function(){
    var types = ['all'];
    modelState.models.forEach(function(m){ var f = (m.format || '').toLowerCase(); if(f && types.indexOf(f) === -1) types.push(f); });
    var i = types.indexOf(modelState.typeFilter);
    modelState.typeFilter = types[(i + 1) % types.length];
    modelTypeFilter.textContent = modelState.typeFilter === 'all' ? tr('models.typeFilter') : tr('models.typeFilterValue', { type: modelState.typeFilter });
    renderModels();
  });
  var modelQuantFilter = document.getElementById('modelQuantFilter');
  if(modelQuantFilter) modelQuantFilter.addEventListener('click', function(){
    var quants = ['all'];
    modelState.models.forEach(function(m){ var q = (m.quant || '').toLowerCase(); if(q && quants.indexOf(q) === -1) quants.push(q); });
    var i = quants.indexOf(modelState.quantFilter);
    modelState.quantFilter = quants[(i + 1) % quants.length];
    modelQuantFilter.textContent = modelState.quantFilter === 'all' ? tr('models.quantFilter') : tr('models.quantFilterValue', { quant: modelState.quantFilter });
    renderModels();
  });
  var engineSearch = document.getElementById('engineSearchInput');
  if(engineSearch) engineSearch.addEventListener('input', function(){ engineState.query = engineSearch.value; renderEngines(); });
  document.querySelectorAll('#engineTabs .tab').forEach(function(t){
    t.addEventListener('click', function(){ engineState.tab = t.getAttribute('data-engine-tab') || 'all'; renderEngines(); });
  });
  /* MCP Servers page + API Keys page: rendered from FalconData, empty
     until the data loads. Cards are built after load, so their buttons
     are wired here directly (the load-time data-proto / data-confirm
     pass cannot see them). */
  var mcpState = { servers: [], query: '', tab: 'all' };
  var apiKeyState = { keys: [], query: '' };
  function mcpCounts(){
    var total = mcpState.servers.length, running = 0, stopped = 0;
    mcpState.servers.forEach(function(s){
      if(s.status === 'running') running++;
      else stopped++;
    });
    return { total: total, running: running, stopped: stopped };
  }
  function mcpCard(s){
    var card = document.createElement('div');
    card.className = 'glass-sm card';
    var top = document.createElement('div'); top.className = 'top';
    var ico = document.createElement('div'); ico.className = 'icobox';
    var ic = document.createElement('span'); ic.className = 'ms'; ic.textContent = 'dns';
    ico.appendChild(ic);
    var head = document.createElement('div'); head.style.flex = '1';
    var name = document.createElement('b'); var srvBdi = document.createElement('bdi'); srvBdi.textContent = s.name || tr('mcp.unnamedServer'); name.appendChild(srvBdi);
    head.appendChild(name);
    var sub = document.createElement('div'); sub.className = 'meta';
    var bits = [];
    if(s.transport) bits.push(s.transport);
    if(s.status) bits.push(statusLabel(s.status));
    sub.textContent = bits.join('  ');
    head.appendChild(sub);
    top.appendChild(ico); top.appendChild(head);
    var setBtn = document.createElement('button');
    setBtn.type = 'button'; setBtn.className = 'icon-btn';
    setBtn.setAttribute('aria-label', tr('mcp.serverSettings'));
    var setIc = document.createElement('span'); setIc.className = 'ms sm'; setIc.textContent = 'settings';
    setBtn.appendChild(setIc);
    setBtn.addEventListener('click', function(e){ e.preventDefault(); protoToast(); });
    top.appendChild(setBtn);
    var sw = document.createElement('button');
    sw.type = 'button'; sw.className = 'switch'; sw.setAttribute('role', 'switch');
    sw.setAttribute('aria-checked', s.status === 'running' ? 'true' : 'false');
    sw.setAttribute('aria-label', tr('mcp.toggleServer', { name: s.name || tr('mcp.serverFallback') }));
    sw.addEventListener('click', function(){
      sw.setAttribute('aria-checked', sw.getAttribute('aria-checked') === 'true' ? 'false' : 'true');
    });
    top.appendChild(sw);
    card.appendChild(top);
    return card;
  }
  function renderMcp(){
    var list = document.getElementById('mcpServerList');
    if(!list) return;
    var c = mcpCounts();
    setText('mcpTabAll', tr('mcp.tabAll', { count: c.total }));
    setText('mcpTabRunning', tr('mcp.tabRunning', { count: c.running }));
    setText('mcpTabStopped', tr('mcp.tabStopped', { count: c.stopped }));
    setText('mcpConnectedLabel', trPlural('mcp.platformsConnected', c.total));
    list.innerHTML = '';
    var q = mcpState.query.trim().toLowerCase();
    var filtered = mcpState.servers.filter(function(s){
      if(mcpState.tab === 'running' && s.status !== 'running') return false;
      if(mcpState.tab === 'stopped' && s.status === 'running') return false;
      if(q && (s.name || '').toLowerCase().indexOf(q) === -1 && (s.transport || '').toLowerCase().indexOf(q) === -1) return false;
      return true;
    });
    if(!filtered.length){
      var empty = document.createElement('div');
      empty.className = 'glass-sm card';
      var top = document.createElement('div'); top.className = 'top';
      var head = document.createElement('div'); head.style.flex = '1';
      var b = document.createElement('b');
      b.textContent = mcpState.servers.length ? tr('mcp.noMatch') : tr('mcp.emptyTitle');
      head.appendChild(b);
      if(!mcpState.servers.length){
        var meta = document.createElement('div'); meta.className = 'meta';
        meta.textContent = tr('mcp.emptyBody');
        head.appendChild(meta);
      }
      top.appendChild(head);
      empty.appendChild(top);
      list.appendChild(empty);
      return;
    }
    filtered.forEach(function(s){ list.appendChild(mcpCard(s)); });
  }
  function loadMcp(){
    var ep = accountEpoch;
    var done = function(servers){ if(ep !== accountEpoch) return; mcpState.servers = servers || []; renderMcp(); };
    if(window.FalconData && window.FalconData.mcp && typeof window.FalconData.mcp.listServers === 'function'){
      var p = window.FalconData.mcp.listServers();
      if(p && typeof p.then === 'function') p.then(function(res){ done(res && res.servers ? res.servers : []); }).catch(function(){ done([]); });
      else done([]);
    } else { done([]); }
  }
  function apiKeyCard(k){
    var card = document.createElement('div');
    card.className = 'glass-sm card';
    card.setAttribute('data-key-id', k.id || '');
    var top = document.createElement('div'); top.className = 'top'; top.style.flexWrap = 'wrap';
    var head = document.createElement('div'); head.style.flex = '1'; head.style.minWidth = '200px';
    var name = document.createElement('b'); var keyBdi = document.createElement('bdi'); keyBdi.textContent = k.name || tr('api.unnamedKey'); name.appendChild(keyBdi);
    head.appendChild(name);
    head.appendChild(document.createTextNode(' '));
    var chip = document.createElement('span');
    if(k.status === 'active'){ chip.className = 'chip green'; chip.textContent = tr('api.statusActive'); }
    else if(k.status === 'expired'){ chip.className = 'chip red'; chip.textContent = tr('api.statusExpired'); }
    else if(k.status === 'revoked'){ chip.className = 'chip red'; chip.textContent = tr('api.statusRevoked'); }
    else { chip.className = 'chip'; chip.textContent = k.status ? statusLabel(k.status) : tr('api.statusUnknown'); }
    head.appendChild(chip);
    var meta = document.createElement('div'); meta.className = 'meta';
    var bits = [];
    var created = pickField(k, "created_at", "createdAt");
    var expires = pickField(k, "expires_at", "expiresAt");
    if(created) bits.push(tr('api.created', { date: fmtUnix(created) }));
    if(expires) bits.push(tr('api.expires', { date: fmtUnix(expires) }));
    else bits.push(tr('api.noExpiration'));
    meta.textContent = bits.join('  ');
    head.appendChild(meta);
    top.appendChild(head);
    if(k.prefix){
      var tok = document.createElement('span'); tok.className = 'mono';
      tok.style.background = 'rgba(248,251,255,.8)';
      tok.style.border = '1px solid var(--line)';
      tok.style.borderRadius = '4px';
      tok.style.padding = '6px 10px';
      var tokBdi = document.createElement('bdi'); tokBdi.textContent = k.prefix; tok.appendChild(tokBdi);
      top.appendChild(tok);
    }
    function keyBtn(label, icon, cls){
      var b = document.createElement('button');
      b.type = 'button'; b.className = cls || 'btn sm';
      var s = document.createElement('span'); s.className = 'ms sm'; s.textContent = icon;
      b.appendChild(s); b.appendChild(document.createTextNode(' ' + label));
      return b;
    }
    var copyBtn = keyBtn(tr('common.copy'), 'content_copy');
    copyBtn.addEventListener('click', function(){ copyText(k.prefix || ''); });
    top.appendChild(copyBtn);
    var revealBtn = keyBtn(tr('api.reveal'), 'visibility');
    revealBtn.addEventListener('click', function(e){ e.preventDefault(); protoToast(); });
    top.appendChild(revealBtn);
    var revokeBtn = keyBtn(tr('common.revoke'), 'block', 'btn sm danger');
    revokeBtn.addEventListener('click', function(e){ e.preventDefault(); openConfirm('revoke-key', revokeBtn); });
    top.appendChild(revokeBtn);
    card.appendChild(top);
    return card;
  }
  function renderApiKeys(){
    var list = document.getElementById('apiKeyList');
    if(!list) return;
    var active = 0;
    apiKeyState.keys.forEach(function(k){ if(k.status === 'active') active++; });
    setText('apiKeyTotalChip', trPlural('api.total', apiKeyState.keys.length));
    setText('apiKeyStatusChip', trPlural('api.activeKeys', active));
    list.innerHTML = '';
    var q = apiKeyState.query.trim().toLowerCase();
    var filtered = apiKeyState.keys.filter(function(k){
      if(q && (k.name || '').toLowerCase().indexOf(q) === -1) return false;
      return true;
    });
    if(!filtered.length){
      var empty = document.createElement('div');
      empty.className = 'glass-sm card';
      var top = document.createElement('div'); top.className = 'top';
      var head = document.createElement('div'); head.style.flex = '1';
      var b = document.createElement('b');
      b.textContent = apiKeyState.keys.length ? tr('api.noMatch') : tr('api.emptyTitle');
      head.appendChild(b);
      if(!apiKeyState.keys.length){
        var meta = document.createElement('div'); meta.className = 'meta';
        meta.textContent = tr('api.emptyBody');
        head.appendChild(meta);
      }
      top.appendChild(head);
      empty.appendChild(top);
      list.appendChild(empty);
      return;
    }
    filtered.forEach(function(k){ list.appendChild(apiKeyCard(k)); });
  }
  function loadApiKeys(){
    var ep = accountEpoch;
    var done = function(keys){ if(ep !== accountEpoch) return; apiKeyState.keys = keys || []; renderApiKeys(); };
    if(window.FalconData && window.FalconData.apiKeys && typeof window.FalconData.apiKeys.list === 'function'){
      var p = window.FalconData.apiKeys.list();
      if(p && typeof p.then === 'function') p.then(function(res){ done(res && res.keys ? res.keys : []); }).catch(function(){ done([]); });
      else done([]);
    } else { done([]); }
  }
  var keyDone = document.getElementById('apiKeyModalDone');
  if(keyDone) keyDone.addEventListener('click', function(){
    var nameInput = document.getElementById('apiKeyModalName');
    var pageName = document.getElementById('keyNameInput');
    var name = (nameInput && nameInput.value.trim()) || (pageName && pageName.value.trim()) || '';
    if(!name){ toast(tr('api.nameNeeded'), tr('api.nameNeededBody'), 'label'); return; }
    /* Expiry comes from the data attribute, never the label text,
       so the choice survives translation. 0 means no expiration. */
    var days = null;
    var seg = document.querySelector('#apiKeyModal .seg button.active');
    if(seg){
      var parsed = parseInt(seg.getAttribute('data-expiry-days') || '', 10);
      if(parsed > 0) days = parsed;
    }
    var note = document.getElementById('apiKeyPendingNote');
    if(!window.FalconData || !window.FalconData.apiKeys || typeof window.FalconData.apiKeys.create !== 'function'){
      toast(tr('common.notConnected'), tr('api.createUnavailable'), 'science');
      return;
    }
    keyDone.disabled = true;
    keyDone.textContent = tr('api.creating');
    var ep = accountEpoch;
    window.FalconData.apiKeys.create(name, days).then(function(res){
      if(ep !== accountEpoch) return;
      keyDone.disabled = false;
      keyDone.textContent = tr('apiModal.createKey');
      if(res && res.secret){
        if(note){
          note.textContent = '';
          var b = document.createElement('b'); b.textContent = tr('api.yourKeyOnce');
          note.appendChild(b);
          var code = document.createElement('span'); code.className = 'mono'; var secretBdi = document.createElement('bdi'); secretBdi.textContent = res.secret; code.appendChild(secretBdi);
          note.appendChild(code);
        }
        toast(tr('api.keyCreated'), tr('api.keyReady', { name: name }), 'check_circle');
        loadApiKeys();
        if(nameInput) nameInput.value = '';
        if(pageName) pageName.value = '';
      } else {
        toast(tr('api.createFailed'), (res && res.error) || tr('api.notCreated'), 'error');
      }
    }).catch(function(err){
      if(ep !== accountEpoch) return;
      keyDone.disabled = false;
      keyDone.textContent = tr('apiModal.createKey');
      toast(tr('api.createFailed'), err && err.message ? err.message : String(err), 'error');
    });
  });
  var mcpSearch = document.getElementById('mcpSearch');
  if(mcpSearch) mcpSearch.addEventListener('input', function(){ mcpState.query = mcpSearch.value; renderMcp(); });
  var mcpTabAll = document.getElementById('mcpTabAll');
  if(mcpTabAll) mcpTabAll.addEventListener('click', function(){ mcpState.tab = 'all'; renderMcp(); });
  var mcpTabRunning = document.getElementById('mcpTabRunning');
  if(mcpTabRunning) mcpTabRunning.addEventListener('click', function(){ mcpState.tab = 'running'; renderMcp(); });
  var mcpTabStopped = document.getElementById('mcpTabStopped');
  if(mcpTabStopped) mcpTabStopped.addEventListener('click', function(){ mcpState.tab = 'stopped'; renderMcp(); });
  var apiKeySearch = document.getElementById('apiKeySearch');
  if(apiKeySearch) apiKeySearch.addEventListener('input', function(){ apiKeyState.query = apiKeySearch.value; renderApiKeys(); });
  /* The mcpServers JSON chip reflects the textarea content: it flips to
     Invalid JSON while the text does not parse, back on a valid edit. */
  var mcpJsonEl = document.getElementById('mcpJson');
  var mcpJsonChip = document.getElementById('mcpJsonValidChip');
  function checkMcpJson(){
    if(!mcpJsonEl || !mcpJsonChip) return;
    var ok = true;
    try{ JSON.parse(mcpJsonEl.value); }catch(e){ ok = false; }
    mcpJsonChip.textContent = ok ? tr('mcpDrawer.validJson') : tr('mcpDrawer.invalidJson');
    mcpJsonChip.className = ok ? 'chip green' : 'chip red';
  }
  if(mcpJsonEl) mcpJsonEl.addEventListener('input', checkMcpJson);
  checkMcpJson();
  /* Empty states render now from the empty arrays, without invoking:
     the data loads on first show of each page (loadPageData). */
  renderModels();
  renderEngines();
  renderMcp();
  renderApiKeys();

  /* Language switch: repaint every label that JS owns, from the
     state already in memory. No refetch, so counts and cards
     keep their data and only the words change. Static markup is
     handled by FalconI18n.apply inside setLocale. */
  function refreshDynamicLabels(){
    /* applyLanguage runs once during startup, before some state
       vars below are initialised; those renderers run later with
       the right locale anyway, so skip what is not ready yet. */
    if(typeof projData !== 'undefined') renderProjects();
    if(typeof missionData !== 'undefined') renderMissions();
    if(typeof modelState !== 'undefined') renderModels();
    if(typeof engineState !== 'undefined') renderEngines();
    if(typeof mcpState !== 'undefined') renderMcp();
    if(typeof apiKeyState !== 'undefined') renderApiKeys();
    if(typeof runtimeState !== 'undefined'){ renderRuntimeBudget(); populateMissionPicker(); }
    if(typeof lastSuggestion !== 'undefined' && lastSuggestion) renderSuggestion(lastSuggestion);
    applySettingsToUI();
    checkMcpJson();
    var typeBtn = document.getElementById('modelTypeFilter');
    if(typeBtn && typeof modelState !== 'undefined') typeBtn.textContent = modelState.typeFilter === 'all' ? tr('models.typeFilter') : tr('models.typeFilterValue', { type: modelState.typeFilter });
    var quantBtn = document.getElementById('modelQuantFilter');
    if(quantBtn && typeof modelState !== 'undefined') quantBtn.textContent = modelState.quantFilter === 'all' ? tr('models.quantFilter') : tr('models.quantFilterValue', { quant: modelState.quantFilter });
    if(window.__falconPageData && window.__falconPageData.refreshLabels) window.__falconPageData.refreshLabels();
  }

  /* Account switch hygiene. accounts.js calls this on sign-out and
     on every sign-in, so the next account never sees the previous
     one's chat, lists, keys, typed text or picked options. It only
     clears; FalconRefresh() after unlock re-fetches for the new
     account, and pageDataDone reset makes every other page load
     fresh on first show. Theme, glass and the desktop icon are
     per-install appearance and stay untouched. */
  function clearAccountState(){
    accountEpoch++;
    pageDataDone = {};
    /* In-memory caches */
    convData = []; projData = []; missionData = [];
    convError = null; missionError = null;
    runtimeState = { loadedModels: [], missions: [], queueDepth: null, ram: null, error: null, loaded: false };
    renderRuntimeBudget();
    renderMissionRuntimeStrip();
    populateMissionPicker();
    settings = { contextTokens: 8192, memoryPreset: 'recommended', acceleration: 'auto', language: settings.language };
    if(chatActive){ chatActive.stopped = true; chatActive.done = true; chatActive = null; }
    setStreamingUI(false);
    showRetry(false);
    sessionConvCache = {};
    lastUserText = '';
    chatConvId = null; chatHistory = []; loadedModelName = null;
    modelState = { models: [], query: '', tab: 'all', typeFilter: 'all', quantFilter: 'all', error: null };
    engineState = { engines: [], query: '', tab: 'all', error: null, activeEngineId: null, acceleration: null, loaded: false };
    mcpState = { servers: [], query: '', tab: 'all' };
    apiKeyState = { keys: [], query: '' };
    confirmState = null;
    closeGlassMenu();
    /* Lists and cards re-render from the empty caches */
    renderConversations(); renderProjects(); renderMissions();
    renderModels(); renderEngines(); renderMcp(); renderApiKeys();
    var suggestBody = document.getElementById('suggestBody');
    lastSuggestion = null;
    if(suggestBody) suggestBody.innerHTML = '<p class="sub" style="margin:0" data-i18n="models.suggestLoading"></p>';
    if(suggestBody && suggestBody.firstChild) suggestBody.firstChild.textContent = tr('models.suggestLoading');
    if(window.__falconPageData && window.__falconPageData.clear) window.__falconPageData.clear();
    /* Chat pane and rail */
    msgList.innerHTML = '<div class="meta" id="emptyChatState" style="padding:18px 4px" data-i18n="chat.empty"></div>';
    document.getElementById('emptyChatState').textContent = tr('chat.empty');
    var railList = document.getElementById('railConvList');
    if(railList){
      railList.innerHTML = '<div class="meta" id="railEmptyState" style="padding:10px 4px" data-i18n="chat.noConversationsYet"></div>';
      document.getElementById('railEmptyState').textContent = tr('chat.noConversationsYet');
    }
    railPos = null;
    if(railRaf) cancelAnimationFrame(railRaf);
    railRaf = null;
    railGlide.style.opacity = '0';
    if(chatScroll) chatScroll.scrollTop = 0;
    var pill = document.getElementById('modelPill');
    if(pill) pill.innerHTML = '<bdi>' + esc(tr('chat.noModelLoaded')) + '</bdi>';
    var stat = document.getElementById('statEngineText');
    if(stat) stat.textContent = tr('chat.noEngine');
    /* Connection badge and sidebar status */
    var txt = document.getElementById('sbStatusText');
    if(txt) txt.textContent = tr('common.notConnected');
    var dot = document.getElementById('sbStatusDot');
    if(dot){ dot.style.background = '#9aa7b4'; dot.style.boxShadow = '0 0 0 3px rgba(154,167,180,0.18)'; }
    var badge = document.getElementById('topConnBadge');
    if(badge) badge.className = 'badge-proto';
    var badgeTxt = document.getElementById('topConnBadgeText');
    if(badgeTxt) badgeTxt.textContent = tr('common.notConnected');
    /* Typed text, picks and filters back to the shipped defaults */
    initialControls.forEach(function(c){
      c.el.value = c.value;
      if(c.el.type === 'checkbox' || c.el.type === 'radio') c.el.checked = c.checked;
      if(c.el.tagName === 'SELECT' && c.index >= 0) c.el.selectedIndex = c.index;
    });
    initialActive.forEach(function(g){
      g.btns.forEach(function(b, i){ b.classList.toggle('active', i === g.on); });
    });
    initialPicks.forEach(function(pk){
      if(pk.el.classList.contains('radio-row')) pk.el.classList.toggle('sel', pk.on);
      else pk.el.classList.toggle('active', pk.on);
      var ck = pk.el.querySelector('.ck');
      if(pk.on && !ck && pk.el.classList.contains('app-pick')){
        var s = document.createElement('span'); s.className = 'ms ck'; s.textContent = 'check_circle';
        pk.el.appendChild(s);
      } else if(!pk.on && ck) ck.remove();
    });
    initialSelects.forEach(function(gs){
      if(gs.label){
        var initialOpt = gs.on >= 0 ? gs.opts[gs.on] : null;
        var initialKey = initialOpt ? initialOpt.getAttribute('data-label-key') : null;
        if(initialKey){ gs.label.setAttribute('data-i18n', initialKey); gs.label.textContent = tr(initialKey); }
        else { gs.label.removeAttribute('data-i18n'); gs.label.textContent = gs.text; }
      }
      gs.opts.forEach(function(o, i){ o.setAttribute('aria-selected', i === gs.on ? 'true' : 'false'); });
    });
    if(modelTypeFilter) modelTypeFilter.textContent = tr('models.typeFilter');
    if(modelQuantFilter) modelQuantFilter.textContent = tr('models.quantFilter');
    document.querySelectorAll('#app .switch').forEach(function(sw){ sw.setAttribute('aria-checked', 'false'); });
    /* Overlays: close them and drop anything typed or shown once */
    document.querySelectorAll('.backdrop.open').forEach(closeModal);
    closeDrawer();
    var note = document.getElementById('apiKeyPendingNote');
    if(note) note.textContent = tr('apiModal.secretOnce');
    var keyDoneBtn = document.getElementById('apiKeyModalDone');
    if(keyDoneBtn){ keyDoneBtn.disabled = false; keyDoneBtn.textContent = tr('apiModal.createKey'); }
    var cTitle = document.getElementById('confirmTitle');
    if(cTitle) cTitle.textContent = tr('confirm.deleteConversation');
    var cMsg = document.getElementById('confirmMsg');
    if(cMsg) cMsg.textContent = tr('confirm.deleteConversationMsg');
    var argList = document.getElementById('mcpArgList');
    if(argList) argList.innerHTML = '';
    checkMcpJson();
    if(toasts) toasts.innerHTML = '';
    /* Terminal DOM. terminal.js keeps its own run cache and poll
       timers; reset() there clears those (see coordinator patch).
       Until then setAutoRun(false) at least drops auto-run. */
    if(window.FalconTerminal){
      if(typeof window.FalconTerminal.reset === 'function') window.FalconTerminal.reset();
      else if(typeof window.FalconTerminal.setAutoRun === 'function') window.FalconTerminal.setAutoRun(false);
    }
    var termOut = document.getElementById('termOutput');
    if(termOut){ termOut.innerHTML = '<div class="term-line term-dim" data-i18n="terminal.outputHint"></div>'; termOut.firstChild.textContent = tr('terminal.outputHint'); }
    var termRuns = document.getElementById('termRuns');
    if(termRuns){ termRuns.innerHTML = '<p class="meta" id="termRunsEmpty" data-i18n="terminal.noRunning"></p>'; termRuns.firstChild.textContent = tr('terminal.noRunning'); }
    var termHist = document.getElementById('termHistory');
    if(termHist){ termHist.innerHTML = '<p class="meta" data-i18n="terminal.noCommandsYet"></p>'; termHist.firstChild.textContent = tr('terminal.noCommandsYet'); }
    var termQueue = document.getElementById('termApprovals');
    if(termQueue){ termQueue.innerHTML = '<p class="meta" id="termApprovalsEmpty" data-i18n="terminal.nothingWaiting"></p>'; termQueue.firstChild.textContent = tr('terminal.nothingWaiting'); }
    var termStatus = document.getElementById('termRunStatus');
    if(termStatus) termStatus.textContent = tr('terminal.noRunYet');
    var termChip = document.getElementById('termExitChip');
    if(termChip){ termChip.hidden = true; termChip.textContent = ''; }
    if(document.activeElement && document.activeElement.blur) document.activeElement.blur();
    /* Land on a clean New Chat page for whoever signs in next */
    showPage('chat');
    positionAllSegLenses(true);
  }
  window.FalconClearAccountState = clearAccountState;
})();
