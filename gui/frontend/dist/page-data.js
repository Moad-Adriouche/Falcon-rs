/* Activity and Settings data, plus the v0.0.9 surfaces below.
   Every FalconData call is guarded: if the layer is absent or
   not connected, the honest empty states stay untouched. The
   data layer fills these values live. */
(function(){
  "use strict";
  /* Bumped on account switch: a fetch started for the old account
     must not paint its results into the new account's pages. */
  var epoch = 0;
  function tr(key, params){
    return window.FalconI18n ? window.FalconI18n.t(key, params) : key;
  }
  /* Last answers, kept so a language switch repaints the labels
     around the same numbers without refetching. */
  var lastSnap = null, lastRuns = null, lastHardware = null, lastStorage = null;
  function setText(id, txt){ var el = document.getElementById(id); if(el) el.textContent = txt; }
  /* The data layer returns snake_case fields; accept camelCase too so
     either spelling fills the values. */
  function pick(o, snake, camel){ if(!o) return null; return o[snake] != null ? o[snake] : o[camel]; }
  function fmtBytes(n){
    if(n == null) return "";
    if(window.FalconI18n) return window.FalconI18n.formatBytes(n);
    var u = ["B", "KB", "MB", "GB", "TB"], i = 0;
    while(n >= 1024 && i < u.length - 1){ n /= 1024; i++; }
    return n.toFixed(1) + " " + u[i];
  }
  function fmtNum(n){
    return window.FalconI18n ? window.FalconI18n.formatNumber(n) : String(n);
  }
  function renderRuns(runs){
    var body = document.getElementById("activityRunsBody");
    if(!body) return;
    if(!runs || !runs.length){
      body.innerHTML = '<tr><td colspan="6" class="meta" data-i18n="activity.noRuns"></td></tr>';
      body.querySelector("td").textContent = tr("activity.noRuns");
      return;
    }
    body.innerHTML = "";
    runs.forEach(function(run){
      var tr = document.createElement("tr");
      var cells = [
        run.model || "",
        run.source || "",
        run.tokens == null ? "" : fmtNum(run.tokens),
        pick(run, "tok_per_sec", "tokPerSec") == null ? "" : tr("activity.tokPerSecValue", { count: fmtNum(pick(run, "tok_per_sec", "tokPerSec")) }),
        pick(run, "latency_ms", "latencyMs") == null ? "" : tr("common.durationMs", { count: fmtNum(pick(run, "latency_ms", "latencyMs")) }),
        run.status || ""
      ];
      cells.forEach(function(text, i){
        var td = document.createElement("td");
        if(i === 0){ var b = document.createElement("b"); var bdi = document.createElement("bdi"); bdi.textContent = text; b.appendChild(bdi); td.appendChild(b); }
        else { td.textContent = text; if(i >= 2 && i <= 4) td.className = "mono"; }
        tr.appendChild(td);
      });
      body.appendChild(tr);
    });
  }
  function paintMetrics(snap){
    var chip = document.getElementById("activityConnChip");
    if(chip){ chip.textContent = tr("activity.live"); chip.classList.add("green"); }
    if(pick(snap, "tok_per_sec", "tokPerSec") != null) setText("speedValue", fmtNum(pick(snap, "tok_per_sec", "tokPerSec")));
    if(pick(snap, "tokens_total", "tokensTotal") != null) setText("tokensValue", fmtNum(pick(snap, "tokens_total", "tokensTotal")));
    if(pick(snap, "runs_total", "runsTotal") != null) setText("runsValue", fmtNum(pick(snap, "runs_total", "runsTotal")));
  }
  function renderMetrics(){
    if(!window.FalconData || !FalconData.metrics || !FalconData.metrics.getSnapshot) return;
    var ep = epoch;
    FalconData.metrics.getSnapshot().then(function(snap){
      if(ep !== epoch || !snap || !snap.connected) return;
      lastSnap = snap;
      paintMetrics(snap);
    }).catch(function(){});
  }
  function renderActivityRuns(){
    if(!window.FalconData || !FalconData.activity || !FalconData.activity.listRuns) return;
    var ep = epoch;
    FalconData.activity.listRuns().then(function(res){
      if(ep === epoch && res && res.runs){ lastRuns = res.runs; renderRuns(res.runs); }
    }).catch(function(){});
  }
  function paintHardware(info){
    if(info.cpu) setText("hardwareName", info.cpu);
    var detail = [info.gpu, pick(info, "ram_bytes", "ramBytes") != null ? fmtBytes(pick(info, "ram_bytes", "ramBytes")) : ""].filter(Boolean).join(" \u00b7 ");
    if(detail) setText("hardwareDetail", detail);
    setText("hardwareChip", tr("common.connected"));
  }
  function renderHardware(){
    if(!window.FalconData || !FalconData.hardware || !FalconData.hardware.getInfo) return;
    var ep = epoch;
    FalconData.hardware.getInfo().then(function(info){
      if(ep !== epoch || !info || !info.connected) return;
      lastHardware = info;
      paintHardware(info);
    }).catch(function(){});
  }
  function paintStorage(info){
    var inp = document.getElementById("modelsFolderInput");
    if(inp) inp.value = info.path || "";
    if(!info.connected){
      setText("storageSummary", tr("settings.storageUnavailable"));
      setText("storageTotal", tr("common.noDataYet"));
      return;
    }
    var used = pick(info, "used_bytes", "usedBytes");
    var free = pick(info, "free_bytes", "freeBytes");
    var total = pick(info, "total_bytes", "totalBytes");
    if(used != null && free != null){
      setText("storageSummary", tr("settings.storageUsedFree", { used: fmtBytes(used), free: fmtBytes(free) }));
    }
    if(total != null){
      setText("storageTotal", tr("settings.storageTotalCapacity", { size: fmtBytes(total) }));
      var bar = document.querySelector("#storageBar i");
      if(bar && used != null) bar.style.width = Math.round(used / total * 100) + "%";
    }
  }
  function renderStorage(){
    if(!window.FalconData || !FalconData.storage || !FalconData.storage.getModelsDir) return;
    var ep = epoch;
    FalconData.storage.getModelsDir().then(function(info){
      if(ep !== epoch || !info) return;
      lastStorage = info;
      paintStorage(info);
    }).catch(function(){});
  }
  /* Deferred: these four feed the Activity / Models / Settings pages,
     not the visible New Chat page, so they run on first show of their
     page (showPage -> loadPageData) instead of at load. */
  /* Back to the static empty states, so nothing from the previous
     account stays on the Activity or Settings page. The next show
     of each page re-fetches (pageDataDone is reset by the caller). */
  function clearPageData(){
    epoch++;
    lastSnap = null; lastRuns = null; lastHardware = null; lastStorage = null;
    var chip = document.getElementById("activityConnChip");
    if(chip){ chip.textContent = tr("common.notConnected"); chip.classList.remove("green"); }
    setText("speedValue", "--");
    setText("tokensValue", "--");
    setText("runsValue", "--");
    renderRuns([]);
    setText("hardwareName", tr("settings.hardwareUnavailable"));
    setText("hardwareDetail", tr("settings.hardwareLoading"));
    setText("hardwareChip", tr("common.notConnected"));
    var inp = document.getElementById("modelsFolderInput");
    if(inp) inp.value = "";
    setText("storageSummary", tr("settings.storageLoading"));
    setText("storageTotal", tr("common.noDataYet"));
    var bar = document.querySelector("#storageBar i");
    if(bar) bar.style.width = "0%";
    if(window.__falconV009) window.__falconV009.clear();
  }
  window.__falconPageData = {
    activity: function(){ renderMetrics(); renderActivityRuns(); renderHardware(); },
    storage: function(){ renderStorage(); },
    clear: clearPageData,
    /* Language switch: repaint from the cached answers. */
    refreshLabels: function(){
      if(lastSnap) paintMetrics(lastSnap);
      if(lastRuns) renderRuns(lastRuns);
      if(lastHardware) paintHardware(lastHardware);
      if(lastStorage) paintStorage(lastStorage);
      if(window.__falconV009) window.__falconV009.refreshLabels();
    }
  };
})();

/* v0.0.9 wiring for the surfaces app.js renders as stubs:
   conversations, projects, MCP, the download modal and the
   settings controls. app.js still owns page switching, the
   confirm dialog and the glass engine, so this module takes
   over only the list containers it renders (detected by a
   signature mismatch when app.js repaints them) and intercepts
   the fake controls app.js binds (star, MCP switch, project
   open) in the capture phase, before those handlers run.
   Every action goes through FalconData and only reports
   success after the backend resolves; in a plain browser the
   seam rejects as not connected and that error is what shows. */
(function(){
  "use strict";
  function tr(key, params){
    return window.FalconI18n ? window.FalconI18n.t(key, params) : key;
  }
  function trPlural(key, count, params){
    return window.FalconI18n ? window.FalconI18n.plural(key, count, params) : key;
  }
  function $(id){ return document.getElementById(id); }
  function pick(o, snake, camel){ if(!o) return null; return o[snake] != null ? o[snake] : o[camel]; }
  function errText(err){ return err && err.message ? err.message : String(err); }
  function fmtBytes(n){
    if(n == null) return "-";
    return window.FalconI18n ? window.FalconI18n.formatBytes(n) : String(n);
  }
  function fmtNum(n){
    return window.FalconI18n ? window.FalconI18n.formatNumber(n) : String(n);
  }
  function fmtUnix(s){
    if(s == null || +s === 0) return "-";
    var d = new Date((+s) * 1000);
    if(isNaN(d.getTime())) return "-";
    return window.FalconI18n ? window.FalconI18n.formatDate(d) : d.toLocaleDateString();
  }
  function make(tag, cls, text){
    var el = document.createElement(tag);
    if(cls) el.className = cls;
    if(text != null) el.textContent = text;
    return el;
  }
  function iconBtn(cls, icon, label){
    var b = make("button", cls);
    b.type = "button";
    if(label) b.setAttribute("aria-label", label);
    var s = make("span", "ms sm", icon);
    b.appendChild(s);
    return b;
  }
  function labelBtn(cls, icon, label){
    var b = make("button", cls);
    b.type = "button";
    if(icon) b.appendChild(make("span", "ms sm", icon));
    b.appendChild(document.createTextNode(label));
    return b;
  }
  function bdiText(tag, cls, text){
    var el = make(tag, cls);
    var bdi = make("bdi", null, text == null ? "" : String(text));
    el.appendChild(bdi);
    return el;
  }
  /* Status lines remember their key so a language switch can
     repaint them instead of leaving the old language behind. */
  var statuses = {};
  function setStatus(id, key, params){
    var el = $(id);
    statuses[id] = key ? { key: key, params: params || null } : null;
    if(el) el.textContent = key ? tr(key, params) : "";
  }
  function showToast(title, body, icon){
    var box = $("toasts");
    if(!box) return;
    var t = make("div", "toast");
    t.appendChild(make("span", "ms", icon || "check_circle"));
    var wrap = make("div");
    wrap.style.flex = "1";
    wrap.appendChild(make("b", null, title));
    if(body) wrap.appendChild(make("p", null, body));
    t.appendChild(wrap);
    box.appendChild(t);
    if(icon === "error"){
      var alertBox = $("toastAlert");
      if(alertBox) alertBox.textContent = title + (body ? ". " + body : "");
    }
    setTimeout(function(){
      t.style.opacity = "0";
      t.style.transition = "opacity .3s";
      setTimeout(function(){ t.remove(); }, 320);
    }, 3400);
  }
  function pageVisible(id){
    var p = $("page-" + id);
    return !!(p && p.classList.contains("visible"));
  }

  var PAGE_SIZE = 10;
  var S = {
    epoch: 0,
    conv: [], convSearchResults: null, convLoaded: false, convError: null,
    convPage: 1, convSort: "newest", convModel: "", convProject: "",
    convQuery: "", convSelected: {}, convFetchAt: 0, convInFlight: false,
    proj: [], projLoaded: false, projError: null, projSort: "name",
    projModel: "", projQuery: "", projFetchAt: 0, projInFlight: false,
    mcp: [], mcpLoaded: false, mcpError: null, mcpTab: "all",
    mcpQuery: "", mcpFetchAt: 0, mcpInFlight: false,
    pullRunning: false, pullCancelAsked: false, suggestionSizeGb: null
  };

  /* ---------- Conversations ---------- */
  function convView(){
    var list = S.convQuery && S.convSearchResults ? S.convSearchResults.slice() : S.conv.slice();
    if(S.convProject){
      list = list.filter(function(c){ return (c.project || "") === S.convProject; });
    }
    if(S.convModel){
      list = list.filter(function(c){ return (c.model || "") === S.convModel; });
    }
    var by = {
      newest: function(a, b){ return (b.updated_at || b.updatedAt || 0) - (a.updated_at || a.updatedAt || 0); },
      oldest: function(a, b){ return (a.updated_at || a.updatedAt || 0) - (b.updated_at || b.updatedAt || 0); },
      tokens: function(a, b){ return (b.tokens || 0) - (a.tokens || 0); },
      title: function(a, b){ return String(a.title || "").localeCompare(String(b.title || "")); }
    };
    list.sort(by[S.convSort] || by.newest);
    return list;
  }
  function convPageItems(view){
    var pages = Math.max(1, Math.ceil(view.length / PAGE_SIZE));
    if(S.convPage > pages) S.convPage = pages;
    if(S.convPage < 1) S.convPage = 1;
    var from = (S.convPage - 1) * PAGE_SIZE;
    return { pages: pages, from: from, items: view.slice(from, from + PAGE_SIZE) };
  }
  function selectedIds(){
    return Object.keys(S.convSelected).filter(function(id){ return S.convSelected[id]; });
  }
  function updateConvChrome(view, pageInfo){
    var sel = selectedIds().length;
    var sc = $("convSessionCount");
    if(sc) sc.textContent = trPlural("conversations.sessions", view.length);
    var cc = $("convSelectedCount");
    if(cc) cc.textContent = trPlural("conversations.selected", sel);
    var starred = S.conv.filter(function(c){ return c.starred; }).length;
    var chip = $("convStarredChip");
    if(chip) chip.textContent = tr("conversations.starredChip", { count: fmtNum(starred) });
    var bd = $("convBulkDeleteLabel");
    if(bd) bd.textContent = tr("conversations.deleteCount", { count: sel });
    var be = $("convBulkExportLabel");
    if(be) be.textContent = tr("conversations.exportCount", { count: sel });
    var sh = $("convShowing");
    if(sh){
      sh.textContent = view.length === 0
        ? tr("conversations.showingEmpty")
        : tr("conversations.showing", {
            from: fmtNum(pageInfo.from + 1),
            to: fmtNum(pageInfo.from + pageInfo.items.length),
            total: fmtNum(view.length)
          });
    }
    var prev = $("convPrevPage"), next = $("convNextPage");
    if(prev) prev.disabled = S.convPage <= 1;
    if(next) next.disabled = S.convPage >= pageInfo.pages;
    var btns = $("convPageBtns");
    if(btns){
      btns.innerHTML = "";
      var start = Math.max(1, Math.min(S.convPage - 3, pageInfo.pages - 6));
      var end = Math.min(pageInfo.pages, start + 6);
      for(var i = start; i <= end; i++){
        var b = make("button", "btn sm" + (i === S.convPage ? " primary" : ""), fmtNum(i));
        b.type = "button";
        b.setAttribute("data-conv-page", String(i));
        b.setAttribute("aria-label", tr("conversations.pageLabel", { count: fmtNum(i) }));
        if(i === S.convPage) b.setAttribute("aria-current", "page");
        btns.appendChild(b);
      }
    }
    var selectAll = $("convSelectAll");
    if(selectAll){
      selectAll.checked = pageInfo.items.length > 0 && pageInfo.items.every(function(c){
        return !!S.convSelected[c.id];
      });
    }
    var empty = $("convEmpty");
    if(empty){
      if(S.convError && !S.conv.length && !S.convSearchResults){
        empty.innerHTML = "";
        empty.appendChild(make("span", null,
          tr("conversations.loadFailed", { error: S.convError }) + " "));
        var retry = make("button", "btn sm", tr("common.retry"));
        retry.type = "button";
        retry.setAttribute("data-v009-retry", "conv");
        empty.appendChild(retry);
        empty.style.display = "";
      } else if(view.length === 0){
        empty.textContent = (S.convQuery || S.convProject || S.convModel)
          ? tr("conversations.noMatch") : tr("conversations.empty");
        empty.style.display = "";
      } else {
        empty.style.display = "none";
      }
    }
    var filterRow = $("convProjectFilterRow");
    if(filterRow){
      filterRow.hidden = !S.convProject;
      var lbl = $("convProjectFilterLabel");
      if(lbl && S.convProject) lbl.textContent = tr("conversations.projectChip", { name: S.convProject });
    }
  }
  function renderConversations(){
    var body = $("convTableBody");
    if(!body) return;
    var view = convView();
    var pageInfo = convPageItems(view);
    body.innerHTML = "";
    pageInfo.items.forEach(function(c){
      var row = make("tr");
      row.setAttribute("data-conv-id", c.id || "");
      row.setAttribute("data-v009", "1");
      var chkTd = make("td");
      var label = make("label", "chk");
      label.style.padding = "0";
      label.style.minHeight = "0";
      var chk = make("input", "conv-chk");
      chk.type = "checkbox";
      chk.checked = !!S.convSelected[c.id];
      chk.setAttribute("aria-label", tr("conversations.selectOne"));
      label.appendChild(chk);
      chkTd.appendChild(label);
      row.appendChild(chkTd);
      var titleTd = make("td");
      var titleRow = make("div", "row");
      titleRow.style.gap = "6px";
      var star = iconBtn("icon-btn star", "star", tr("common.star"));
      star.style.width = "26px";
      star.style.height = "26px";
      star.style.minHeight = "26px";
      star.setAttribute("aria-pressed", c.starred ? "true" : "false");
      var starIcon = star.querySelector(".ms");
      if(c.starred){ starIcon.classList.add("fill"); starIcon.style.color = "#b7791f"; }
      titleRow.appendChild(star);
      titleRow.appendChild(bdiText("b", null, c.title || tr("common.untitled")));
      titleTd.appendChild(titleRow);
      var chips = [];
      if(c.project) chips.push(tr("conversations.projectChip", { name: c.project }));
      (c.tags || []).forEach(function(t){ chips.push(String(t)); });
      if(chips.length){
        var chipRow = make("div", "row mt");
        chipRow.style.gap = "4px";
        chips.forEach(function(text){ chipRow.appendChild(make("span", "chip", text)); });
        titleTd.appendChild(chipRow);
      }
      row.appendChild(titleTd);
      var modelTd = make("td");
      var modelChip = make("span", "chip");
      modelChip.appendChild(make("bdi", null, c.model || "-"));
      modelTd.appendChild(modelChip);
      row.appendChild(modelTd);
      var tokTd = make("td");
      tokTd.appendChild(make("span", "mono",
        c.tokens != null ? tr("conversations.tokenCount", { count: fmtNum(c.tokens) }) : "-"));
      row.appendChild(tokTd);
      row.appendChild(make("td", "meta", fmtUnix(pick(c, "updated_at", "updatedAt"))));
      var actTd = make("td");
      actTd.appendChild(iconBtn("icon-btn conv-open", "open_in_new", tr("common.open")));
      actTd.appendChild(iconBtn("icon-btn conv-export", "download", tr("common.download")));
      var del = iconBtn("icon-btn danger-icon", "delete", tr("common.delete"));
      del.setAttribute("data-confirm", "delete-conv");
      actTd.appendChild(del);
      row.appendChild(actTd);
      body.appendChild(row);
    });
    updateConvChrome(view, pageInfo);
    populateConvModelMenu();
  }
  function populateConvModelMenu(){
    var menu = $("convModelMenu");
    if(!menu) return;
    var models = [];
    S.conv.forEach(function(c){
      if(c.model && models.indexOf(c.model) === -1) models.push(c.model);
    });
    models.sort();
    var sig = models.join("|") + "#" + S.convModel;
    if(menu.getAttribute("data-v009-sig") === sig) return;
    menu.setAttribute("data-v009-sig", sig);
    menu.innerHTML = "";
    function option(model, labelKey, labelText){
      var b = make("button", "glass-option");
      b.type = "button";
      b.setAttribute("role", "option");
      b.setAttribute("aria-selected", S.convModel === model ? "true" : "false");
      b.setAttribute("data-conv-model", model);
      if(labelKey) b.setAttribute("data-label-key", labelKey);
      var span = make("span", null, labelText);
      if(labelKey) span.setAttribute("data-i18n", labelKey);
      b.appendChild(span);
      b.appendChild(make("span", "ms sm opt-check", "check"));
      menu.appendChild(b);
    }
    option("", "conversations.allModels", tr("conversations.allModels"));
    models.forEach(function(m){ option(m, null, m); });
  }
  function loadConversations(force){
    var now = Date.now();
    if(S.convInFlight) return;
    if(!force && S.convLoaded && now - S.convFetchAt < 800) return;
    if(!window.FalconData || !FalconData.conversations) return;
    S.convInFlight = true;
    S.convFetchAt = now;
    var ep = S.epoch;
    var query = S.convQuery;
    var request = query
      ? FalconData.conversations.search(query)
      : FalconData.conversations.list();
    request.then(function(res){
      if(ep !== S.epoch) return;
      if(res && res.connected === false) throw new Error(res.error || tr("errors.backendNotConnected"));
      var list = (res && res.conversations) || [];
      S.convError = null;
      S.convLoaded = true;
      if(query){
        S.convSearchResults = list;
        setStatus("convSearchNote", "conversations.searchResults", { query: query });
      } else {
        S.conv = list;
        S.convSearchResults = null;
        if(S.convProject){
          setStatus("convSearchNote", "projects.openedNote", { name: S.convProject });
        } else {
          setStatus("convSearchNote", null);
        }
      }
      renderConversations();
    }).catch(function(err){
      if(ep !== S.epoch) return;
      if(query){
        /* Content search failed: say so, and fall back to title
           matches from the list already loaded, never silently. */
        var q = query.toLowerCase();
        S.convSearchResults = S.conv.filter(function(c){
          return String(c.title || "").toLowerCase().indexOf(q) !== -1;
        });
        setStatus("convSearchNote", "conversations.searchUnavailable", { error: errText(err) });
      } else {
        S.convError = errText(err);
        S.convLoaded = true;
      }
      renderConversations();
    }).then(function(){ S.convInFlight = false; });
  }
  function exportConversations(ids){
    var pathInput = $("convExportPath");
    var panel = $("convToolsPanel");
    if(!ids.length){
      if(panel) panel.hidden = false;
      setStatus("convToolsStatus", "conversations.exportNeedSelection");
      return;
    }
    var path = pathInput ? pathInput.value.trim() : "";
    if(!path){
      if(panel) panel.hidden = false;
      setStatus("convToolsStatus", "conversations.exportNeedPath");
      if(pathInput) pathInput.focus();
      return;
    }
    var seg = $("convExportFormat");
    var active = seg ? seg.querySelector("button.active") : null;
    var format = active ? active.getAttribute("data-export-format") : "markdown";
    var ep = S.epoch;
    FalconData.conversations.exportToFile(ids, format, path).then(function(res){
      if(ep !== S.epoch) return;
      var count = res && res.count != null ? res.count : ids.length;
      var donePath = (res && res.path) || path;
      setStatus("convToolsStatus", "conversations.exportDone",
        { count: fmtNum(count), path: donePath });
      showToast(tr("conversations.exportDone", { count: fmtNum(count), path: donePath }), "", "check_circle");
    }).catch(function(err){
      if(ep !== S.epoch) return;
      setStatus("convToolsStatus", "conversations.exportFailed", { error: errText(err) });
      showToast(tr("conversations.exportFailed", { error: errText(err) }), "", "error");
    });
  }
  function applyToSelected(ids, fn, doneKey, doneParams, failKey){
    if(!ids.length){
      var panel = $("convToolsPanel");
      if(panel) panel.hidden = false;
      setStatus("convToolsStatus", "conversations.exportNeedSelection");
      return;
    }
    var ep = S.epoch;
    var chain = Promise.resolve();
    ids.forEach(function(id){
      chain = chain.then(function(){ return fn(id); });
    });
    chain.then(function(){
      if(ep !== S.epoch) return;
      setStatus("convToolsStatus", doneKey, doneParams);
      loadConversations(true);
    }).catch(function(err){
      if(ep !== S.epoch) return;
      setStatus("convToolsStatus", failKey, { error: errText(err) });
      loadConversations(true);
    });
  }

  /* ---------- Projects ---------- */
  function projView(){
    var list = S.proj.slice();
    var q = S.projQuery.trim().toLowerCase();
    if(q){
      list = list.filter(function(p){
        return String(p.name || "").toLowerCase().indexOf(q) !== -1 ||
          String(p.model || "").toLowerCase().indexOf(q) !== -1;
      });
    }
    if(S.projModel){
      list = list.filter(function(p){ return (p.model || "") === S.projModel; });
    }
    if(S.projSort === "modified"){
      list.sort(function(a, b){
        return (pick(b, "created_unix", "createdUnix") || 0) -
          (pick(a, "created_unix", "createdUnix") || 0) ||
          String(a.name || "").localeCompare(String(b.name || ""));
      });
    } else {
      list.sort(function(a, b){
        return String(a.name || "").localeCompare(String(b.name || ""));
      });
    }
    return list;
  }
  function renderProjects(){
    var grid = $("projGrid");
    if(!grid) return;
    grid.style.gridTemplateColumns = S.projView === "list" ? "1fr" : "";
    var view = projView();
    grid.innerHTML = "";
    if(S.projError && !S.proj.length){
      var errCard = make("div", "glass-sm card");
      errCard.setAttribute("data-v009", "1");
      errCard.appendChild(make("p", "sub", tr("projects.loadFailed", { error: S.projError })));
      var retry = make("button", "btn sm mt", tr("common.retry"));
      retry.type = "button";
      retry.setAttribute("data-v009-retry", "proj");
      errCard.appendChild(retry);
      grid.appendChild(errCard);
    }
    view.forEach(function(p){
      var card = make("div", "glass-sm card");
      card.setAttribute("data-v009", "1");
      card.setAttribute("data-proj-name", p.name || "");
      card.appendChild(bdiText("h3", "mt", p.name || tr("common.untitled")));
      var metaRow = make("div", "row mt");
      metaRow.style.gap = "4px";
      metaRow.style.flexWrap = "wrap";
      metaRow.appendChild(make("span", "chip",
        p.model ? tr("projects.modelChip", { name: p.model }) : tr("projects.noModel")));
      var count = pick(p, "conversation_count", "conversationCount");
      if(count != null){
        metaRow.appendChild(make("span", "chip",
          tr("projects.conversationCount", { count: fmtNum(count) })));
      }
      var created = pick(p, "created_unix", "createdUnix");
      if(created){
        metaRow.appendChild(make("span", "chip",
          tr("projects.createdOn", { date: fmtUnix(created) })));
      }
      card.appendChild(metaRow);
      var row = make("div", "row mt");
      var spacer = make("span");
      spacer.style.flex = "1";
      row.appendChild(spacer);
      var open = labelBtn("btn primary sm proj-open", null, tr("common.open"));
      row.appendChild(open);
      var del = labelBtn("btn sm danger proj-delete", "delete", tr("common.delete"));
      del.setAttribute("aria-expanded", "false");
      row.appendChild(del);
      card.appendChild(row);
      var confirm = make("div", "mt proj-confirm");
      confirm.hidden = true;
      confirm.appendChild(make("b", null, tr("projects.deleteConfirm", { name: p.name || "" })));
      [["keep", "projects.deleteKeep", true], ["cascade", "projects.deleteCascade", false]]
        .forEach(function(opt){
          var lab = make("label", "row mt");
          lab.style.gap = "6px";
          var radio = make("input");
          radio.type = "radio";
          radio.name = "proj-delete-" + (p.name || "");
          radio.value = opt[0];
          radio.checked = opt[2];
          lab.appendChild(radio);
          lab.appendChild(make("span", null, tr(opt[1])));
          confirm.appendChild(lab);
        });
      var confirmRow = make("div", "row mt");
      confirmRow.style.justifyContent = "flex-end";
      confirmRow.appendChild(labelBtn("btn sm proj-delete-cancel", null, tr("common.cancel")));
      confirmRow.appendChild(labelBtn("btn sm danger-solid proj-delete-confirm", "delete",
        tr("projects.deleteConfirmBtn")));
      confirm.appendChild(confirmRow);
      card.appendChild(confirm);
      grid.appendChild(card);
    });
    var n = S.proj.length;
    var chip = $("projCountChip");
    if(chip) chip.textContent = trPlural("projects.repos", n);
    var total = $("projFooterTotal");
    if(total) total.textContent = tr("projects.total", { count: fmtNum(n) });
    var all = $("projTabAll");
    if(all) all.textContent = tr("projects.tabAll", { count: fmtNum(n) });
    var empty = $("projEmpty");
    if(empty){
      if(S.projError && !n) empty.style.display = "none";
      else if(n === 0){ empty.textContent = tr("projects.empty"); empty.style.display = ""; }
      else if(view.length === 0){ empty.textContent = tr("projects.noMatch"); empty.style.display = ""; }
      else empty.style.display = "none";
    }
    var sortLabel = $("projSortLabel");
    if(sortLabel){
      sortLabel.textContent = tr(S.projSort === "modified"
        ? "projects.sortModified" : "projects.sortName");
    }
    var modelLabel = $("projModelFilterLabel");
    if(modelLabel) modelLabel.textContent = S.projModel || tr("conversations.allModels");
  }
  function loadProjects(force){
    var now = Date.now();
    if(S.projInFlight) return;
    if(!force && S.projLoaded && now - S.projFetchAt < 800) return;
    if(!window.FalconData || !FalconData.projects) return;
    S.projInFlight = true;
    S.projFetchAt = now;
    var ep = S.epoch;
    FalconData.projects.list().then(function(res){
      if(ep !== S.epoch) return;
      if(res && res.connected === false) throw new Error(res.error || tr("errors.backendNotConnected"));
      S.proj = (res && res.projects) || [];
      S.projError = null;
      S.projLoaded = true;
      renderProjects();
    }).catch(function(err){
      if(ep !== S.epoch) return;
      S.projError = errText(err);
      S.projLoaded = true;
      renderProjects();
    }).then(function(){ S.projInFlight = false; });
  }
  function openProject(name){
    S.convProject = name;
    S.convPage = 1;
    var nav = document.querySelector('.nav-item[data-page="conversations"]');
    if(nav) nav.click();
    setStatus("convSearchNote", "projects.openedNote", { name: name });
    loadConversations(true);
  }

  /* ---------- MCP ---------- */
  function mcpEnabled(s){
    if(s.enabled != null) return !!s.enabled;
    return s.status === "running";
  }
  function mcpView(){
    var list = S.mcp.slice();
    if(S.mcpTab === "running") list = list.filter(mcpEnabled);
    if(S.mcpTab === "stopped") list = list.filter(function(s){ return !mcpEnabled(s); });
    var q = S.mcpQuery.trim().toLowerCase();
    if(q){
      list = list.filter(function(s){
        return String(s.name || "").toLowerCase().indexOf(q) !== -1 ||
          String(s.command || "").toLowerCase().indexOf(q) !== -1 ||
          String(s.transport || "").toLowerCase().indexOf(q) !== -1;
      });
    }
    return list;
  }
  function renderMcp(){
    var list = $("mcpServerList");
    if(!list) return;
    var total = S.mcp.length;
    var enabled = S.mcp.filter(mcpEnabled).length;
    var tabAll = $("mcpTabAll"), tabRun = $("mcpTabRunning"), tabStop = $("mcpTabStopped");
    if(tabAll) tabAll.textContent = tr("mcp.tabAll", { count: fmtNum(total) });
    if(tabRun) tabRun.textContent = tr("mcp.tabRunning", { count: fmtNum(enabled) });
    if(tabStop) tabStop.textContent = tr("mcp.tabStopped", { count: fmtNum(total - enabled) });
    [tabAll, tabRun, tabStop].forEach(function(t){
      if(t) t.classList.toggle("active",
        (t === tabAll && S.mcpTab === "all") ||
        (t === tabRun && S.mcpTab === "running") ||
        (t === tabStop && S.mcpTab === "stopped"));
    });
    var label = $("mcpConnectedLabel");
    if(label) label.textContent = trPlural("mcp.serversCount", total);
    list.innerHTML = "";
    if(S.mcpError && !total){
      var errCard = make("div", "glass-sm card");
      errCard.setAttribute("data-v009", "1");
      errCard.appendChild(make("p", "sub", tr("mcp.loadFailed", { error: S.mcpError })));
      var retry = make("button", "btn sm mt", tr("common.retry"));
      retry.type = "button";
      retry.setAttribute("data-v009-retry", "mcp");
      errCard.appendChild(retry);
      list.appendChild(errCard);
      return;
    }
    var view = mcpView();
    if(!view.length){
      var empty = make("div", "glass-sm card");
      empty.setAttribute("data-v009", "1");
      var top = make("div", "top");
      var head = make("div");
      head.style.flex = "1";
      head.appendChild(make("b", null, total ? tr("mcp.noMatch") : tr("mcp.emptyTitle")));
      if(!total) head.appendChild(make("div", "meta", tr("mcp.emptyBody")));
      top.appendChild(head);
      empty.appendChild(top);
      list.appendChild(empty);
      return;
    }
    view.forEach(function(s){
      var card = make("div", "glass-sm card");
      card.setAttribute("data-v009", "1");
      card.setAttribute("data-mcp-name", s.name || s.id || "");
      var top = make("div", "top");
      var ico = make("div", "icobox");
      ico.appendChild(make("span", "ms", "dns"));
      top.appendChild(ico);
      var head = make("div");
      head.style.flex = "1";
      head.appendChild(bdiText("b", null, s.name || tr("mcp.unnamedServer")));
      var sub = make("div", "meta");
      var bits = [];
      if(s.transport) bits.push(s.transport);
      bits.push(tr(mcpEnabled(s) ? "mcp.enabled" : "mcp.disabled"));
      sub.textContent = bits.join("  ");
      head.appendChild(sub);
      top.appendChild(head);
      var sw = make("button", "switch mcp-toggle");
      sw.type = "button";
      sw.setAttribute("role", "switch");
      sw.setAttribute("aria-checked", mcpEnabled(s) ? "true" : "false");
      sw.setAttribute("aria-label",
        tr("mcp.toggleServer", { name: s.name || tr("mcp.serverFallback") }));
      top.appendChild(sw);
      card.appendChild(top);
      if(s.command){
        var cmd = make("div", "meta mt mono");
        cmd.style.wordBreak = "break-all";
        var cmdText = [s.command].concat(s.args || []).join(" ");
        cmd.appendChild(make("bdi", null, cmdText));
        card.appendChild(cmd);
      }
      var envKeys = s.envKeys || s.env_keys || [];
      var envLine = make("div", "meta mt");
      envLine.textContent = envKeys.length
        ? tr("mcp.envKeys", { keys: envKeys.map(function(k){
            return k + "=\u2022\u2022\u2022\u2022";
          }).join(", ") })
        : tr("mcp.noEnv");
      card.appendChild(envLine);
      var row = make("div", "row mt");
      row.style.flexWrap = "wrap";
      row.appendChild(labelBtn("btn sm mcp-ping", "network_ping", tr("mcp.ping")));
      row.appendChild(labelBtn("btn sm mcp-tools", "build", tr("mcp.tools")));
      var spacer = make("span");
      spacer.style.flex = "1";
      row.appendChild(spacer);
      var remove = labelBtn("btn sm danger mcp-remove", "delete", tr("mcp.remove"));
      remove.setAttribute("aria-expanded", "false");
      row.appendChild(remove);
      card.appendChild(row);
      var confirm = make("div", "mt mcp-confirm");
      confirm.hidden = true;
      confirm.appendChild(make("b", null,
        tr("mcp.removeConfirm", { name: s.name || "" })));
      var confirmRow = make("div", "row mt");
      confirmRow.style.justifyContent = "flex-end";
      confirmRow.appendChild(labelBtn("btn sm mcp-remove-cancel", null, tr("common.cancel")));
      confirmRow.appendChild(labelBtn("btn sm danger-solid mcp-remove-confirm", "delete",
        tr("mcp.removeConfirmBtn")));
      confirm.appendChild(confirmRow);
      card.appendChild(confirm);
      list.appendChild(card);
    });
  }
  function loadMcp(force){
    var now = Date.now();
    if(S.mcpInFlight) return;
    if(!force && S.mcpLoaded && now - S.mcpFetchAt < 800) return;
    if(!window.FalconData || !FalconData.mcp) return;
    S.mcpInFlight = true;
    S.mcpFetchAt = now;
    var ep = S.epoch;
    FalconData.mcp.listServers().then(function(res){
      if(ep !== S.epoch) return;
      if(res && res.connected === false) throw new Error(res.error || tr("errors.backendNotConnected"));
      S.mcp = (res && res.servers) || [];
      S.mcpError = null;
      S.mcpLoaded = true;
      renderMcp();
    }).catch(function(err){
      if(ep !== S.epoch) return;
      S.mcpError = errText(err);
      S.mcpLoaded = true;
      renderMcp();
    }).then(function(){ S.mcpInFlight = false; });
  }
  function mcpCardName(el){
    var card = el.closest("[data-mcp-name]");
    return card ? card.getAttribute("data-mcp-name") : "";
  }
  function showMcpTools(name, tools){
    var panel = $("mcpToolsPanel"), title = $("mcpToolsTitle"), body = $("mcpToolsBody");
    if(!panel || !body) return;
    panel.hidden = false;
    if(title) title.textContent = tr("mcp.toolsTitle", { name: name });
    body.innerHTML = "";
    if(!tools.length){
      body.appendChild(make("p", "sub", tr("mcp.toolsEmpty")));
      return;
    }
    tools.forEach(function(tool){
      var row = make("div", "row mt");
      row.style.alignItems = "flex-start";
      row.appendChild(make("span", "ms sm", "build"));
      var wrap = make("div");
      wrap.style.flex = "1";
      wrap.appendChild(bdiText("b", "mono", tool.name || ""));
      if(tool.description) wrap.appendChild(make("div", "meta", tool.description));
      row.appendChild(wrap);
      body.appendChild(row);
    });
  }

  /* MCP drawer form */
  function drawerArgs(){
    var args = [];
    document.querySelectorAll("#mcpArgList .mcp-arg-input").forEach(function(input){
      var v = input.value.trim();
      if(v) args.push(v);
    });
    return args;
  }
  function drawerEnvRows(){
    var rows = [];
    document.querySelectorAll("#mcpEnvList .mcp-env-row").forEach(function(row){
      var key = row.querySelector(".mcp-env-key").value.trim();
      var value = row.querySelector(".mcp-env-value").value;
      rows.push({ key: key, value: value });
    });
    return rows;
  }
  function updateMcpPreview(){
    var nameInput = $("mcpNameInput"), cmdInput = $("mcpCommandInput");
    var preview = $("mcpJson"), chip = $("mcpJsonValidChip"), count = $("mcpEnvCount");
    var env = {};
    var setCount = 0;
    drawerEnvRows().forEach(function(row){
      if(row.key){ env[row.key] = "********"; setCount++; }
    });
    if(count) count.textContent = tr("mcpDrawer.envSet", { count: fmtNum(setCount) });
    if(!preview) return;
    var name = nameInput && nameInput.value.trim() ? nameInput.value.trim() : "server";
    var def = {};
    def[name] = {
      command: cmdInput ? cmdInput.value.trim() : "",
      args: drawerArgs(),
      env: env
    };
    preview.value = JSON.stringify({ mcpServers: def }, null, 2);
    if(chip){
      chip.textContent = tr("mcpDrawer.validJson");
      chip.className = "chip green";
    }
  }
  function addArgRow(value){
    var list = $("mcpArgList");
    if(!list) return;
    var row = make("div", "row mt");
    var wrap = make("div", "input");
    wrap.style.flex = "1";
    wrap.appendChild(make("span", "ms", "terminal"));
    var input = make("input", "mcp-arg-input mono");
    input.type = "text";
    input.value = value || "";
    input.setAttribute("aria-label", tr("mcpDrawer.arguments"));
    input.autocomplete = "off";
    input.spellcheck = false;
    wrap.appendChild(input);
    row.appendChild(wrap);
    row.appendChild(iconBtn("icon-btn danger-icon mcp-arg-remove", "close",
      tr("mcpDrawer.removeArg")));
    list.appendChild(row);
    updateMcpPreview();
    return input;
  }
  function addEnvRow(){
    var list = $("mcpEnvList");
    if(!list) return;
    var row = make("div", "row mt mcp-env-row");
    row.style.flexWrap = "wrap";
    var keyWrap = make("div", "input");
    keyWrap.style.flex = "1";
    keyWrap.style.minWidth = "140px";
    var key = make("input", "mcp-env-key mono");
    key.type = "text";
    key.placeholder = tr("mcpDrawer.envKeyPlaceholder");
    key.setAttribute("aria-label", tr("mcpDrawer.envKeyLabel"));
    key.autocomplete = "off";
    key.spellcheck = false;
    keyWrap.appendChild(key);
    row.appendChild(keyWrap);
    var valWrap = make("div", "input");
    valWrap.style.flex = "1";
    valWrap.style.minWidth = "140px";
    valWrap.appendChild(make("span", "ms", "lock"));
    var value = make("input", "mcp-env-value");
    value.type = "password";
    value.placeholder = tr("mcpDrawer.envValuePlaceholder");
    value.setAttribute("aria-label", tr("mcpDrawer.envValueLabel"));
    value.autocomplete = "off";
    valWrap.appendChild(value);
    row.appendChild(valWrap);
    row.appendChild(iconBtn("icon-btn danger-icon mcp-env-remove", "close",
      tr("mcpDrawer.removeEnv")));
    list.appendChild(row);
    updateMcpPreview();
    return key;
  }

  /* ---------- Download modal ---------- */
  function pullFields(){
    return {
      repo: ($("pullRepoInput") || {}).value ? $("pullRepoInput").value.trim() : "",
      file: ($("pullFileInput") || {}).value ? $("pullFileInput").value.trim() : "",
      projector: ($("pullProjectorInput") || {}).value ? $("pullProjectorInput").value.trim() : ""
    };
  }
  function updatePullLines(){
    var f = pullFields();
    var source = $("pullSourceLine");
    if(source){
      source.textContent = f.repo && f.file
        ? tr("download.sourceLine", { repo: f.repo, file: f.file }) : "";
    }
  }
  function refreshDiskLine(){
    var line = $("pullDiskLine");
    if(!line || !window.FalconData || !FalconData.storage) return;
    var ep = S.epoch;
    FalconData.storage.getModelsDir().then(function(info){
      if(ep !== S.epoch) return;
      var free = info ? pick(info, "free_bytes", "freeBytes") : null;
      if(free == null || (info && info.connected === false)){
        line.textContent = tr("download.diskUnknown");
      } else if(S.suggestionSizeGb){
        line.textContent = tr("download.diskLine", {
          free: fmtBytes(free),
          size: fmtBytes(S.suggestionSizeGb * 1000 * 1000 * 1000)
        });
      } else {
        line.textContent = tr("download.diskFreeOnly", { free: fmtBytes(free) });
      }
    }).catch(function(){
      if(ep === S.epoch) line.textContent = tr("download.diskUnknown");
    });
  }
  function setPullRunning(running){
    S.pullRunning = running;
    var start = $("pullStartBtn"), cancel = $("pullCancelBtn"), bar = $("pullProgressBar");
    if(start) start.disabled = running;
    if(cancel) cancel.hidden = !running;
    if(bar && running) bar.hidden = false;
  }
  function renderPullProgress(msg){
    if(typeof msg === "string"){
      try{ msg = JSON.parse(msg); }catch(e){ return; }
    }
    if(!msg || typeof msg !== "object") return;
    var downloaded = pick(msg, "downloaded_bytes", "downloadedBytes");
    var total = pick(msg, "total_bytes", "totalBytes");
    var resumed = pick(msg, "resumed_bytes", "resumedBytes");
    var line = $("pullProgressLine"), bar = $("pullProgressBar");
    if(bar) bar.hidden = false;
    var fill = bar ? bar.querySelector("i") : null;
    // Name the phase the backend is in, so a slow first
    // connection does not read as a stuck download at 0 bytes.
    var phase = msg.status || msg.state;
    if(phase === "queued" || phase === "checkingDisk"){
      if(line) line.textContent = tr("download.contacting");
      return;
    }
    if(phase === "verifying"){
      if(line) line.textContent = tr("download.verifying");
      return;
    }
    if(phase === "registering"){
      if(line) line.textContent = tr("download.registering");
      return;
    }
    if(downloaded != null && total){
      var percent = Math.max(0, Math.min(100, Math.round(downloaded / total * 100)));
      if(fill) fill.style.width = percent + "%";
      if(line) line.textContent = tr("download.progressLine", {
        downloaded: fmtBytes(downloaded), total: fmtBytes(total),
        percent: fmtNum(percent)
      });
    } else if(downloaded != null){
      if(line) line.textContent = tr("download.progressUnknown",
        { downloaded: fmtBytes(downloaded) });
    }
    if(resumed){
      setStatus("pullStatus", "download.resumedLine", { size: fmtBytes(resumed) });
    }
  }
  function validPullFields(f){
    if(!f.repo || !f.file){
      setStatus("pullStatus", "download.needRepoFile");
      return false;
    }
    if(!/\.gguf$/i.test(f.file) || (f.projector && !/\.gguf$/i.test(f.projector))){
      setStatus("pullStatus", "download.needGgufFile");
      return false;
    }
    return true;
  }

  /* ---------- Settings ---------- */
  var systemThemeQuery = window.matchMedia
    ? window.matchMedia("(prefers-color-scheme: dark)") : null;
  function storedTheme(){
    try{ return localStorage.getItem("falcon-theme"); }catch(e){ return null; }
  }
  function applyResolvedTheme(resolved){
    document.documentElement.setAttribute("data-theme", resolved);
    var toggle = $("themeToggle");
    if(toggle){
      var icon = toggle.querySelector(".ms");
      if(icon) icon.textContent = resolved === "dark" ? "light_mode" : "dark_mode";
    }
  }
  function markSystemThemeActive(){
    var seg = $("themeSeg");
    if(!seg) return;
    seg.querySelectorAll("button").forEach(function(b){
      b.classList.toggle("active", b.id === "themeSystemBtn");
      b.setAttribute("aria-pressed", b.id === "themeSystemBtn" ? "true" : "false");
    });
  }
  function applySystemTheme(save){
    if(save){
      try{ localStorage.setItem("falcon-theme", "system"); }catch(e){}
    }
    applyResolvedTheme(systemThemeQuery && systemThemeQuery.matches ? "dark" : "light");
    markSystemThemeActive();
  }
  if(systemThemeQuery){
    var onSystemThemeChange = function(){
      if(storedTheme() === "system") applySystemTheme(false);
    };
    if(systemThemeQuery.addEventListener){
      systemThemeQuery.addEventListener("change", onSystemThemeChange);
    } else if(systemThemeQuery.addListener){
      systemThemeQuery.addListener(onSystemThemeChange);
    }
  }

  /* ---------- Event wiring (capture first) ---------- */
  var searchTimer = null;
  document.addEventListener("click", function(e){
    var t = e.target;
    function closest(sel){ return t.closest ? t.closest(sel) : null; }

    var retry = closest("[data-v009-retry]");
    if(retry){
      var kind = retry.getAttribute("data-v009-retry");
      if(kind === "conv") loadConversations(true);
      else if(kind === "proj") loadProjects(true);
      else if(kind === "mcp") loadMcp(true);
      return;
    }

    /* Conversations: star and per-row export replace the fake
       app.js handlers, so stop them here. */
    var star = closest("#convTableBody .star");
    if(star){
      e.preventDefault();
      e.stopPropagation();
      var row = star.closest("tr");
      var id = row ? row.getAttribute("data-conv-id") : "";
      var conv = S.conv.concat(S.convSearchResults || []).filter(function(c){
        return c.id === id;
      })[0];
      var next = !(conv && conv.starred);
      star.disabled = true;
      var epStar = S.epoch;
      FalconData.conversations.setStarred(id, next).then(function(){
        if(epStar !== S.epoch) return;
        [S.conv, S.convSearchResults || []].forEach(function(list){
          list.forEach(function(c){ if(c.id === id) c.starred = next; });
        });
        setStatus("convToolsStatus", next ? "conversations.starredDone" : "conversations.unstarredDone");
        renderConversations();
      }).catch(function(err){
        if(epStar !== S.epoch) return;
        star.disabled = false;
        setStatus("convToolsStatus", "conversations.starFailed", { error: errText(err) });
        showToast(tr("conversations.starFailed", { error: errText(err) }), "", "error");
      });
      return;
    }
    var rowExport = closest("#convTableBody .conv-export");
    if(rowExport){
      e.preventDefault();
      e.stopPropagation();
      var erow = rowExport.closest("tr");
      exportConversations(erow ? [erow.getAttribute("data-conv-id")] : []);
      return;
    }
    if(closest("#convBulkExportBtn")){ exportConversations(selectedIds()); return; }
    if(closest("#convTagMoveBtn")){
      var panel = $("convToolsPanel");
      if(panel){
        panel.hidden = !panel.hidden;
        $("convTagMoveBtn").setAttribute("aria-expanded", panel.hidden ? "false" : "true");
      }
      return;
    }
    if(closest("#convApplyTagsBtn")){
      var tags = ($("convTagsInput").value || "").split(",")
        .map(function(x){ return x.trim(); }).filter(Boolean);
      applyToSelected(selectedIds(), function(id){
        return FalconData.conversations.setTags(id, tags);
      }, "conversations.tagsApplied", { count: fmtNum(selectedIds().length) },
        "conversations.tagsFailed");
      return;
    }
    if(closest("#convMoveProjectBtn")){
      var project = $("convProjectInput").value.trim();
      if(!project){
        setStatus("convToolsStatus", "conversations.projectNeedName");
        $("convProjectInput").focus();
        return;
      }
      applyToSelected(selectedIds(), function(id){
        return FalconData.conversations.setProject(id, project);
      }, "conversations.movedToProject",
        { name: project, count: fmtNum(selectedIds().length) },
        "conversations.projectMoveFailed");
      return;
    }
    if(closest("#convClearProjectBtn")){
      applyToSelected(selectedIds(), function(id){
        return FalconData.conversations.setProject(id, null);
      }, "conversations.removedFromProject",
        { count: fmtNum(selectedIds().length) },
        "conversations.projectMoveFailed");
      return;
    }
    if(closest("#convProjectFilterClear")){
      S.convProject = "";
      S.convPage = 1;
      setStatus("convSearchNote", null);
      renderConversations();
      return;
    }
    if(closest("#convPrevPage")){ S.convPage--; renderConversations(); return; }
    if(closest("#convNextPage")){ S.convPage++; renderConversations(); return; }
    var pageBtn = closest("[data-conv-page]");
    if(pageBtn){
      S.convPage = parseInt(pageBtn.getAttribute("data-conv-page"), 10) || 1;
      renderConversations();
      return;
    }
    if(closest("#convSearchClear")){
      e.preventDefault();
      e.stopPropagation();
      var cs = $("convSearch");
      if(cs){ cs.value = ""; cs.focus(); }
      S.convQuery = "";
      S.convSearchResults = null;
      S.convPage = 1;
      setStatus("convSearchNote", null);
      loadConversations(true);
      return;
    }
    var convOption = closest("#page-conversations .glass-option, body > .glass-menu .glass-option");
    if(convOption && pageVisible("conversations")){
      var labelKey = convOption.getAttribute("data-label-key") || "";
      var model = convOption.getAttribute("data-conv-model");
      if(model != null){
        e.preventDefault();
        e.stopPropagation();
        S.convModel = model;
        S.convPage = 1;
        var menu = convOption.closest(".glass-menu");
        if(menu) menu.hidden = true;
        var values = document.querySelectorAll("#page-conversations .glass-select-value");
        if(values[0]){
          values[0].textContent = model
            ? tr("conversations.modelFilterValue", { name: model })
            : tr("conversations.modelFilter");
        }
        renderConversations();
        return;
      }
      var sortMap = {
        "conversations.sortNewest": "newest",
        "conversations.sortOldest": "oldest",
        "conversations.sortTokens": "tokens",
        "conversations.sortTitle": "title"
      };
      if(sortMap[labelKey]){
        S.convSort = sortMap[labelKey];
        S.convPage = 1;
        setTimeout(renderConversations, 0);
        return;
      }
    }

    /* Projects */
    if(closest("#projNewBtn")){
      var createPanel = $("projCreatePanel");
      if(createPanel){
        createPanel.hidden = !createPanel.hidden;
        $("projNewBtn").setAttribute("aria-expanded", createPanel.hidden ? "false" : "true");
        if(!createPanel.hidden) $("projNameInput").focus();
      }
      return;
    }
    if(closest("#projCreateBtn")){
      var name = $("projNameInput").value.trim();
      var modelName = $("projModelInput").value.trim();
      if(!name){
        setStatus("projCreateStatus", "projects.nameNeeded");
        $("projNameInput").focus();
        return;
      }
      var btn = $("projCreateBtn");
      btn.disabled = true;
      var epCreate = S.epoch;
      FalconData.projects.create(name, modelName || null).then(function(){
        if(epCreate !== S.epoch) return;
        btn.disabled = false;
        $("projNameInput").value = "";
        $("projModelInput").value = "";
        setStatus("projCreateStatus", "projects.createdDone", { name: name });
        showToast(tr("projects.createdDone", { name: name }), "", "check_circle");
        loadProjects(true);
      }).catch(function(err){
        if(epCreate !== S.epoch) return;
        btn.disabled = false;
        setStatus("projCreateStatus", "projects.createFailed", { error: errText(err) });
      });
      return;
    }
    var projOpen = closest("#projGrid .proj-open");
    if(projOpen){
      var card = projOpen.closest("[data-proj-name]");
      if(card) openProject(card.getAttribute("data-proj-name"));
      return;
    }
    var projDelete = closest("#projGrid .proj-delete");
    if(projDelete){
      var dcard = projDelete.closest("[data-proj-name]");
      var confirmBox = dcard ? dcard.querySelector(".proj-confirm") : null;
      if(confirmBox){
        confirmBox.hidden = !confirmBox.hidden;
        projDelete.setAttribute("aria-expanded", confirmBox.hidden ? "false" : "true");
      }
      return;
    }
    var projDeleteCancel = closest("#projGrid .proj-delete-cancel");
    if(projDeleteCancel){
      var ccard = projDeleteCancel.closest("[data-proj-name]");
      if(ccard) ccard.querySelector(".proj-confirm").hidden = true;
      return;
    }
    var projDeleteConfirm = closest("#projGrid .proj-delete-confirm");
    if(projDeleteConfirm){
      var pcard = projDeleteConfirm.closest("[data-proj-name]");
      var pname = pcard ? pcard.getAttribute("data-proj-name") : "";
      var chosen = pcard ? pcard.querySelector("input[type=radio]:checked") : null;
      var cascade = !!(chosen && chosen.value === "cascade");
      projDeleteConfirm.disabled = true;
      var epDelete = S.epoch;
      FalconData.projects.delete(pname, cascade).then(function(){
        if(epDelete !== S.epoch) return;
        if(S.convProject === pname) S.convProject = "";
        setStatus("projSummaryStatus", "projects.deletedDone", { name: pname });
        showToast(tr("projects.deletedDone", { name: pname }), "", "check_circle");
        loadProjects(true);
      }).catch(function(err){
        if(epDelete !== S.epoch) return;
        projDeleteConfirm.disabled = false;
        setStatus("projSummaryStatus", "projects.deleteFailed", { error: errText(err) });
      });
      return;
    }
    if(closest("#projSortBtn")){
      S.projSort = S.projSort === "name" ? "modified" : "name";
      renderProjects();
      return;
    }
    if(closest("#projModelFilterBtn")){
      var models = [""];
      S.proj.forEach(function(p){
        if(p.model && models.indexOf(p.model) === -1) models.push(p.model);
      });
      var idx = models.indexOf(S.projModel);
      S.projModel = models[(idx + 1) % models.length];
      renderProjects();
      return;
    }
    if(closest("#projSummaryBtn")){
      var withModel = S.proj.filter(function(p){ return !!p.model; }).length;
      var counts = S.proj.map(function(p){
        return pick(p, "conversation_count", "conversationCount");
      });
      if(counts.every(function(c){ return c != null; }) && S.proj.length){
        var sum = counts.reduce(function(a, b){ return a + b; }, 0);
        setStatus("projSummaryStatus", "projects.summaryDone", {
          count: fmtNum(S.proj.length), withModel: fmtNum(withModel),
          conversations: fmtNum(sum)
        });
      } else {
        setStatus("projSummaryStatus", "projects.summaryNoCounts", {
          count: fmtNum(S.proj.length), withModel: fmtNum(withModel)
        });
      }
      return;
    }
    var projViewBtn = closest("#projViewSeg [data-proj-view]");
    if(projViewBtn){
      S.projView = projViewBtn.getAttribute("data-proj-view");
      setTimeout(renderProjects, 0);
      return;
    }

    /* MCP page */
    if(closest("#mcpRefreshBtn")){ loadMcp(true); return; }
    var mcpTab = closest("#mcpTabAll, #mcpTabRunning, #mcpTabStopped");
    if(mcpTab){
      e.preventDefault();
      e.stopPropagation();
      S.mcpTab = mcpTab.id === "mcpTabRunning" ? "running"
        : mcpTab.id === "mcpTabStopped" ? "stopped" : "all";
      renderMcp();
      return;
    }
    var mcpToggle = closest("#mcpServerList .mcp-toggle");
    if(mcpToggle){
      e.preventDefault();
      e.stopPropagation();
      var tname = mcpCardName(mcpToggle);
      var server = S.mcp.filter(function(s){ return (s.name || s.id) === tname; })[0];
      var nextEnabled = !(server && mcpEnabled(server));
      mcpToggle.disabled = true;
      var epToggle = S.epoch;
      FalconData.mcp.setEnabled(tname, nextEnabled).then(function(){
        if(epToggle !== S.epoch) return;
        if(server) server.enabled = nextEnabled;
        setStatus("mcpStatus", nextEnabled ? "mcp.enabledDone" : "mcp.disabledDone",
          { name: tname });
        renderMcp();
      }).catch(function(err){
        if(epToggle !== S.epoch) return;
        mcpToggle.disabled = false;
        setStatus("mcpStatus", "mcp.toggleFailed", { error: errText(err) });
      });
      return;
    }
    var mcpPing = closest("#mcpServerList .mcp-ping");
    if(mcpPing){
      var pingName = mcpCardName(mcpPing);
      mcpPing.disabled = true;
      var epPing = S.epoch;
      FalconData.mcp.pingServer(pingName).then(function(res){
        if(epPing !== S.epoch) return;
        mcpPing.disabled = false;
        var reported = res && (res.serverName || res.server_name || res.name);
        var version = res && (res.serverVersion || res.server_version || res.version);
        if(reported){
          setStatus("mcpStatus", "mcp.pingOk",
            { name: reported, version: version || "" });
        } else {
          setStatus("mcpStatus", "mcp.pingOkPlain");
        }
      }).catch(function(err){
        if(epPing !== S.epoch) return;
        mcpPing.disabled = false;
        setStatus("mcpStatus", "mcp.pingFailed", { error: errText(err) });
      });
      return;
    }
    var mcpTools = closest("#mcpServerList .mcp-tools");
    if(mcpTools){
      var toolsName = mcpCardName(mcpTools);
      mcpTools.disabled = true;
      var epTools = S.epoch;
      FalconData.mcp.listTools(toolsName).then(function(res){
        if(epTools !== S.epoch) return;
        mcpTools.disabled = false;
        showMcpTools(toolsName, (res && res.tools) || []);
      }).catch(function(err){
        if(epTools !== S.epoch) return;
        mcpTools.disabled = false;
        setStatus("mcpStatus", "mcp.toolsFailed", { error: errText(err) });
      });
      return;
    }
    if(closest("#mcpToolsClose")){
      var toolsPanel = $("mcpToolsPanel");
      if(toolsPanel) toolsPanel.hidden = true;
      return;
    }
    var mcpRemove = closest("#mcpServerList .mcp-remove");
    if(mcpRemove){
      var rcard = mcpRemove.closest("[data-mcp-name]");
      var rconfirm = rcard ? rcard.querySelector(".mcp-confirm") : null;
      if(rconfirm){
        rconfirm.hidden = !rconfirm.hidden;
        mcpRemove.setAttribute("aria-expanded", rconfirm.hidden ? "false" : "true");
      }
      return;
    }
    var mcpRemoveCancel = closest("#mcpServerList .mcp-remove-cancel");
    if(mcpRemoveCancel){
      var mccard = mcpRemoveCancel.closest("[data-mcp-name]");
      if(mccard) mccard.querySelector(".mcp-confirm").hidden = true;
      return;
    }
    var mcpRemoveConfirm = closest("#mcpServerList .mcp-remove-confirm");
    if(mcpRemoveConfirm){
      var removeName = mcpCardName(mcpRemoveConfirm);
      mcpRemoveConfirm.disabled = true;
      var epRemove = S.epoch;
      FalconData.mcp.removeServer(removeName).then(function(){
        if(epRemove !== S.epoch) return;
        setStatus("mcpStatus", "mcp.removedDone", { name: removeName });
        showToast(tr("mcp.removedDone", { name: removeName }), "", "check_circle");
        loadMcp(true);
      }).catch(function(err){
        if(epRemove !== S.epoch) return;
        mcpRemoveConfirm.disabled = false;
        setStatus("mcpStatus", "mcp.removeFailed", { error: errText(err) });
      });
      return;
    }

    /* MCP drawer */
    if(closest("#mcpAddArgBtn")){
      var argInput = addArgRow("");
      if(argInput) argInput.focus();
      return;
    }
    var argRemove = closest(".mcp-arg-remove");
    if(argRemove){
      var argRow = argRemove.closest(".row");
      if(argRow) argRow.remove();
      updateMcpPreview();
      return;
    }
    if(closest("#mcpAddEnvBtn")){
      var envKey = addEnvRow();
      if(envKey) envKey.focus();
      return;
    }
    var envRemove = closest(".mcp-env-remove");
    if(envRemove){
      var envRow = envRemove.closest(".mcp-env-row");
      if(envRow) envRow.remove();
      updateMcpPreview();
      return;
    }
    if(closest("#mcpFormatBtn")){
      var preview = $("mcpJson");
      if(preview){
        try{
          preview.value = JSON.stringify(JSON.parse(preview.value), null, 2);
        }catch(err){ updateMcpPreview(); }
      }
      return;
    }
    if(closest("#mcpAddServerBtn")){
      var sname = $("mcpNameInput").value.trim();
      var command = $("mcpCommandInput").value.trim();
      if(!sname){
        setStatus("mcpDrawerStatus", "mcpDrawer.nameNeeded");
        $("mcpNameInput").focus();
        return;
      }
      if(!/^[a-z0-9_-]+$/.test(sname)){
        setStatus("mcpDrawerStatus", "mcpDrawer.invalidName");
        $("mcpNameInput").focus();
        return;
      }
      if(!command){
        setStatus("mcpDrawerStatus", "mcpDrawer.commandNeeded");
        $("mcpCommandInput").focus();
        return;
      }
      var env = {};
      var envError = null;
      drawerEnvRows().forEach(function(row){
        if(envError || !row.key) return;
        if(!/^[A-Za-z_][A-Za-z0-9_]*$/.test(row.key)){
          envError = { key: "mcpDrawer.invalidEnvKey", params: null };
        } else if(Object.prototype.hasOwnProperty.call(env, row.key)){
          envError = { key: "mcpDrawer.duplicateEnvKey", params: { name: row.key } };
        } else {
          env[row.key] = row.value;
        }
      });
      if(envError){
        setStatus("mcpDrawerStatus", envError.key, envError.params);
        return;
      }
      var addBtn = $("mcpAddServerBtn");
      addBtn.disabled = true;
      var epAdd = S.epoch;
      FalconData.mcp.addServer({
        name: sname, command: command, args: drawerArgs(), env: env
      }).then(function(){
        if(epAdd !== S.epoch) return;
        addBtn.disabled = false;
        document.querySelectorAll("#mcpEnvList .mcp-env-value").forEach(function(input){
          input.value = "";
        });
        setStatus("mcpDrawerStatus", "mcpDrawer.addedStatus", { name: sname });
        showToast(tr("mcpDrawer.addedStatus", { name: sname }), "", "check_circle");
        loadMcp(true);
      }).catch(function(err){
        if(epAdd !== S.epoch) return;
        addBtn.disabled = false;
        setStatus("mcpDrawerStatus", "mcpDrawer.addFailed", { error: errText(err) });
      });
      return;
    }
    if(closest("#addServerBtn")){
      setTimeout(function(){
        updateMcpPreview();
        var nameField = $("mcpNameInput");
        if(nameField) nameField.focus();
      }, 0);
      return;
    }

    /* Models page and download modal */
    if(closest("#modelSearchFocusBtn")){
      var search = $("modelSearchInput");
      if(search) search.focus();
      return;
    }
    var modelCardBtn = closest("#modelGrid button");
    if(modelCardBtn){
      var btnText = modelCardBtn.textContent.replace(/\s+/g, " ").trim();
      var unavailable = ["models.benchmark", "models.quantize", "models.parameters"]
        .filter(function(key){ return btnText.indexOf(tr(key)) !== -1; })[0];
      if(!unavailable && modelCardBtn.getAttribute("aria-label") === tr("settings.title")){
        unavailable = "settings.title";
      }
      if(unavailable){
        e.preventDefault();
        e.stopPropagation();
        setStatus("modelUpdatesStatus", "models.unavailableAction",
          { name: tr(unavailable) });
        return;
      }
    }
    if(closest("#modelUpdatesCheckBtn")){
      var checkBtn = $("modelUpdatesCheckBtn");
      checkBtn.disabled = true;
      setStatus("modelUpdatesStatus", "models.updatesChecking");
      var epUpdates = S.epoch;
      FalconData.models.checkUpdates().then(function(res){
        if(epUpdates !== S.epoch) return;
        checkBtn.disabled = false;
        var updates = (res && res.updates) || [];
        var unknown = (res && (res.unknownSource || res.unknown_source)) || [];
        if(updates.length){
          setStatus("modelUpdatesStatus", "models.updatesFound", {
            names: updates.map(function(u){ return u.name || u.file || ""; }).join(", ")
          });
        } else if(unknown.length){
          setStatus("modelUpdatesStatus", "models.updatesUnknown",
            { names: unknown.join(", ") });
        } else {
          setStatus("modelUpdatesStatus", "models.updatesNone",
            { count: fmtNum((res && res.checked) || 0) });
        }
      }).catch(function(err){
        if(epUpdates !== S.epoch) return;
        checkBtn.disabled = false;
        setStatus("modelUpdatesStatus", "models.updatesFailed", { error: errText(err) });
      });
      return;
    }
    var openModalBtn = closest("[data-open-modal='downloadModal']");
    if(openModalBtn){
      var focusImport = openModalBtn.id === "modelImportOpenBtn";
      setTimeout(function(){
        updatePullLines();
        refreshDiskLine();
        if(focusImport){
          var importField = $("importPathInput");
          if(importField) importField.focus();
        }
      }, 0);
      return;
    }
    if(closest("#pullUseSuggestionBtn")){
      var suggestBtn = $("pullUseSuggestionBtn");
      suggestBtn.disabled = true;
      var epSuggest = S.epoch;
      FalconData.suggest().then(function(res){
        if(epSuggest !== S.epoch) return;
        suggestBtn.disabled = false;
        var rec = res && res.recommendation;
        if(!rec || !rec.repo || !rec.file){
          setStatus("pullStatus", "download.suggestionFailed",
            { error: (res && res.error) || tr("errors.backendNotConnected") });
          return;
        }
        $("pullRepoInput").value = rec.repo;
        $("pullFileInput").value = rec.file;
        S.suggestionSizeGb = pick(rec, "size_gb", "sizeGb");
        updatePullLines();
        refreshDiskLine();
        setStatus("pullStatus", "download.suggestionFilled");
      }).catch(function(err){
        if(epSuggest !== S.epoch) return;
        suggestBtn.disabled = false;
        setStatus("pullStatus", "download.suggestionFailed", { error: errText(err) });
      });
      return;
    }
    if(closest("#pullStatusBtn")){
      var fields = pullFields();
      if(!validPullFields(fields)) return;
      var statusBtn = $("pullStatusBtn");
      statusBtn.disabled = true;
      var epStatus = S.epoch;
      FalconData.models.pullStatus(fields.repo, fields.file).then(function(res){
        if(epStatus !== S.epoch) return;
        statusBtn.disabled = false;
        var state = (res && res.state) || "none";
        var downloaded = res ? pick(res, "downloaded_bytes", "downloadedBytes") : null;
        var total = res ? pick(res, "total_bytes", "totalBytes") : null;
        if(state === "complete") setStatus("pullStatus", "download.resumeComplete");
        else if(state === "downloading") setStatus("pullStatus", "download.resumeDownloading");
        else if(state === "partial" && total){
          setStatus("pullStatus", "download.resumePartial", {
            downloaded: fmtBytes(downloaded), total: fmtBytes(total)
          });
        } else if(state === "partial"){
          setStatus("pullStatus", "download.resumePartialUnknownTotal",
            { downloaded: fmtBytes(downloaded) });
        } else setStatus("pullStatus", "download.resumeNone");
      }).catch(function(err){
        if(epStatus !== S.epoch) return;
        statusBtn.disabled = false;
        setStatus("pullStatus", "download.resumeFailed", { error: errText(err) });
      });
      return;
    }
    if(closest("#pullStartBtn")){
      var pull = pullFields();
      if(!validPullFields(pull) || S.pullRunning) return;
      S.pullCancelAsked = false;
      setPullRunning(true);
      var barFill = document.querySelector("#pullProgressBar i");
      if(barFill) barFill.style.width = "0%";
      var progressLine = $("pullProgressLine");
      if(progressLine) progressLine.textContent = "";
      setStatus("pullStatus", "download.pullStarting");
      var epPull = S.epoch;
      FalconData.models.pull({
        repo: pull.repo, file: pull.file,
        projectorFile: pull.projector || null,
        onProgress: renderPullProgress
      }).then(function(res){
        if(epPull !== S.epoch) return;
        setPullRunning(false);
        var name = (res && res.name) || pull.file;
        var source = res && res.source;
        if(source && source.repo && source.file){
          setStatus("pullStatus", "download.pullDone",
            { name: name, repo: source.repo, file: source.file });
        } else {
          setStatus("pullStatus", "download.pullDoneNoSource", { name: name });
        }
        showToast(tr("download.pullDoneNoSource", { name: name }), "", "check_circle");
      }).catch(function(err){
        if(epPull !== S.epoch) return;
        setPullRunning(false);
        if(S.pullCancelAsked){
          setStatus("pullStatus", "download.pullCancelled");
        } else {
          setStatus("pullStatus", "download.pullFailed", { error: errText(err) });
          showToast(tr("download.pullFailed", { error: errText(err) }), "", "error");
        }
      });
      return;
    }
    if(closest("#pullCancelBtn")){
      var cancelFields = pullFields();
      S.pullCancelAsked = true;
      var cancelBtn = $("pullCancelBtn");
      cancelBtn.disabled = true;
      var epCancel = S.epoch;
      FalconData.models.cancelPull(cancelFields.repo, cancelFields.file)
        .then(function(){
          if(epCancel === S.epoch) cancelBtn.disabled = false;
        }).catch(function(err){
          if(epCancel !== S.epoch) return;
          cancelBtn.disabled = false;
          S.pullCancelAsked = false;
          setStatus("pullStatus", "download.cancelFailed", { error: errText(err) });
        });
      return;
    }
    if(closest("#importStartBtn")){
      var importPath = $("importPathInput").value.trim();
      var importProjector = $("importProjectorInput").value.trim();
      if(!importPath){
        setStatus("importStatus", "download.importNeedPath");
        $("importPathInput").focus();
        return;
      }
      if(/\.safetensors$/i.test(importPath) || /\.safetensors$/i.test(importProjector)){
        setStatus("importStatus", "download.importRefusedSafetensors");
        return;
      }
      if(!/\.gguf$/i.test(importPath) ||
          (importProjector && !/\.gguf$/i.test(importProjector))){
        setStatus("importStatus", "download.needGgufFile");
        return;
      }
      var importBtn = $("importStartBtn");
      importBtn.disabled = true;
      var epImport = S.epoch;
      FalconData.models.importLocal(importPath, importProjector || null)
        .then(function(res){
          if(epImport !== S.epoch) return;
          importBtn.disabled = false;
          var name = (res && res.name) || importPath.split(/[\\/]/).pop();
          setStatus("importStatus", "download.importDone", { name: name });
          showToast(tr("download.importDone", { name: name }), "", "check_circle");
        }).catch(function(err){
          if(epImport !== S.epoch) return;
          importBtn.disabled = false;
          setStatus("importStatus", "download.importFailed", { error: errText(err) });
        });
      return;
    }

    /* Settings */
    if(closest("#themeSystemBtn")){
      e.preventDefault();
      e.stopPropagation();
      applySystemTheme(true);
      return;
    }
    var themeBtn = closest("#themeSeg [data-theme-set]");
    if(themeBtn){
      var systemBtn = $("themeSystemBtn");
      if(systemBtn){
        systemBtn.classList.remove("active");
        systemBtn.setAttribute("aria-pressed", "false");
      }
      return;
    }
    if(closest("#settingsResetBtn")){
      var resetPanel = $("settingsResetPanel");
      if(resetPanel){
        resetPanel.hidden = !resetPanel.hidden;
        $("settingsResetBtn").setAttribute("aria-expanded",
          resetPanel.hidden ? "false" : "true");
      }
      return;
    }
    if(closest("#settingsResetCancel")){
      var panelToHide = $("settingsResetPanel");
      if(panelToHide) panelToHide.hidden = true;
      return;
    }
    if(closest("#settingsResetConfirm")){
      try{
        var who = "default";
        var meta = document.querySelector(".sb-foot .user-meta span");
        if(meta && meta.textContent.trim().charAt(0) === "@"){
          who = meta.textContent.trim().slice(1) || "default";
        }
        ["falcon-theme", "falcon-glass-value", "falcon-glass-mode",
         "falcon-language"].forEach(function(key){
          localStorage.removeItem(key);
        });
        var prefix = "falcon-pref:" + who + ":";
        Object.keys(localStorage).forEach(function(key){
          if(key.indexOf(prefix) === 0) localStorage.removeItem(key);
        });
      }catch(err){ /* reload still applies the defaults it can */ }
      window.location.reload();
      return;
    }
    if(closest("#openModelsFolderBtn")){
      var folderInput = $("modelsFolderInput");
      if(!folderInput || !folderInput.value.trim()){
        setStatus("modelsFolderStatus", "settings.modelsFolderUnavailable");
        if(window.__falconPageData) window.__falconPageData.storage();
        return;
      }
      var openBtn = $("openModelsFolderBtn");
      openBtn.disabled = true;
      var epOpen = S.epoch;
      FalconData.storage.openModelsFolder().then(function(res){
        if(epOpen !== S.epoch) return;
        openBtn.disabled = false;
        setStatus("modelsFolderStatus", "settings.modelsFolderOpened",
          { path: (res && res.path) || folderInput.value.trim() });
      }).catch(function(err){
        if(epOpen !== S.epoch) return;
        openBtn.disabled = false;
        setStatus("modelsFolderStatus", "settings.modelsFolderOpenFailed",
          { error: errText(err) });
      });
      return;
    }
    if(closest("#settingsCheckUpdatesBtn")){
      var updateBtn = $("settingsCheckUpdatesBtn");
      updateBtn.disabled = true;
      setStatus("settingsUpdateStatus", "settings.updateChecking");
      var epUpdate = S.epoch;
      FalconData.settings.checkForUpdates().then(function(res){
        if(epUpdate !== S.epoch) return;
        updateBtn.disabled = false;
        var current = res && (res.currentVersion || res.current_version);
        var latest = res && (res.latestVersion || res.latest_version);
        var available = res && (res.updateAvailable != null
          ? res.updateAvailable : res.update_available);
        if(available && latest){
          setStatus("settingsUpdateStatus", "settings.updateAvailable",
            { latest: latest, current: current || "-" });
        } else if(res && res.note && !latest){
          var noteEl = $("settingsUpdateStatus");
          statuses.settingsUpdateStatus = null;
          if(noteEl) noteEl.textContent = res.note;
        } else if(current){
          setStatus("settingsUpdateStatus", "settings.updateCurrent",
            { current: current });
        } else if(res && res.note){
          var statusEl = $("settingsUpdateStatus");
          statuses.settingsUpdateStatus = null;
          if(statusEl) statusEl.textContent = res.note;
        } else {
          setStatus("settingsUpdateStatus", "settings.updateCheckFailed",
            { error: tr("errors.backendNotConnected") });
        }
      }).catch(function(err){
        if(epUpdate !== S.epoch) return;
        updateBtn.disabled = false;
        setStatus("settingsUpdateStatus", "settings.updateCheckFailed",
          { error: errText(err) });
      });
      return;
    }
    if(closest("#accountPasswordBtn")){
      var currentField = $("accountCurrentPassword");
      var newField = $("accountNewPassword");
      var confirmField = $("accountConfirmPassword");
      var currentPw = currentField.value;
      var newPw = newField.value;
      function failPassword(key, field){
        setStatus("accountPasswordStatus", key);
        if(field) field.focus();
      }
      if(!currentPw){ failPassword("settings.passwordNeedCurrent", currentField); return; }
      if(newPw.length < 8){ failPassword("settings.passwordTooShort", newField); return; }
      if(newPw !== confirmField.value){
        failPassword("settings.passwordMismatch", confirmField);
        return;
      }
      if(newPw === currentPw){ failPassword("settings.passwordSame", newField); return; }
      var pwBtn = $("accountPasswordBtn");
      pwBtn.disabled = true;
      var epPw = S.epoch;
      FalconData.account.changePassword(currentPw, newPw).then(function(){
        if(epPw !== S.epoch) return;
        pwBtn.disabled = false;
        currentField.value = "";
        newField.value = "";
        confirmField.value = "";
        setStatus("accountPasswordStatus", "settings.passwordChanged");
        showToast(tr("settings.passwordChanged"), "", "check_circle");
      }).catch(function(err){
        if(epPw !== S.epoch) return;
        pwBtn.disabled = false;
        newField.value = "";
        confirmField.value = "";
        setStatus("accountPasswordStatus", "settings.passwordFailed",
          { error: errText(err) });
      });
      return;
    }

    /* Page loads: app.js shows the page first (bubble order on
       the nav item), this capture handler only schedules. */
    var nav = closest(".nav-item[data-page]");
    if(nav){
      var page = nav.getAttribute("data-page");
      setTimeout(function(){
        if(page === "conversations") loadConversations(false);
        else if(page === "projects") loadProjects(false);
        else if(page === "mcp") loadMcp(false);
      }, 0);
    }
  }, true);

  document.addEventListener("input", function(e){
    var t = e.target;
    if(t.id === "convSearch"){
      e.stopPropagation();
      var query = t.value.trim();
      if(searchTimer) clearTimeout(searchTimer);
      searchTimer = setTimeout(function(){
        S.convQuery = query;
        S.convPage = 1;
        if(!query){
          S.convSearchResults = null;
          setStatus("convSearchNote", null);
        }
        loadConversations(true);
      }, 300);
      return;
    }
    if(t.id === "projSearch"){
      e.stopPropagation();
      S.projQuery = t.value;
      renderProjects();
      return;
    }
    if(t.id === "mcpSearch"){
      e.stopPropagation();
      S.mcpQuery = t.value;
      renderMcp();
      return;
    }
    if(t.closest && t.closest("#mcpDrawer")) updateMcpPreview();
    if(t.id === "pullRepoInput" || t.id === "pullFileInput" ||
        t.id === "pullProjectorInput"){
      updatePullLines();
    }
  }, true);

  document.addEventListener("change", function(e){
    var t = e.target;
    if(t.id === "convSelectAll"){
      e.stopPropagation();
      var view = convView();
      var pageInfo = convPageItems(view);
      pageInfo.items.forEach(function(c){
        S.convSelected[c.id] = t.checked;
      });
      renderConversations();
      return;
    }
    if(t.classList && t.classList.contains("conv-chk")){
      var row = t.closest("tr");
      if(row) S.convSelected[row.getAttribute("data-conv-id")] = t.checked;
      setTimeout(function(){
        var v = convView();
        updateConvChrome(v, convPageItems(v));
      }, 0);
    }
  }, true);

  /* app.js repaints these containers on load, language switch
     and account clear. When the DOM no longer matches what this
     module rendered, refetch and render the real surface. */
  function domSignature(container, attr){
    if(!container) return "";
    var parts = [];
    container.querySelectorAll("[" + attr + "]").forEach(function(el){
      parts.push(el.getAttribute(attr));
    });
    return parts.join("|");
  }
  function watchContainer(id, page, attr, expected, load){
    var container = $(id);
    if(!container || !window.MutationObserver) return;
    var scheduled = false;
    var observer = new MutationObserver(function(){
      if(scheduled || !pageVisible(page)) return;
      if(domSignature(container, attr) === expected()) return;
      scheduled = true;
      setTimeout(function(){
        scheduled = false;
        if(pageVisible(page) && domSignature(container, attr) !== expected()){
          load(true);
        }
      }, 60);
    });
    observer.observe(container, { childList: true });
  }
  function init(){
    if(storedTheme() === "system") applySystemTheme(false);
    renderConversations();
    renderProjects();
    renderMcp();
    updateMcpPreview();
    updatePullLines();
    watchContainer("convTableBody", "conversations", "data-conv-id", function(){
      return convPageItems(convView()).items.map(function(c){ return c.id; }).join("|");
    }, loadConversations);
    watchContainer("projGrid", "projects", "data-proj-name", function(){
      return projView().map(function(p){ return p.name; }).join("|");
    }, loadProjects);
    watchContainer("mcpServerList", "mcp", "data-mcp-name", function(){
      return mcpView().map(function(s){ return s.name || s.id; }).join("|");
    }, loadMcp);
  }
  if(document.readyState === "loading"){
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }

  window.__falconV009 = {
    clear: function(){
      S.epoch++;
      S.conv = []; S.convSearchResults = null; S.convLoaded = false;
      S.convError = null; S.convPage = 1; S.convModel = "";
      S.convProject = ""; S.convQuery = ""; S.convSelected = {};
      S.proj = []; S.projLoaded = false; S.projError = null;
      S.projModel = ""; S.projQuery = "";
      S.mcp = []; S.mcpLoaded = false; S.mcpError = null;
      S.mcpTab = "all"; S.mcpQuery = "";
      S.pullCancelAsked = false;
      S.suggestionSizeGb = null;
      Object.keys(statuses).forEach(function(id){ setStatus(id, null); });
      ["convToolsPanel", "projCreatePanel", "settingsResetPanel",
       "mcpToolsPanel"].forEach(function(id){
        var el = $(id);
        if(el) el.hidden = true;
      });
      ["accountCurrentPassword", "accountNewPassword",
       "accountConfirmPassword", "convExportPath", "convTagsInput",
       "convProjectInput", "projNameInput", "projModelInput",
       "mcpNameInput", "mcpCommandInput", "pullRepoInput",
       "pullFileInput", "pullProjectorInput", "importPathInput",
       "importProjectorInput"].forEach(function(id){
        var el = $(id);
        if(el) el.value = "";
      });
      var argList = $("mcpArgList");
      if(argList) argList.innerHTML = "";
      var envList = $("mcpEnvList");
      if(envList) envList.innerHTML = "";
      var progressBar = $("pullProgressBar");
      if(progressBar) progressBar.hidden = true;
      var progressLine = $("pullProgressLine");
      if(progressLine) progressLine.textContent = "";
      setPullRunning(false);
      renderConversations();
      renderProjects();
      renderMcp();
      updateMcpPreview();
      updatePullLines();
    },
    refreshLabels: function(){
      renderConversations();
      renderProjects();
      renderMcp();
      updateMcpPreview();
      updatePullLines();
      Object.keys(statuses).forEach(function(id){
        var entry = statuses[id];
        if(entry) setStatus(id, entry.key, entry.params);
      });
    }
  };
})();
