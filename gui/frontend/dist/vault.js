/* FALCON password vault page.
   Talks only to FalconData.vault (Tauri commands vault_*). The
   list call returns metadata without passwords; a secret reaches
   this file only when the user presses Reveal or opens an entry
   to edit it, and revealed secrets are dropped on lock, on
   account switch and after 30 seconds on screen. Copy happens in
   Rust, so a copied secret never passes through here at all.
   Every state is honest: no backend means a not connected panel,
   a failed unlock gets one generic message, and nothing reports
   success the backend did not confirm. */
(function () {
  "use strict";

  var state = {
    view: "loading", /* loading | not-connected | setup | locked | unlocked */
    error: null,
    entries: [],
    query: "",
    revealed: {},
    revealTimers: {},
    autolockMinutes: null,
    editingId: null,
    deleting: null,
    epoch: 0,
    loadedOnce: false
  };

  function $(id) { return document.getElementById(id); }
  function tr(key, params) {
    return window.FalconI18n ? window.FalconI18n.t(key, params) : key;
  }
  function trPlural(key, count, params) {
    return window.FalconI18n ? window.FalconI18n.plural(key, count, params) : key;
  }
  function bdiText(tag, cls, text) {
    var n = document.createElement(tag);
    if (cls) n.className = cls;
    var b = document.createElement("bdi");
    b.textContent = text;
    n.appendChild(b);
    return n;
  }
  function vault() {
    return (window.FalconData && window.FalconData.vault) || null;
  }
  function pick(o, names) {
    if (!o) return null;
    for (var i = 0; i < names.length; i++) {
      if (o[names[i]] != null) return o[names[i]];
    }
    return null;
  }
  function errText(err) {
    return err && err.message ? err.message : String(err || tr("vault.unknownError"));
  }
  function icon(name, cls) {
    var s = document.createElement("span");
    s.className = "ms" + (cls ? " " + cls : "");
    s.setAttribute("aria-hidden", "true");
    s.textContent = name;
    return s;
  }
  function btn(label, iconName, cls) {
    var b = document.createElement("button");
    b.type = "button";
    b.className = cls || "btn sm";
    if (iconName) b.appendChild(icon(iconName, "sm"));
    if (label) b.appendChild(document.createTextNode(" " + label));
    return b;
  }
  function announce(msg) {
    var live = $("vaultLive");
    if (!live) return;
    live.textContent = "";
    setTimeout(function () { live.textContent = msg; }, 30);
  }
  function setChip(text, cls) {
    var chip = $("vaultStateChip");
    if (!chip) return;
    chip.textContent = text;
    chip.className = "chip" + (cls ? " " + cls : "");
    var lockBtn = $("vaultLockBtn");
    if (lockBtn) lockBtn.hidden = state.view !== "unlocked";
  }
  function errorBox(msg) {
    var box = document.createElement("div");
    box.className = "vault-error";
    box.setAttribute("role", "alert");
    box.appendChild(icon("error"));
    var span = document.createElement("span");
    span.textContent = msg;
    box.appendChild(span);
    return box;
  }
  function warnNote(msg) {
    var box = document.createElement("div");
    box.className = "warn-strip vault-note";
    box.appendChild(icon("warning"));
    var span = document.createElement("span");
    span.textContent = msg;
    box.appendChild(span);
    return box;
  }
  function clearSecrets() {
    Object.keys(state.revealTimers).forEach(function (id) {
      clearTimeout(state.revealTimers[id]);
    });
    state.revealTimers = {};
    state.revealed = {};
  }

  /* ---------- dialogs: focus trap, Escape, focus restore ---------- */
  var openDialogEl = null;
  var dialogOpener = null;
  function focusables(root) {
    return Array.prototype.slice.call(root.querySelectorAll(
      "button:not([disabled]), input:not([disabled]), select:not([disabled]), " +
      "textarea:not([disabled]), [href], [tabindex]:not([tabindex='-1'])"
    )).filter(function (el) { return el.offsetParent !== null || el === document.activeElement; });
  }
  function openDialog(id, opener, focusId) {
    var dlg = $(id);
    if (!dlg) return;
    dialogOpener = opener || document.activeElement;
    openDialogEl = dlg;
    dlg.classList.add("open");
    var target = (focusId && $(focusId)) || focusables(dlg)[0];
    if (target) target.focus();
  }
  function closeDialog(dlg) {
    dlg = dlg || openDialogEl;
    if (!dlg) return;
    dlg.classList.remove("open");
    if (openDialogEl === dlg) openDialogEl = null;
    if (dialogOpener && document.body.contains(dialogOpener)) dialogOpener.focus();
    dialogOpener = null;
  }
  document.addEventListener("keydown", function (e) {
    if (!openDialogEl) return;
    if (e.key === "Escape") { e.preventDefault(); closeDialog(); return; }
    if (e.key !== "Tab") return;
    var items = focusables(openDialogEl);
    if (!items.length) return;
    var first = items[0], last = items[items.length - 1];
    if (e.shiftKey && document.activeElement === first) {
      e.preventDefault(); last.focus();
    } else if (!e.shiftKey && document.activeElement === last) {
      e.preventDefault(); first.focus();
    }
  });
  ["vaultEntryDialog", "vaultDeleteDialog", "vaultExportDialog"].forEach(function (id) {
    var dlg = $(id);
    if (!dlg) return;
    dlg.addEventListener("click", function (e) {
      if (e.target === dlg) closeDialog(dlg);
      if (e.target.closest && e.target.closest("[data-vault-close]")) closeDialog(dlg);
    });
  });

  /* ---------- status and views ---------- */
  function normalizeStatus(res) {
    if (!res || res.connected === false) return "not-connected";
    var s = String(pick(res, ["state", "status"]) || "").toLowerCase();
    if (s === "none" || s === "no-vault" || s === "missing" || s === "setup") return "setup";
    if (s === "locked") return "locked";
    if (s === "unlocked" || s === "open") return "unlocked";
    var exists = pick(res, ["exists", "has_vault", "hasVault", "created"]);
    if (exists === false) return "setup";
    var locked = pick(res, ["locked", "is_locked", "isLocked"]);
    if (locked === true) return "locked";
    if (locked === false) return "unlocked";
    var unlocked = pick(res, ["unlocked", "is_unlocked", "isUnlocked"]);
    if (unlocked === true) return "unlocked";
    if (unlocked === false && exists) return "locked";
    return "not-connected";
  }
  function loadStatus() {
    var body = $("vaultBody");
    if (!body) return;
    var v = vault();
    if (!v || typeof v.status !== "function") {
      state.view = "not-connected";
      state.error = tr("vault.commandsUnavailable");
      render();
      return;
    }
    var ep = state.epoch;
    v.status().then(function (res) {
      if (ep !== state.epoch) return;
      state.loadedOnce = true;
      state.autolockMinutes = pick(res, ["autolock_minutes", "autolockMinutes", "auto_lock_minutes"]);
      var view = normalizeStatus(res);
      if (view !== "unlocked") { clearSecrets(); state.entries = []; }
      state.view = view;
      state.error = view === "not-connected"
        ? ((res && res.error) || tr("errors.backendNotConnected"))
        : null;
      render();
      if (view === "unlocked") loadList();
    }).catch(function (err) {
      if (ep !== state.epoch) return;
      state.loadedOnce = true;
      state.view = "not-connected";
      state.error = errText(err);
      render();
    });
  }
  function loadList() {
    var v = vault();
    if (!v) return;
    var ep = state.epoch;
    v.list().then(function (res) {
      if (ep !== state.epoch) return;
      var list = Array.isArray(res) ? res : (res && res.entries) || [];
      state.entries = list;
      state.error = null;
      if (state.view === "unlocked") render();
    }).catch(function (err) {
      if (ep !== state.epoch) return;
      /* A list failure after unlock usually means the vault
         auto-locked in the backend. Re-check status so the page
         shows the real state instead of a stale list. */
      state.error = tr("vault.couldNotLoadEntries", { error: errText(err) });
      loadStatus();
    });
  }

  function field(labelText, input, hint) {
    var wrap = document.createElement("div");
    wrap.className = "vault-field";
    var label = document.createElement("label");
    label.textContent = labelText;
    if (input.id) label.setAttribute("for", input.id);
    wrap.appendChild(label);
    wrap.appendChild(input);
    if (hint) {
      var h = document.createElement("div");
      h.className = "hint";
      h.textContent = hint;
      wrap.appendChild(h);
    }
    return wrap;
  }
  function glassInput(id, type, autocomplete) {
    var wrap = document.createElement("div");
    wrap.className = "glass-input";
    var input = document.createElement("input");
    input.id = id;
    input.type = type || "text";
    if (autocomplete) input.setAttribute("autocomplete", autocomplete);
    wrap.appendChild(input);
    return { wrap: wrap, input: input };
  }
  function panel(title, sub, iconName) {
    var card = document.createElement("div");
    card.className = "glass-sm card vault-panel";
    var top = document.createElement("div");
    top.className = "top";
    var ico = document.createElement("div");
    ico.className = "icobox";
    ico.appendChild(icon(iconName || "lock"));
    var head = document.createElement("div");
    head.style.flex = "1";
    var h = document.createElement("h3");
    h.textContent = title;
    head.appendChild(h);
    if (sub) {
      var p = document.createElement("p");
      p.className = "sub";
      p.textContent = sub;
      head.appendChild(p);
    }
    top.appendChild(ico);
    top.appendChild(head);
    card.appendChild(top);
    return card;
  }

  function renderNotConnected(body) {
    setChip(tr("common.notConnected"), "amber");
    var card = panel(tr("vault.unavailableTitle"), tr("vault.unavailableSub"), "lock");
    if (state.error) card.appendChild(errorBox(state.error));
    var row = document.createElement("div");
    row.className = "row mt";
    var retry = btn(tr("common.retry"), "refresh", "btn");
    retry.addEventListener("click", loadStatus);
    row.appendChild(retry);
    card.appendChild(row);
    body.appendChild(card);
  }

  function renderSetup(body) {
    setChip(tr("vault.noVaultYet"));
    var card = panel(tr("vault.createTitle"), tr("vault.createSub"), "vpn_key");
    card.appendChild(warnNote(tr("vault.noRecoveryWarn")));
    var form = document.createElement("form");
    form.setAttribute("novalidate", "");
    var pass = glassInput("vaultSetupPass", "password", "new-password");
    var confirm = glassInput("vaultSetupConfirm", "password", "new-password");
    form.appendChild(field(tr("vault.passphrase"), pass.wrap, tr("vault.passphraseHint")));
    form.appendChild(field(tr("vault.repeatPassphrase"), confirm.wrap));
    var ackWrap = document.createElement("div");
    ackWrap.className = "vault-field";
    var ackLabel = document.createElement("label");
    ackLabel.className = "chk";
    var ack = document.createElement("input");
    ack.type = "checkbox";
    ack.id = "vaultSetupAck";
    ackLabel.appendChild(ack);
    ackLabel.appendChild(document.createTextNode(tr("vault.ackNoRecovery")));
    ackWrap.appendChild(ackLabel);
    form.appendChild(ackWrap);
    var errSlot = document.createElement("div");
    form.appendChild(errSlot);
    var row = document.createElement("div");
    row.className = "row mt";
    var submit = btn(tr("vault.createVault"), "lock", "btn primary");
    submit.type = "submit";
    row.appendChild(submit);
    form.appendChild(row);
    form.addEventListener("submit", function (e) {
      e.preventDefault();
      errSlot.innerHTML = "";
      if (pass.input.value.length < 8) {
        errSlot.appendChild(errorBox(tr("vault.passphraseAtLeast8")));
        pass.input.focus();
        return;
      }
      if (pass.input.value !== confirm.input.value) {
        errSlot.appendChild(errorBox(tr("vault.passphrasesDontMatch")));
        confirm.input.focus();
        return;
      }
      if (!ack.checked) {
        errSlot.appendChild(errorBox(tr("vault.confirmNoRecovery")));
        ack.focus();
        return;
      }
      submit.disabled = true;
      submit.textContent = tr("vault.creating");
      var ep = state.epoch;
      vault().setup(pass.input.value).then(function () {
        if (ep !== state.epoch) return;
        pass.input.value = ""; confirm.input.value = "";
        announce(tr("vault.createdUnlocked"));
        loadStatus();
      }).catch(function (err) {
        if (ep !== state.epoch) return;
        submit.disabled = false;
        submit.textContent = tr("vault.createVault");
        errSlot.appendChild(errorBox(tr("vault.couldNotCreate", { error: errText(err) })));
      });
    });
    card.appendChild(form);
    body.appendChild(card);
  }

  function renderLocked(body) {
    setChip(tr("vault.lockedChip"));
    var card = panel(tr("vault.lockedTitle"), tr("vault.lockedSub"), "lock");
    var form = document.createElement("form");
    form.setAttribute("novalidate", "");
    var pass = glassInput("vaultUnlockPass", "password", "current-password");
    form.appendChild(field(tr("vault.passphrase"), pass.wrap));
    var errSlot = document.createElement("div");
    form.appendChild(errSlot);
    var row = document.createElement("div");
    row.className = "row mt";
    var submit = btn(tr("common.unlock"), "lock_open", "btn primary");
    submit.type = "submit";
    row.appendChild(submit);
    form.appendChild(row);
    form.addEventListener("submit", function (e) {
      e.preventDefault();
      errSlot.innerHTML = "";
      if (!pass.input.value) {
        errSlot.appendChild(errorBox(tr("vault.enterPassphrase")));
        pass.input.focus();
        return;
      }
      submit.disabled = true;
      submit.textContent = tr("vault.unlocking");
      var ep = state.epoch;
      vault().unlock(pass.input.value).then(function () {
        if (ep !== state.epoch) return;
        pass.input.value = "";
        announce(tr("vault.unlockedAnnounce"));
        loadStatus();
      }).catch(function (err) {
        if (ep !== state.epoch) return;
        submit.disabled = false;
        submit.textContent = tr("common.unlock");
        pass.input.value = "";
        /* One generic message: never say which part was wrong. */
        var msg = /not connected|unavailable/i.test(errText(err))
          ? tr("vault.couldNotReach", { error: errText(err) })
          : tr("vault.couldNotUnlock");
        errSlot.appendChild(errorBox(msg));
        pass.input.focus();
      });
    });
    card.appendChild(form);
    body.appendChild(card);
  }

  /* ---------- unlocked ---------- */
  function entryTags(entry) {
    if (Array.isArray(entry.tags)) return entry.tags;
    if (typeof entry.tags === "string" && entry.tags) {
      return entry.tags.split(",").map(function (t) { return t.trim(); }).filter(Boolean);
    }
    return [];
  }
  function matchesQuery(entry, q) {
    if (!q) return true;
    var hay = [entry.title, entry.username, entry.url]
      .concat(entryTags(entry)).join(" ").toLowerCase();
    return hay.indexOf(q) !== -1;
  }
  function secretText(res) {
    if (typeof res === "string") return res;
    return pick(res, ["password", "secret", "value"]) || "";
  }

  function entryCard(entry) {
    var card = document.createElement("div");
    card.className = "glass-sm card vault-entry";
    var top = document.createElement("div");
    top.className = "top";
    var ico = document.createElement("div");
    ico.className = "icobox";
    ico.appendChild(icon("vpn_key"));
    var head = document.createElement("div");
    head.style.flex = "1";
    head.style.minWidth = "0";
    head.appendChild(bdiText("b", null, entry.title || tr("vault.untitledEntry")));
    if (entry.username) head.appendChild(bdiText("div", "meta", entry.username));
    if (entry.url) head.appendChild(bdiText("div", "meta vault-url", entry.url));
    top.appendChild(ico);
    top.appendChild(head);
    card.appendChild(top);

    var tags = entryTags(entry);
    if (tags.length) {
      var tagRow = document.createElement("div");
      tagRow.className = "vault-tags";
      tags.forEach(function (t) {
        tagRow.appendChild(bdiText("span", "chip", t));
      });
      card.appendChild(tagRow);
    }
    if (entry.notes) card.appendChild(bdiText("p", "sub", entry.notes));

    var secretSlot = document.createElement("div");
    card.appendChild(secretSlot);
    function renderSecret() {
      secretSlot.innerHTML = "";
      var secret = state.revealed[entry.id];
      if (secret == null) return;
      var box = document.createElement("div");
      box.className = "keybox vault-secret";
      var code = document.createElement("code");
      var codeBdi = document.createElement("bdi");
      codeBdi.textContent = secret;
      code.appendChild(codeBdi);
      box.appendChild(code);
      secretSlot.appendChild(box);
      var hint = document.createElement("div");
      hint.className = "meta";
      hint.textContent = tr("vault.shownSeconds");
      secretSlot.appendChild(hint);
    }
    renderSecret();

    var actions = document.createElement("div");
    actions.className = "vault-actions";
    var revealBtn = btn(state.revealed[entry.id] != null ? tr("common.hide") : tr("vault.reveal"),
      state.revealed[entry.id] != null ? "visibility_off" : "visibility");
    revealBtn.setAttribute("aria-pressed", state.revealed[entry.id] != null ? "true" : "false");
    revealBtn.addEventListener("click", function () {
      if (state.revealed[entry.id] != null) {
        delete state.revealed[entry.id];
        clearTimeout(state.revealTimers[entry.id]);
        render();
        return;
      }
      revealBtn.disabled = true;
      var ep = state.epoch;
      vault().reveal(entry.id).then(function (res) {
        if (ep !== state.epoch) return;
        state.revealed[entry.id] = secretText(res);
        clearTimeout(state.revealTimers[entry.id]);
        state.revealTimers[entry.id] = setTimeout(function () {
          delete state.revealed[entry.id];
          if (state.view === "unlocked") render();
        }, 30000);
        announce(tr("vault.passwordShown", { title: entry.title || tr("vault.entryFallback") }));
        render();
      }).catch(function (err) {
        if (ep !== state.epoch) return;
        revealBtn.disabled = false;
        announce(tr("vault.couldNotReveal", { error: errText(err) }));
        showInlineError(errText(err));
      });
    });
    actions.appendChild(revealBtn);

    var copyBtn = btn(tr("common.copy"), "content_copy");
    copyBtn.addEventListener("click", function () {
      copyBtn.disabled = true;
      var ep = state.epoch;
      vault().copy(entry.id).then(function (res) {
        if (ep !== state.epoch) return;
        copyBtn.disabled = false;
        var secs = pick(res, ["cleared_after_secs", "clearedAfterSecs", "clear_after_secs", "clearAfterSecs"]);
        announce(secs
          ? trPlural("vault.copiedClearsAfter", secs)
          : tr("vault.copiedClearsShortly"));
      }).catch(function (err) {
        if (ep !== state.epoch) return;
        copyBtn.disabled = false;
        announce(tr("vault.copyFailed", { error: errText(err) }));
        showInlineError(tr("vault.copyFailed", { error: errText(err) }));
      });
    });
    actions.appendChild(copyBtn);

    var editBtn = btn(tr("common.edit"), "edit");
    editBtn.addEventListener("click", function () { openEntryDialog(entry, editBtn); });
    actions.appendChild(editBtn);

    var sp = document.createElement("span");
    sp.className = "sp";
    actions.appendChild(sp);

    var delBtn = btn(tr("common.delete"), "delete", "btn sm danger");
    delBtn.addEventListener("click", function () {
      state.deleting = entry;
      var msg = $("vaultDeleteMsg");
      if (msg) {
        msg.textContent = tr("vaultDialog.deleteNamed",
          { title: entry.title || tr("vaultDialog.thisEntry") });
      }
      var err = $("vaultDeleteError");
      if (err) err.innerHTML = "";
      openDialog("vaultDeleteDialog", delBtn, "vaultDeleteCancel");
    });
    actions.appendChild(delBtn);
    card.appendChild(actions);
    return card;
  }

  function showInlineError(msg) {
    var slot = $("vaultInlineError");
    if (!slot) return;
    slot.innerHTML = "";
    slot.appendChild(errorBox(msg));
  }

  function renderUnlocked(body) {
    setChip(tr("vault.unlockedChip"), "green");
    var toolbar = document.createElement("div");
    toolbar.className = "vault-toolbar";
    var searchWrap = document.createElement("div");
    searchWrap.className = "input glass-input";
    searchWrap.appendChild(icon("search"));
    var search = document.createElement("input");
    search.type = "search";
    search.id = "vaultSearch";
    search.placeholder = tr("vault.searchPlaceholder");
    search.setAttribute("aria-label", tr("vault.searchLabel"));
    search.value = state.query;
    search.addEventListener("input", function () {
      state.query = search.value;
      renderEntries();
    });
    searchWrap.appendChild(search);
    toolbar.appendChild(searchWrap);
    var addBtn = btn(tr("vaultDialog.addEntry"), "add", "btn primary");
    addBtn.addEventListener("click", function () { openEntryDialog(null, addBtn); });
    toolbar.appendChild(addBtn);
    var lockBtn = btn(tr("vault.lockNow"), "lock", "btn");
    lockBtn.addEventListener("click", doLock);
    toolbar.appendChild(lockBtn);
    body.appendChild(toolbar);

    var errSlot = document.createElement("div");
    errSlot.id = "vaultInlineError";
    body.appendChild(errSlot);
    if (state.error) errSlot.appendChild(errorBox(state.error));

    var grid = document.createElement("div");
    grid.className = "vault-grid";
    grid.id = "vaultGrid";
    body.appendChild(grid);
    renderEntries();

    var settings = document.createElement("div");
    settings.className = "vault-settings";
    settings.appendChild(generatorCard());
    settings.appendChild(autolockCard());
    settings.appendChild(changePassphraseCard());
    settings.appendChild(importExportCard());
    body.appendChild(settings);
  }

  function renderEntries() {
    var grid = $("vaultGrid");
    if (!grid) return;
    grid.innerHTML = "";
    var q = state.query.trim().toLowerCase();
    var list = state.entries.filter(function (e) { return matchesQuery(e, q); });
    if (!list.length) {
      var empty = document.createElement("div");
      empty.className = "glass-sm card vault-empty";
      var p = document.createElement("p");
      p.className = "sub";
      p.style.margin = "0";
      p.textContent = state.entries.length
        ? tr("vault.noMatch")
        : tr("vault.noEntries");
      empty.appendChild(p);
      grid.appendChild(empty);
      return;
    }
    list.forEach(function (entry) { grid.appendChild(entryCard(entry)); });
  }

  function generatorOptions(prefix) {
    var length = parseInt(($(prefix + "Length") || {}).value, 10) || 20;
    return {
      length: length,
      lowercase: !!($(prefix + "Lower") || {}).checked,
      uppercase: !!($(prefix + "Upper") || {}).checked,
      digits: !!($(prefix + "Digits") || {}).checked,
      symbols: !!($(prefix + "Symbols") || {}).checked
    };
  }
  function checkRow(id, label, checked) {
    var wrap = document.createElement("label");
    wrap.className = "chk";
    var box = document.createElement("input");
    box.type = "checkbox";
    box.id = id;
    box.checked = !!checked;
    wrap.appendChild(box);
    wrap.appendChild(document.createTextNode(" " + label));
    return wrap;
  }
  function generatorCard() {
    var card = panel(tr("vault.generatorTitle"), tr("vault.generatorSub"), "refresh");
    card.classList.remove("vault-panel");
    var lenField = document.createElement("div");
    lenField.className = "vault-field";
    var lenLabel = document.createElement("label");
    lenLabel.setAttribute("for", "vaultGenLength");
    lenLabel.textContent = tr("vault.length");
    lenField.appendChild(lenLabel);
    var rangeRow = document.createElement("div");
    rangeRow.className = "vault-range-row";
    var range = document.createElement("input");
    range.type = "range";
    range.id = "vaultGenLength";
    range.min = "8"; range.max = "64"; range.value = "20";
    var lenVal = document.createElement("span");
    lenVal.className = "mono";
    lenVal.textContent = trPlural("vault.characters", 20);
    range.addEventListener("input", function () {
      lenVal.textContent = trPlural("vault.characters", parseInt(range.value, 10));
    });
    rangeRow.appendChild(range);
    rangeRow.appendChild(lenVal);
    lenField.appendChild(rangeRow);
    card.appendChild(lenField);
    var checks = document.createElement("div");
    checks.className = "vault-checks";
    checks.appendChild(checkRow("vaultGenLower", tr("vault.lowercase"), true));
    checks.appendChild(checkRow("vaultGenUpper", tr("vault.uppercase"), true));
    checks.appendChild(checkRow("vaultGenDigits", tr("vault.digits"), true));
    checks.appendChild(checkRow("vaultGenSymbols", tr("vault.symbols"), true));
    card.appendChild(checks);
    var outSlot = document.createElement("div");
    card.appendChild(outSlot);
    var row = document.createElement("div");
    row.className = "row mt";
    var genBtn = btn(tr("vault.generate"), "refresh", "btn primary");
    genBtn.addEventListener("click", function () {
      var opts = generatorOptions("vaultGen");
      if (!opts.lowercase && !opts.uppercase && !opts.digits && !opts.symbols) {
        outSlot.innerHTML = "";
        outSlot.appendChild(errorBox(tr("vault.pickCharType")));
        return;
      }
      genBtn.disabled = true;
      var ep = state.epoch;
      vault().generate(opts).then(function (res) {
        if (ep !== state.epoch) return;
        genBtn.disabled = false;
        var secret = secretText(res);
        outSlot.innerHTML = "";
        if (!secret) {
          outSlot.appendChild(errorBox(tr("vault.generatorEmpty")));
          return;
        }
        var out = document.createElement("div");
        out.className = "keybox vault-gen-out";
        var code = document.createElement("code");
        var genBdi = document.createElement("bdi");
        genBdi.textContent = secret;
        code.appendChild(genBdi);
        out.appendChild(code);
        var copyGen = btn(tr("common.copy"), "content_copy", "btn sm");
        copyGen.addEventListener("click", function () {
          if (navigator.clipboard && navigator.clipboard.writeText) {
            navigator.clipboard.writeText(secret).then(function () {
              announce(tr("vault.generatedCopied"));
            }, function () {
              announce(tr("vault.copyManual"));
            });
          } else {
            announce(tr("vault.copyUnavailable"));
          }
        });
        out.appendChild(copyGen);
        outSlot.appendChild(out);
        var useRow = document.createElement("div");
        useRow.className = "row mt";
        var useBtn = btn(tr("vault.useInNewEntry"), "add", "btn sm");
        useBtn.addEventListener("click", function () {
          openEntryDialog(null, useBtn, secret);
        });
        useRow.appendChild(useBtn);
        outSlot.appendChild(useRow);
        announce(tr("vault.generatedAnnounce"));
      }).catch(function (err) {
        if (ep !== state.epoch) return;
        genBtn.disabled = false;
        outSlot.innerHTML = "";
        outSlot.appendChild(errorBox(tr("vault.couldNotGenerate", { error: errText(err) })));
      });
    });
    row.appendChild(genBtn);
    card.appendChild(row);
    return card;
  }

  function autolockCard() {
    var card = panel(tr("vault.autolockTitle"), tr("vault.autolockSub"), "lock");
    card.classList.remove("vault-panel");
    var select = document.createElement("select");
    select.className = "field";
    select.id = "vaultAutolock";
    [1, 5, 10, 15, 30, 60, 0].forEach(function (minutes) {
      var opt = document.createElement("option");
      opt.value = String(minutes);
      opt.textContent = minutes === 0 ? tr("vault.never")
        : minutes === 60 ? tr("vault.afterHour")
        : trPlural("vault.afterMinutes", minutes);
      select.appendChild(opt);
    });
    if (state.autolockMinutes != null) select.value = String(state.autolockMinutes);
    else select.value = "5";
    card.appendChild(field(tr("vault.lockWhenIdle"), select,
      state.autolockMinutes == null ? tr("vault.autolockUnknownHint") : null));
    var errSlot = document.createElement("div");
    card.appendChild(errSlot);
    var row = document.createElement("div");
    row.className = "row mt";
    var save = btn(tr("vault.saveAutolock"), "check", "btn");
    save.addEventListener("click", function () {
      var minutes = parseInt(select.value, 10);
      save.disabled = true;
      var ep = state.epoch;
      vault().setAutolock(minutes).then(function () {
        if (ep !== state.epoch) return;
        save.disabled = false;
        state.autolockMinutes = minutes;
        errSlot.innerHTML = "";
        announce(minutes === 0
          ? tr("vault.autolockOff")
          : trPlural("vault.autolockAfter", minutes));
      }).catch(function (err) {
        if (ep !== state.epoch) return;
        save.disabled = false;
        errSlot.innerHTML = "";
        errSlot.appendChild(errorBox(tr("vault.couldNotSaveAutolock", { error: errText(err) })));
        if (state.autolockMinutes != null) select.value = String(state.autolockMinutes);
      });
    });
    row.appendChild(save);
    card.appendChild(row);
    return card;
  }

  function downloadText(filename, text) {
    var blob = new Blob([text], { type: "text/plain;charset=utf-8" });
    var url = URL.createObjectURL(blob);
    var a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(function () { URL.revokeObjectURL(url); }, 4000);
  }
  function handleExportResult(res, format) {
    var data = typeof res === "string" ? res : pick(res, ["data", "content", "csv", "text"]);
    var path = pick(res, ["path", "file", "saved_to", "savedTo"]);
    if (data) {
      downloadText(format === "csv" ? "falcon-vault-export.csv" : "falcon-vault-export.txt", data);
      announce(format === "csv" ? tr("vault.csvDownloaded") : tr("vault.encryptedDownloaded"));
      return true;
    }
    if (path) {
      announce(tr("vault.exportSavedTo", { path: path }));
      return true;
    }
    announce(tr("vault.exportNoFile"));
    return false;
  }
  function runExport(format, errSlot, done) {
    var ep = state.epoch;
    vault().exportVault({
      format: format,
      plaintextConfirmed: format === "csv"
    }).then(function (res) {
      if (ep !== state.epoch) return;
      handleExportResult(res, format);
      if (done) done(true);
    }).catch(function (err) {
      if (ep !== state.epoch) return;
      if (errSlot) {
        errSlot.innerHTML = "";
        errSlot.appendChild(errorBox(tr("vault.exportFailed", { error: errText(err) })));
      }
      announce(tr("vault.exportFailed", { error: errText(err) }));
      if (done) done(false);
    });
  }

  function changePassphraseCard() {
    var card = panel(tr("vault.changePassTitle"), tr("vault.changePassSub"), "vpn_key");
    card.classList.remove("vault-panel");
    var oldPass = glassInput("vaultOldPass", "password", "current-password");
    var newPass = glassInput("vaultNewPass", "password", "new-password");
    var confirmPass = glassInput("vaultConfirmPass", "password", "new-password");
    card.appendChild(field(tr("vault.currentPass"), oldPass.wrap, null));
    card.appendChild(field(tr("vault.newPass"), newPass.wrap, null));
    card.appendChild(field(tr("vault.confirmNewPass"), confirmPass.wrap, null));
    var errSlot = document.createElement("div");
    card.appendChild(errSlot);
    var row = document.createElement("div");
    row.className = "row mt";
    var save = btn(tr("vault.changePass"), "vpn_key", "btn");
    save.addEventListener("click", function () {
      errSlot.innerHTML = "";
      if (newPass.input.value !== confirmPass.input.value) {
        errSlot.appendChild(errorBox(tr("vault.passMismatch")));
        return;
      }
      save.disabled = true;
      var ep = state.epoch;
      vault().changePassphrase(oldPass.input.value, newPass.input.value).then(function () {
        if (ep !== state.epoch) return;
        oldPass.input.value = ""; newPass.input.value = ""; confirmPass.input.value = "";
        announce(tr("vault.passChanged"));
        loadStatus();
      }).catch(function (err) {
        if (ep !== state.epoch) return;
        save.disabled = false;
        errSlot.appendChild(errorBox(tr("vault.passChangeFailed", { error: errText(err) })));
      });
    });
    row.appendChild(save);
    card.appendChild(row);
    return card;
  }

  function importExportCard() {
    var card = panel(tr("vault.importExportTitle"), tr("vault.importExportSub"), "download");
    card.classList.remove("vault-panel");
    var errSlot = document.createElement("div");
    var row = document.createElement("div");
    row.className = "row mt";
    var encBtn = btn(tr("vault.exportEncrypted"), "download", "btn");
    encBtn.addEventListener("click", function () {
      encBtn.disabled = true;
      runExport("encrypted", errSlot, function () { encBtn.disabled = false; });
    });
    row.appendChild(encBtn);
    var csvBtn = btn(tr("vault.exportCsv"), "warning", "btn danger");
    csvBtn.addEventListener("click", function () {
      var input = $("vaultExportConfirm");
      if (input) input.value = "";
      var ok = $("vaultExportOk");
      if (ok) ok.disabled = true;
      var err = $("vaultExportError");
      if (err) err.innerHTML = "";
      openDialog("vaultExportDialog", csvBtn, "vaultExportConfirm");
    });
    row.appendChild(csvBtn);
    card.appendChild(row);

    var importField = document.createElement("div");
    importField.className = "vault-field";
    var importLabel = document.createElement("label");
    importLabel.setAttribute("for", "vaultImportFile");
    importLabel.textContent = tr("vault.importFromFile");
    importField.appendChild(importLabel);
    var fileRow = document.createElement("div");
    fileRow.className = "vault-file-row";
    var file = document.createElement("input");
    file.type = "file";
    file.id = "vaultImportFile";
    file.accept = ".csv,.txt,.json,.falcon-vault";
    fileRow.appendChild(file);
    var format = document.createElement("select");
    format.className = "field";
    format.id = "vaultImportFormat";
    format.setAttribute("aria-label", tr("vault.importFormatLabel"));
    [["auto", "vault.detectFormat"], ["encrypted", "vault.encryptedVault"], ["csv", "vault.csvPlaintext"]]
      .forEach(function (pair) {
        var opt = document.createElement("option");
        opt.value = pair[0];
        opt.textContent = tr(pair[1]);
        format.appendChild(opt);
      });
    fileRow.appendChild(format);
    var importBtn = btn(tr("vault.import"), "upload_file", "btn");
    fileRow.appendChild(importBtn);
    importField.appendChild(fileRow);
    var hint = document.createElement("div");
    hint.className = "hint";
    hint.textContent = tr("vault.importHint");
    importField.appendChild(hint);
    card.appendChild(importField);
    card.appendChild(errSlot);
    var resultSlot = document.createElement("div");
    card.appendChild(resultSlot);

    importBtn.addEventListener("click", function () {
      errSlot.innerHTML = "";
      resultSlot.innerHTML = "";
      if (!file.files || !file.files.length) {
        errSlot.appendChild(errorBox(tr("vault.chooseFileFirst")));
        file.focus();
        return;
      }
      var chosen = file.files[0];
      importBtn.disabled = true;
      var ep = state.epoch;
      var readText = typeof chosen.text === "function"
        ? chosen.text()
        : new Promise(function (resolve, reject) {
            var reader = new FileReader();
            reader.onload = function () { resolve(String(reader.result || "")); };
            reader.onerror = function () { reject(new Error(tr("vault.couldNotReadFile"))); };
            reader.readAsText(chosen);
          });
      readText.then(function (text) {
        if (ep !== state.epoch) return null;
        return vault().importVault({
          format: format.value,
          data: text,
          filename: chosen.name
        });
      }).then(function (res) {
        if (ep !== state.epoch || res === null) return;
        importBtn.disabled = false;
        var imported = pick(res, ["imported", "added", "count"]);
        var skipped = pick(res, ["skipped"]);
        var conflicts = (res && res.conflicts) || [];
        var parts = [];
        if (imported != null) parts.push(trPlural("vault.importedCount", imported));
        if (skipped != null) parts.push(trPlural("vault.skippedCount", skipped));
        if (conflicts.length) parts.push(trPlural("vault.conflictsCount", conflicts.length));
        announce(parts.length
          ? tr("vault.importFinishedParts", { parts: parts.join(", ") })
          : tr("vault.importFinished"));
        if (conflicts.length) {
          var box = document.createElement("div");
          box.className = "warn-strip vault-note";
          box.appendChild(icon("warning"));
          var span = document.createElement("span");
          span.textContent = tr("vault.conflictsKept", { names: conflicts.map(function (c) {
            return typeof c === "string" ? c : (c.title || c.id || tr("vault.entryFallback"));
          }).join(", ") });
          box.appendChild(span);
          resultSlot.appendChild(box);
        }
        file.value = "";
        loadList();
      }).catch(function (err) {
        if (ep !== state.epoch) return;
        importBtn.disabled = false;
        errSlot.appendChild(errorBox(tr("vault.importFailed", { error: errText(err) })));
      });
    });
    return card;
  }

  function doLock() {
    var v = vault();
    if (!v) return;
    var ep = state.epoch;
    v.lock().then(function () {
      if (ep !== state.epoch) return;
      clearSecrets();
      state.entries = [];
      state.query = "";
      state.view = "locked";
      state.error = null;
      announce(tr("vault.lockedAnnounce"));
      render();
    }).catch(function (err) {
      if (ep !== state.epoch) return;
      announce(tr("vault.lockFailed", { error: errText(err) }));
      showInlineError(tr("vault.lockFailedStillUnlocked", { error: errText(err) }));
    });
  }

  /* ---------- entry dialog ---------- */
  function openEntryDialog(entry, opener, presetPassword) {
    state.editingId = entry ? entry.id : null;
    var title = $("vaultEntryDialogTitle");
    if (title) title.textContent = entry ? tr("vaultDialog.editEntry") : tr("vaultDialog.addEntry");
    var err = $("vaultEntryError");
    if (err) err.innerHTML = "";
    $("vaultEntryTitle").value = entry ? (entry.title || "") : "";
    $("vaultEntryUsername").value = entry ? (entry.username || "") : "";
    $("vaultEntryUrl").value = entry ? (entry.url || "") : "";
    $("vaultEntryNotes").value = entry ? (entry.notes || "") : "";
    $("vaultEntryTags").value = entry ? entryTags(entry).join(", ") : "";
    var pass = $("vaultEntryPassword");
    pass.type = "password";
    pass.value = presetPassword || "";
    var save = $("vaultEntrySave");
    save.disabled = false;
    save.textContent = entry ? tr("vault.saveChanges") : tr("vaultDialog.addEntry");
    openDialog("vaultEntryDialog", opener, "vaultEntryTitle");
    if (entry) {
      /* Fill the current password from an explicit reveal so an
         edit can never silently blank it. If the reveal fails,
         saving stays disabled rather than guessing. */
      save.disabled = true;
      var ep = state.epoch;
      vault().reveal(entry.id).then(function (res) {
        if (ep !== state.epoch) return;
        pass.value = secretText(res);
        save.disabled = false;
      }).catch(function (err2) {
        if (ep !== state.epoch) return;
        if (err) {
          err.innerHTML = "";
          err.appendChild(errorBox(
            tr("vault.couldNotLoadCurrent", { error: errText(err2) })));
        }
      });
    }
  }
  function wireEntryDialog() {
    var save = $("vaultEntrySave");
    if (!save) return;
    var showBtn = $("vaultEntryShow");
    if (showBtn) {
      showBtn.addEventListener("click", function () {
        var pass = $("vaultEntryPassword");
        var showing = pass.type === "text";
        pass.type = showing ? "password" : "text";
        showBtn.setAttribute("aria-pressed", showing ? "false" : "true");
        showBtn.setAttribute("aria-label",
          showing ? tr("vaultDialog.showPassword") : tr("vaultDialog.hidePassword"));
      });
    }
    var genBtn = $("vaultEntryGenerate");
    if (genBtn) {
      genBtn.addEventListener("click", function () {
        genBtn.disabled = true;
        var ep = state.epoch;
        vault().generate({
          length: 20, lowercase: true, uppercase: true, digits: true, symbols: true
        }).then(function (res) {
          if (ep !== state.epoch) return;
          genBtn.disabled = false;
          var secret = secretText(res);
          if (secret) {
            $("vaultEntryPassword").value = secret;
            announce(tr("vault.generatedForEntry"));
          } else {
            announce(tr("vault.generatorEmpty"));
          }
        }).catch(function (err) {
          if (ep !== state.epoch) return;
          genBtn.disabled = false;
          var slot = $("vaultEntryError");
          if (slot) {
            slot.innerHTML = "";
            slot.appendChild(errorBox(tr("vault.couldNotGenerate", { error: errText(err) })));
          }
        });
      });
    }
    save.addEventListener("click", function () {
      var err = $("vaultEntryError");
      err.innerHTML = "";
      var entry = {
        title: $("vaultEntryTitle").value.trim(),
        username: $("vaultEntryUsername").value.trim(),
        url: $("vaultEntryUrl").value.trim(),
        password: $("vaultEntryPassword").value,
        notes: $("vaultEntryNotes").value.trim(),
        tags: $("vaultEntryTags").value.split(",")
          .map(function (t) { return t.trim(); }).filter(Boolean)
      };
      if (!entry.title) {
        err.appendChild(errorBox(tr("vault.giveTitle")));
        $("vaultEntryTitle").focus();
        return;
      }
      if (state.editingId) entry.id = state.editingId;
      save.disabled = true;
      var ep = state.epoch;
      var call = state.editingId ? vault().update(entry) : vault().add(entry);
      call.then(function () {
        if (ep !== state.epoch) return;
        $("vaultEntryPassword").value = "";
        closeDialog($("vaultEntryDialog"));
        announce(state.editingId ? tr("vault.entryUpdated") : tr("vault.entryAdded"));
        state.editingId = null;
        loadList();
      }).catch(function (err2) {
        if (ep !== state.epoch) return;
        save.disabled = false;
        err.appendChild(errorBox(tr("vault.couldNotSaveEntry", { error: errText(err2) })));
      });
    });
  }
  function wireDeleteDialog() {
    var ok = $("vaultDeleteOk");
    if (!ok) return;
    ok.addEventListener("click", function () {
      if (!state.deleting) return;
      ok.disabled = true;
      var ep = state.epoch;
      var entry = state.deleting;
      vault().delete(entry.id).then(function () {
        if (ep !== state.epoch) return;
        ok.disabled = false;
        delete state.revealed[entry.id];
        state.deleting = null;
        closeDialog($("vaultDeleteDialog"));
        announce(tr("vault.entryDeleted"));
        loadList();
      }).catch(function (err) {
        if (ep !== state.epoch) return;
        ok.disabled = false;
        var slot = $("vaultDeleteError");
        if (slot) {
          slot.innerHTML = "";
          slot.appendChild(errorBox(tr("vault.couldNotDeleteEntry", { error: errText(err) })));
        }
      });
    });
  }
  function wireExportDialog() {
    var input = $("vaultExportConfirm");
    var ok = $("vaultExportOk");
    if (!input || !ok) return;
    input.addEventListener("input", function () {
      ok.disabled = input.value.trim() !== "EXPORT";
    });
    ok.addEventListener("click", function () {
      if (input.value.trim() !== "EXPORT") return;
      ok.disabled = true;
      runExport("csv", $("vaultExportError"), function (success) {
        if (success) {
          input.value = "";
          closeDialog($("vaultExportDialog"));
        } else {
          ok.disabled = false;
        }
      });
    });
  }

  /* ---------- render root ---------- */
  function render() {
    var body = $("vaultBody");
    if (!body) return;
    body.innerHTML = "";
    if (state.view === "loading") {
      setChip(tr("vault.checkingChip"));
      var p = document.createElement("p");
      p.className = "sub";
      p.style.marginTop = "18px";
      p.textContent = tr("vaultPage.checkingVault");
      body.appendChild(p);
    } else if (state.view === "setup") renderSetup(body);
    else if (state.view === "locked") renderLocked(body);
    else if (state.view === "unlocked") renderUnlocked(body);
    else renderNotConnected(body);
  }

  function clearAccount() {
    state.epoch++;
    clearSecrets();
    state.entries = [];
    state.query = "";
    state.error = null;
    state.view = "loading";
    state.loadedOnce = false;
    state.editingId = null;
    state.deleting = null;
    ["vaultEntryDialog", "vaultDeleteDialog", "vaultExportDialog"].forEach(function (id) {
      var dlg = $(id);
      if (dlg) dlg.classList.remove("open");
    });
    openDialogEl = null;
    var pass = $("vaultEntryPassword");
    if (pass) pass.value = "";
    render();
  }

  if (window.FalconI18n) {
    window.FalconI18n.onChange(function () {
      /* Repaint in the new language without losing typed
         passphrases, generator choices or the search text.
         File inputs cannot be restored by script; a chosen
         import file would need picking again. */
      var body = $("vaultBody");
      var saved = {};
      if (body) {
        body.querySelectorAll("input[id], select[id]").forEach(function (f) {
          if (f.type === "file") return;
          saved[f.id] = f.type === "checkbox" ? f.checked : f.value;
        });
      }
      render();
      Object.keys(saved).forEach(function (id) {
        var f = $(id);
        if (!f) return;
        if (f.type === "checkbox") f.checked = saved[id];
        else f.value = saved[id];
        if (id === "vaultGenLength") f.dispatchEvent(new Event("input"));
      });
      var title = $("vaultEntryDialogTitle");
      if (title) title.textContent = state.editingId
        ? tr("vaultDialog.editEntry") : tr("vaultDialog.addEntry");
      var save = $("vaultEntrySave");
      if (save) save.textContent = state.editingId
        ? tr("vault.saveChanges") : tr("vaultDialog.addEntry");
      var msg = $("vaultDeleteMsg");
      if (msg && state.deleting) {
        msg.textContent = tr("vaultDialog.deleteNamed",
          { title: state.deleting.title || tr("vaultDialog.thisEntry") });
      }
      var showBtn = $("vaultEntryShow");
      var pass = $("vaultEntryPassword");
      if (showBtn && pass) {
        showBtn.setAttribute("aria-label", pass.type === "text"
          ? tr("vaultDialog.hidePassword") : tr("vaultDialog.showPassword"));
      }
    });
  }

  var lockBtn = $("vaultLockBtn");
  if (lockBtn) lockBtn.addEventListener("click", doLock);
  wireEntryDialog();
  wireDeleteDialog();
  wireExportDialog();
  render();

  /* Account switch hygiene: the main script owns sign-out and
     calls window.FalconClearAccountState. Wrap it so vault
     secrets and entries are dropped at the same moment, and wrap
     FalconRefresh so a fresh sign-in re-checks vault status. */
  if (typeof window.FalconClearAccountState === "function") {
    var origClear = window.FalconClearAccountState;
    window.FalconClearAccountState = function () {
      clearAccount();
      origClear();
    };
  }
  if (typeof window.FalconRefresh === "function") {
    var origRefresh = window.FalconRefresh;
    window.FalconRefresh = function () {
      origRefresh();
      var page = $("page-vault");
      if (page && page.classList.contains("visible")) loadStatus();
      else state.loadedOnce = false;
    };
  }

  window.FalconVault = {
    onShow: function () { loadStatus(); },
    clear: clearAccount
  };
})();
