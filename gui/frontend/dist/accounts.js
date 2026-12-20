// FALCON accounts UI (v0.0.2). Full-screen auth overlay shown before
// the main app; the app stays hidden until an account unlocks it.
// Talks to the falcon_* account commands and the falcon_backend_*
// lifecycle commands via window.__TAURI__.core.invoke. In a plain
// browser (no Tauri global) it says so honestly and offers a preview
// unlock instead of faking a sign-in.
(function () {
  var root = document.getElementById("falcon-auth-root");
  if (!root) {
    root = document.createElement("div");
    root.id = "falcon-auth-root";
    document.body.appendChild(root);
  }
  document.documentElement.setAttribute("data-auth", "locked");
  root.classList.add("open");

  var hasTauri = !!(window.__TAURI__ && window.__TAURI__.core &&
    typeof window.__TAURI__.core.invoke === "function");

  function invoke(name, args) {
    if (!hasTauri) return null;
    return window.__TAURI__.core.invoke(name, args || {});
  }

  function tr(key, params) {
    return window.FalconI18n ? window.FalconI18n.t(key, params) : key;
  }

  function el(tag, cls, text) {
    var n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text !== undefined && text !== null) n.textContent = text;
    return n;
  }

  function initialOf(name) {
    return (name || "?").trim().charAt(0).toUpperCase() || "?";
  }

  function lastUsedLabel(account) {
    if (!account.last_used_unix) return "@" + account.username;
    var d = new Date(account.last_used_unix * 1000);
    var date = window.FalconI18n ? window.FalconI18n.formatDate(d) : d.toLocaleDateString();
    return tr("auth.lastUsed", { date: date, username: account.username });
  }

  // Strength: +1 >=8 chars, +1 >=12, +1 mixed upper+lower, +1 digit or symbol.
  function strength(pw) {
    var score = 0;
    if (pw.length >= 8) score++;
    if (pw.length >= 12) score++;
    if (/[a-z]/.test(pw) && /[A-Z]/.test(pw)) score++;
    if (/[0-9]/.test(pw) || /[^A-Za-z0-9]/.test(pw)) score++;
    var labels = ["auth.strengthTooShort", "auth.strengthWeak", "auth.strengthOkay",
      "auth.strengthStrong", "auth.strengthExcellent"];
    var colors = ["#ff7161", "#ff7161", "#fbbf24", "#2dd4bf", "#34d399"];
    return { score: score, label: tr(labels[score]), color: colors[score] };
  }

  var state = {
    tab: "signin",
    accounts: [],
    selected: "",
    current: null,
  };

  // Sidebar user row: show who is signed in, with a sign-out button.
  function updateSidebar() {
    var row = document.querySelector(".sb-foot .user-row");
    if (!row) return;
    var old = row.querySelectorAll("[data-auth-user]");
    for (var i = 0; i < old.length; i++) old[i].remove();
    if (!state.current) return;
    var avatar = el("span", "avatar", initialOf(state.current.display_name));
    avatar.setAttribute("data-auth-user", "");
    var meta = el("div", "user-meta");
    meta.setAttribute("data-auth-user", "");
    var nameB = el("b");
    nameB.appendChild(el("bdi", null, state.current.display_name));
    meta.appendChild(nameB);
    var userSpan = el("span");
    userSpan.appendChild(el("bdi", null, "@" + state.current.username));
    meta.appendChild(userSpan);
    var out = el("button", "icon-btn");
    out.setAttribute("data-auth-user", "");
    out.title = tr("auth.signOut");
    out.setAttribute("aria-label", tr("auth.signOut"));
    out.appendChild(el("span", "ms", "logout"));
    out.addEventListener("click", signOut);
    row.insertBefore(avatar, row.firstChild);
    row.insertBefore(meta, row.firstChild.nextSibling);
    row.appendChild(out);
  }

  function lockApp() {
    document.documentElement.setAttribute("data-auth", "locked");
    root.classList.add("open");
  }

  function unlockNow() {
    document.documentElement.removeAttribute("data-auth");
    root.classList.remove("open");
    updateSidebar();
    if (window.FalconRefresh) window.FalconRefresh();
  }

  // Entering the workspace first gives the integrated Astrolabe
  // setup its turn: engine choice, setup flag, and the optional
  // first model download run signed in, then setup unlocks.
  function unlockApp() {
    if (window.FalconSetup && window.FalconSetup.beforeUnlock()) {
      root.classList.remove("open");
      return;
    }
    unlockNow();
  }

  // Drop every frontend cache that holds per-account content (chat,
  // lists, keys, typed text). Defined in index.html; guarded because
  // this file loads first. Clearing is local and instant, so it runs
  // before the backend sign-out resolves.
  function clearAccountCaches() {
    if (typeof window.FalconClearAccountState === "function") {
      window.FalconClearAccountState();
    }
  }

  function signOut() {
    clearAccountCaches();
    var p = invoke("falcon_sign_out");
    if (p) p.catch(function () {});
    state.current = null;
    state.selected = "";
    state.tab = "signin";
    updateSidebar();
    lockApp();
    renderForm();
  }

  function passwordField(id, placeholder) {
    var wrap = el("div", "fa-field-wrap");
    var input = el("input", "fa-field");
    input.type = "password";
    input.id = id;
    input.placeholder = placeholder;
    input.autocomplete = id.indexOf("create") === 0 ? "new-password" : "current-password";
    var eye = el("button", "fa-eye", tr("common.show"));
    eye.type = "button";
    eye.addEventListener("click", function () {
      var show = input.type === "password";
      input.type = show ? "text" : "password";
      eye.textContent = show ? tr("common.hide") : tr("common.show");
    });
    wrap.appendChild(input);
    wrap.appendChild(eye);
    return wrap;
  }

  function setErr(node, msg) {
    node.textContent = msg || "";
  }

  function renderForm() {
    root.innerHTML = "";
    var auth = el("div", "fa-auth");
    var inner = el("div", "fa-auth-inner");

    // Left brand panel.
    var brand = el("div", "fa-brand");
    var tile = el("div", "fa-tile");
    var bird = document.createElement("img");
    bird.src = "assets/brand/svg/falcon-flat.svg";
    bird.alt = "Falcon"; /* brand name, not translated */
    tile.appendChild(bird);
    brand.appendChild(tile);
    var h1 = el("h1");
    h1.appendChild(document.createTextNode(tr("auth.headlineBefore")));
    h1.appendChild(el("span", "fa-accent", tr("auth.headlineAccent")));
    h1.appendChild(document.createTextNode(tr("auth.headlineAfter")));
    brand.appendChild(h1);
    var points = el("div", "fa-points");
    var pointData = [
      ["group", "auth.pointSeparate"],
      ["lock", "auth.pointLocal"],
      ["play_arrow", "auth.pointEngine"],
    ];
    pointData.forEach(function (p) {
      var row = el("div", "fa-point");
      var chip = el("span", "fa-chip");
      chip.appendChild(el("span", "ms", p[0]));
      row.appendChild(chip);
      row.appendChild(el("span", null, tr(p[1])));
      points.appendChild(row);
    });
    brand.appendChild(points);
    inner.appendChild(brand);

    // Right glass card.
    var card = el("div", "fa-card");
    var tabs = el("div", "fa-tabs");
    var tabIn = el("button", "fa-tab" + (state.tab === "signin" ? " active" : ""), tr("auth.signIn"));
    var tabCreate = el("button", "fa-tab" + (state.tab === "create" ? " active" : ""), tr("auth.createAccount"));
    tabIn.type = "button";
    tabCreate.type = "button";
    tabIn.addEventListener("click", function () { state.tab = "signin"; renderForm(); });
    tabCreate.addEventListener("click", function () { state.tab = "create"; renderForm(); });
    tabs.appendChild(tabIn);
    tabs.appendChild(tabCreate);
    card.appendChild(tabs);

    if (!hasTauri) {
      var note = el("div", "fa-note", tr("auth.browserNote"));
      card.appendChild(note);
      var preview = el("button", "fa-primary", tr("auth.continuePreview"));
      preview.type = "button";
      preview.addEventListener("click", unlockApp);
      card.appendChild(preview);
    } else if (state.tab === "signin") {
      renderSignIn(card);
    } else {
      renderCreate(card);
    }
    inner.appendChild(card);
    auth.appendChild(inner);

    var footer = el("div", "fa-footer");
    footer.appendChild(el("span", null, tr("auth.footerTagline")));
    footer.appendChild(el("span", null, "© 2026 Falcon Team")); /* brand line */
    auth.appendChild(footer);
    root.appendChild(auth);

    if (hasTauri && state.tab === "signin") loadAccounts();
  }

  function renderSignIn(card) {
    card.appendChild(el("h2", null, tr("auth.welcomeBack")));
    card.appendChild(el("div", "fa-sub", tr("auth.pickAccount")));

    var label = el("label", "fa-label", tr("auth.accountsOnDevice"));
    card.appendChild(label);
    var picker = el("div", "fa-picker");
    picker.id = "fa-picker";
    card.appendChild(picker);

    var newBtn = el("button", "fa-link", tr("auth.newAccount"));
    newBtn.type = "button";
    newBtn.addEventListener("click", function () { state.tab = "create"; renderForm(); });
    card.appendChild(newBtn);

    var userLabel = el("label", "fa-label", tr("auth.username"));
    userLabel.setAttribute("for", "fa-signin-user");
    card.appendChild(userLabel);
    var userInput = el("input", "fa-field");
    userInput.id = "fa-signin-user";
    userInput.placeholder = tr("auth.usernamePlaceholder");
    userInput.autocomplete = "username";
    userInput.value = state.selected;
    card.appendChild(userInput);
    var userErr = el("div", "fa-err");
    card.appendChild(userErr);

    var pwLabel = el("label", "fa-label", tr("auth.password"));
    pwLabel.setAttribute("for", "fa-signin-pass");
    card.appendChild(pwLabel);
    card.appendChild(passwordField("fa-signin-pass", tr("auth.passwordPlaceholder")));
    var pwErr = el("div", "fa-err");
    card.appendChild(pwErr);

    var formErr = el("div", "fa-form-err");
    card.appendChild(formErr);

    var row = el("div", "fa-row-between");
    var forgot = el("button", "fa-link", tr("auth.forgot"));
    forgot.type = "button";
    forgot.addEventListener("click", function () {
      var n = el("div", "fa-note", tr("auth.noRecovery"));
      var go = el("button", "fa-link", tr("auth.createNewAccount"));
      go.type = "button";
      go.addEventListener("click", function () { state.tab = "create"; renderForm(); });
      n.appendChild(document.createElement("br"));
      n.appendChild(go);
      card.appendChild(n);
      forgot.disabled = true;
    });
    row.appendChild(forgot);
    card.appendChild(row);

    var submit = el("button", "fa-primary", tr("auth.unlockStart"));
    submit.type = "button";
    submit.addEventListener("click", function () {
      setErr(userErr, "");
      setErr(pwErr, "");
      setErr(formErr, "");
      var username = userInput.value.trim();
      var password = document.getElementById("fa-signin-pass").value;
      if (!username) { setErr(userErr, tr("auth.enterUsername")); return; }
      if (!password) { setErr(pwErr, tr("auth.enterPassword")); return; }
      submit.disabled = true;
      submit.textContent = tr("auth.unlocking");
      invoke("falcon_sign_in", { username: username, password: password })
        .then(function (account) {
          // Belt and braces: sign-out already cleared, but never let
          // a previous account's caches reach this one if it did not.
          clearAccountCaches();
          state.current = account;
          renderBoot(account, false);
        })
        .catch(function (err) {
          submit.disabled = false;
          submit.textContent = tr("auth.unlockStart");
          setErr(formErr, String(err));
        });
    });
    card.appendChild(submit);

    userInput.addEventListener("keydown", function (e) {
      if (e.key === "Enter") submit.click();
    });
    var pw = card.querySelector("#fa-signin-pass");
    if (pw) pw.addEventListener("keydown", function (e) {
      if (e.key === "Enter") submit.click();
    });
  }

  function renderCreate(card) {
    card.appendChild(el("h2", null, tr("auth.createTitle")));
    card.appendChild(el("div", "fa-sub", tr("auth.createSub")));

    var nameLabel = el("label", "fa-label", tr("auth.displayName"));
    nameLabel.setAttribute("for", "fa-create-name");
    card.appendChild(nameLabel);
    var nameInput = el("input", "fa-field");
    nameInput.id = "fa-create-name";
    nameInput.placeholder = tr("auth.displayNamePlaceholder");
    nameInput.autocomplete = "name";
    card.appendChild(nameInput);
    var nameErr = el("div", "fa-err");
    card.appendChild(nameErr);

    var userLabel = el("label", "fa-label", tr("auth.username"));
    userLabel.setAttribute("for", "fa-create-user");
    card.appendChild(userLabel);
    var userInput = el("input", "fa-field");
    userInput.id = "fa-create-user";
    userInput.placeholder = tr("auth.usernameExample");
    userInput.autocomplete = "username";
    card.appendChild(userInput);
    card.appendChild(el("div", "fa-hint", tr("auth.usernameHint")));
    var userErr = el("div", "fa-err");
    card.appendChild(userErr);

    var pwLabel = el("label", "fa-label", tr("auth.password"));
    pwLabel.setAttribute("for", "fa-create-pass");
    card.appendChild(pwLabel);
    card.appendChild(passwordField("fa-create-pass", tr("auth.choosePassword")));
    var meter = el("div", "fa-meter");
    for (var i = 0; i < 4; i++) meter.appendChild(document.createElement("i"));
    card.appendChild(meter);
    var meterLabel = el("div", "fa-meter-label", tr("auth.strengthTooShort"));
    card.appendChild(meterLabel);
    var pwErr = el("div", "fa-err");
    card.appendChild(pwErr);

    var confirmLabel = el("label", "fa-label", tr("auth.confirmPassword"));
    confirmLabel.setAttribute("for", "fa-create-confirm");
    card.appendChild(confirmLabel);
    card.appendChild(passwordField("fa-create-confirm", tr("auth.repeatPassword")));
    var confirmErr = el("div", "fa-err");
    card.appendChild(confirmErr);

    var formErr = el("div", "fa-form-err");
    card.appendChild(formErr);

    var pwInput = card.querySelector("#fa-create-pass");
    pwInput.addEventListener("input", function () {
      var s = strength(pwInput.value);
      var segs = meter.querySelectorAll("i");
      for (var j = 0; j < segs.length; j++) {
        segs[j].style.background = j < s.score ? s.color : "";
      }
      meterLabel.textContent = s.label;
      meterLabel.style.color = pwInput.value ? s.color : "";
    });

    var submit = el("button", "fa-primary", tr("auth.createStart"));
    submit.type = "button";
    submit.addEventListener("click", function () {
      setErr(nameErr, "");
      setErr(userErr, "");
      setErr(pwErr, "");
      setErr(confirmErr, "");
      setErr(formErr, "");
      var displayName = nameInput.value.trim();
      var username = userInput.value.trim();
      var password = pwInput.value;
      var confirm = document.getElementById("fa-create-confirm").value;
      if (!displayName) { setErr(nameErr, tr("auth.giveDisplayName")); return; }
      if (!/^[A-Za-z0-9_-]{3,}$/.test(username)) {
        setErr(userErr, tr("auth.pickUsername"));
        return;
      }
      if (password.length < 8) { setErr(pwErr, tr("auth.atLeast8")); return; }
      if (password !== confirm) { setErr(confirmErr, tr("auth.passwordsDontMatch")); return; }
      submit.disabled = true;
      submit.textContent = tr("auth.creating");
      invoke("falcon_create_account", {
        displayName: displayName,
        username: username,
        password: password,
      })
        .then(function (account) {
          clearAccountCaches();
          state.current = account;
          renderBoot(account, true);
        })
        .catch(function (err) {
          submit.disabled = false;
          submit.textContent = tr("auth.createStart");
          setErr(formErr, String(err));
        });
    });
    card.appendChild(submit);
  }

  function loadAccounts() {
    var picker = document.getElementById("fa-picker");
    if (!picker) return;
    invoke("falcon_list_accounts")
      .then(function (list) {
        state.accounts = (list && list.accounts) || [];
        picker.innerHTML = "";
        if (!state.accounts.length) {
          // First launch: no accounts yet, so show the create form
          // instead of an empty sign-in picker.
          if (state.tab === "signin") {
            state.tab = "create";
            renderForm();
            return;
          }
          picker.appendChild(el("div", "fa-hint", tr("auth.noAccountsYet")));
          return;
        }
        state.accounts.forEach(function (account) {
          var btn = el("button", "fa-pick" + (state.selected === account.username ? " selected" : ""));
          btn.type = "button";
          btn.appendChild(el("span", "fa-avatar", initialOf(account.display_name)));
          var meta = el("div");
          var pickName = el("b");
          pickName.appendChild(el("bdi", null, account.display_name));
          meta.appendChild(pickName);
          var pickMeta = el("span");
          pickMeta.appendChild(el("bdi", null, lastUsedLabel(account)));
          meta.appendChild(pickMeta);
          btn.appendChild(meta);
          btn.addEventListener("click", function () {
            state.selected = account.username;
            var userInput = document.getElementById("fa-signin-user");
            if (userInput) userInput.value = account.username;
            var chips = picker.querySelectorAll(".fa-pick");
            for (var i = 0; i < chips.length; i++) chips[i].classList.remove("selected");
            btn.classList.add("selected");
            var pw = document.getElementById("fa-signin-pass");
            if (pw) pw.focus();
          });
          picker.appendChild(btn);
        });
      })
      .catch(function () {
        picker.appendChild(el("div", "fa-hint", tr("auth.couldNotList")));
      });
  }

  // Boot flow: real events, not timers. Step 1 is done by the sign-in
  // itself; steps 2 and 3 call the backend lifecycle commands. If
  // either fails, the error shows honestly but Enter stays enabled:
  // the app opens without a model and the user retries from Models.
  function renderBoot(account, isNew) {
    root.innerHTML = "";
    var auth = el("div", "fa-auth");
    var inner = el("div", "fa-auth-inner");
    inner.style.gridTemplateColumns = "1fr";
    inner.style.maxWidth = "620px";
    var card = el("div", "fa-card");
    var boot = el("div", "fa-boot");
    boot.appendChild(el("div", "fa-boot-avatar", initialOf(account.display_name)));
    var bootTitle = el("h2");
    bootTitle.appendChild(el("bdi", null, tr(
      isNew ? "auth.createdWelcome" : "auth.welcomeBackNamed",
      { name: account.display_name })));
    boot.appendChild(bootTitle);
    boot.appendChild(el("div", "fa-sub", tr("auth.startingWorkspace")));
    var steps = el("div", "fa-steps");
    var stepNames = [
      "auth.stepUnlocked",
      "auth.stepApi",
      "auth.stepModel",
      "auth.stepReady",
    ];
    var stepEls = stepNames.map(function (name, i) {
      var row = el("div", "fa-step");
      row.appendChild(el("span", "fa-num", String(i + 1)));
      row.appendChild(el("span", null, tr(name)));
      steps.appendChild(row);
      return row;
    });
    boot.appendChild(steps);
    card.appendChild(boot);

    var enter = el("button", "fa-primary", tr("auth.enterWorkspace"));
    enter.disabled = true;
    enter.style.opacity = "0.55";
    enter.addEventListener("click", unlockApp);
    card.appendChild(enter);

    var signOutBtn = el("button", "fa-ghost", tr("auth.signOut"));
    signOutBtn.type = "button";
    signOutBtn.addEventListener("click", signOut);
    card.appendChild(signOutBtn);
    inner.appendChild(card);
    auth.appendChild(inner);
    root.appendChild(auth);

    function mark(i, cls, note) {
      stepEls[i].classList.add(cls);
      if (note) {
        var n = el("div", "fa-step-note", note);
        steps.insertBefore(n, stepEls[i].nextSibling);
      }
    }
    function enableEnter() {
      enter.disabled = false;
      enter.style.opacity = "1";
    }

    mark(0, "done");
    stepEls[1].classList.add("active");
    var ensure = invoke("falcon_backend_ensure");
    var ensureDone = ensure ? ensure.then(function (st) {
      stepEls[1].classList.remove("active");
      if (st && st.running) {
        mark(1, "done");
      } else {
        mark(1, "failed", tr("auth.apiDidNotStart", { error: (st && st.error) || tr("auth.serverNotAnswering") }));
      }
    }).catch(function (err) {
      stepEls[1].classList.remove("active");
      mark(1, "failed", tr("auth.apiDidNotStart", { error: String(err) }));
    }) : Promise.resolve().then(function () {
      stepEls[1].classList.remove("active");
      mark(1, "failed", tr("auth.backendUnavailable"));
    });
    ensureDone.then(function () {
      stepEls[2].classList.add("active");
      var load = invoke("falcon_backend_load_last_or_default");
      var loadDone = load ? load.then(function (res) {
        stepEls[2].classList.remove("active");
        if (res && res.error) {
          mark(2, "failed", tr("auth.noModelReconnected", { error: res.error }));
        } else {
          mark(2, "done");
        }
      }).catch(function (err) {
        stepEls[2].classList.remove("active");
        mark(2, "failed", tr("auth.noModelReconnected", { error: String(err) }));
      }) : Promise.resolve().then(function () {
        stepEls[2].classList.remove("active");
        mark(2, "failed", tr("auth.backendUnavailableRetry"));
      });
      loadDone.then(function () {
        mark(3, "done");
        enableEnter();
      });
    });
  }

  if (window.FalconI18n) {
    window.FalconI18n.onChange(function () {
      updateSidebar();
      // The setup wizard owns the screen on first launch; never
      // paint the auth form behind it on a language change.
      if (window.FalconSetup && window.FalconSetup.isOpen()) return;
      if (!root.classList.contains("open") || state.current) return;
      var saved = {};
      var fields = root.querySelectorAll("input[id]");
      for (var i = 0; i < fields.length; i++) saved[fields[i].id] = fields[i].value;
      renderForm();
      Object.keys(saved).forEach(function (id) {
        var f = document.getElementById(id);
        if (f) f.value = saved[id];
      });
    });
  }

  // Hooks for the integrated setup wizard (setup.js).
  window.FalconAuth = {
    showForm: function (tab) {
      state.tab = tab === "create" ? "create" : "signin";
      lockApp();
      renderForm();
    },
    unlockNow: unlockNow,
  };

  function start() {
    // First launch: Astrolabe setup owns the screen until it
    // hands over to the account form. Existing users (account or
    // setup flag present) go straight to sign-in.
    if (window.FalconSetup && window.FalconSetup.gate) {
      window.FalconSetup.gate.then(function (wizardShown) {
        if (!wizardShown) renderForm();
      });
    } else {
      renderForm();
    }
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", start);
  } else {
    start();
  }
})();
