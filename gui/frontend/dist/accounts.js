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
    return "last used " + d.toLocaleDateString() + " \u00b7 @" + account.username;
  }

  // Strength: +1 >=8 chars, +1 >=12, +1 mixed upper+lower, +1 digit or symbol.
  function strength(pw) {
    var score = 0;
    if (pw.length >= 8) score++;
    if (pw.length >= 12) score++;
    if (/[a-z]/.test(pw) && /[A-Z]/.test(pw)) score++;
    if (/[0-9]/.test(pw) || /[^A-Za-z0-9]/.test(pw)) score++;
    var labels = ["Too short", "Weak", "Okay", "Strong", "Excellent"];
    var colors = ["#ff7161", "#ff7161", "#fbbf24", "#2dd4bf", "#34d399"];
    return { score: score, label: labels[score], color: colors[score] };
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
    meta.appendChild(el("b", null, state.current.display_name));
    meta.appendChild(el("span", null, "@" + state.current.username));
    var out = el("button", "icon-btn");
    out.setAttribute("data-auth-user", "");
    out.title = "Sign out";
    out.setAttribute("aria-label", "Sign out");
    out.innerHTML = '<span class="ms">logout</span>';
    out.addEventListener("click", signOut);
    row.insertBefore(avatar, row.firstChild);
    row.insertBefore(meta, row.firstChild.nextSibling);
    row.appendChild(out);
  }

  function lockApp() {
    document.documentElement.setAttribute("data-auth", "locked");
    root.classList.add("open");
  }

  function unlockApp() {
    document.documentElement.removeAttribute("data-auth");
    root.classList.remove("open");
    updateSidebar();
    if (window.FalconRefresh) window.FalconRefresh();
  }

  function signOut() {
    var p = invoke("falcon_sign_out");
    if (p) p.catch(function () {});
    state.current = null;
    state.selected = "";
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
    var eye = el("button", "fa-eye", "Show");
    eye.type = "button";
    eye.addEventListener("click", function () {
      var show = input.type === "password";
      input.type = show ? "text" : "password";
      eye.textContent = show ? "Hide" : "Show";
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
    bird.alt = "Falcon";
    tile.appendChild(bird);
    brand.appendChild(tile);
    var h1 = el("h1");
    h1.innerHTML = 'Your AI, <span class="fa-accent">your</span> accounts. Still only on this machine.';
    brand.appendChild(h1);
    var points = el("div", "fa-points");
    var pointData = [
      ["group", "Separate data per account"],
      ["lock", "Local only, no cloud sign-in"],
      ["play_arrow", "Engine starts on sign-in"],
    ];
    pointData.forEach(function (p) {
      var row = el("div", "fa-point");
      var chip = el("span", "fa-chip");
      chip.innerHTML = '<span class="ms">' + p[0] + "</span>";
      row.appendChild(chip);
      row.appendChild(el("span", null, p[1]));
      points.appendChild(row);
    });
    brand.appendChild(points);
    inner.appendChild(brand);

    // Right glass card.
    var card = el("div", "fa-card");
    var tabs = el("div", "fa-tabs");
    var tabIn = el("button", "fa-tab" + (state.tab === "signin" ? " active" : ""), "Sign in");
    var tabCreate = el("button", "fa-tab" + (state.tab === "create" ? " active" : ""), "Create account");
    tabIn.type = "button";
    tabCreate.type = "button";
    tabIn.addEventListener("click", function () { state.tab = "signin"; renderForm(); });
    tabCreate.addEventListener("click", function () { state.tab = "create"; renderForm(); });
    tabs.appendChild(tabIn);
    tabs.appendChild(tabCreate);
    card.appendChild(tabs);

    if (!hasTauri) {
      var note = el("div", "fa-note",
        "Local accounts run inside the desktop app. This browser preview cannot sign in.");
      card.appendChild(note);
      var preview = el("button", "fa-primary", "Continue to workspace (browser preview)");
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
    footer.appendChild(el("span", null, "FALCON \u00b7 local AI in Rust"));
    footer.appendChild(el("span", null, "\u00a9 2026 Falcon Team"));
    auth.appendChild(footer);
    root.appendChild(auth);

    if (hasTauri && state.tab === "signin") loadAccounts();
  }

  function renderSignIn(card) {
    card.appendChild(el("h2", null, "Welcome back"));
    card.appendChild(el("div", "fa-sub", "Pick an account and unlock it."));

    var label = el("label", "fa-label", "Accounts on this device");
    card.appendChild(label);
    var picker = el("div", "fa-picker");
    picker.id = "fa-picker";
    card.appendChild(picker);

    var newBtn = el("button", "fa-link", "+ New account");
    newBtn.type = "button";
    newBtn.addEventListener("click", function () { state.tab = "create"; renderForm(); });
    card.appendChild(newBtn);

    var userLabel = el("label", "fa-label", "Username");
    userLabel.setAttribute("for", "fa-signin-user");
    card.appendChild(userLabel);
    var userInput = el("input", "fa-field");
    userInput.id = "fa-signin-user";
    userInput.placeholder = "your username";
    userInput.autocomplete = "username";
    userInput.value = state.selected;
    card.appendChild(userInput);
    var userErr = el("div", "fa-err");
    card.appendChild(userErr);

    var pwLabel = el("label", "fa-label", "Password");
    pwLabel.setAttribute("for", "fa-signin-pass");
    card.appendChild(pwLabel);
    card.appendChild(passwordField("fa-signin-pass", "your password"));
    var pwErr = el("div", "fa-err");
    card.appendChild(pwErr);

    var formErr = el("div", "fa-form-err");
    card.appendChild(formErr);

    var row = el("div", "fa-row-between");
    var forgot = el("button", "fa-link", "Forgot password?");
    forgot.type = "button";
    forgot.addEventListener("click", function () {
      var n = el("div", "fa-note",
        "Local accounts have no email reset and no password recovery. " +
        "Your data stays locked without the password.");
      var go = el("button", "fa-link", "Create a new account");
      go.type = "button";
      go.addEventListener("click", function () { state.tab = "create"; renderForm(); });
      n.appendChild(document.createElement("br"));
      n.appendChild(go);
      card.appendChild(n);
      forgot.disabled = true;
    });
    row.appendChild(forgot);
    card.appendChild(row);

    var submit = el("button", "fa-primary", "Unlock & start FALCON \u2192");
    submit.type = "button";
    submit.addEventListener("click", function () {
      setErr(userErr, "");
      setErr(pwErr, "");
      setErr(formErr, "");
      var username = userInput.value.trim();
      var password = document.getElementById("fa-signin-pass").value;
      if (!username) { setErr(userErr, "Enter your username."); return; }
      if (!password) { setErr(pwErr, "Enter your password to unlock this account."); return; }
      submit.disabled = true;
      submit.textContent = "Unlocking\u2026";
      invoke("falcon_sign_in", { username: username, password: password })
        .then(function (account) {
          state.current = account;
          renderBoot(account, false);
        })
        .catch(function (err) {
          submit.disabled = false;
          submit.textContent = "Unlock & start FALCON \u2192";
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
    card.appendChild(el("h2", null, "Create your account"));
    card.appendChild(el("div", "fa-sub", "Set up your account on this device."));

    var nameLabel = el("label", "fa-label", "Display name");
    nameLabel.setAttribute("for", "fa-create-name");
    card.appendChild(nameLabel);
    var nameInput = el("input", "fa-field");
    nameInput.id = "fa-create-name";
    nameInput.placeholder = "e.g. Falcon User";
    nameInput.autocomplete = "name";
    card.appendChild(nameInput);
    var nameErr = el("div", "fa-err");
    card.appendChild(nameErr);

    var userLabel = el("label", "fa-label", "Username");
    userLabel.setAttribute("for", "fa-create-user");
    card.appendChild(userLabel);
    var userInput = el("input", "fa-field");
    userInput.id = "fa-create-user";
    userInput.placeholder = "e.g. falcon";
    userInput.autocomplete = "username";
    card.appendChild(userInput);
    card.appendChild(el("div", "fa-hint", "Used to sign in on this device"));
    var userErr = el("div", "fa-err");
    card.appendChild(userErr);

    var pwLabel = el("label", "fa-label", "Password");
    pwLabel.setAttribute("for", "fa-create-pass");
    card.appendChild(pwLabel);
    card.appendChild(passwordField("fa-create-pass", "choose a password"));
    var meter = el("div", "fa-meter");
    for (var i = 0; i < 4; i++) meter.appendChild(document.createElement("i"));
    card.appendChild(meter);
    var meterLabel = el("div", "fa-meter-label", "Too short");
    card.appendChild(meterLabel);
    var pwErr = el("div", "fa-err");
    card.appendChild(pwErr);

    var confirmLabel = el("label", "fa-label", "Confirm password");
    confirmLabel.setAttribute("for", "fa-create-confirm");
    card.appendChild(confirmLabel);
    card.appendChild(passwordField("fa-create-confirm", "repeat your password"));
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

    var submit = el("button", "fa-primary", "Create account & start FALCON \u2192");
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
      if (!displayName) { setErr(nameErr, "Give your account a display name."); return; }
      if (!/^[A-Za-z0-9_-]{3,}$/.test(username)) {
        setErr(userErr, "Pick a username (letters, numbers, _ or -).");
        return;
      }
      if (password.length < 8) { setErr(pwErr, "Use at least 8 characters."); return; }
      if (password !== confirm) { setErr(confirmErr, "The passwords don't match."); return; }
      submit.disabled = true;
      submit.textContent = "Creating\u2026";
      invoke("falcon_create_account", {
        displayName: displayName,
        username: username,
        password: password,
      })
        .then(function (account) {
          state.current = account;
          renderBoot(account, true);
        })
        .catch(function (err) {
          submit.disabled = false;
          submit.textContent = "Create account & start FALCON \u2192";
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
          picker.appendChild(el("div", "fa-hint", "No accounts on this device yet."));
          return;
        }
        state.accounts.forEach(function (account) {
          var btn = el("button", "fa-pick" + (state.selected === account.username ? " selected" : ""));
          btn.type = "button";
          btn.appendChild(el("span", "fa-avatar", initialOf(account.display_name)));
          var meta = el("div");
          meta.appendChild(el("b", null, account.display_name));
          meta.appendChild(el("span", null, lastUsedLabel(account)));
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
        picker.appendChild(el("div", "fa-hint", "Could not list accounts on this device."));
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
    boot.appendChild(el("h2", null,
      isNew ? "Account created, welcome, " + account.display_name
            : "Welcome back, " + account.display_name));
    boot.appendChild(el("div", "fa-sub", "Starting your workspace\u2026"));
    var steps = el("div", "fa-steps");
    var stepNames = [
      "Account unlocked on this device",
      "Starting the Falcon API",
      "Reconnecting your last model",
      "Workspace ready",
    ];
    var stepEls = stepNames.map(function (name, i) {
      var row = el("div", "fa-step");
      row.appendChild(el("span", "fa-num", String(i + 1)));
      row.appendChild(el("span", null, name));
      steps.appendChild(row);
      return row;
    });
    boot.appendChild(steps);
    card.appendChild(boot);

    var enter = el("button", "fa-primary", "Enter workspace");
    enter.disabled = true;
    enter.style.opacity = "0.55";
    enter.addEventListener("click", unlockApp);
    card.appendChild(enter);

    var signOutBtn = el("button", "fa-ghost", "Sign out");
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
        mark(1, "failed", "Falcon API did not start: " + ((st && st.error) || "server is not answering."));
      }
    }).catch(function (err) {
      stepEls[1].classList.remove("active");
      mark(1, "failed", "Falcon API did not start: " + err);
    }) : Promise.resolve().then(function () {
      stepEls[1].classList.remove("active");
      mark(1, "failed", "Backend commands are not available yet.");
    });
    ensureDone.then(function () {
      stepEls[2].classList.add("active");
      var load = invoke("falcon_backend_load_last_or_default");
      var loadDone = load ? load.then(function (res) {
        stepEls[2].classList.remove("active");
        if (res && res.error) {
          mark(2, "failed", "No model reconnected: " + res.error + " You can retry from the Models page.");
        } else {
          mark(2, "done");
        }
      }).catch(function (err) {
        stepEls[2].classList.remove("active");
        mark(2, "failed", "No model reconnected: " + err + " You can retry from the Models page.");
      }) : Promise.resolve().then(function () {
        stepEls[2].classList.remove("active");
        mark(2, "failed", "Backend commands are not available yet. You can retry from the Models page.");
      });
      loadDone.then(function () {
        mark(3, "done");
        enableEnter();
      });
    });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", renderForm);
  } else {
    renderForm();
  }
})();
