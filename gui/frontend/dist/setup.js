// Astrolabe, integrated: the first-run wizard inside FALCON.
// On first launch (no account and no setup flag) FALCON opens
// here instead of the sign-in screen: language, hardware check,
// engine, an optional first model, privacy, then the account
// step. The model downloads after the account exists, through
// the same guarded GUI pull as the Models page, never before
// consent and never on its own. Existing users skip straight to
// sign-in; Settings can run the wizard again.
//
// In a plain browser there is no Tauri bridge, so the wizard is
// a labelled preview with sample scan data and downloads
// nothing. The preview done-flag lives in localStorage only.
(function () {
  "use strict";

  var root = document.getElementById("falcon-setup-root");
  if (!root) {
    root = document.createElement("div");
    root.id = "falcon-setup-root";
    document.body.appendChild(root);
  }

  var hasTauri = !!(window.__TAURI__ && window.__TAURI__.core &&
    typeof window.__TAURI__.core.invoke === "function");

  function invoke(name, args) {
    if (!hasTauri) return Promise.reject(new Error("preview"));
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

  function fmtBytes(bytes) {
    if (window.FalconI18n) return window.FalconI18n.formatBytes(bytes);
    return String(bytes);
  }

  var TOTAL = 5;
  var state = {
    open: false,
    reopen: false,
    step: 1,
    lang: (window.FalconI18n && window.FalconI18n.getLocale()) || "en",
    scan: null,
    scanState: "idle", // idle, running, done, error
    scanError: "",
    engine: "llama-cpp-cpu",
    modelChoice: "skip", // skip, recommended, alt-0, ...
    consent: false,
    error: "",
    pull: null, // {jobId, done, failed, message}
  };
  // Choices waiting for the account step to finish. Applied in
  // beforeUnlock(): engine switch, setup flag, optional pull.
  var pending = null;
  var applying = false;

  function chosenModel() {
    if (!state.scan || state.modelChoice === "skip") return null;
    var s = state.scan.suggestion;
    if (!s) return null;
    if (state.modelChoice === "recommended") return s.recommendation;
    var i = Number(state.modelChoice.replace("alt-", ""));
    return (s.alternatives || [])[i] || null;
  }

  function choices() {
    var model = chosenModel();
    return {
      language: state.lang,
      engine: state.engine,
      model: model ? model.name : null,
    };
  }

  // Browser preview sample, always labelled as one on screen.
  function previewScan() {
    function model(name, repo, file, size) {
      return { name: name, repo: repo, file: file, sizeGb: size,
        quant: "Q4_K_M", reason: "", pullCommand: "" };
    }
    return {
      cpu: "Sample CPU (preview)", logicalCores: 8, physicalCores: 4,
      ramBytes: 16 * 1024 * 1024 * 1024, gpuNames: [], vulkanProven: false,
      suggestion: {
        tier: "16 GB class", ramGb: 16, cpu: null, logicalCores: 8,
        hardwareSource: "preview",
        recommendation: model("Qwen2.5-3B-Instruct",
          "bartowski/Qwen2.5-3B-Instruct-GGUF",
          "Qwen2.5-3B-Instruct-Q4_K_M.gguf", 1.93),
        alternatives: [model("Qwen2.5-Coder-3B-Instruct",
          "bartowski/Qwen2.5-Coder-3B-Instruct-GGUF",
          "Qwen2.5-Coder-3B-Instruct-Q4_K_M.gguf", 1.93)],
        floorNote: "",
      },
    };
  }

  function runScan() {
    state.scanState = "running";
    state.scanError = "";
    render();
    var work = hasTauri
      ? invoke("falcon_setup_scan")
      : new Promise(function (resolve) {
          setTimeout(function () { resolve(previewScan()); }, 350);
        });
    return work.then(function (scan) {
      state.scan = scan;
      state.scanState = "done";
    }).catch(function (err) {
      state.scan = null;
      state.scanState = "error";
      state.scanError = String(err);
    }).then(function () {
      if (state.open) render();
    });
  }

  function setLanguage(lang) {
    state.lang = lang;
    try { localStorage.setItem("falcon-language", lang); } catch (e) {}
    if (window.FalconI18n) window.FalconI18n.setLocale(lang);
  }

  function choice(name, value, title, desc, opts) {
    opts = opts || {};
    var label = el("label", "fs-choice" + (opts.checked ? " selected" : ""));
    var input = el("input");
    input.type = "radio";
    input.name = name;
    input.value = value;
    input.checked = !!opts.checked;
    label.appendChild(input);
    var box = el("span");
    var head = el("b", null, title);
    if (opts.badge) head.appendChild(el("span", "fs-badge", opts.badge));
    box.appendChild(head);
    if (desc) box.appendChild(el("span", "fs-desc", desc));
    label.appendChild(box);
    input.addEventListener("change", function () {
      if (opts.onPick) opts.onPick(value);
    });
    return label;
  }

  function renderStep(card) {
    if (state.step === 1) {
      card.appendChild(el("h2", null, tr("setup.welcomeTitle")));
      card.appendChild(el("p", "fs-body", tr("setup.welcomeBody")));
      var list = el("div", "fs-choices");
      [["en", "English", "English"], ["ar", "العربية", "Arabic"],
       ["fr", "Français", "French"]].forEach(function (l) {
        list.appendChild(choice("fs-lang", l[0], l[1], l[2], {
          checked: state.lang === l[0],
          onPick: function (v) { setLanguage(v); render(); },
        }));
      });
      card.appendChild(list);
      card.appendChild(el("p", "fs-note", tr("setup.langNote")));
    } else if (state.step === 2) {
      card.appendChild(el("h2", null, tr("setup.scanTitle")));
      card.appendChild(el("p", "fs-body", tr("setup.scanBody")));
      if (state.scanState === "running" || state.scanState === "idle") {
        card.appendChild(el("p", "fs-note", tr("setup.scanning")));
      } else if (state.scanState === "error") {
        card.appendChild(el("p", "fs-error",
          tr("setup.scanError", { error: state.scanError })));
      } else if (state.scan) {
        var s = state.scan;
        var tier = el("p", "fs-tier");
        tier.appendChild(el("span", null, tr("setup.tier") + ": "));
        var tierB = el("b");
        tierB.appendChild(el("bdi", null,
          (s.suggestion && s.suggestion.tier) || tr("setup.unknown")));
        tier.appendChild(tierB);
        card.appendChild(tier);
        var grid = el("div", "fs-scan");
        var cores = s.physicalCores
          ? tr("setup.cores", { physical: s.physicalCores, logical: s.logicalCores || "?" })
          : (s.logicalCores
              ? tr("setup.threadsOnly", { logical: s.logicalCores }) : "");
        grid.appendChild(cell(tr("setup.cpu"), s.cpu || tr("setup.unknown"), cores));
        grid.appendChild(cell(tr("setup.ram"),
          s.ramBytes ? fmtBytes(s.ramBytes) : tr("setup.unknown"), ""));
        card.appendChild(grid);
      }
    } else if (state.step === 3) {
      card.appendChild(el("h2", null, tr("setup.engineTitle")));
      card.appendChild(el("p", "fs-body", tr("setup.engineBody")));
      var engines = el("div", "fs-choices");
      engines.appendChild(choice("fs-engine", "llama-cpp-cpu",
        tr("setup.engineCpu"), tr("setup.engineCpuDesc"), {
          checked: state.engine === "llama-cpp-cpu",
          onPick: function (v) { state.engine = v; render(); },
        }));
      engines.appendChild(choice("fs-engine", "llama-cpp-vulkan",
        tr("setup.engineVulkan"), tr("setup.engineVulkanDesc"), {
          checked: state.engine === "llama-cpp-vulkan",
          badge: tr("setup.unverified"),
          onPick: function (v) { state.engine = v; render(); },
        }));
      card.appendChild(engines);
    } else if (state.step === 4) {
      card.appendChild(el("h2", null, tr("setup.modelTitle")));
      card.appendChild(el("p", "fs-body", tr("setup.modelBody")));
      var models = el("div", "fs-choices");
      models.appendChild(choice("fs-model", "skip",
        tr("setup.modelSkip"), tr("setup.modelSkipDesc"), {
          checked: state.modelChoice === "skip",
          onPick: function (v) {
            state.modelChoice = v; state.consent = false; render();
          },
        }));
      if (state.scan && state.scan.suggestion) {
        var sug = state.scan.suggestion;
        models.appendChild(modelChoice("recommended",
          tr("setup.recommended"), sug.recommendation));
        (sug.alternatives || []).forEach(function (m, i) {
          models.appendChild(modelChoice("alt-" + i,
            tr("setup.alternative"), m));
        });
      }
      card.appendChild(models);
      var model = chosenModel();
      if (model) {
        var consent = el("label", "fs-consent");
        var box = el("input");
        box.type = "checkbox";
        box.checked = state.consent;
        box.addEventListener("change", function () {
          state.consent = box.checked;
          state.error = "";
        });
        consent.appendChild(box);
        consent.appendChild(el("span", null, tr("setup.consent", {
          size: Number(model.sizeGb).toFixed(2),
        })));
        card.appendChild(consent);
      }
    } else {
      card.appendChild(el("h2", null, tr("setup.privacyTitle")));
      card.appendChild(el("p", "fs-body", tr("setup.privacyBody")));
      var ul = el("ul", "fs-privacy");
      ["setup.privacy1", "setup.privacy2", "setup.privacy3", "setup.privacy4"]
        .forEach(function (key) { ul.appendChild(el("li", null, tr(key))); });
      card.appendChild(ul);
      if (!state.reopen) {
        card.appendChild(el("p", "fs-note",
          tr("setup.accountTitle") + ": " + tr("setup.accountBody")));
      }
    }
    if (!hasTauri) {
      card.appendChild(el("p", "fs-note", tr("setup.previewNote")));
    }
    if (state.error) card.appendChild(el("p", "fs-error", state.error));
  }

  function cell(label, value, sub) {
    var c = el("div", "fs-cell");
    c.appendChild(el("div", "fs-label", label));
    var v = el("div", "fs-value");
    v.appendChild(el("bdi", null, value));
    c.appendChild(v);
    if (sub) c.appendChild(el("div", "fs-sub", sub));
    return c;
  }

  function modelChoice(value, badge, m) {
    return choice("fs-model", value, m.name,
      badge + " · " + tr("setup.sizeOnDisk", {
        size: Number(m.sizeGb).toFixed(2),
      }) + " · " + m.repo + "/" + m.file, {
        checked: state.modelChoice === value,
        onPick: function (v) { state.modelChoice = v; render(); },
      });
  }

  function renderPull(card) {
    var pull = state.pull || {};
    card.appendChild(el("h2", null, tr("setup.finishTitle")));
    card.appendChild(el("p", "fs-body", tr("setup.finishBody")));
    var bar = el("div", "fs-pull-bar");
    var fill = el("i");
    fill.style.width = (pull.percent || 0) + "%";
    bar.appendChild(fill);
    card.appendChild(bar);
    card.appendChild(el("p", "fs-pull-status", pull.message || ""));
    if (pull.failed) {
      card.appendChild(el("p", "fs-error", pull.message));
    }
    var foot = el("div", "fs-foot");
    if (!pull.done && !pull.failed && pull.jobId) {
      var cancel = el("button", "fs-btn danger", tr("setup.cancelPull"));
      cancel.type = "button";
      cancel.addEventListener("click", function () {
        invoke("falcon_model_pull_cancel", { jobId: pull.jobId })
          .catch(function () {});
      });
      foot.appendChild(cancel);
    }
    foot.appendChild(el("span", "fs-spacer"));
    var enter = el("button", "fs-btn primary", tr("setup.enter"));
    enter.type = "button";
    enter.disabled = !pull.done && !pull.failed;
    enter.addEventListener("click", closeToApp);
    foot.appendChild(enter);
    card.appendChild(foot);
  }

  function render() {
    if (!state.open) return;
    root.innerHTML = "";
    var wrap = el("div", "fs-wrap");
    var card = el("div", "fs-card");
    var head = el("div", "fs-head");
    var tile = el("div", "fs-tile");
    var img = document.createElement("img");
    img.src = "assets/brand/svg/falcon-flat.svg";
    img.alt = "Falcon";
    tile.appendChild(img);
    head.appendChild(tile);
    var brand = el("div", "fs-brand");
    brand.appendChild(el("b", null, "FALCON"));
    brand.appendChild(el("span", null, tr("setup.tagline")));
    head.appendChild(brand);
    if (!state.pull) {
      head.appendChild(el("span", "fs-step-count", tr("setup.stepOf", {
        current: state.step, total: TOTAL,
      })));
    }
    card.appendChild(head);
    if (!state.pull) {
      var progress = el("div", "fs-progress");
      var fill = el("i");
      fill.style.width = Math.round((state.step / TOTAL) * 100) + "%";
      progress.appendChild(fill);
      card.appendChild(progress);
      renderStep(card);
      var foot = el("div", "fs-foot");
      var back = el("button", "fs-btn", tr("setup.back"));
      back.type = "button";
      back.disabled = state.step === 1;
      back.addEventListener("click", function () {
        state.step = Math.max(1, state.step - 1);
        state.error = "";
        render();
      });
      foot.appendChild(back);
      var skip = el("button", "fs-skip",
        tr(state.reopen ? "common.cancel" : "setup.skipSetup"));
      skip.type = "button";
      skip.addEventListener("click", function () {
        if (state.reopen) closeToApp();
        else skipSetup();
      });
      foot.appendChild(skip);
      foot.appendChild(el("span", "fs-spacer"));
      var next = el("button", "fs-btn primary",
        state.step === TOTAL
          ? (state.reopen ? tr("setup.enter") : tr("setup.toAccount"))
          : tr("setup.next"));
      next.type = "button";
      next.disabled = state.step === 2 && state.scanState === "running";
      next.addEventListener("click", onNext);
      foot.appendChild(next);
      card.appendChild(foot);
    } else {
      renderPull(card);
    }
    wrap.appendChild(card);
    root.appendChild(wrap);
  }

  function onNext() {
    if (state.step === 4 && chosenModel() && !state.consent) {
      state.error = tr("setup.consentRequired");
      render();
      return;
    }
    state.error = "";
    if (state.step < TOTAL) {
      state.step += 1;
      render();
      if (state.step === 2 && state.scanState === "idle") runScan();
      return;
    }
    finishWizard();
  }

  function openWizard(reopen) {
    state.open = true;
    state.reopen = !!reopen;
    state.step = 1;
    state.error = "";
    state.pull = null;
    root.classList.add("open");
    document.documentElement.setAttribute("data-auth", "locked");
    var auth = document.getElementById("falcon-auth-root");
    if (auth) auth.classList.remove("open");
    render();
  }

  function hideWizard() {
    state.open = false;
    root.classList.remove("open");
    root.innerHTML = "";
  }

  function skipSetup() {
    // Skipping still records completion once signed in, so the
    // wizard does not come back on every launch.
    pending = { choices: choices(), model: null, skipped: true };
    hideWizard();
    if (window.FalconAuth) window.FalconAuth.showForm("create");
  }

  function finishWizard() {
    var model = chosenModel();
    if (state.reopen) {
      applyChoices({
        choices: choices(),
        model: state.consent ? model : null,
      }, true);
      return;
    }
    pending = {
      choices: choices(),
      model: state.consent ? model : null,
    };
    hideWizard();
    if (!hasTauri) {
      try { localStorage.setItem("falcon-setup-done", "1"); } catch (e) {}
    }
    if (window.FalconAuth) window.FalconAuth.showForm("create");
  }

  function closeToApp() {
    hideWizard();
    state.pull = null;
    if (window.FalconAuth) window.FalconAuth.unlockNow();
    if (window.FalconRefresh) window.FalconRefresh();
  }

  // Apply engine + flag, then the optional pull. Runs signed in:
  // after the account step (beforeUnlock) or from Settings.
  function applyChoices(job, fromSettings) {
    if (applying) return;
    applying = true;
    var work = Promise.resolve();
    if (hasTauri && job.choices.engine) {
      work = work.then(function () {
        return invoke("falcon_engine_switch", {
          engineId: job.choices.engine,
        }).catch(function () {});
      });
    }
    if (hasTauri) {
      work = work.then(function () {
        return invoke("falcon_setup_complete", { choices: job.choices })
          .catch(function () {});
      });
    }
    work.then(function () {
      applying = false;
      if (job.model && hasTauri) {
        startPull(job.model);
      } else if (fromSettings) {
        state.pull = {
          done: true, percent: 100,
          message: tr("setup.pullSkipped"),
        };
        state.open = true;
        root.classList.add("open");
        render();
      } else {
        closeToApp();
      }
    });
  }

  function startPull(model) {
    state.pull = {
      jobId: null, done: false, failed: false, percent: 0,
      message: tr("download.contacting"),
    };
    state.open = true;
    root.classList.add("open");
    document.documentElement.setAttribute("data-auth", "locked");
    render();
    invoke("falcon_model_pull_start", {
      request: {
        model: { repo: model.repo, file: model.file, revision: null },
        projector: null,
        force: false,
      },
    }).then(function (job) {
      state.pull.jobId = job.id;
      pollPull(job);
    }).catch(function (err) {
      state.pull.failed = true;
      state.pull.message = tr("setup.pullFailed", { error: String(err) });
      render();
    });
  }

  function pollPull(job) {
    var phase = job.state;
    if (phase === "completed") {
      state.pull.done = true;
      state.pull.percent = 100;
      state.pull.message = tr("setup.pullDone", {
        name: job.modelName || job.model.file,
      });
      render();
      return;
    }
    if (phase === "failed" || phase === "cancelled") {
      state.pull.failed = true;
      state.pull.message = tr("setup.pullFailed", {
        error: job.error || phase,
      });
      render();
      return;
    }
    if (phase === "queued" || phase === "checkingDisk") {
      state.pull.message = tr("download.contacting");
    } else if (phase === "verifying") {
      state.pull.message = tr("download.verifying");
    } else if (phase === "registering") {
      state.pull.message = tr("download.registering");
    } else if (job.totalBytes) {
      state.pull.percent = Math.max(0, Math.min(100,
        Math.round((job.downloadedBytes || 0) / job.totalBytes * 100)));
      state.pull.message = tr("download.progressLine", {
        downloaded: fmtBytes(job.downloadedBytes || 0),
        total: fmtBytes(job.totalBytes),
        percent: state.pull.percent,
      });
    } else if (job.downloadedBytes) {
      state.pull.message = tr("download.progressUnknown", {
        downloaded: fmtBytes(job.downloadedBytes),
      });
    }
    render();
    setTimeout(function () {
      invoke("falcon_model_pull_get", { jobId: state.pull.jobId })
        .then(pollPull)
        .catch(function (err) {
          state.pull.failed = true;
          state.pull.message = tr("setup.pullFailed", {
            error: String(err),
          });
          render();
        });
    }, 600);
  }

  // Called by accounts.js when the user enters the workspace.
  // Returns true when setup took over the screen (pull running);
  // the pull finish button then unlocks for real.
  function beforeUnlock() {
    if (!pending) return false;
    var job = pending;
    pending = null;
    if (!hasTauri) return false;
    applyChoices(job, false);
    return !!(job.model);
  }

  // First-launch gate. accounts.js waits on this before deciding
  // between the wizard and the sign-in screen.
  var gate = (function () {
    if (!hasTauri) {
      var done = false;
      try { done = localStorage.getItem("falcon-setup-done") === "1"; }
      catch (e) {}
      if (!done) {
        // Preview: wizard first, labelled as a preview on screen.
        openWizard(false);
        return Promise.resolve(true);
      }
      return Promise.resolve(false);
    }
    return invoke("falcon_setup_state").then(function (st) {
      if (st && !st.completed) {
        openWizard(false);
        return true;
      }
      return false;
    }).catch(function () {
      // If the state check itself fails, fall back to sign-in
      // rather than trapping the user in setup.
      return false;
    });
  })();

  if (window.FalconI18n) {
    window.FalconI18n.onChange(function () {
      if (state.open) render();
    });
  }

  // Alt+Arrow moves between steps, same as the old Astrolabe.
  document.addEventListener("keydown", function (event) {
    if (!state.open || state.pull || !event.altKey) return;
    var rtl = document.documentElement.dir === "rtl";
    if (event.key === "ArrowRight") {
      event.preventDefault();
      if (rtl) { state.step = Math.max(1, state.step - 1); render(); }
      else onNext();
    } else if (event.key === "ArrowLeft") {
      event.preventDefault();
      if (rtl) onNext();
      else { state.step = Math.max(1, state.step - 1); render(); }
    }
  });

  // Settings re-open button (markup in index.html).
  document.addEventListener("click", function (event) {
    var btn = event.target.closest
      ? event.target.closest("#setupReopenBtn") : null;
    if (btn) openWizard(true);
  });

  window.FalconSetup = {
    gate: gate,
    isOpen: function () { return state.open; },
    open: function () { openWizard(true); },
    beforeUnlock: beforeUnlock,
  };
})();
