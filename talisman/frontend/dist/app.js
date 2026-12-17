// Astrolabe wizard. Static SPA, no build step, no external
// requests. Inside Tauri it calls the real Rust commands
// (scan_hardware, install_defaults, build_install_plan,
// execute_install, launch_installed) and listens for install
// progress events. In a plain browser it runs as a labelled
// preview with sample scan data, so the screens can be reviewed
// without the app shell.
//
// Honesty rules: Install is enabled only when the Rust plan
// says executable (Linux per-user, portable or custom mode).
// System-wide mode is shown disabled with its reason, the
// browser preview never installs, a placeholder payload is
// named as one before and after installing, and Astrolabe
// downloads nothing; a chosen model is recorded for FALCON
// first run.
(function () {
  "use strict";

  var TOTAL_STEPS = 7;
  var invoke = window.__TAURI__ && window.__TAURI__.core
    ? window.__TAURI__.core.invoke
    : null;
  var isPreview = !invoke;

  var state = {
    lang: "en",
    step: 1,
    scan: null,          // ScanReport from Rust, or preview sample
    scanState: "idle",   // idle, running, done, error
    scanError: "",
    defaults: null,
    engine: "auto",      // auto, cpu, vulkan (own is never selectable)
    modelChoice: "skip", // skip, recommended, alt-0, alt-1, ...
    modelConsent: false,
    locationMode: "per_user",
    customPath: "",
    plan: null,
    planError: "",
    installing: false,
    installEvents: [],
    installReport: null,
    installError: "",
    launchNote: ""
  };

  function t(key, vars) {
    var table = window.ASTROLABE_I18N[state.lang] || window.ASTROLABE_I18N.en;
    var text = table[key] || window.ASTROLABE_I18N.en[key] || key;
    if (vars) {
      Object.keys(vars).forEach(function (name) {
        text = text.replace("{" + name + "}", String(vars[name]));
      });
    }
    return text;
  }

  function esc(value) {
    return String(value == null ? "" : value)
      .replace(/&/g, "&amp;").replace(/</g, "&lt;")
      .replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  }

  function fmtBytes(bytes) {
    if (bytes == null) return t("unknown");
    var gib = bytes / (1024 * 1024 * 1024);
    if (gib >= 1) return gib.toFixed(1) + " GiB";
    return Math.round(bytes / (1024 * 1024)) + " MiB";
  }

  function engineLabel(engine) {
    if (engine === "vulkan") return t("engineVulkan");
    return t("engineCpu");
  }

  function autoEngine() {
    return state.scan ? state.scan.auto_engine : "cpu";
  }

  function resolvedEngine() {
    return state.engine === "auto" ? autoEngine() : state.engine;
  }

  function chosenModel() {
    if (!state.scan || state.modelChoice === "skip") return null;
    var s = state.scan.suggestion;
    if (state.modelChoice === "recommended") return s.recommendation;
    var index = Number(state.modelChoice.replace("alt-", ""));
    return s.alternatives[index] || null;
  }

  function tierPlain() {
    if (!state.scan) return t("plainUnknown");
    var key = {
      floor: "plainFloor",
      standard8: "plainStandard8",
      standard16: "plainStandard16",
      large32: "plainLarge32"
    }[state.scan.tier_key];
    return key ? t(key) : t("plainUnknown");
  }

  // ---- Preview sample data (browser only, always labelled) ----
  function previewScan() {
    function model(name, repo, file, size, ram) {
      return {
        name: name, repo: repo, file: file, size_gb: size,
        quant: "Q4_K_M", estimated_ram_gb_at_8k: ram,
        reason: "", pull_command: "falcon pull " + repo + "/" + file
      };
    }
    return {
      os: "linux", arch: "x86_64",
      cpu_brand: "Sample CPU (preview)", cpu_vendor: "Sample",
      logical_cores: 8, physical_cores: 4,
      avx2: true, fma: true, avx512f: false,
      ram_total_bytes: 16 * 1024 * 1024 * 1024,
      ram_available_bytes: 11 * 1024 * 1024 * 1024,
      gpus: [{
        name: "Sample integrated GPU (preview)", vendor: "Intel",
        driver: null, dedicated_memory_bytes: null,
        shared_memory_bytes: null, proven_apis: []
      }],
      vulkan_loader_present: true,
      disk: {
        mount_point: "/home",
        total_bytes: 256 * 1024 * 1024 * 1024,
        available_bytes: 120 * 1024 * 1024 * 1024
      },
      tier_key: "standard16",
      auto_engine: "cpu",
      suggestion: {
        tier: "Standard16",
        tier_label: "16 GB class",
        recommendation: model("Qwen2.5-3B-Instruct",
          "bartowski/Qwen2.5-3B-Instruct-GGUF",
          "Qwen2.5-3B-Instruct-Q4_K_M.gguf", 1.93, 3.3),
        alternatives: [
          model("Qwen2.5-Coder-3B-Instruct",
            "bartowski/Qwen2.5-Coder-3B-Instruct-GGUF",
            "Qwen2.5-Coder-3B-Instruct-Q4_K_M.gguf", 1.93, 3.3),
          model("Qwen2.5-7B-Instruct",
            "bartowski/Qwen2.5-7B-Instruct-GGUF",
            "Qwen2.5-7B-Instruct-Q4_K_M.gguf", 4.68, 5.5)
        ],
        floor_behavior: "", notes: [],
        input: {}
      }
    };
  }

  function loadDefaults() {
    if (isPreview) {
      state.defaults = {
        os: "linux", arch: "x86_64",
        per_user_dir: "/home/user/.local/share/falcon",
        payload_present: false
      };
      return Promise.resolve();
    }
    return invoke("install_defaults").then(function (d) {
      state.defaults = d;
      if (!d.per_user_dir && state.locationMode === "per_user") {
        state.locationMode = "custom";
      }
    }).catch(function () {
      state.defaults = { os: "", arch: "", per_user_dir: null, payload_present: false };
    });
  }

  // Adaptive UI by hardware tier. Floor machines (4 GB class,
  // dual-core, no GPU) get the minimal flat logo, opaque panels
  // and no blur or animation. Standard 8 GB keeps a light blur.
  // Anything stronger gets the full blurry glass logo and panels.
  function applyPerfTier(report) {
    var root = document.documentElement;
    var logo = document.getElementById("brand-logo");
    var weak = !report || report.tier_key === "floor" ||
      (report.ram_total_bytes && report.ram_total_bytes < 6 * 1024 * 1024 * 1024) ||
      (report.physical_cores && report.physical_cores <= 2);
    if (weak) {
      root.dataset.perf = "weak";
      if (logo) logo.src = "astrolabe-logo-minimal.png";
    } else if (report.tier_key === "standard8") {
      root.dataset.perf = "mid";
      if (logo) logo.src = "astrolabe-logo.png";
    } else {
      root.dataset.perf = "full";
      if (logo) logo.src = "astrolabe-logo.png";
    }
  }

  // Before the scan runs, guess from what the webview exposes so
  // a weak machine never paints the heavy version first.
  function guessPerfTier() {
    var cores = navigator.hardwareConcurrency || 4;
    var mem = navigator.deviceMemory || 8;
    if (cores <= 2 || mem <= 4) {
      document.documentElement.dataset.perf = "weak";
      var logo = document.getElementById("brand-logo");
      if (logo) logo.src = "astrolabe-logo-minimal.png";
    }
  }

  function runScan() {
    state.scanState = "running";
    state.scanError = "";
    render();
    var work = isPreview
      ? new Promise(function (resolve) {
          setTimeout(function () { resolve(previewScan()); }, 450);
        })
      : invoke("scan_hardware");
    return work.then(function (report) {
      state.scan = report;
      state.scanState = "done";
      applyPerfTier(report);
    }).catch(function (err) {
      state.scan = null;
      state.scanState = "error";
      state.scanError = String(err);
    }).then(render);
  }

  // Local mirror of plan.rs for the browser preview. The Rust
  // command is authoritative inside the app; both refuse a model
  // without consent. The preview plan is never executable: a
  // browser tab must not install anything.
  function previewPlan(req) {
    if (req.model_name && !req.model_consent) {
      return Promise.reject(t("consentRequired"));
    }
    var dir = req.location_mode === "per_user"
      ? (state.defaults && state.defaults.per_user_dir) || ""
      : req.location_mode === "portable"
        ? "FALCON folder next to Astrolabe (portable)"
        : req.location_mode === "system"
          ? "/usr/local/share/falcon (system-wide)"
          : (req.custom_path || "").trim();
    if (!dir) return Promise.reject(t("customPathRequired"));
    var steps = [
      { kind: "create_dir", detail: dir },
      { kind: "copy_payload", detail: resolvedEngine() },
      { kind: "verify_copy", detail: "" },
      { kind: "write_config", detail: req.language },
      { kind: "create_data_dir", detail: "" },
      { kind: "desktop_entry", detail: "" },
      { kind: "uninstall_script", detail: "" }
    ];
    if (req.model_name) {
      steps.push({
        kind: "record_model",
        detail: req.model_name + " (" + Number(req.model_size_gb).toFixed(2) + " GB)"
      });
    } else {
      steps.push({ kind: "skip_model", detail: "" });
    }
    steps.push({ kind: "launch_offer", detail: "" });
    return Promise.resolve({
      language: req.language,
      engine: resolvedEngine(),
      engine_was_auto: req.engine === "auto",
      model_name: req.model_name,
      location_mode: req.location_mode,
      install_dir: dir,
      steps: steps,
      executable: false,
      not_executable_reason: "",
      not_executable_reason_key: req.location_mode === "system" ? "system_mode" : "preview"
    });
  }

  function planRequest() {
    var model = chosenModel();
    return {
      language: state.lang,
      engine: state.engine,
      auto_engine: autoEngine(),
      model_name: model ? model.name : null,
      model_size_gb: model ? model.size_gb : null,
      model_consent: state.modelConsent,
      location_mode: state.locationMode,
      custom_path: state.customPath || null
    };
  }

  function loadPlan() {
    var req = planRequest();
    var work = isPreview
      ? previewPlan(req)
      : invoke("build_install_plan", { request: req });
    return work.then(function (plan) {
      state.plan = plan;
      state.planError = "";
    }).catch(function (err) {
      state.plan = null;
      state.planError = String(err);
    }).then(render);
  }

  // ---- Install execution ----
  // Progress arrives as Tauri events from execute_install. The
  // listener is registered once; events outside an install are
  // ignored. In the browser preview there is no listener and
  // Install stays disabled.
  if (!isPreview && window.__TAURI__.event && window.__TAURI__.event.listen) {
    window.__TAURI__.event.listen("astrolabe://install-progress", function (event) {
      if (!state.installing) return;
      state.installEvents.push(event.payload);
      if (state.step === 7) render();
    }).catch(function () { /* progress is best effort; the report still returns */ });
  }

  function runInstall() {
    if (isPreview || state.installing || !state.plan || !state.plan.executable) return;
    state.installing = true;
    state.installEvents = [];
    state.installError = "";
    state.installReport = null;
    render();
    invoke("execute_install", { request: planRequest() }).then(function (report) {
      state.installing = false;
      state.installReport = report;
      state.step = 8;
      render(true);
    }).catch(function (err) {
      state.installing = false;
      state.installError = String(err);
      render();
    });
  }

  function progressText(step) {
    var map = {
      validate: "progValidate",
      prepare: "progPrepare",
      copy_payload: "progCopyPayload",
      write_config: "progWriteConfig",
      uninstall_script: "progUninstallScript",
      desktop_entry: "progDesktopEntry",
      verify_copy: "progVerifyCopy",
      install_files: "progInstallFiles",
      done: "progDone",
      rollback: "progRollback"
    };
    return t(map[step] || step);
  }

  function warningText(key) {
    var map = {
      placeholder_payload: "warnPlaceholder",
      model_pending: "warnModelPending",
      no_launch_binary: "warnNoLaunch",
      no_desktop_entry: "warnNoDesktop",
      backup_cleanup_failed: "warnBackupCleanup"
    };
    return t(map[key] || key);
  }

  // ---- Rendering ----
  var els = {};
  ["tagline", "preview-banner", "step-count", "progress", "progress-fill",
   "step-title", "step-body", "step-content", "step-error",
   "back-btn", "next-btn", "skip-btn", "close-note", "theme-toggle"
  ].forEach(function (id) { els[id] = document.getElementById(id); });

  function choice(name, value, title, desc, opts) {
    opts = opts || {};
    var checked = opts.checked ? " checked" : "";
    var disabled = opts.disabled ? " disabled" : "";
    var badge = opts.badge
      ? ' <span class="badge' + (opts.badgeWarn ? " warn" : "") + '">' +
        esc(opts.badge) + "</span>"
      : "";
    return '<label class="choice' + (opts.checked ? " selected" : "") +
      (opts.disabled ? " disabled" : "") + '">' +
      '<input type="radio" name="' + esc(name) + '" value="' + esc(value) + '"' +
      checked + disabled + ">" +
      "<span><span class=\"choice-title\">" + esc(title) + badge + "</span>" +
      '<span class="choice-desc">' + esc(desc) + "</span></span></label>";
  }

  function renderStep1() {
    return '<div class="choice-list" role="radiogroup">' +
      choice("lang", "en", t("langEn"), "English", { checked: state.lang === "en" }) +
      choice("lang", "ar", t("langAr"), "العربية", { checked: state.lang === "ar" }) +
      choice("lang", "fr", t("langFr"), "Français", { checked: state.lang === "fr" }) +
      "</div><p class=\"note\">" + esc(t("langNote")) + "</p>";
  }

  function renderStep2() {
    if (state.scanState === "running") {
      return '<p aria-live="polite">' + esc(t("scanning")) + "</p>";
    }
    if (state.scanState === "error") {
      return '<p class="error">' +
        esc(t("scanError", { error: state.scanError })) + "</p>" +
        '<div class="install-row"><button type="button" class="btn" id="scan-btn">' +
        esc(t("scanAgain")) + "</button></div>";
    }
    if (!state.scan) {
      return "<p>" + esc(t("scanPending")) + "</p>" +
        '<div class="install-row"><button type="button" class="btn primary" id="scan-btn">' +
        esc(t("scanNow")) + "</button></div>";
    }
    var s = state.scan;
    var cores = s.physical_cores
      ? t("cores", { physical: s.physical_cores, logical: s.logical_cores })
      : t("threadsOnly", { logical: s.logical_cores });
    var gpu = s.gpus.length ? s.gpus[0] : null;
    var gpuValue = gpu ? gpu.name : t("noneFound");
    var gpuSub = gpu
      ? (gpu.dedicated_memory_bytes
          ? t("dedicatedVram") + ": " + fmtBytes(gpu.dedicated_memory_bytes)
          : t("sharedMemory"))
      : "";
    var diskValue = s.disk
      ? t("freeOf", { free: fmtBytes(s.disk.available_bytes), total: fmtBytes(s.disk.total_bytes) })
      : t("unknown");
    var cells =
      cell(t("cpu"), s.cpu_brand || t("unknown"), cores) +
      cell(t("ram"), fmtBytes(s.ram_total_bytes),
        t("available", { amount: fmtBytes(s.ram_available_bytes) })) +
      cell(t("gpu"), gpuValue, gpuSub) +
      cell(t("disk"), diskValue, s.disk ? s.disk.mount_point : "");
    var details = [
      t("os") + ": " + (s.os || t("unknown")),
      t("arch") + ": " + (s.arch || t("unknown")),
      "AVX2: " + (s.avx2 ? "yes" : "no") +
        ", FMA: " + (s.fma ? "yes" : "no") +
        ", AVX-512F: " + (s.avx512f ? "yes" : "no"),
      t("vulkanLoader") + ": " + (s.vulkan_loader_present ? t("present") : t("notFound"))
    ];
    s.gpus.forEach(function (g) {
      details.push(t("gpu") + ": " + g.name + " (" + g.vendor + ")" +
        (g.driver ? ", " + t("driver") + ": " + g.driver : "") +
        ", " + t("provenApis") + ": " +
        (g.proven_apis.length ? g.proven_apis.join(", ") : t("notProven")));
    });
    return '<p class="tier-line">' + esc(t("tier")) + ": " +
      esc(s.suggestion.tier_label || s.tier_key) + "</p>" +
      "<p>" + esc(tierPlain()) + "</p>" +
      '<div class="scan-grid">' + cells + "</div>" +
      "<details><summary>" + esc(t("details")) + "</summary>" +
      '<ul class="detail-list">' +
      details.map(function (d) { return "<li>" + esc(d) + "</li>"; }).join("") +
      "</ul></details>" +
      '<div class="install-row"><button type="button" class="btn ghost" id="scan-btn">' +
      esc(t("scanAgain")) + "</button></div>";
  }

  function cell(label, value, sub) {
    return '<div class="scan-cell"><div class="label">' + esc(label) +
      '</div><div class="value">' + esc(value) + "</div>" +
      (sub ? '<div class="sub">' + esc(sub) + "</div>" : "") + "</div>";
  }

  function renderStep3() {
    return '<div class="choice-list" role="radiogroup">' +
      choice("engine", "auto", t("engineAuto"),
        t("engineAutoDesc", { engine: engineLabel(autoEngine()) }),
        { checked: state.engine === "auto" }) +
      choice("engine", "cpu", t("engineCpu"), t("engineCpuDesc"),
        { checked: state.engine === "cpu" }) +
      choice("engine", "vulkan", t("engineVulkan"), t("engineVulkanDesc"),
        { checked: state.engine === "vulkan", badge: t("unverified"), badgeWarn: true }) +
      choice("engine", "own", t("engineOwn"), t("engineOwnDesc"),
        { disabled: true, badge: t("notYet"), badgeWarn: true }) +
      "</div>";
  }

  function modelChoice(value, badge, m) {
    return choice("model", value, m.name,
      badge + " · " + t("sizeOnDisk", { size: m.size_gb.toFixed(2) }) +
      " · " + t("estRam", { size: m.estimated_ram_gb_at_8k.toFixed(1) }) +
      " · " + m.repo + "/" + m.file,
      { checked: state.modelChoice === value });
  }

  function renderStep4() {
    var html = '<div class="choice-list" role="radiogroup">' +
      choice("model", "skip", t("modelSkip"), t("modelSkipDesc"),
        { checked: state.modelChoice === "skip" });
    if (state.scan) {
      var s = state.scan.suggestion;
      html += modelChoice("recommended", t("recommended"), s.recommendation);
      s.alternatives.forEach(function (m, i) {
        html += modelChoice("alt-" + i, t("alternative"), m);
      });
    }
    html += "</div>";
    var model = chosenModel();
    if (model) {
      html += '<label class="consent"><input type="checkbox" id="consent"' +
        (state.modelConsent ? " checked" : "") + "><span>" +
        esc(t("consent", { size: model.size_gb.toFixed(2) })) +
        "</span></label>";
    }
    html += '<p class="note">' + esc(t("noDownloadNote")) + "</p>";
    return html;
  }

  function renderStep5() {
    var perUser = state.defaults && state.defaults.per_user_dir;
    var html = '<div class="choice-list" role="radiogroup">' +
      choice("location", "per_user", t("locPerUser"),
        perUser ? t("locPerUserDesc", { path: perUser }) : t("locPerUserUnknown"),
        { checked: state.locationMode === "per_user", disabled: !perUser }) +
      choice("location", "portable", t("locPortable"), t("locPortableDesc"),
        { checked: state.locationMode === "portable" }) +
      choice("location", "custom", t("locCustom"), t("locCustomDesc"),
        { checked: state.locationMode === "custom" }) +
      choice("location", "system", t("locSystem"), t("locSystemDesc"),
        { disabled: true, badge: t("notYet"), badgeWarn: true }) +
      "</div>";
    if (state.locationMode === "custom") {
      html += '<label class="note" for="custom-path">' +
        esc(t("customPathLabel")) + "</label>" +
        '<input class="text-input" id="custom-path" type="text" value="' +
        esc(state.customPath) + '" autocomplete="off" spellcheck="false">';
    }
    return html;
  }

  function renderStep6() {
    return '<ul class="privacy-list">' +
      ["privacy1", "privacy2", "privacy3", "privacy4"].map(function (key) {
        return "<li>" + esc(t(key)) + "</li>";
      }).join("") + "</ul>";
  }

  function planStepText(step) {
    var map = {
      create_dir: "planCreateDir",
      copy_payload: "planCopyPayload",
      verify_copy: "planVerifyCopy",
      write_config: "planWriteConfig",
      create_data_dir: "planCreateDataDir",
      desktop_entry: "planDesktopEntry",
      uninstall_script: "planUninstallScript",
      record_model: "planRecordModel",
      skip_model: "planSkipModel",
      launch_offer: "planLaunchOffer"
    };
    return t(map[step.kind] || step.kind, { detail: step.detail });
  }

  function renderStep7() {
    var model = chosenModel();
    var langName = { en: t("langEn"), ar: t("langAr"), fr: t("langFr") }[state.lang];
    var rows = [
      [t("summaryLanguage"), langName],
      [t("summaryTier"), state.scan
        ? (state.scan.suggestion.tier_label || state.scan.tier_key)
        : t("unknown")],
      [t("summaryEngine"), engineLabel(resolvedEngine()) +
        (state.engine === "auto" ? " (auto)" : "") +
        (resolvedEngine() === "vulkan" ? " · " + t("unverified") : "")],
      [t("summaryModel"), model
        ? model.name + " · " + t("sizeOnDisk", { size: model.size_gb.toFixed(2) })
        : t("noModel")],
      [t("summaryLocation"), state.plan ? state.plan.install_dir : t("unknown")],
      [t("summaryPayload"), state.defaults && state.defaults.payload_present
        ? t("payloadReal") : t("payloadPlaceholder")]
    ];
    var html = '<table class="summary">' + rows.map(function (row) {
      return "<tr><th>" + esc(row[0]) + "</th><td>" + esc(row[1]) + "</td></tr>";
    }).join("") + "</table>";
    if (state.planError) {
      html += '<p class="error">' + esc(state.planError) + "</p>";
    } else if (state.plan) {
      html += "<h2>" + esc(t("planTitle")) + '</h2><ol class="plan-list">' +
        state.plan.steps.map(function (step) {
          return "<li>" + esc(planStepText(step)) + "</li>";
        }).join("") + "</ol>";
    }
    var canInstall = !isPreview && state.plan && state.plan.executable &&
      !state.installing;
    var note;
    if (state.installing) {
      note = t("installing");
    } else if (isPreview) {
      note = t("installDisabledPreview");
    } else if (state.plan && state.plan.not_executable_reason_key === "system_mode") {
      note = t("installDisabledSystem");
    } else if (state.plan && state.plan.not_executable_reason_key === "non_linux") {
      note = t("installDisabledNonLinux");
    } else if (state.plan && state.plan.executable) {
      note = state.defaults && state.defaults.payload_present
        ? t("installReadyPayload") : t("installReadyPlaceholder");
    } else {
      note = state.plan ? state.plan.not_executable_reason : "";
    }
    html += '<div class="install-row">' +
      '<button type="button" class="btn primary" id="install-btn"' +
      (canInstall ? "" : " disabled") + ' aria-describedby="install-note">' +
      esc(state.installing ? t("installing") : t("install")) + "</button>" +
      '<p class="install-note" id="install-note">' + esc(note) + "</p>" +
      "</div>";
    if (state.installing || state.installEvents.length) {
      var last = state.installEvents[state.installEvents.length - 1];
      var percent = last ? last.percent : 0;
      html += '<div class="install-progress" aria-live="polite">' +
        '<div class="progress" role="progressbar" aria-valuemin="0" ' +
        'aria-valuemax="100" aria-valuenow="' + percent + '">' +
        '<span class="progress-fill" style="width:' + percent + '%"></span></div>' +
        '<ul class="progress-list">' +
        state.installEvents.filter(function (event) {
          return event.status !== "running" || event === last;
        }).map(function (event) {
          return "<li>" + esc(progressText(event.step)) +
            (event.detail ? " · " + esc(event.detail) : "") + "</li>";
        }).join("") + "</ul></div>";
    }
    if (state.installError) {
      html += '<p class="error" role="alert">' +
        esc(t("installFailed", { error: state.installError })) + "</p>" +
        '<p class="note">' + esc(t("rollbackNote")) + "</p>";
    }
    if (isPreview) {
      html += '<div class="install-row"><button type="button" class="btn ghost" id="finish-btn">' +
        esc(t("finishPreview")) + "</button></div>";
    }
    return html;
  }

  function renderFinish() {
    var report = state.installReport;
    if (!report) {
      // Browser preview of the finish screen, labelled as one.
      return '<div class="install-row">' +
        '<button type="button" class="btn primary" disabled aria-describedby="launch-note">' +
        esc(t("launch")) + "</button>" +
        '<p class="install-note" id="launch-note">' +
        esc(t("launchDisabledPlaceholder")) + "</p></div>";
    }
    var rows = [
      [t("summaryPayload"), report.payload_kind === "payload"
        ? t("payloadReal") : t("payloadPlaceholder")],
      [t("finishInstallDir"), report.install_dir],
      [t("finishDataDir"), report.data_dir],
      [t("finishDesktop"), report.desktop_entry || t("unknown")],
      [t("finishUninstall"), report.uninstall_path]
    ];
    var html = '<table class="summary">' + rows.map(function (row) {
      return "<tr><th>" + esc(row[0]) + "</th><td>" + esc(row[1]) + "</td></tr>";
    }).join("") + "</table>";
    if (report.model_pending && report.model_name) {
      html += '<p class="note">' +
        esc(t("finishModelPending", { detail: report.model_name })) + "</p>";
    }
    if (report.warnings && report.warnings.length) {
      html += '<ul class="privacy-list">' + report.warnings.map(function (key) {
        return "<li>" + esc(warningText(key)) + "</li>";
      }).join("") + "</ul>";
    }
    var canLaunch = !!report.launch_path;
    html += '<div class="install-row">' +
      '<button type="button" class="btn primary" id="launch-btn"' +
      (canLaunch ? "" : " disabled") + ' aria-describedby="launch-note">' +
      esc(t("launch")) + "</button>" +
      '<p class="install-note" id="launch-note">' +
      esc(state.launchNote || (canLaunch ? report.launch_path
        : t("launchDisabledPlaceholder"))) + "</p></div>";
    return html;
  }

  var STEP_TEXT = {
    1: ["s1Title", "s1Body"], 2: ["s2Title", "s2Body"],
    3: ["s3Title", "s3Body"], 4: ["s4Title", "s4Body"],
    5: ["s5Title", "s5Body"], 6: ["s6Title", "s6Body"],
    7: ["s7Title", "s7Body"], 8: ["finishTitle", "finishBody"]
  };
  var RENDERERS = {
    1: renderStep1, 2: renderStep2, 3: renderStep3, 4: renderStep4,
    5: renderStep5, 6: renderStep6, 7: renderStep7, 8: renderFinish
  };

  function render(focusTitle) {
    document.documentElement.lang = state.lang;
    document.documentElement.dir = state.lang === "ar" ? "rtl" : "ltr";
    els["tagline"].textContent = t("tagline");
    els["preview-banner"].hidden = !isPreview;
    els["preview-banner"].textContent = t("previewBanner");
    els["theme-toggle"].setAttribute("aria-label", t("themeToggle"));
    els["close-note"].textContent = t("closeNote");

    var shownStep = Math.min(state.step, TOTAL_STEPS);
    els["step-count"].textContent =
      t("stepOf", { current: shownStep, total: TOTAL_STEPS });
    els["progress"].setAttribute("aria-valuenow", String(shownStep));
    els["progress-fill"].style.width =
      Math.round((shownStep / TOTAL_STEPS) * 100) + "%";

    var text = STEP_TEXT[state.step];
    if (state.step === 8 && !state.installReport) {
      text = ["finishTitlePreview", "finishBodyPreview"];
    }
    els["step-title"].textContent = t(text[0]);
    els["step-body"].textContent = t(text[1]);
    els["step-content"].innerHTML = RENDERERS[state.step]();
    els["step-error"].hidden = true;
    els["step-error"].textContent = "";

    els["back-btn"].textContent = t("back");
    els["back-btn"].disabled = state.step === 1 || state.installing;
    els["skip-btn"].hidden = state.step !== 4;
    els["skip-btn"].textContent = t("skip");
    els["next-btn"].hidden = state.step === 7;
    els["next-btn"].textContent = state.step === 8 ? t("startOver") : t("next");
    els["next-btn"].disabled = state.installing ||
      (state.step === 2 && state.scanState === "running");

    bindStepEvents();
    if (focusTitle) els["step-title"].focus();
  }

  function showError(message) {
    els["step-error"].textContent = message;
    els["step-error"].hidden = false;
  }

  function bindStepEvents() {
    var content = els["step-content"];
    content.querySelectorAll('input[name="lang"]').forEach(function (input) {
      input.addEventListener("change", function () {
        state.lang = input.value;
        render(); // RTL flips immediately, same step, same choices
      });
    });
    content.querySelectorAll('input[name="engine"]').forEach(function (input) {
      input.addEventListener("change", function () {
        state.engine = input.value;
        render();
      });
    });
    content.querySelectorAll('input[name="model"]').forEach(function (input) {
      input.addEventListener("change", function () {
        state.modelChoice = input.value;
        if (input.value === "skip") state.modelConsent = false;
        render();
      });
    });
    content.querySelectorAll('input[name="location"]').forEach(function (input) {
      input.addEventListener("change", function () {
        state.locationMode = input.value;
        render();
        var path = document.getElementById("custom-path");
        if (path) path.focus();
      });
    });
    var consent = document.getElementById("consent");
    if (consent) {
      consent.addEventListener("change", function () {
        state.modelConsent = consent.checked;
      });
    }
    var customPath = document.getElementById("custom-path");
    if (customPath) {
      customPath.addEventListener("input", function () {
        state.customPath = customPath.value;
      });
    }
    var scanBtn = document.getElementById("scan-btn");
    if (scanBtn) scanBtn.addEventListener("click", runScan);
    var installBtn = document.getElementById("install-btn");
    if (installBtn) installBtn.addEventListener("click", runInstall);
    var launchBtn = document.getElementById("launch-btn");
    if (launchBtn) {
      launchBtn.addEventListener("click", function () {
        if (!state.installReport) return;
        invoke("launch_installed", { installDir: state.installReport.install_dir })
          .then(function () {
            state.launchNote = t("launched");
            render();
          }).catch(function (err) {
            state.launchNote = t("launchFailed", { error: String(err) });
            render();
          });
      });
    }
    var finishBtn = document.getElementById("finish-btn");
    if (finishBtn) {
      finishBtn.addEventListener("click", function () {
        state.step = 8;
        render(true);
      });
    }
  }

  function goTo(step) {
    state.step = step;
    if (step === 2 && state.scanState === "idle") {
      render(true);
      runScan();
      return;
    }
    if (step === 7) {
      state.plan = null;
      state.planError = "";
      state.installError = "";
      state.installEvents = [];
      render(true);
      loadPlan();
      return;
    }
    render(true);
  }

  function validateStep() {
    if (state.step === 4 && chosenModel() && !state.modelConsent) {
      return t("consentRequired");
    }
    if (state.step === 5 && state.locationMode === "custom" &&
        !state.customPath.trim()) {
      return t("customPathRequired");
    }
    return "";
  }

  els["next-btn"].addEventListener("click", function () {
    if (state.installing) return;
    if (state.step === 7) return; // summary: Install lives in the step
    if (state.step === 8) {
      state.step = 1;
      state.installReport = null;
      state.installEvents = [];
      state.installError = "";
      state.launchNote = "";
      render(true);
      return;
    }
    var problem = validateStep();
    if (problem) {
      showError(problem);
      return;
    }
    goTo(Math.min(state.step + 1, TOTAL_STEPS));
  });
  els["back-btn"].addEventListener("click", function () {
    if (state.installing) return;
    goTo(state.step === 8 ? 7 : Math.max(state.step - 1, 1));
  });
  els["skip-btn"].addEventListener("click", function () {
    state.modelChoice = "skip";
    state.modelConsent = false;
    goTo(5);
  });

  // Keyboard: Tab walks every control (native radios and buttons),
  // Alt+Arrow moves between steps without fighting radio keys.
  document.addEventListener("keydown", function (event) {
    if (!event.altKey) return;
    var rtl = document.documentElement.dir === "rtl";
    if (event.key === "ArrowRight") {
      event.preventDefault();
      (rtl ? els["back-btn"] : els["next-btn"]).click();
    } else if (event.key === "ArrowLeft") {
      event.preventDefault();
      (rtl ? els["next-btn"] : els["back-btn"]).click();
    }
  });

  els["theme-toggle"].addEventListener("click", function () {
    var root = document.documentElement;
    root.dataset.theme = root.dataset.theme === "dark" ? "light" : "dark";
  });
  if (window.matchMedia &&
      window.matchMedia("(prefers-color-scheme: dark)").matches) {
    document.documentElement.dataset.theme = "dark";
  }

  guessPerfTier();
  loadDefaults().then(function () { render(false); });
  render(false);
})();
