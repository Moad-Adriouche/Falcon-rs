/* Integrated terminal panel (v0.0.2).
   Integration point for the agent loop (chat model -> tool call ->
   proposal): window.FalconTerminal.propose(command, source). The chat
   calls propose(); the user approves in the panel; only Approve runs
   the command. Nothing runs silently: every execution shows live
   output here. Approval is backend-enforced: after the user clicks
   Approve (or auto-run applies) this page asks the backend for a
   one-time token bound to the exact command, then runs with it.
   falcon_terminal_run without a token executes nothing. Auto-run is
   session-only (default off); the opt-in lives in the backend, and
   destructive commands never get an auto-run token. The destructive
   detector below mirrors terminal.rs is_destructive(); the Rust copy
   is the tested reference, keep both in sync. */
(function () {
  "use strict";

  var core = window.__TAURI__ && window.__TAURI__.core;
  var POLL_MS = 300;

  var autoRun = false; // session only, resets when the app closes
  var runs = {}; // runId -> {id, command, startedUnix, lastSeq, lines, done, exitCode, killed, timer}
  var selectedRunId = null;
  var historyLoaded = false;
  var lastHistory = null; // cached so a language switch repaints labels
  var epoch = 0; // bumped on account switch; in-flight work from the old account drops its result

  function invoke(cmd, args) {
    if (!core || typeof core.invoke !== "function") return null;
    return core.invoke(cmd, args || {});
  }

  function $(id) { return document.getElementById(id); }

  function tr(key, params) {
    return window.FalconI18n ? window.FalconI18n.t(key, params) : key;
  }

  function el(tag, cls, text) {
    var n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text !== undefined && text !== null) n.textContent = text;
    return n;
  }

  function fmtTime(unix) {
    try {
      var d = new Date(unix * 1000);
      return window.FalconI18n ? window.FalconI18n.formatDateTime(d) : d.toLocaleString();
    } catch (e) { return ""; }
  }

  function exitLabel(run) {
    if (run.killed) return tr("terminal.killed");
    if (run.exitCode === null || run.exitCode === undefined) return tr("status.running");
    return tr("terminal.exitCode", { code: run.exitCode });
  }

  /* Destructive detector: mirror of terminal.rs is_destructive. */
  function tokenize(cmd) {
    var tokens = [];
    var cur = "";
    var i, ch;
    for (i = 0; i < cmd.length; i++) {
      ch = cmd[i];
      if (/\s/.test(ch) || ";|&<>()`".indexOf(ch) !== -1) {
        if (cur) { tokens.push(cur); cur = ""; }
        if (ch === ">") tokens.push(">");
      } else {
        cur += ch;
      }
    }
    if (cur) tokens.push(cur);
    return tokens.map(function (t) { return t.replace(/^["']+|["']+$/g, ""); });
  }

  function hasFlag(args, short, long) {
    return args.some(function (a) {
      return (a.charAt(0) === "-" && a.slice(0, 2) !== "--" && a.indexOf(short) !== -1) || a === long;
    });
  }

  function isDestructive(cmd) {
    var lower = String(cmd || "").toLowerCase();
    var squashed = lower.replace(/\s+/g, "");
    if (squashed.indexOf(":(){:|:&};:") !== -1) return true;
    var tokens = tokenize(lower);
    var forbidden = ["/", "~", "/*", "/home", "$home", "${home}", "~/*", "~/"];
    var sysDirs = ["/", "/bin", "/sbin", "/usr", "/etc", "/lib", "/lib64", "/boot", "/sys", "/proc", "/dev"];
    var i, t, rest;
    for (i = 0; i < tokens.length; i++) {
      t = tokens[i];
      rest = tokens.slice(i + 1);
      if (t === "mkfs" || t === "shred" || t === "shutdown" || t === "reboot" || t === "poweroff" || t === "halt") return true;
      if (t.indexOf("mkfs.") === 0) return true;
      if (t.indexOf("of=/dev/") === 0) return true;
      if (t === "dd" && rest.some(function (x) { return x.indexOf("of=/dev/") === 0; })) return true;
      if (t === "rm" && hasFlag(rest, "r", "--recursive") &&
          rest.some(function (x) { return x.charAt(0) !== "-" && forbidden.indexOf(x) !== -1; })) return true;
      if ((t === "chmod" || t === "chown") && hasFlag(rest, "r", "--recursive") &&
          rest.some(function (x) { return x === "/" || x === "/*"; })) return true;
      if (t === "mv" && rest.some(function (x) { return x.charAt(0) !== "-" && sysDirs.indexOf(x) !== -1; })) return true;
      if (t === ">" && tokens[i + 1] && (tokens[i + 1].indexOf("/dev/sd") === 0 || tokens[i + 1].indexOf("/dev/nvme") === 0)) return true;
    }
    return false;
  }

  /* ---- output view ---- */

  function renderOutput() {
    var box = $("termOutput");
    if (!box) return;
    box.innerHTML = "";
    var run = selectedRunId ? runs[selectedRunId] : null;
    if (!run) {
      box.appendChild(el("div", "term-line term-dim", tr("terminal.outputHint")));
      return;
    }
    run.lines.forEach(function (line) {
      box.appendChild(el("div", "term-line " + (line.stream === "err" ? "term-line-err" : "term-line-out"), line.text));
    });
    box.scrollTop = box.scrollHeight;
    var status = $("termRunStatus");
    if (status) {
      status.textContent = "";
      status.appendChild(el("bdi", null, "$ " + run.command));
      status.appendChild(document.createTextNode("  -  " + exitLabel(run)));
    }
    var chip = $("termExitChip");
    if (chip) {
      if (run.done) {
        chip.hidden = false;
        chip.textContent = exitLabel(run);
      } else {
        chip.hidden = true;
      }
    }
  }

  function renderRuns() {
    var list = $("termRuns");
    if (!list) return;
    list.innerHTML = "";
    var ids = Object.keys(runs);
    if (!ids.length) {
      list.appendChild(el("p", "meta", tr("terminal.noRunning")));
      return;
    }
    ids.forEach(function (id) {
      var run = runs[id];
      var row = el("div", "term-run-row" + (id === selectedRunId ? " selected" : ""));
      var cmdSpan = el("span", "term-run-cmd");
      cmdSpan.appendChild(el("bdi", null, run.command));
      row.appendChild(cmdSpan);
      if (run.destructive) {
        var tag = el("span", "chip", tr("terminal.destructive"));
        tag.style.color = "var(--danger)";
        tag.style.borderColor = "var(--danger-rim)";
        row.appendChild(tag);
      }
      row.appendChild(el("span", "chip", exitLabel(run)));
      if (!run.done) {
        var kill = el("button", "btn sm danger", null);
        kill.type = "button";
        kill.setAttribute("aria-label", tr("terminal.killCommand", { command: run.command }));
        var icon = el("span", "ms sm", "stop");
        kill.appendChild(icon);
        kill.appendChild(document.createTextNode(" " + tr("terminal.kill")));
        kill.addEventListener("click", function (e) {
          e.stopPropagation();
          killRun(id);
        });
        row.appendChild(kill);
      }
      row.addEventListener("click", function () {
        selectedRunId = id;
        renderRuns();
        renderOutput();
      });
      list.appendChild(row);
    });
  }

  /* ---- run lifecycle ---- */

  function pollRun(run) {
    var p = invoke("falcon_terminal_output", { runId: run.id, after: run.lastSeq });
    if (!p) return;
    p.then(function (res) {
      if (!res || !res.lines) return;
      var added = res.lines.length;
      res.lines.forEach(function (line) {
        run.lines.push(line);
        if (line.seq > run.lastSeq) run.lastSeq = line.seq;
      });
      if (res.done) {
        run.done = true;
        run.exitCode = res.exit_code === undefined ? null : res.exit_code;
        if (run.timer) { clearInterval(run.timer); run.timer = null; }
        refreshHistory();
      }
      // A quiet poll changes nothing on screen: skip both DOM
      // rebuilds when zero new lines arrived and the run is still
      // going. A finished run still renders once for its exit state.
      if (added === 0 && !res.done) return;
      if (run.id === selectedRunId) renderOutput();
      renderRuns();
    }).catch(function () {});
  }

  // auto=true is the auto-run path: the backend checks its own
  // opt-in and the destructive list before issuing a token.
  // auto=false means the user just clicked Approve on this command.
  function runCommand(command, source, auto) {
    var ep = epoch;
    var box = $("termOutput");
    var approve = invoke("falcon_terminal_approve", { command: command, auto: !!auto });
    if (!approve) {
      if (box) {
        box.innerHTML = "";
        box.appendChild(el("div", "term-line term-line-err", tr("terminal.desktopOnly")));
      }
      return;
    }
    var p = approve.then(function (token) {
      if (ep !== epoch) throw "account switched";
      return invoke("falcon_terminal_run", { command: command, approvalToken: token });
    });
    p.then(function (res) {
      if (ep !== epoch) return; // account switched while starting; do not paint the old account's run
      var run = {
        id: res.run_id, command: res.command, startedUnix: res.started_unix,
        destructive: !!res.destructive,
        lastSeq: 0, lines: [], done: false, exitCode: null, killed: false, timer: null
      };
      runs[run.id] = run;
      selectedRunId = run.id;
      run.timer = setInterval(function () { pollRun(run); }, POLL_MS);
      pollRun(run);
      renderRuns();
      renderOutput();
    }).catch(function (err) {
      if (ep !== epoch) return;
      if (box) {
        box.innerHTML = "";
        box.appendChild(el("div", "term-line term-line-err", tr("terminal.couldNotStart", { error: String(err) })));
      }
    });
  }

  function killRun(runId) {
    var run = runs[runId];
    if (!run || run.done) return;
    var p = invoke("falcon_terminal_kill", { runId: runId });
    if (!p) return;
    p.then(function () {
      run.killed = true;
      renderRuns();
      renderOutput();
    }).catch(function () {});
  }

  /* ---- approval queue ---- */

  function propose(command, source) {
    var cmd = String(command || "").trim();
    if (!cmd) return null;
    var queue = $("termApprovals");
    if (!queue) return null;
    var empty = $("termApprovalsEmpty");
    if (empty) empty.remove();
    var destructive = isDestructive(cmd);
    // Auto-run skips the card only for safe commands from approved
    // sources. Destructive commands always wait for approval.
    if (autoRun && !destructive) {
      runCommand(cmd, source || "agent", true);
      return null;
    }
    var card = el("div", "term-approval-card" + (destructive ? " destructive" : ""));
    card.setAttribute("data-destructive", destructive ? "1" : "");
    card.setAttribute("data-source", source || "");
    var label = el("div", "term-approval-label");
    paintApprovalLabel(label, destructive, source);
    card.appendChild(label);
    var cmdBox = el("div", "term-approval-cmd");
    cmdBox.appendChild(el("bdi", null, cmd));
    card.appendChild(cmdBox);
    var row = el("div", "row");
    var approve = el("button", "btn primary", null);
    approve.type = "button";
    approve.appendChild(el("span", "ms", "check"));
    approve.appendChild(el("span", "term-approve-text", " " + tr("terminal.approve")));
    approve.addEventListener("click", function () {
      card.remove();
      if (!queue.children.length) showApprovalsEmpty(queue);
      runCommand(cmd, source || "agent", false);
    });
    var reject = el("button", "btn", null);
    reject.type = "button";
    reject.appendChild(el("span", "ms", "close"));
    reject.appendChild(el("span", "term-reject-text", " " + tr("terminal.reject")));
    reject.addEventListener("click", function () {
      card.remove();
      if (!queue.children.length) showApprovalsEmpty(queue);
    });
    row.appendChild(approve);
    row.appendChild(reject);
    card.appendChild(row);
    queue.appendChild(card);
    return card;
  }

  function paintApprovalLabel(label, destructive, source) {
    label.textContent = "";
    if (destructive) {
      var warn = el("span", "ms sm", "warning");
      warn.style.verticalAlign = "-4px";
      warn.style.marginInlineEnd = "4px";
      label.appendChild(warn);
    }
    label.appendChild(document.createTextNode(
      tr(destructive ? "terminal.destructiveApproval" : "terminal.approvalRequested") +
      (source ? "  -  " + source : "")));
  }

  function showApprovalsEmpty(queue) {
    queue.appendChild(el("p", "meta", tr("terminal.nothingWaiting")));
  }

  /* ---- history ---- */

  function paintHistory(entries) {
    var list = $("termHistory");
    if (!list) return;
    list.innerHTML = "";
    if (!entries || !entries.length) {
      list.appendChild(el("p", "meta", tr("terminal.noCommandsYet")));
      return;
    }
    entries.forEach(function (entry) {
      var item = el("button", "term-history-item", null);
      item.type = "button";
      item.title = entry.command;
      var cmdSpan = el("span", "term-history-cmd");
      cmdSpan.appendChild(el("bdi", null, entry.command));
      item.appendChild(cmdSpan);
      var meta = (entry.killed ? tr("terminal.killed") : (entry.exit_code === null || entry.exit_code === undefined ? "?" : tr("terminal.exitCode", { code: entry.exit_code }))) +
        "  -  " + fmtTime(entry.started_unix);
      item.appendChild(el("span", "meta", meta));
      item.addEventListener("click", function () {
        var input = $("termInput");
        if (input) { input.value = entry.command; input.focus(); }
      });
      list.appendChild(item);
    });
  }

  function refreshHistory() {
    var ep = epoch;
    var list = $("termHistory");
    if (!list) return;
    var p = invoke("falcon_terminal_history");
    if (!p) {
      if (!historyLoaded) {
        list.innerHTML = "";
        list.appendChild(el("p", "meta", tr("terminal.historyDesktopOnly")));
        historyLoaded = true;
      }
      return;
    }
    p.then(function (entries) {
      if (ep !== epoch) return; // account switched; old history must not paint
      lastHistory = entries || [];
      paintHistory(lastHistory);
    }).catch(function () {});
  }

  /* ---- wiring ---- */

  function paintAutoRun() {
    var t = $("termAutoRun");
    if (t) t.setAttribute("aria-checked", autoRun ? "true" : "false");
  }

  // The opt-in lives in the backend; the toggle only flips once the
  // backend confirms. Turning off is local-first so reset() during
  // an account switch never leaves the page believing auto-run is
  // on (the backend opt-in is tied to the old account anyway).
  function setAutoRun(on) {
    on = !!on;
    if (!on) {
      autoRun = false;
      paintAutoRun();
      var off = invoke("falcon_terminal_set_auto_run", { enabled: false });
      if (off) off.catch(function () {});
      return;
    }
    var ep = epoch;
    var p = invoke("falcon_terminal_set_auto_run", { enabled: true });
    if (!p) { autoRun = false; paintAutoRun(); return; }
    p.then(function () {
      if (ep !== epoch) return;
      autoRun = true;
      paintAutoRun();
    }).catch(function () {
      if (ep !== epoch) return;
      autoRun = false;
      paintAutoRun();
    });
  }

  /* Account switch: drop every run, timer, approval and history trace
     of the previous account. Called from the account clear path. */
  function reset() {
    epoch++;
    Object.keys(runs).forEach(function (id) {
      if (runs[id].timer) clearInterval(runs[id].timer);
    });
    runs = {};
    selectedRunId = null;
    historyLoaded = false;
    lastHistory = null;
    setAutoRun(false);
    var queue = $("termApprovals");
    if (queue) { queue.innerHTML = ""; showApprovalsEmpty(queue); }
    var hist = $("termHistory");
    if (hist) { hist.innerHTML = ""; hist.appendChild(el("p", "meta", tr("terminal.noCommandsYet"))); }
    var input = $("termInput");
    if (input) input.value = "";
    renderOutput();
    renderRuns();
  }

  function onShow() {
    refreshHistory();
    renderOutput();
    renderRuns();
  }

  function init() {
    var runBtn = $("termRunBtn");
    var input = $("termInput");
    var toggle = $("termAutoRun");
    if (!runBtn || !input) return; // Terminal page not in this build
    if (!core) {
      var note = $("termNote");
      if (note) note.hidden = false;
      runBtn.disabled = true;
    }
    function submit() {
      var cmd = input.value.trim();
      if (!cmd) return;
      propose(cmd, "manual");
      input.value = "";
      input.focus();
    }
    runBtn.addEventListener("click", submit);
    input.addEventListener("keydown", function (e) {
      if (e.key === "Enter") { e.preventDefault(); submit(); }
    });
    if (toggle) {
      toggle.addEventListener("click", function () { setAutoRun(!autoRun); });
    }
    renderOutput();
    renderRuns();
  }

  if (window.FalconI18n) {
    window.FalconI18n.onChange(function () {
      renderOutput();
      renderRuns();
      if (lastHistory) paintHistory(lastHistory);
      var cards = document.querySelectorAll(".term-approval-card");
      cards.forEach(function (card) {
        var label = card.querySelector(".term-approval-label");
        if (label) paintApprovalLabel(label, card.getAttribute("data-destructive") === "1",
          card.getAttribute("data-source") || "");
        var a = card.querySelector(".term-approve-text");
        if (a) a.textContent = " " + tr("terminal.approve");
        var r = card.querySelector(".term-reject-text");
        if (r) r.textContent = " " + tr("terminal.reject");
      });
      var queue = $("termApprovals");
      if (queue && queue.children.length === 1 && !queue.querySelector(".term-approval-card")) {
        queue.innerHTML = "";
        showApprovalsEmpty(queue);
      }
    });
  }

  window.FalconTerminal = {
    propose: propose,
    onShow: onShow,
    isDestructive: isDestructive,
    setAutoRun: setAutoRun,
    reset: reset,
    run: function (command) { propose(command, "manual"); }
  };

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
