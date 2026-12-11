/* Integrated terminal panel (v0.0.2).
   Integration point for the agent loop (chat model -> tool call ->
   proposal): window.FalconTerminal.propose(command, source). The chat
   calls propose(); the user approves in the panel; only Approve runs
   the command. Nothing runs silently: every execution shows live
   output here. Auto-run is session-only (in-memory, default off) and
   never skips approval for destructive commands. The destructive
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

  function invoke(cmd, args) {
    if (!core || typeof core.invoke !== "function") return null;
    return core.invoke(cmd, args || {});
  }

  function $(id) { return document.getElementById(id); }

  function el(tag, cls, text) {
    var n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text !== undefined && text !== null) n.textContent = text;
    return n;
  }

  function fmtTime(unix) {
    try { return new Date(unix * 1000).toLocaleString(); }
    catch (e) { return ""; }
  }

  function exitLabel(run) {
    if (run.killed) return "Killed";
    if (run.exitCode === null || run.exitCode === undefined) return "Running";
    return "Exit " + run.exitCode;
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
      box.appendChild(el("div", "term-line term-dim", "Output appears here. Standard output and errors are shown in different colors."));
      return;
    }
    run.lines.forEach(function (line) {
      box.appendChild(el("div", "term-line " + (line.stream === "err" ? "term-line-err" : "term-line-out"), line.text));
    });
    box.scrollTop = box.scrollHeight;
    var status = $("termRunStatus");
    if (status) status.textContent = "$ " + run.command + "  -  " + exitLabel(run);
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
      list.appendChild(el("p", "meta", "No running commands."));
      return;
    }
    ids.forEach(function (id) {
      var run = runs[id];
      var row = el("div", "term-run-row" + (id === selectedRunId ? " selected" : ""));
      row.appendChild(el("span", "term-run-cmd", run.command));
      if (run.destructive) {
        var tag = el("span", "chip", "Destructive");
        tag.style.color = "var(--danger)";
        tag.style.borderColor = "var(--danger-rim)";
        row.appendChild(tag);
      }
      row.appendChild(el("span", "chip", exitLabel(run)));
      if (!run.done) {
        var kill = el("button", "btn sm danger", null);
        kill.type = "button";
        kill.setAttribute("aria-label", "Kill " + run.command);
        var icon = el("span", "ms sm", "stop");
        kill.appendChild(icon);
        kill.appendChild(document.createTextNode(" Kill"));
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

  function runCommand(command, source) {
    var p = invoke("falcon_terminal_run", { command: command });
    var box = $("termOutput");
    if (!p) {
      if (box) {
        box.innerHTML = "";
        box.appendChild(el("div", "term-line term-line-err", "Terminal runs in the FALCON desktop app, not in a plain browser preview."));
      }
      return;
    }
    p.then(function (res) {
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
      if (box) {
        box.innerHTML = "";
        box.appendChild(el("div", "term-line term-line-err", "Could not start command: " + err));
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
      runCommand(cmd, source || "agent");
      return null;
    }
    var card = el("div", "term-approval-card" + (destructive ? " destructive" : ""));
    var label = el("div", "term-approval-label",
      (destructive ? "Destructive command - approval required" : "Approval requested") +
      (source ? "  -  " + source : ""));
    if (destructive) {
      var warn = el("span", "ms sm", "warning");
      warn.style.verticalAlign = "-4px";
      warn.style.marginRight = "4px";
      label.insertBefore(warn, label.firstChild);
    }
    card.appendChild(label);
    card.appendChild(el("div", "term-approval-cmd", cmd));
    var row = el("div", "row");
    var approve = el("button", "btn primary", null);
    approve.type = "button";
    approve.appendChild(el("span", "ms", "check"));
    approve.appendChild(document.createTextNode(" Approve"));
    approve.addEventListener("click", function () {
      card.remove();
      if (!queue.children.length) showApprovalsEmpty(queue);
      runCommand(cmd, source || "agent");
    });
    var reject = el("button", "btn", null);
    reject.type = "button";
    reject.appendChild(el("span", "ms", "close"));
    reject.appendChild(document.createTextNode(" Reject"));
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

  function showApprovalsEmpty(queue) {
    queue.appendChild(el("p", "meta", "Nothing waiting for approval."));
  }

  /* ---- history ---- */

  function refreshHistory() {
    var list = $("termHistory");
    if (!list) return;
    var p = invoke("falcon_terminal_history");
    if (!p) {
      if (!historyLoaded) {
        list.innerHTML = "";
        list.appendChild(el("p", "meta", "History is available in the FALCON desktop app."));
        historyLoaded = true;
      }
      return;
    }
    p.then(function (entries) {
      list.innerHTML = "";
      if (!entries || !entries.length) {
        list.appendChild(el("p", "meta", "No commands run yet."));
        return;
      }
      entries.forEach(function (entry) {
        var item = el("button", "term-history-item", null);
        item.type = "button";
        item.title = entry.command;
        item.appendChild(el("span", "term-history-cmd", entry.command));
        var meta = (entry.killed ? "Killed" : (entry.exit_code === null || entry.exit_code === undefined ? "?" : "Exit " + entry.exit_code)) +
          "  -  " + fmtTime(entry.started_unix);
        item.appendChild(el("span", "meta", meta));
        item.addEventListener("click", function () {
          var input = $("termInput");
          if (input) { input.value = entry.command; input.focus(); }
        });
        list.appendChild(item);
      });
    }).catch(function () {});
  }

  /* ---- wiring ---- */

  function setAutoRun(on) {
    autoRun = !!on;
    var t = $("termAutoRun");
    if (t) t.setAttribute("aria-checked", autoRun ? "true" : "false");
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

  window.FalconTerminal = {
    propose: propose,
    onShow: onShow,
    isDestructive: isDestructive,
    setAutoRun: setAutoRun,
    run: function (command) { propose(command, "manual"); }
  };

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
