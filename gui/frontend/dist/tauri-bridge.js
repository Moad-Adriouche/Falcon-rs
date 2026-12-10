// FALCON Tauri bridge shim. Isolated on purpose: the prototype stays a
// plain static SPA, and this file is inert in a normal browser.
// It only runs when the Tauri global is present, and it only talks to
// the commands in src/commands.rs (app info, event reporting, and the
// desktop icon get/set pair the Settings picker uses). No prototype
// code depends on it.
(function () {
  var core = window.__TAURI__ && window.__TAURI__.core;
  if (!core || typeof core.invoke !== "function") return;

  // Events are queued until the first invoke succeeds, so errors fired
  // during page load are not lost if IPC is not ready yet.
  var queue = [];
  var ready = false;

  function send(level, message) {
    if (ready) {
      core.invoke("report_frontend_event", { level: level, message: String(message) }).catch(function () {});
    } else {
      queue.push([level, message]);
    }
  }

  function flush() {
    ready = true;
    queue.forEach(function (item) { send(item[0], item[1]); });
    queue = [];
  }

  window.addEventListener("error", function (event) {
    send("error", event.message + " @ " + (event.filename || "?") + ":" + (event.lineno || "?"));
  });

  window.addEventListener("unhandledrejection", function (event) {
    var reason = event.reason;
    var detail = reason && reason.stack ? reason.stack : String(reason);
    send("error", "unhandled rejection: " + detail);
  });

  var origError = console.error.bind(console);
  console.error = function () {
    try { send("error", Array.prototype.join.call(arguments, " ")); } catch (e) {}
    origError.apply(console, arguments);
  };

  function onReady() {
    core.invoke("get_app_info")
      .then(function (info) {
        flush();
        send("info", "bridge ok: " + info.name + " " + info.version);
      })
      .catch(function (err) {
        flush();
        send("error", "get_app_info failed: " + err);
      });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", onReady);
  } else {
    onReady();
  }
})();
