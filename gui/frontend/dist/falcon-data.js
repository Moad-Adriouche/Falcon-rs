// FALCON frontend data seam. The single place page code talks to
// the backend: every method returns a Promise of the shape the
// matching Tauri command in src-tauri/src/commands.rs returns.
// Inside the Tauri app it invokes those commands; in a plain
// browser (no window.__TAURI__) it falls back to identical stub
// shapes, so the page works standalone. chat.send resolves, never
// rejects, so UI code has one path.
(function () {
  var NOT_CONNECTED = "Backend not connected.";
  var MODEL_DIR = "~/.local/share/falcon/models";

  function invoke(name, args) {
    var core = window.__TAURI__ && window.__TAURI__.core;
    if (core && typeof core.invoke === "function") {
      return core.invoke(name, args || {});
    }
    return null;
  }

  // The fallback must stay lazy: passing Promise.reject(...) directly
  // would create a rejected promise on every call, and the engine
  // reports it as unhandled even when the real invoke succeeds and
  // the fallback is thrown away. So a function fallback is called
  // only when there is no Tauri invoke to use.
  function call(name, args, fallback) {
    var result = invoke(name, args);
    if (result) return result;
    if (typeof fallback === "function") return fallback();
    return Promise.resolve(fallback);
  }

  function notConnected() {
    return Promise.reject(new Error(NOT_CONNECTED));
  }

  window.FalconData = {
    connection: {
      getStatus: function () {
        return call("falcon_get_status", null, {
          connected: false,
          server_url: null,
          note: "Backend not connected.",
        });
      },
    },
    models: {
      list: function () {
        return call("falcon_list_models", null, { connected: false, models: [] });
      },
      load: function (model, contextTokens) {
        return call(
          "falcon_load_model",
          { model: model, contextTokens: contextTokens || null },
          notConnected,
        );
      },
      unload: function (model) {
        return call("falcon_unload_model", { model: model }, notConnected);
      },
      // Deletes the weights file and the registry entry for real.
      // Rejects while the server holds the model loaded.
      delete: function (model) {
        return call("falcon_delete_model", { model: model }, notConnected);
      },
    },
    runtime: {
      getStatus: function () {
        return call("falcon_get_runtime", null, {
          connected: false,
          loaded_model: null,
          uptime_secs: null,
        });
      },
    },
    hardware: {
      getInfo: function () {
        return call("falcon_get_hardware", null, {
          connected: false,
          cpu: null,
          gpu: null,
          ram_bytes: null,
        });
      },
    },
    metrics: {
      getSnapshot: function () {
        return call("falcon_get_metrics", null, {
          connected: false,
          tokens_total: null,
          runs_total: null,
          tok_per_sec: null,
        });
      },
    },
    conversations: {
      list: function () {
        return call("falcon_list_conversations", null, {
          connected: false,
          conversations: [],
        });
      },
      // Deletes the conversation JSON files for real. Resolves with
      // the ids actually deleted, so the UI only removes those rows.
      delete: function (ids) {
        return call("falcon_delete_conversations", { ids: ids || [] }, notConnected);
      },
      clearAll: function () {
        return call("falcon_clear_conversations", null, notConnected);
      },
    },
    projects: {
      list: function () {
        return call("falcon_list_projects", null, { connected: false, projects: [] });
      },
    },
    missions: {
      list: function () {
        return call("falcon_list_missions", null, { connected: false, missions: [] });
      },
    },
    mcp: {
      listServers: function () {
        return call("falcon_list_mcp_servers", null, { connected: false, servers: [] });
      },
    },
    apiKeys: {
      list: function () {
        return call("falcon_list_api_keys", null, { connected: false, keys: [] });
      },
      create: function (name, expiresDays) {
        return call(
          "falcon_create_api_key",
          { name: name, expiresDays: expiresDays == null ? null : expiresDays },
          notConnected,
        );
      },
      revoke: function (id) {
        return call("falcon_revoke_api_key", { id: id }, notConnected);
      },
    },
    activity: {
      listRuns: function () {
        return call("falcon_list_runs", null, { connected: false, runs: [] });
      },
    },
    storage: {
      getModelsDir: function () {
        return call("falcon_get_storage", null, {
          connected: false,
          path: MODEL_DIR,
          used_bytes: null,
          free_bytes: null,
          total_bytes: null,
        });
      },
    },
    chat: {
      send: function (request) {
        var req = request || {};
        var result = call(
          "falcon_send_chat",
          {
            model: req.model || "",
            messages: req.messages || [],
            conversationId: req.conversationId || null,
          },
          { connected: false, reply: null, error: NOT_CONNECTED },
        );
        // One path for callers: a failed invoke still resolves.
        return result.catch(function () {
          return { connected: false, reply: null, error: NOT_CONNECTED };
        });
      },
      // Streaming send: onDelta gets each text chunk as it arrives.
      // Resolves when the stream ends; rejects on a failed stream.
      // The channel is only available inside Tauri; in a plain
      // browser it falls back to a single non-streaming send.
      sendStream: function (request) {
        var req = request || {};
        var core = window.__TAURI__ && window.__TAURI__.core;
        if (core && typeof core.invoke === "function" && typeof core.Channel === "function") {
          var channel = new core.Channel();
          channel.onmessage = function (msg) {
            if (msg === "[DONE]") return;
            if (typeof req.onDelta === "function") req.onDelta(msg);
          };
          return core.invoke("falcon_send_chat_stream", {
            model: req.model || "",
            messages: req.messages || [],
            conversationId: req.conversationId || null,
            onDelta: channel,
          });
        }
        return this.send(req).then(function (res) {
          if (res && res.reply && typeof req.onDelta === "function") req.onDelta(res.reply);
          if (res && !res.connected) throw new Error(res.error || NOT_CONNECTED);
        });
      },
    },
  };
})();
