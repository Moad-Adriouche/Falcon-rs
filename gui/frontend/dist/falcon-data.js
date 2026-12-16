// FALCON frontend data seam. The single place page code talks to
// the backend: every method returns a Promise of the shape the
// matching Tauri command in src-tauri/src/commands.rs returns.
// Inside the Tauri app it invokes those commands; in a plain
// browser (no window.__TAURI__) it falls back to identical stub
// shapes, so the page works standalone. chat.send resolves, never
// rejects, so UI code has one path.
(function () {
  // Stub errors are user-visible, so they resolve through i18n
  // at call time (i18n.js loads before this file). The English
  // fallback only fires if i18n.js failed to load.
  function tr(key) {
    return window.FalconI18n ? window.FalconI18n.t(key) : key;
  }
  function notConnectedText() {
    var text = tr("errors.backendNotConnected");
    return text === "errors.backendNotConnected" ? "Backend not connected." : text;
  }
  // Channel marker for a reply that was cut off mid-stream. The
  // NUL bytes keep it apart from model text. The Rust command
  // sends this prefix plus the reason instead of "[DONE]".
  var INCOMPLETE_MARKER = "\u0000FALCON_INCOMPLETE\u0000";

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
    return Promise.reject(new Error(notConnectedText()));
  }

  // A cut-off reply rejects like a failure, but the error carries
  // the partial text and the incomplete flag so the UI can show
  // both honestly instead of a plain "not sent".
  function incompleteError(reason, partial) {
    var err = new Error(reason || tr("errors.replyCutOff"));
    err.incomplete = true;
    err.partial = partial || "";
    return err;
  }

  window.FalconData = {
    connection: {
      getStatus: function () {
        return call("falcon_get_status", null, {
          connected: false,
          server_url: null,
          note: notConnectedText(),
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
      // Explicit pull only: the caller is a button the user just
      // clicked, never a background path. The backend job is
      // polled for progress; cancel leaves a resumable partial.
      // A projectorFile makes it a vision pair pull: both files
      // land and register together, or neither does.
      pull: function (request) {
        var req = request || {};
        var start = call("falcon_model_pull_start", {
          request: {
            model: { repo: req.repo || "", file: req.file || "", revision: null },
            projector: req.projectorFile
              ? { repo: req.repo || "", file: req.projectorFile, revision: null }
              : null,
            force: false,
          },
        }, notConnected);
        return start.then(function (job) {
          function poll(current) {
            if (typeof req.onProgress === "function") {
              req.onProgress({
                downloadedBytes: current.downloadedBytes || 0,
                totalBytes: current.totalBytes || null,
                resumedBytes: current.resumedFromBytes || 0,
                status: current.state,
              });
            }
            if (current.state === "completed") {
              return {
                name: current.modelName || req.file,
                path: current.path,
                source: current.source,
                job: current,
              };
            }
            if (current.state === "cancelled" || current.state === "failed") {
              throw new Error(current.error || ("Pull " + current.state + "."));
            }
            return new Promise(function (resolve) {
              setTimeout(resolve, 500);
            }).then(function () {
              return call("falcon_model_pull_get", { jobId: current.id }, notConnected);
            }).then(poll);
          }
          return poll(job);
        });
      },
      cancelPull: function (repo, file) {
        return call("falcon_model_pull_list", null, notConnected).then(function (jobs) {
          var job = (jobs || []).filter(function (item) {
            return item.model && item.model.repo === repo && item.model.file === file &&
              ["queued", "checkingDisk", "downloading", "verifying", "registering"]
                .indexOf(item.state) !== -1;
          })[0];
          if (!job) return { cancelled: false };
          return call("falcon_model_pull_cancel", { jobId: job.id }, notConnected)
            .then(function () { return { cancelled: true }; });
        });
      },
      pullStatus: function (repo, file) {
        return Promise.all([
          call("falcon_model_pull_list", null, notConnected),
          call("falcon_model_source_list", null, notConnected),
        ]).then(function (parts) {
          var jobs = parts[0] || [];
          var sources = parts[1] || [];
          var job = jobs.filter(function (item) {
            return item.model && item.model.repo === repo && item.model.file === file;
          })[0];
          if (job) {
            return {
              state: job.state === "completed" ? "complete"
                : job.state === "cancelled" || job.state === "failed" ? "partial"
                : "downloading",
              downloadedBytes: job.downloadedBytes || 0,
              totalBytes: job.totalBytes || null,
              source: job.source || null,
            };
          }
          var done = sources.filter(function (item) {
            return item.origin && item.origin.kind === "pull" &&
              item.origin.source && item.origin.source.repo === repo &&
              item.origin.source.file === file;
          })[0];
          if (done) {
            return {
              state: "complete",
              downloadedBytes: done.origin.source.sizeBytes || null,
              totalBytes: done.origin.source.sizeBytes || null,
              source: done.origin.source,
            };
          }
          return { state: "none", downloadedBytes: 0, totalBytes: null, source: null };
        });
      },
      importLocal: function (path, projectorPath) {
        return call("falcon_model_import", {
          request: {
            path: path || "",
            projectorPath: projectorPath || null,
            mode: "registerInPlace",
          },
        }, notConnected);
      },
      // User-triggered update check against recorded pull
      // sources. Resolves {checked, updates: [{name, repo, file,
      // currentSha256, latestSha256}], unknownSource: [names]}.
      // Never called on a timer or at startup.
      checkUpdates: function () {
        return call("falcon_check_model_updates", null, notConnected);
      },
    },
    runtime: {
      getStatus: function () {
        return call("falcon_get_runtime", null, {
          connected: false,
          loaded_model: null,
          loaded_models: [],
          missions: [],
          queue_depth: null,
          ram: null,
          uptime_secs: null,
          error: notConnectedText(),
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
      // Single conversation with its messages, for reopening.
      // falcon_get_conversation resolves {id, title, model,
      // messages: [{role, content, incomplete}]}. In a plain
      // browser it rejects as not connected and the UI says so.
      get: function (id) {
        return call("falcon_get_conversation", { id: id || "" }, notConnected);
      },
      // Content search over titles and message bodies. Resolves
      // the same shape as list, with tags and project on each
      // conversation when the store reports them.
      search: function (query) {
        return call("falcon_search_conversations", {
          query: query || "",
        }, notConnected);
      },
      setStarred: function (id, starred) {
        return call("falcon_set_conversation_starred", {
          id: id || "",
          starred: !!starred,
        }, notConnected);
      },
      setTags: function (id, tags) {
        return call("falcon_set_conversation_tags", {
          id: id || "",
          tags: tags || [],
        }, notConnected);
      },
      // Move to a project by name, or out of any project with
      // null. The project must already exist.
      setProject: function (id, project) {
        return call("falcon_set_conversation_project", {
          id: id || "",
          project: project || null,
        }, notConnected);
      },
      // Export the given conversations to one user-picked file
      // path, as "markdown" or "json". Resolves {path, count}
      // with the number actually written.
      exportToFile: function (ids, format, path) {
        return call("falcon_export_conversations", {
          ids: ids || [],
          format: format || "markdown",
          path: path || "",
        }, notConnected);
      },
    },
    projects: {
      // Each project: {id, name, model, created_unix,
      // conversation_count}. The last three may be absent from
      // older backends; the UI shows only what is reported.
      list: function () {
        return call("falcon_list_projects", null, { connected: false, projects: [] });
      },
      create: function (name, model) {
        return call("falcon_create_project", {
          name: name || "",
          model: model || null,
        }, notConnected);
      },
      // deleteConversations picks the cascade: true deletes the
      // project's conversations too, false keeps them and only
      // unassigns them. Resolves {deleted, conversationsDeleted,
      // conversationsKept}.
      delete: function (name, deleteConversations) {
        return call("falcon_delete_project", {
          name: name || "",
          deleteConversations: !!deleteConversations,
        }, notConnected);
      },
    },
    missions: {
      list: function () {
        return call("falcon_list_missions", null, { connected: false, missions: [] });
      },
    },
    // MCP registry, shared with the CLI. A server is
    // {id, name, command, args, envKeys, transport, enabled,
    // status}. Env values are write-only from here: add sends
    // them once, list returns key names only, and no call in
    // this seam ever receives a value back to render.
    mcp: {
      listServers: function () {
        return call("falcon_list_mcp_servers", null, { connected: false, servers: [] });
      },
      addServer: function (server) {
        var s = server || {};
        return call("falcon_add_mcp_server", {
          name: s.name || "",
          command: s.command || "",
          args: s.args || [],
          env: s.env || {},
        }, notConnected);
      },
      removeServer: function (name) {
        return call("falcon_remove_mcp_server", {
          name: name || "",
        }, notConnected);
      },
      setEnabled: function (name, enabled) {
        return call("falcon_set_mcp_server_enabled", {
          name: name || "",
          enabled: !!enabled,
        }, notConnected);
      },
      // Spawn, initialize, stop. Resolves {ok, serverName,
      // serverVersion} from the handshake; rejects with the
      // spawn or protocol error as reported.
      pingServer: function (name) {
        return call("falcon_ping_mcp_server", {
          name: name || "",
        }, notConnected);
      },
      // Spawn, initialize, tools/list, stop. Resolves
      // {tools: [{name, description}]}. Listing only: running a
      // tool from chat is a separate approval-gated feature.
      listTools: function (name) {
        return call("falcon_list_mcp_tools", {
          name: name || "",
        }, notConnected);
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
      // path is the real configured models folder as the backend
      // resolved it. In a plain browser there is no honest path
      // to show, so it is null and the UI says unknown.
      getModelsDir: function () {
        return call("falcon_get_storage", null, {
          connected: false,
          path: null,
          used_bytes: null,
          free_bytes: null,
          total_bytes: null,
        });
      },
      // Open that folder in the OS file manager (portal-safe on
      // Flatpak). Resolves {path} with what was opened.
      openModelsFolder: function () {
        return call("falcon_open_models_folder", null, notConnected);
      },
    },
    settings: {
      // User-triggered app update check. Resolves
      // {currentVersion, latestVersion, updateAvailable, url,
      // note}. Only ever called from the Settings button.
      checkForUpdates: function () {
        return call("falcon_check_for_updates", null, notConnected);
      },
    },
    account: {
      // Change the signed-in account password. The vault keeps
      // its own separate passphrase and is untouched by this.
      changePassword: function (oldPassword, newPassword) {
        return call("falcon_change_account_password", {
          oldPassword: oldPassword || "",
          newPassword: newPassword || "",
        }, notConnected);
      },
    },
    engines: {
      // Built-in engines only in this build. list resolves with
      // {engines, activeEngineId, acceleration}; in a plain browser
      // it resolves connected:false with an error, so the page can
      // show a backend-down state instead of an empty list.
      list: function () {
        return call("falcon_engines_list", null, {
          connected: false,
          engines: [],
          activeEngineId: null,
          acceleration: null,
          error: notConnectedText(),
        });
      },
      // Resolves with the same shape as list, or {ok:true}.
      switchEngine: function (engineId) {
        return call("falcon_engine_switch", { engineId: engineId }, notConnected);
      },
      assignMission: function (missionId, engineId) {
        return call(
          "falcon_mission_assign_engine",
          { missionId: missionId, engineId: engineId },
          notConnected,
        );
      },
    },
    acceleration: {
      get: function () {
        return call("falcon_acceleration_get", null, {
          connected: false,
          mode: null,
          error: notConnectedText(),
        });
      },
      set: function (mode) {
        return call("falcon_acceleration_set", { mode: mode }, notConnected);
      },
    },
    // Hardware based model suggestion. Read only: it fills the
    // download form, and nothing downloads until the user then
    // clicks Pull (models.pull above) as a separate action.
    suggest: function () {
      return call("falcon_model_suggestion", null, {
        connected: false,
        recommendation: null,
        alternatives: [],
        error: notConnectedText(),
      });
    },
    // Local password vault (Tauri commands owned by the vault
    // module in src-tauri). List returns metadata only, never a
    // password. Reveal is the only call that returns a secret to
    // the frontend, and only on an explicit user action. Copy is
    // done in Rust so the secret never reaches this layer, and the
    // backend clears the clipboard after a short delay. In a plain
    // browser every call reports not connected; nothing is faked.
    vault: {
      status: function () {
        return call("vault_status", null, {
          connected: false,
          exists: null,
          locked: null,
          error: notConnectedText(),
        });
      },
      setup: function (passphrase) {
        return call("vault_setup", { passphrase: passphrase }, notConnected);
      },
      unlock: function (passphrase) {
        return call("vault_unlock", { passphrase: passphrase }, notConnected);
      },
      lock: function () {
        return call("vault_lock", null, notConnected);
      },
      list: function () {
        return call("vault_list", null, notConnected);
      },
      add: function (entry) {
        return call("vault_add", { entry: entry }, notConnected);
      },
      update: function (entry) {
        return call("vault_update", { entry: entry }, notConnected);
      },
      delete: function (id) {
        return call("vault_delete", { id: id }, notConnected);
      },
      reveal: function (id) {
        return call("vault_reveal", { id: id }, notConnected);
      },
      copy: function (id) {
        return call("vault_copy", { id: id }, notConnected);
      },
      generate: function (options) {
        return call("vault_generate", { options: options || {} }, notConnected);
      },
      // Export and import pass one options object through. Export
      // options: { format: "encrypted" | "csv", plaintextConfirmed }.
      // Import options: { format, data } where data is the file
      // text the user picked. The backend decides what it accepts
      // and reports conflicts; the UI never overwrites silently.
      exportVault: function (options) {
        return call("vault_export", options || {}, notConnected);
      },
      importVault: function (options) {
        return call("vault_import", options || {}, notConnected);
      },
      setAutolock: function (minutes) {
        return call("vault_set_autolock", { minutes: minutes }, notConnected);
      },
      changePassphrase: function (oldPassphrase, newPassphrase) {
        return call("vault_change_passphrase", {
          oldPassphrase: oldPassphrase,
          newPassphrase: newPassphrase,
        }, notConnected);
      },
    },
    backup: {
      exportAccount: function (path, overwrite) {
        return call("falcon_backup_export", {
          path: path,
          overwrite: !!overwrite,
        }, notConnected);
      },
      inspect: function (path) {
        return call("falcon_backup_inspect", { path: path }, notConnected);
      },
      restore: function (path, confirmOverwrite) {
        return call("falcon_backup_restore", {
          path: path,
          confirmOverwrite: !!confirmOverwrite,
        }, notConnected);
      },
    },
    chat: {
      // Best effort cancel of the in-flight reply through
      // falcon_cancel_chat, which resolves {cancelled: bool}.
      // In a plain browser there is nothing to cancel, so this
      // resolves {cancelled:false} and the UI stops rendering
      // the stream locally while saying the backend may finish
      // in the background.
      cancel: function (conversationId) {
        var result = invoke("falcon_cancel_chat", {
          conversationId: conversationId || null,
        });
        if (!result) return Promise.resolve({ cancelled: false });
        return result.then(
          function (res) {
            return { cancelled: !!(res && res.cancelled !== false) };
          },
          function () {
            return { cancelled: false };
          },
        );
      },
      send: function (request) {
        var req = request || {};
        var args = {
          model: req.model || "",
          messages: req.messages || [],
          conversationId: req.conversationId || null,
        };
        // Mission routing is opt in: the keys are only sent when
        // the user picked a mission, so the default request keeps
        // its exact previous shape.
        if (req.mission) {
          args.mission = req.mission;
          args.delegate = !!req.delegate;
        }
        var result = call(
          "falcon_send_chat",
          args,
          { connected: false, reply: null, error: notConnectedText(), incomplete: false },
        );
        // One path for callers: a failed invoke still resolves.
        return result.catch(function () {
          return { connected: false, reply: null, error: notConnectedText(), incomplete: false };
        });
      },
      // Streaming send: onDelta gets each text chunk as it arrives.
      // Resolves only when the reply finished cleanly. A cut-off
      // reply rejects with err.incomplete and err.partial set, so
      // partial text is never mistaken for a complete answer. The
      // channel is only available inside Tauri; in a plain browser
      // it falls back to a single non-streaming send.
      sendStream: function (request) {
        var req = request || {};
        var core = window.__TAURI__ && window.__TAURI__.core;
        if (core && typeof core.invoke === "function" && typeof core.Channel === "function") {
          var partial = "";
          var cutOffReason = null;
          var channel = new core.Channel();
          // Delegation status events ride the same channel. The
          // shape is still settling on the backend, so accept an
          // object event, a NUL marked JSON string, or a plain JSON
          // string whose type names a status or delegation. Plain
          // model text is never reinterpreted: a JSON looking chunk
          // without a known type stays text.
          function statusEvent(msg) {
            var ev = null;
            if (msg && typeof msg === "object") ev = msg;
            else if (typeof msg === "string" && msg.charAt(0) === "\u0000") {
              var jsonStart = msg.indexOf("{");
              if (jsonStart === -1) return null;
              try { ev = JSON.parse(msg.slice(jsonStart)); } catch (e) { return null; }
            } else if (typeof msg === "string" && msg.charAt(0) === "{") {
              try { ev = JSON.parse(msg); } catch (e) { return null; }
            }
            if (!ev || typeof ev !== "object") return null;
            var type = String(ev.type || ev.event || ev.kind || "");
            if (type === "status" || type === "delegation" || type === "delegate" ||
                type === "delegation_start" || type === "delegation_end" ||
                ev.delegation || ev.trace) {
              return ev;
            }
            return null;
          }
          channel.onmessage = function (msg) {
            if (msg === "[DONE]") return;
            if (typeof msg === "string" && msg.indexOf(INCOMPLETE_MARKER) === 0) {
              cutOffReason = msg.slice(INCOMPLETE_MARKER.length) || tr("errors.replyCutOff");
              return;
            }
            var ev = statusEvent(msg);
            if (ev) {
              if (typeof req.onStatus === "function") req.onStatus(ev);
              return;
            }
            if (typeof msg !== "string") return;
            partial += msg;
            if (typeof req.onDelta === "function") req.onDelta(msg);
          };
          var streamArgs = {
            model: req.model || "",
            messages: req.messages || [],
            conversationId: req.conversationId || null,
            onDelta: channel,
          };
          if (req.mission) {
            streamArgs.mission = req.mission;
            streamArgs.delegate = !!req.delegate;
          }
          return core
            .invoke("falcon_send_chat_stream", streamArgs)
            .then(function (result) {
              if (cutOffReason) throw incompleteError(cutOffReason, partial);
              // The command may resolve with a delegation trace.
              // Hand it back untouched; the caller renders a card
              // only from fields that are really there.
              return result;
            })
            .catch(function (e) {
              if (e && e.incomplete) throw e;
              // A failed invoke after some text arrived is a
              // cut-off reply too, whatever the backend called it.
              if (partial) {
                throw incompleteError(e && e.message ? e.message : String(e), partial);
              }
              throw e;
            });
        }
        return this.send(req).then(function (res) {
          if (res && typeof req.onStatus === "function") {
            var trace = res.delegations || res.delegation || res.trace;
            if (trace) req.onStatus({ type: "delegation", delegations: trace });
          }
          if (res && res.reply && typeof req.onDelta === "function") req.onDelta(res.reply);
          if (res && res.incomplete) {
            throw incompleteError(res.error || tr("errors.replyCutOff"), res.reply || "");
          }
          if (res && !res.connected) throw new Error(res.error || notConnectedText());
        });
      },
    },
  };
})();
