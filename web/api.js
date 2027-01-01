/* MaxNova v6.1 — Real HTTP/Tauri API Client & Reactive State Store
 * Aligned 100% with C:\AI-work\MaxNova-v6-work\swarm-v61\API-CONTRACT-V61.md
 * Zero mock data. Strictly loopback 127.0.0.1.
 */
(function () {
  'use strict';

  const DEFAULT_PORT = 18198;
  const BASE_URL = (location.protocol === 'http:' || location.protocol === 'https:')
    ? location.origin
    : `http://127.0.0.1:${DEFAULT_PORT}`;

  const ENDPOINTS = {
    // Health & operations
    ping:           { method: 'GET',  path: '/api/ping' },
    health:         { method: 'GET',  path: '/health' },
    operation:      id => ({ method: 'GET', path: `/api/operations/${encodeURIComponent(id)}` }),

    // Page 1: Overview
    status:         { method: 'GET',  path: '/api/status' },
    telemetry:      { method: 'GET',  path: '/api/telemetry' },
    serviceStart:   { method: 'POST', path: '/api/service/start' },
    serviceStop:    { method: 'POST', path: '/api/service/stop' },
    chatCancel:     { method: 'POST', path: '/api/chat/cancel' },
    load:           { method: 'POST', path: '/api/load' },
    mode:           { method: 'POST', path: '/api/mode' },
    deviceMode:     { method: 'POST', path: '/api/device-mode' },
    ctxQuickSwitch: { method: 'POST', path: '/api/ctx/quick-switch' },

    // Page 2: Models
    models:         { method: 'GET',  path: '/api/models' },
    modelsScan:     { method: 'POST', path: '/api/models/scan' },
    modelsImport:   { method: 'POST', path: '/api/models/import' },
    modelsSearch:   { method: 'GET',  path: '/api/models/search' },
    modelsIntegrity:{ method: 'POST', path: '/api/models/integrity' },
    modelsUnload:   { method: 'POST', path: '/api/models/unload' },
    modelsDownload: { method: 'POST', path: '/api/models/download' },
    modelsDownloads:{ method: 'GET',  path: '/api/models/downloads' },
    modelsDlCancel: { method: 'POST', path: '/api/models/downloads/cancel' },
    modelsDirs:     { method: 'GET',  path: '/api/models/dirs' },
    modelsDirsPost: { method: 'POST', path: '/api/models/dirs' },

    // Page 3: Tuning
    tuningSchema:   { method: 'GET',  path: '/api/tuning/schema' },
    tuningState:    { method: 'GET',  path: '/api/tuning/state' },
    tuningValidate: { method: 'POST', path: '/api/tuning/validate' },
    tuningApply:    { method: 'POST', path: '/api/tuning/apply' },
    tuningExport:   { method: 'GET',  path: '/api/tuning/export' },
    tuningImport:   { method: 'POST', path: '/api/tuning/import' },
    profiles:       { method: 'GET',  path: '/api/profiles' },
    profilesSave:   { method: 'POST', path: '/api/profiles/save' },
    profilesActivate:{ method: 'POST', path: '/api/profiles/activate' },
    profilesDelete: { method: 'POST', path: '/api/profiles/delete' },
    config:         { method: 'GET',  path: '/api/config' },
    configSave:     { method: 'POST', path: '/api/config' },
    kvStatus:       { method: 'GET',  path: '/api/kv-cache/status' },
    kvExpand:       { method: 'POST', path: '/api/kv-cache/expand' },
    kvClear:        { method: 'POST', path: '/api/kv-cache/clear' },
    kvEvict:        { method: 'POST', path: '/api/kv-cache/evict' },

    // Page 4: Agents
    agentStatus:    { method: 'GET',  path: '/api/agent/status' },
    agentConnect:   { method: 'POST', path: '/api/agent/connect' },
    agentDisconnect:{ method: 'POST', path: '/api/agent/disconnect' },
    agentRestore:   { method: 'POST', path: '/api/agent/restore' },
    agentReadback:  { method: 'POST', path: '/api/agent/readback' },
    agentTest:      { method: 'POST', path: '/api/agent/test' },
    agentConfigure: { method: 'POST', path: '/api/agent/configure' },
    lanStatus:      { method: 'GET',  path: '/api/lan/status' },
    lanEnable:      { method: 'POST', path: '/api/lan/enable' },
    lanRotate:      { method: 'POST', path: '/api/lan/rotate' },
    lanDisable:     { method: 'POST', path: '/api/lan/disable' },

    // Page 5: Bench
    benchRun:       { method: 'POST', path: '/api/bench/run' },
    benchCancel:    { method: 'POST', path: '/api/bench/cancel' },
    benchHistory:   { method: 'GET',  path: '/api/bench/history' },
    benchExport:    { method: 'GET',  path: '/api/bench/export' },
    benchDelete:    id => ({ method: 'DELETE', path: `/api/bench/history/${encodeURIComponent(id)}` }),

    // Page 6: Logs
    logs:           { method: 'GET',  path: '/api/logs' },
    logsExport:     { method: 'GET',  path: '/api/logs/export' },
    logsRotate:     { method: 'POST', path: '/api/logs/rotate' },
    history:        { method: 'GET',  path: '/api/history' },
    historyClear:   { method: 'POST', path: '/api/history/clear' },

    // Page 7: Settings & System
    settings:       { method: 'GET',  path: '/api/settings' },
    settingsSave:   { method: 'POST', path: '/api/settings' },
    preferences:    { method: 'POST', path: '/api/preferences' },
    envCheck:       { method: 'GET',  path: '/api/system/env-check' },
    sysVersion:     { method: 'GET',  path: '/api/system/version' },
    sysBackup:      { method: 'POST', path: '/api/system/backup' },
    sysBackups:     { method: 'GET',  path: '/api/system/backups' },
    sysRestore:     { method: 'POST', path: '/api/system/restore' },
  };

  function isTauri() {
    return !!(window.__TAURI__ && (window.__TAURI__.core?.invoke || window.__TAURI__.invoke));
  }

  async function invokeTauri(cmd, args) {
    const inv = window.__TAURI__?.core?.invoke || window.__TAURI__?.invoke;
    if (!inv) throw new Error('桌面 IPC 接口不可用');
    return inv(cmd, args || {});
  }

  function qs(params) {
    if (!params) return '';
    const sp = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => {
      if (v !== undefined && v !== null && v !== '') sp.set(k, String(v));
    });
    const s = sp.toString();
    return s ? `?${s}` : '';
  }

  async function request(path, options) {
    const opts = Object.assign({ method: 'GET', timeoutMs: 15000 }, options);
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), opts.timeoutMs);
    try {
      const headers = Object.assign({ 'Accept': 'application/json' }, opts.headers);
      let body;
      if (opts.method !== 'GET' && opts.method !== 'HEAD') {
        headers['Content-Type'] = 'application/json';
        body = JSON.stringify(opts.body !== undefined ? opts.body : {});
      }
      const res = await fetch(BASE_URL + path, {
        method: opts.method,
        headers,
        body,
        signal: controller.signal,
      });
      const text = await res.text();
      let data = null;
      if (text) {
        try { data = JSON.parse(text); } catch { data = { raw: text }; }
      }
      if (!res.ok) {
        const msg = (data && (data.error?.message || data.error || data.message)) || `HTTP ${res.status}`;
        const err = new Error(msg);
        err.status = res.status;
        err.code = data?.code || null;
        err.field = data?.field || null;
        err.details = data?.details || null;
        err.data = data;
        throw err;
      }
      return data;
    } finally {
      clearTimeout(timer);
    }
  }

  /* Reactive store */
  const state = {
    connected: false,
    version: 'v6.2.0',
    status: null,
    telemetry: null,
    lastError: null,
    port: DEFAULT_PORT,
    epoch: 0,
  };
  let lastInstanceKey = '';
  let lastModelKey = '';
  const listeners = new Set();

  function getState() { return state; }

  function setState(patch) {
    Object.assign(state, patch);
    listeners.forEach(fn => {
      try { fn(state); } catch (e) { console.error('[MN_API] listener error', e); }
    });
  }

  function subscribe(fn) {
    listeners.add(fn);
    return () => listeners.delete(fn);
  }

  /* Polling loop with error backoff & visibility adaptation */
  let pollTimer = null;
  let pollIntervalMs = 2000;
  let pollFailCount = 0;
  let pollingActive = false;
  let visibilityBound = false;

  let pollBusy = false, seq = 0;
  async function pollOnce() {
    const token = ++seq;
    pollBusy = true;
    try {
      const [status, telemetry] = await Promise.all([
        request(ENDPOINTS.status.path, { timeoutMs: 4000 }),
        request(ENDPOINTS.telemetry.path, { timeoutMs: 4000 }).catch(() => null),
      ]);
      if (token !== seq) return;
      pollFailCount = 0;
      const patch = { connected: true, status, lastError: null };
      patch.telemetry = telemetry;
      if (status && status.version) {
        const verStr = String(status.semver ?? status.version);
        patch.version = verStr.startsWith('v') ? verStr : `v${verStr}`;
      }
      if (status && status.port) patch.port = status.port;
      // Wave 8 (BS-04): invalidate sessionStorage in-flight tasks & bump epoch on backend restart or model/profile switch
      const instKey = `${status?.instance_id || ''}|${status?.pid || ''}`;
      const modelKey = `${status?.configured_profile_id || status?.active_profile_id || ''}|${status?.running_profile_id || ''}|${status?.model_name || ''}`;
      const instChanged = Boolean(lastInstanceKey && instKey !== '|' && instKey !== lastInstanceKey);
      const modelChanged = Boolean(lastModelKey && modelKey !== '||' && modelKey !== lastModelKey);
      if (instChanged) {
        clearAllInFlightTasks();
        patch.epoch = state.epoch + 1;
      } else if (modelChanged) {
        const tasks = getInFlightTasks();
        if (tasks.bench && tasks.bench.model && status?.model_name && tasks.bench.model !== status.model_name) {
          clearInFlightTask('bench');
        }
        patch.epoch = state.epoch + 1;
      }
      if (instKey !== '|') lastInstanceKey = instKey;
      if (modelKey !== '||') lastModelKey = modelKey;
      setState(patch);
    } catch (err) {
      if (token !== seq) return;
      pollFailCount++;
      setState({ connected: false, lastError: err.message || '无法连接后端服务' });
    } finally { if (token === seq) pollBusy = false; }
  }

  function nextPollDelay() {
    const base = document.hidden ? Math.max(pollIntervalMs * 3, 6000) : pollIntervalMs;
    if (pollFailCount <= 0) return base;
    return Math.min(base * Math.pow(2, Math.min(pollFailCount, 4)), 30000);
  }

  function scheduleNextPoll() {
    if (!pollingActive) return;
    if (pollTimer) clearTimeout(pollTimer);
    pollTimer = setTimeout(async () => {
      if (!pollingActive) return;
      if (!pollBusy) await pollOnce();
      scheduleNextPoll();
    }, nextPollDelay());
  }

  function handleVisibilityChange() {
    if (!pollingActive) return;
    if (!document.hidden && !pollBusy) {
      pollFailCount = 0;
      pollOnce().finally(scheduleNextPoll);
    } else {
      scheduleNextPoll();
    }
  }

  function startPolling(intervalMs) {
    stopPolling();
    if (intervalMs) pollIntervalMs = intervalMs;
    pollingActive = true;
    if (!visibilityBound && typeof document !== 'undefined' && document.addEventListener) {
      document.addEventListener('visibilitychange', handleVisibilityChange);
      visibilityBound = true;
    }
    pollOnce().finally(scheduleNextPoll);
  }

  function stopPolling() {
    pollingActive = false;
    if (pollTimer) {
      clearTimeout(pollTimer);
      pollTimer = null;
    }
  }

  /* Standard async operation polling helper (§0.3) */
  async function waitOperation(operationId, onProgress, intervalMs = 500, maxWaitMs = 600000) {
    const start = Date.now();
    while (Date.now() - start < maxWaitMs) {
      const op = await request(ENDPOINTS.operation(operationId).path, { timeoutMs: 5000 });
      if (typeof onProgress === 'function') onProgress(op);
      if (op.state === 'succeeded') return op;
      if (op.state === 'failed') throw new Error(op.error || '操作执行失败');
      await new Promise(r => setTimeout(r, intervalMs));
    }
    throw new Error('操作等待超时');
  }

  /* Session-scoped in-flight task persistence (BS-04: survive page refresh) */
  const TASK_STORE_KEY = 'maxnova.inflight_tasks';
  function getInFlightTasks() {
    try { return JSON.parse(sessionStorage.getItem(TASK_STORE_KEY) || '{}') || {}; }
    catch { return {}; }
  }
  function saveInFlightTask(key, info) {
    try {
      const all = getInFlightTasks();
      all[key] = Object.assign({ started_at: Date.now() }, info || {});
      sessionStorage.setItem(TASK_STORE_KEY, JSON.stringify(all));
    } catch {}
  }
  function clearInFlightTask(key) {
    try {
      const all = getInFlightTasks();
      delete all[key];
      sessionStorage.setItem(TASK_STORE_KEY, JSON.stringify(all));
    } catch {}
  }
  function clearAllInFlightTasks() {
    try { sessionStorage.removeItem(TASK_STORE_KEY); } catch {}
  }

  window.MN_API = {
    BASE_URL,
    ENDPOINTS,
    isTauri,
    invokeTauri,
    request,
    qs,
    getState,
    setState,
    subscribe,
    startPolling,
    stopPolling,
    pollOnce,
    waitOperation,
    getInFlightTasks,
    saveInFlightTask,
    clearInFlightTask,
    clearAllInFlightTasks,

    // Convenience methods aligned with API-CONTRACT-V61.md
    getPing:          ()           => request(ENDPOINTS.ping.path),
    getHealth:        ()           => request(ENDPOINTS.health.path),
    getOperation:     id           => request(ENDPOINTS.operation(id).path),
    getStatus:        ()           => request(ENDPOINTS.status.path),
    getTelemetry:     ()           => request(ENDPOINTS.telemetry.path),
    startService:     body         => request(ENDPOINTS.serviceStart.path, { method: 'POST', body }),
    stopService:      ()           => request(ENDPOINTS.serviceStop.path, { method: 'POST', body: {} }),
    cancelChat:       request_id   => request(ENDPOINTS.chatCancel.path, { method: 'POST', body: { request_id } }),
    loadModel:        body         => request(ENDPOINTS.load.path, { method: 'POST', body }),
    setMode:          body         => request(ENDPOINTS.mode.path, { method: 'POST', body }),
    setDeviceMode:    body         => request(ENDPOINTS.deviceMode.path, { method: 'POST', body }),
    quickSwitchCtx:   body         => request(ENDPOINTS.ctxQuickSwitch.path, { method: 'POST', body }),

    getModels:        params       => request(ENDPOINTS.models.path + qs(params)),
    scanModels:       body         => request(ENDPOINTS.modelsScan.path, { method: 'POST', body }),
    importModel:      body         => request(ENDPOINTS.modelsImport.path, { method: 'POST', body }),
    searchModels:     params       => request(ENDPOINTS.modelsSearch.path + qs(params)),
    checkIntegrity:   model_id     => request(ENDPOINTS.modelsIntegrity.path, { method: 'POST', body: { model_id } }),
    unloadModel:      ()           => request(ENDPOINTS.modelsUnload.path, { method: 'POST', body: {} }),
    downloadModel:    body         => request(ENDPOINTS.modelsDownload.path, { method: 'POST', body }),
    getDownloads:     ()           => request(ENDPOINTS.modelsDownloads.path),
    cancelDownload:   download_id  => request(ENDPOINTS.modelsDlCancel.path, { method: 'POST', body: { download_id } }),
    getModelDirs:     ()           => request(ENDPOINTS.modelsDirs.path),
    updateModelDirs:  body         => request(ENDPOINTS.modelsDirsPost.path, { method: 'POST', body }),

    getTuningSchema:  ()           => request(ENDPOINTS.tuningSchema.path),
    getTuningState:   ()           => request(ENDPOINTS.tuningState.path),
    validateTuning:   body         => request(ENDPOINTS.tuningValidate.path, { method: 'POST', body }),
    applyTuning:      body         => request(ENDPOINTS.tuningApply.path, { method: 'POST', body }),
    exportTuning:     profile_id   => request(ENDPOINTS.tuningExport.path + qs({ profile_id })),
    importTuning:     body         => request(ENDPOINTS.tuningImport.path, { method: 'POST', body }),

    getAgentStatus:   ()           => request(ENDPOINTS.agentStatus.path),
    connectAgent:     body         => request(ENDPOINTS.agentConnect.path, { method: 'POST', body }),
    disconnectAgent:  target       => request(ENDPOINTS.agentDisconnect.path, { method: 'POST', body: { target } }),
    restoreAgent:     target       => request(ENDPOINTS.agentRestore.path, { method: 'POST', body: { target } }),
    readbackAgent:    target       => request(ENDPOINTS.agentReadback.path, { method: 'POST', body: { target } }),
    testAgent:        protocol     => request(ENDPOINTS.agentTest.path, { method: 'POST', body: { protocol } }),

    runBench:         body         => request(ENDPOINTS.benchRun.path, { method: 'POST', body, timeoutMs: 30000 }),
    cancelBench:      operation_id => request(ENDPOINTS.benchCancel.path, { method: 'POST', body: { operation_id } }),
    getBenchHistory:  params       => request(ENDPOINTS.benchHistory.path + qs(params)),
    deleteBenchRun:   id           => request(ENDPOINTS.benchDelete(id).path, { method: 'DELETE' }),

    getLogs:          params       => request(ENDPOINTS.logs.path + qs(params)),
    rotateLogs:       keep_files   => request(ENDPOINTS.logsRotate.path, { method: 'POST', body: { keep_files } }),

    getSettings:      ()           => request(ENDPOINTS.settings.path),
    saveSettings:     body         => request(ENDPOINTS.settingsSave.path, { method: 'POST', body }),
    getEnvCheck:      ()           => request(ENDPOINTS.envCheck.path),
    getSystemVersion: ()           => request(ENDPOINTS.sysVersion.path),
    createBackup:     ()           => request(ENDPOINTS.sysBackup.path, { method: 'POST', body: {} }),
    listBackups:      ()           => request(ENDPOINTS.sysBackups.path),
    restoreBackup:    backup_id    => request(ENDPOINTS.sysRestore.path, { method: 'POST', body: { backup_id } }),

    // Tauri desktop IPC wrappers
    setDarkTitlebar:  dark         => invokeTauri('set_dark_titlebar', { dark }),
    pickDirectory:    opts         => invokeTauri('pick_directory', opts || {}),
    pickFile:         opts         => invokeTauri('pick_file', opts || {}),
    saveFileDialog:   opts         => invokeTauri('save_file_dialog', opts || {}),
  };
})();
