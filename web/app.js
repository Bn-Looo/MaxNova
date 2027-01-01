/* MaxNova v6.1 — V5 Visual Fidelity Shell & Shared Frontend Components
 * Canonical page hook:
 *   window.MN.registerPage(id, { render?(ctx), mount?(root, ctx), updateTelemetry?(ctx), bind?(root, ctx), unmount?() })
 * Also supports ES module exports from pages/*.js (mount*Page / render* / default / updateOverviewTelemetry / bindOverviewEvents / destroy*).
 */
(function () {
  'use strict';

  const $ = id => document.getElementById(id);
  const esc = x => String(x ?? '')
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;')
    .replaceAll("'", '&#39;');

  const ICONS = [
    'M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z', // 0 overview
    'M2 7l10-5 10 5-10 5zM2 12l10 5 10-5M2 17l10 5 10-5', // 1 models
    'M2 7h5m4 0h11M2 17h11m4 0h5M7 4h4v6H7zM13 14h4v6h-4z', // 2 tuning
    'M8 5H5v6h14V5h-3M12 2v5m-5 4v3a5 5 0 0010 0v-3M12 19v3', // 3 agents
    'M3 18a10 10 0 1118 0M12 14l5-6M5 18h14', // 4 bench
    'M4 4h16v16H4zM8 9h8M8 14h6', // 5 logs
    'M10 3h4l1 3 3-1 2 3-2 3 3 2-1 4-4 0-1 4H9l-1-4H4l-1-4 3-2-2-3 2-3 3 1zM15 12a3 3 0 11-6 0 3 3 0 016 0', // 6 settings
    'M4 4h16v16H4zM8 8h8v8H8zM8 1v3m8-3v3M8 20v3m8-3v3M1 8h3m-3 8h3m16-8h3m-3 8h3', // 7 hardware
    'M8 8h12v13H8zM5 16H3V3h12v2', // 8 copy
    'M5 5l14 14M19 5L5 19', // 9 close
    'M3 6h18M3 12h12M3 18h16', // 10 menu
    'M12 3a6 6 0 009 9 9 9 0 11-9-9z', // 11 moon
    'M12 2v2m0 16v2M4.9 4.9l1.4 1.4m11.4 11.4l1.4 1.4M2 12h2m16 0h2M4.9 19.1l1.4-1.4m11.4-11.4l1.4-1.4M12 8a4 4 0 100 8 4 4 0 000-8z', // 12 sun
  ];

  const LOGO_SVG = window.MN_ICONS?.brand
    ? window.MN_ICONS.brand(28)
    : '<svg class="logo" width="28" height="28" viewBox="0 0 40 40" aria-hidden="true"><rect x="1" y="1" width="38" height="38" rx="8.5" fill="#132230" stroke="#54dfbb" stroke-opacity="0.55" stroke-width="1.2"/><g transform="translate(5.200 5.570) scale(0.740)"><path d="M1 32 13 7h6l4 11-5 10-3-9-6 13zm19 0L32 7h7L27 32Z" fill="#54dfbb"/></g></svg>';

  const ico = (i, n = 18) => window.MN_ICONS?.svg
    ? window.MN_ICONS.svg(i, n)
    : `<svg class="mn-icon" width="${n}" height="${n}" viewBox="0 0 24 24" stroke="currentColor" fill="none" stroke-linecap="round" stroke-linejoin="round" stroke-width="1.8" aria-hidden="true"><path d="${ICONS[i] || ICONS[0]}"/></svg>`;

  const icoBox = (i, n = 16, boxSize = 20) =>
    `<span class="mn-ico-box" style="width:${boxSize}px;height:${boxSize}px">${ico(i, n)}</span>`;

  const btn = (s, f = '', c = '', dis = false) =>
    `<button type="button" class="${esc(c)}"${f ? ` onclick="${f}"` : ''}${dis ? ' disabled' : ''}>${s}</button>`;

  const tag = (s, c = '') =>
    `<span class="tag ${esc(c)}">${s}</span>`;

  const sw = (v, f = '', d = false, label = '切换') =>
    `<button type="button" role="switch" aria-label="${esc(label)}" aria-checked="${!!v}" class="switch ${v ? 'y' : ''}"${f ? ` onclick="${f}"` : ''}${d ? ' disabled' : ''}><i></i></button>`;

  const sel = (a, v, f = '', name = '选项', d = false) =>
    `<select aria-label="${esc(name)}"${f ? ` onchange="${f}"` : ''}${d ? ' disabled' : ''}>${(a || []).map(x => {
      const val = typeof x === 'object' ? x.value : x;
      const lbl = typeof x === 'object' ? x.label : x;
      return `<option value="${esc(val)}"${String(val) === String(v) ? ' selected' : ''}>${esc(lbl)}</option>`;
    }).join('')}</select>`;

  const pair = (t, p, w) =>
    `<div class="pair setting"><div><h3>${t}</h3><p>${p}</p></div>${w}</div>`;

  /* Toast */
  let toastTimer = null;
  function message(s, ms = 2600) {
    const el = $('toast');
    if (!el) return;
    clearTimeout(toastTimer);
    el.textContent = String(s);
    el.hidden = false;
    toastTimer = setTimeout(() => { el.hidden = true; }, ms);
  }

  /* Safe date/time formatters (prevents Invalid Date, normalizes s/ms epochs to local time) */
  function toValidDate(v) {
    if (v === null || v === undefined || v === '') return null;
    if (v instanceof Date) return Number.isNaN(v.getTime()) ? null : v;
    if (typeof v === 'number') {
      if (!Number.isFinite(v)) return null;
      const ms = Math.abs(v) < 1e12 ? v * 1000 : v;
      const d = new Date(ms);
      return Number.isNaN(d.getTime()) ? null : d;
    }
    const s = String(v).trim();
    if (!s) return null;
    if (/^\d+(\.\d+)?$/.test(s)) return toValidDate(Number(s));
    const d = new Date(s);
    return Number.isNaN(d.getTime()) ? null : d;
  }
  const pad2 = n => String(n).padStart(2, '0');
  function fmtTime(v, fallback = '—') {
    const d = toValidDate(v);
    if (!d) return fallback;
    return `${pad2(d.getHours())}:${pad2(d.getMinutes())}:${pad2(d.getSeconds())}`;
  }
  function fmtDate(v, withTime = true, fallback = '—') {
    const d = toValidDate(v);
    if (!d) return fallback;
    const date = `${d.getFullYear()}-${pad2(d.getMonth() + 1)}-${pad2(d.getDate())}`;
    return withTime ? `${date} ${pad2(d.getHours())}:${pad2(d.getMinutes())}:${pad2(d.getSeconds())}` : date;
  }

  /* Modal dialog */
  function popup(t, b, end = '', wide = false) {
    const d = $('modal');
    if (!d) return;
    d.className = wide ? 'wide' : '';
    d.innerHTML = `<div class="bar" style="flex-shrink:0"><h2>${t}</h2>${btn(ico(9), 'MN.closeM()', 'flat')}</div><hr style="flex-shrink:0"><div class="modal-body">${b}</div>${end ? `<div class="row end">${end}</div>` : ''}`;
    if (!d.open) d.showModal();
  }

  function closeM() {
    const d = $('modal');
    if (d && d.open) d.close();
  }

  /* Clipboard */
  async function copy(s) {
    try {
      await navigator.clipboard.writeText(String(s));
      message('已复制到剪贴板');
      return true;
    } catch {
      try {
        const ta = document.createElement('textarea');
        ta.value = String(s);
        ta.style.position = 'fixed';
        ta.style.opacity = '0';
        document.body.appendChild(ta);
        ta.select();
        document.execCommand('copy');
        document.body.removeChild(ta);
        message('已复制到剪贴板');
        return true;
      } catch {
        message('复制失败，请手动复制');
        return false;
      }
    }
  }

  /* Download JSON helper */
  function saveJSON(v, filename = 'MaxNova-config.json') {
    const url = URL.createObjectURL(new Blob([JSON.stringify(v, null, 2)], { type: 'application/json' }));
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 5000);
  }

  /* Theme */
  const THEME_KEY = 'maxnova.theme';
  function applyTheme(theme) {
    const isLight = theme === 'light';
    document.body.classList.toggle('light', isLight);
    try { localStorage.setItem(THEME_KEY, isLight ? 'light' : 'dark'); } catch {}
    if (window.MN_API?.isTauri?.()) {
      window.MN_API.setDarkTitlebar(!isLight).catch(() => {});
    }
    renderNav();
  }

  function getTheme() {
    return document.body.classList.contains('light') ? 'light' : 'dark';
  }

  function toggleTheme() {
    applyTheme(getTheme() === 'light' ? 'dark' : 'light');
  }

  /* EXACT 7 tabs from MaxNova-V5.html — NO chat page */
  const PAGES = [
    { id: 'overview', title: '服务概览', icon: 0 },
    { id: 'models',   title: '模型库',   icon: 1 },
    { id: 'tuning',   title: '性能调优', icon: 2 },
    { id: 'agents',   title: 'Agent 配置', icon: 3, sep: true },
    { id: 'bench',    title: '性能测试', icon: 4 },
    { id: 'logs',     title: '运行记录', icon: 5 },
    { id: 'settings', title: '系统设置', icon: 6, sep: true },
  ];

  const pageModules = new Map();
  const loadingPages = new Set();
  let currentIdx = 0;
  let activeUnmount = null;

  function normalizeModule(mod) {
    if (!mod) return null;
    const def = {};
    if (typeof mod.mount === 'function') def.mount = mod.mount;
    else if (typeof mod.mountAgentsPage === 'function') def.mount = mod.mountAgentsPage;
    else if (typeof mod.mountBenchPage === 'function') def.mount = mod.mountBenchPage;
    else if (typeof mod.mountLogsPage === 'function') def.mount = mod.mountLogsPage;
    else if (typeof mod.mountSettingsPage === 'function') def.mount = mod.mountSettingsPage;

    if (typeof mod.render === 'function') def.render = mod.render;
    else if (typeof mod.renderOverview === 'function') def.render = mod.renderOverview;
    else if (typeof mod.renderModels === 'function') def.render = mod.renderModels;
    else if (typeof mod.default === 'function') def.render = mod.default;

    if (typeof mod.updateTelemetry === 'function') def.updateTelemetry = mod.updateTelemetry;
    else if (typeof mod.updateOverviewTelemetry === 'function') def.updateTelemetry = mod.updateOverviewTelemetry;

    if (typeof mod.bind === 'function') def.bind = mod.bind;
    else if (typeof mod.bindOverviewEvents === 'function') def.bind = mod.bindOverviewEvents;

    if (typeof mod.unmount === 'function') def.unmount = mod.unmount;
    else if (typeof mod.destroyModels === 'function') def.unmount = mod.destroyModels;

    if (typeof mod.headerRight === 'function') def.headerRight = mod.headerRight;
    if (typeof mod.onState === 'function') def.onState = mod.onState;
    return def;
  }

  function registerPage(id, def) {
    pageModules.set(id, normalizeModule(def) || def);
    if (PAGES[currentIdx]?.id === id) renderView();
  }

  async function loadPageModule(id) {
    if (pageModules.has(id) || loadingPages.has(id)) return;
    loadingPages.add(id);
    try {
      const mod = await import(`./pages/${id}.js`);
      if (!pageModules.has(id)) {
        pageModules.set(id, normalizeModule(mod) || mod);
      }
      if (PAGES[currentIdx]?.id === id) renderView();
    } catch (err) {
      console.warn(`[MN] failed to load pages/${id}.js`, err);
      if (PAGES[currentIdx]?.id === id) renderView(true);
    } finally {
      loadingPages.delete(id);
    }
  }

  function renderNav() {
    const side = $('side');
    if (!side) return;
    const st = window.MN_API ? window.MN_API.getState() : { version: 'v6.2.0' };
    const isLight = getTheme() === 'light';
    const tabsHtml = PAGES.map((p, i) =>
      `${p.sep ? '<hr>' : ''}${btn(icoBox(p.icon, 16, 18) + `<span>${esc(p.title)}</span>`, `MN.go(${i})`, i === currentIdx ? 'on' : '')}`
    ).join('');
    const diagBtn = `<button type="button" class="icon-btn" onclick="MN.openDiagnostics()" title="自检中心与诊断导出" aria-label="自检中心">${ico('shield', 16)}</button>`;
    side.innerHTML =
      `<div class="row brand" style="gap:8px">${LOGO_SVG}<span>MaxNova</span></div>` +
      `<nav class="tabs" aria-label="页面切换">${tabsHtml}</nav>` +
      `<footer>${diagBtn}<span class="version" id="app-version">${esc(st.version || 'v6.2.0')}</span>` +
      `<button type="button" class="icon-btn" onclick="MN.toggleTheme()" title="${isLight ? '切换深色主题' : '切换浅色主题'}" aria-label="切换主题">${ico(isLight ? 11 : 12, 16)}</button>` +
      `</footer>`;
  }

  /* Redact personal paths, keys, tokens, and session content for diagnostic export */
  function redactDiagText(raw) {
    return String(raw ?? '')
      .replace(/([A-Za-z]:\\Users\\)[^\\/\s"']+/gi, '$1<USER>')
      .replace(/(authorization\s*[:=]\s*bearer\s+)[^\s"',}]+/gi, '$1[已脱敏]')
      .replace(/(api[_-]?key\s*[:=]\s*["']?)[^\s"',}]+/gi, '$1[已脱敏]')
      .replace(/(token\s*[:=]\s*["']?)[^\s"',}]+/gi, '$1[已脱敏]')
      .replace(/(password\s*[:=]\s*["']?)[^\s"',}]+/gi, '$1[已脱敏]')
      .replace(/sk-[a-zA-Z0-9_-]{12,}/g, '[已脱敏]');
  }

  let diagSeq = 0;
  async function openDiagnostics() {
    const token = ++diagSeq;
    popup(
      `${icoBox('shield', 18, 22)} <span>自检中心</span>`,
      `<div class="empty-state" style="padding:20px"><p>正在执行只读环境、端口、客户端与启动诊断检查…</p></div>`,
      `<button type="button" onclick="MN.closeM()">关闭</button>`,
      true
    );

    const [stRes, envRes, agRes, logRes] = await Promise.allSettled([
      api.getStatus?.() || Promise.resolve(null),
      api.getEnvCheck?.() || Promise.resolve(null),
      api.getAgentStatus?.() || Promise.resolve(null),
      api.getLogs?.({ source: 'all', limit: 60 }) || Promise.resolve(null),
    ]);
    if (token !== diagSeq) return;

    const st = stRes.status === 'fulfilled' ? (stRes.value || {}) : {};
    const env = envRes.status === 'fulfilled' ? (envRes.value || {}) : {};
    const ag = agRes.status === 'fulfilled' ? (agRes.value || {}) : {};
    const logs = logRes.status === 'fulfilled' ? (logRes.value || {}) : {};
    const uiPort = Number(location.port) || 0;
    const srvPort = Number(st.port || 0);
    const portOk = !uiPort || !srvPort || uiPort === srvPort;
    const failInfo = st.last_error || st.startup_failure || null;
    const hw = st.hardware_summary || {};
    const checks = [
      {
        title: '唯一端口一致性',
        ok: portOk && stRes.status === 'fulfilled',
        detail: stRes.status !== 'fulfilled'
          ? '无法连接后端服务，请确认进程是否存活或端口是否被外部程序占用。'
          : (portOk ? `控制台端口 (${uiPort || srvPort}) 与后端监听端口 (${srvPort || '—'}) 一致。`
            : `端口不一致！控制台地址端口 ${uiPort}，但后端报告端口 ${srvPort}。请统一配置后重启。`),
      },
      {
        title: '五态就绪校验（防假就绪）',
        ok: !!st.ready,
        detail: `进程=${st.process_alive ?? (stRes.status === 'fulfilled')} · 监听=${st.port_listening ?? (stRes.status === 'fulfilled')} · 就绪=${!!st.ready} · 可生成=${st.model_generatable ?? !!st.ready}`,
      },
      {
        title: '设备与驱动状态',
        ok: !!(env.igpu_name || hw.igpu_name),
        detail: `${env.igpu_name || hw.igpu_name || '未检测到核显'} · ${hw.dgpu_present || env.dgpu_detected ? '已连接独显扩展坞' : '无独显（纯核显模式）'}`,
      },
      {
        title: '引擎文件与依赖',
        ok: !!(env.fusion_exe_found || env.exl3_exe_found),
        detail: `GGUF=${env.fusion_exe_found ? '就绪' : '缺失'} · EXL3=${env.exl3_exe_found ? '就绪' : '缺失'} · HIP运行时目录=${env.hip_runtime_dir_count ?? '未知'}`,
      },
      {
        title: '系统环境只读体检',
        ok: env.tdr_ok !== false,
        detail: `TdrDelay=${env.tdr_delay_sec != null ? env.tdr_delay_sec + 's' : '系统默认/未读取'} · 锁页内存=${env.lock_memory_privilege != null ? (env.lock_memory_privilege ? '已授予' : '未授予') : '只读未变更'}`,
      },
      {
        title: '客户端端口一致性',
        ok: (() => {
          const targets = ag?.targets || {};
          const items = Object.values(targets).filter(x => x && x.configured_url);
          if (!items.length || !srvPort) return true;
          return items.every(x => String(x.configured_url).includes(`:${srvPort}`));
        })(),
        detail: (() => {
          const targets = ag?.targets || {};
          const stale = Object.entries(targets)
            .filter(([, x]) => x && x.configured_url && srvPort && !String(x.configured_url).includes(`:${srvPort}`))
            .map(([k, x]) => `${k}(${x.configured_url})`);
          return stale.length ? `发现过期配置：${stale.join('、')}，请前往 Agent 配置页一键更新。` : '已接入客户端地址与当前服务一致（或尚未接入）。';
        })(),
      },
    ];

    const failHtml = failInfo ? `
      <div class="note warm" style="margin-top:12px">
        <div class="row" style="gap:6px">${ico('error', 16)}<b>最近一次启动失败诊断</b></div>
        <p>${esc(redactDiagText(typeof failInfo === 'string' ? failInfo : (failInfo.message || failInfo.reason || '启动异常')))}</p>
        ${failInfo.exit_code != null ? `<p>退出码：<code>${esc(failInfo.exit_code)}</code> · 阶段：<code>${esc(failInfo.startup_stage || '未知')}</code></p>` : ''}
        ${failInfo.stderr_tail ? `<pre class="diag-stderr">${esc(redactDiagText(failInfo.stderr_tail))}</pre>` : ''}
        ${failInfo.suggestion ? `<p class="accent">建议：${esc(failInfo.suggestion)}</p>` : ''}
      </div>` : '';

    const bundle = {
      exported_at: new Date().toISOString(),
      sanitized: true,
      redaction_note: '已自动脱敏：个人用户名路径、API Key、Bearer 令牌与对话正文均已剔除。',
      ui_port: uiPort,
      status_summary: {
        ready: !!st.ready,
        service_state: st.service_state || null,
        port: srvPort || null,
        device_mode: st.device_mode || null,
        model_name: st.model_name || null,
        last_error: failInfo ? redactDiagText(JSON.stringify(failInfo)) : null,
      },
      checks,
      env_readonly: env,
      recent_logs_tail: (Array.isArray(logs.entries) ? logs.entries : []).slice(0, 30).map(e => redactDiagText(e?.message || e?.text || String(e))),
    };
    window.__MN_LAST_DIAG__ = bundle;

    const okCount = checks.filter(c => c.ok).length;
    const body = `
      <div class="diag-summary">
        <div class="row" style="gap:8px">${ico(okCount === checks.length ? 'check' : 'warn', 18)}<b>检查完成：${okCount} / ${checks.length} 项正常</b></div>
        <small>只读诊断 · 绝不擅自修改系统注册表或驱动</small>
      </div>
      <div class="diag-grid">
        ${checks.map(c => `
          <div class="diag-item">
            <div class="diag-lead">
              ${icoBox(c.ok ? 'check' : 'warn', 15, 18)}
              <div><h4>${esc(c.title)}</h4><p>${esc(c.detail)}</p></div>
            </div>
            <span class="tag ${c.ok ? 'live' : 'warn'}">${c.ok ? '正常' : '需关注'}</span>
          </div>`).join('')}
      </div>
      ${failHtml}
      <details style="margin-top:10px">
        <summary>在线预览脱敏诊断包内容（导出前可核对无隐私）</summary>
        <pre style="max-height:200px;font-size:11.5px">${esc(JSON.stringify(bundle, null, 2))}</pre>
      </details>
    `;
    const footer =
      `<button type="button" onclick="MN.openDiagnostics()">${ico('refresh', 15)}重新检测</button>` +
      `<button type="button" onclick="MN.go('agents')">前往修复客户端</button>` +
      `<button type="button" class="primary" onclick="MN.saveJSON(window.__MN_LAST_DIAG__, 'MaxNova-Diag-Sanitized.json');MN.toast('已导出脱敏诊断包')">${ico('download', 15)}导出脱敏诊断包</button>` +
      `<button type="button" onclick="MN.closeM()">关闭</button>`;
    popup(`${icoBox('shield', 18, 22)} <span>自检中心</span>`, body, footer, true);
  }

  async function checked(path,opts) {
    const r = await window.MN_API.request(path,opts);
    if (r?.ok === false) throw Error(r.error?.message || r.error || r.message || '后端拒绝操作');
    return r;
  }
  const api = Object.assign(checked, window.MN_API, {request:checked});
  let pending = false;
  function live() {
    const state = api.getState(), s = state.status || {};
    return {...s, port: Number(location.port) || s.port, modelId: s.model_name,
      running: Boolean(state.connected && s.ready)};
  }
  async function action(run, label) {
    if (pending) return message('上一个操作尚未完成');
    pending = true;
    try {
      const s = live();
      if (!api.getState().connected) throw Error('后端未连接');
      const r = await run(s.active_profile_id);
      if (r?.ok === false) throw Error(r.error?.message || r.error || r.message || '操作失败');
      message(r?.message || label);
    } catch(e) { message(e.message, 5000); }
    finally { await api.pollOnce().catch(()=>{}); pending = false; }
  }
  function getCtx() {
    const st = window.MN_API ? window.MN_API.getState() : {};
    return {
      api, getState: live, refresh: api.pollOnce, closeModal: closeM,
      openDiagnostics, redactDiagText,
      onGotoTune: () => go('tuning'),
      onGotoAgent: () => go('agents'),
      onSwitchModel: () => go('models'),
      onCopyApi: copy,
      onStart: () => action(expected_profile_id => api.startService({expected_profile_id,wait:false}), '已请求启动'),
      onStop: () => action(() => api.stopService(), '已请求停止'),
      onCancelLoad: () => action(() => api.stopService(), '已请求取消加载'),
      onQuickContext: ctx_tokens => action(expected_profile_id => api.quickSwitchCtx({expected_profile_id,ctx_tokens,apply_reload:false}), '已提交上下文设置'),
      onToggleSmartSwitch: () => action(() => api.setDeviceMode({ device_mode: 'igpu_only' }), '已切换为手动纯核显模式'),
      onManualDeviceMode: mode => action(() => api.setDeviceMode({ device_mode: mode }), mode === 'dual_gpu' ? '已请求切换为双卡协同' : '已请求切换为纯核显模式'),
      state: st,
      status: st.status || null,
      telemetry: st.telemetry || null,
      go,
      toast: (s,ms) => message(s,Number.isFinite(ms)?ms:3000),
      popup,
      closeM,
      copy,
      saveJSON,
      esc,
      ico,
      icoBox,
      btn,
      tag,
      sw,
      sel,
      pair,
      fmtTime,
      fmtDate,
      getTheme,
      setTheme: applyTheme,
      toggleTheme,
    };
  }

  function renderHeader(mod) {
    const top = $('top');
    if (!top) return;
    const p = PAGES[currentIdx];
    const st = window.MN_API ? window.MN_API.getState() : { connected: false, status: null };
    const s = st.status || {};
    const ready = !!(st.connected && s.ready);
    const needsReload = !!(ready && (
      (s.running_profile_id && s.active_profile_id && s.running_profile_id !== s.active_profile_id) ||
      (s.running_ctx && s.configured_ctx && s.running_ctx !== s.configured_ctx) ||
      s.effective_state?.needs_reload === true
    ));
    const pillText = !st.connected ? '未连接' : ['starting','warming','loading'].includes(s.service_state) ? '加载中' : (needsReload ? '待重启' : (ready ? '运行中' : '已停止'));
    const pillCls = 'pill ' + (needsReload ? 'warn' : (ready ? '' : 'gray'));
    const right = (mod && typeof mod.headerRight === 'function') ? mod.headerRight(getCtx()) : '';
    top.innerHTML =
      `<div class="row"><h1>${esc(p.title)}</h1>${tag(pillText, pillCls)}</div>` +
      `<div class="row">${right}</div>`;
  }

  function renderView(loadFailed = false) {
    const old = $('view');
    if (!old) return;
    const view = old.cloneNode(false);
    old.replaceWith(view);
    if (typeof activeUnmount === 'function') {
      try { activeUnmount(); } catch {}
      activeUnmount = null;
    }
    const p = PAGES[currentIdx];
    const mod = pageModules.get(p.id);
    renderHeader(mod);

    if (!mod) {
      if (loadFailed) {
        view.innerHTML = `<article class="empty-state"><h2>${esc(p.title)}</h2><p>页面模块 pages/${esc(p.id)}.js 尚未就绪。</p></article>`;
      } else {
        loadPageModule(p.id);
        view.innerHTML = `<article class="empty-state"><p>正在加载 ${esc(p.title)}…</p></article>`;
      }
      return;
    }

    const ctx = getCtx();
    if (typeof mod.mount === 'function') {
      view.innerHTML = '';
      const cleanup = mod.mount(view, ctx);
      if (typeof cleanup === 'function') activeUnmount = cleanup;
      else if (cleanup?.destroy) activeUnmount = () => cleanup.destroy();
    } else if (typeof mod.render === 'function') {
      const out = mod.render(ctx);
      if (typeof out === 'string' && out) view.innerHTML = out;
      if (mod.updateTelemetry) mod.updateTelemetry(ctx);
      if (typeof mod.bind === 'function') mod.bind(view, ctx);
      if (typeof mod.unmount === 'function') activeUnmount = mod.unmount;
    }
  }

  function draw() {
    renderNav();
    renderView();
  }

  function go(indexOrId) {
    closeM();
    let idx = typeof indexOrId === 'number'
      ? indexOrId
      : PAGES.findIndex(p => p.id === indexOrId);
    if (idx < 0 || idx >= PAGES.length) idx = 0;
    currentIdx = idx;
    try { history.replaceState(null, '', '#' + PAGES[idx].id); } catch {}
    draw();
    window.scrollTo(0, 0);
  }

  window.MN = {
    $, esc, ICONS, LOGO_SVG, PAGES,
    ico, icoBox, btn, tag, sw, sel, pair, fmtTime, fmtDate,
    message, toast: message, popup, closeM, copy, saveJSON,
    getTheme, setTheme: applyTheme, toggleTheme,
    openDiagnostics, redactDiagText,
    registerPage, go, draw, renderNav, renderHeader, renderView,
  };

  /* Boot */
  try {
    if (localStorage.getItem(THEME_KEY) === 'light') document.body.classList.add('light');
  } catch {}

  const hash = (location.hash || '').replace('#', '');
  const hashIdx = PAGES.findIndex(p => p.id === hash);
  if (hashIdx >= 0) currentIdx = hashIdx;

  draw();

  if (window.MN_API) {
    window.MN_API.subscribe(() => {
      if ($('app-version')) $('app-version').textContent = api.getState().version;
      const mod = pageModules.get(PAGES[currentIdx].id);
      renderHeader(mod);
      if (mod && typeof mod.updateTelemetry === 'function') {
        try { mod.updateTelemetry(getCtx()); } catch {}
      }
      if (mod && typeof mod.onState === 'function') {
        try { mod.onState(window.MN_API.getState(), getCtx()); } catch {}
      }
    });
    const ms = Number(localStorage.getItem('mn.interval'));
    window.MN_API.startPolling([1000,2000,5000].includes(ms) ? ms : 2000);
    PAGES.slice(1).forEach(p => { if (p.id !== PAGES[currentIdx].id) loadPageModule(p.id); });
  }
})();
