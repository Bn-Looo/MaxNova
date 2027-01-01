// MaxNova v6.1 - Page 4: Agent Configuration (DSH / WorkBuddy + OpenAI / Anthropic)
// Zero fake success: every action hits the real Rust bridge API and reports actual status/errors.

const ESC_MAP = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' };
const esc = (s) => String(s ?? '').replace(/[&<>"]/g, (c) => ESC_MAP[c]);

const CLIENT_META = [
  { id: 'dsh', name: 'DeepSeekHar', short: 'DSH', desc: 'DeepSeekHar 本地客户端一键接入' },
  { id: 'wb', name: 'WorkBuddy', short: 'WB', desc: 'WorkBuddy 桌面助手一键接入' },
];

const ACTION_ZH = {
  connect: '接入',
  disconnect: '断开接入',
  restore: '恢复备份',
  test: '核对配置',
};

const STATE_LABEL = {
  connected: { text: '已接入', cls: '' },
  stale: { text: '需重新接入', cls: 'gray' },
  stale_config: { text: '需重新接入', cls: 'gray' },
  disconnected: { text: '未接入', cls: 'gray' },
  'not-connected': { text: '未接入', cls: 'gray' },
  not_installed: { text: '未安装', cls: 'gray' },
  'not-installed': { text: '未安装', cls: 'gray' },
  error: { text: '异常', cls: 'gray' },
};

const DETAIL_ZH_MAP = {
  'MaxNova provider matches active URL and model ID': '配置校验通过，地址与当前模型一致',
  'MaxNova entry matches active URL and model ID': '配置校验通过，地址与当前模型一致',
  'MaxNova provider differs from active URL or model ID; reconnect recommended': '配置已过期，地址或模型与当前运行不一致，建议重新接入',
  'MaxNova entry differs from active URL or model ID; reconnect recommended': '配置已过期，地址或模型与当前运行不一致，建议重新接入',
  'MaxNova provider not configured in cordis.patch.yml': '尚未写入 MaxNova 本地提供方配置',
  'MaxNova entry not configured in models.json': '尚未写入 MaxNova 本地模型配置',
  'DeepSeek Harness installation/profile not found': '未检测到本地 DeepSeekHar 安装或配置目录',
  'WorkBuddy installation/config directory not found': '未检测到本地 WorkBuddy 安装或配置目录',
};

function translateBridgeDetail(raw) {
  const s = String(raw ?? '').trim();
  if (!s) return '';
  if (DETAIL_ZH_MAP[s]) return DETAIL_ZH_MAP[s];
  if (/matches active URL and model ID/i.test(s)) return '配置校验通过，地址与当前模型一致';
  if (/differs from active URL or model ID/i.test(s)) return '配置已过期，地址或模型与当前运行不一致，建议重新接入';
  if (/not configured in/i.test(s)) return '尚未写入 MaxNova 本地配置';
  if (/not found/i.test(s)) return '未检测到本地客户端安装或配置目录';
  return s;
}

function defaultApi(path, opts = {}) {
  const init = {
    method: opts.method || 'GET',
    headers: { 'Content-Type': 'application/json', ...(opts.headers || {}) },
  };
  if (opts.body !== undefined) init.body = JSON.stringify(opts.body);
  return fetch(path, init).then(async (r) => {
    const data = await r.json().catch(() => null);
    if (!r.ok) {
      const msg = (data && (data.error || data.message)) || `HTTP ${r.status}`;
      throw new Error(msg);
    }
    return data;
  });
}

function createState() {
  return {
    tab: 'openai', // 'openai' | 'anthropic'
    clients: {
      dsh: { installed: false, version: null, state: 'not-installed', backupAvailable: false, lastMessage: '', configPath: '' },
      wb: { installed: false, version: null, state: 'not-installed', backupAvailable: false, lastMessage: '', configPath: '' },
    },
    loading: false,
    busyId: null,
    testResult: null, // { ok, text, latencyMs, endpoint }
    clientTest: {}, // { dsh: { ok, text }, wb: { ok, text } }
    error: '',
  };
}

export function mountAgentsPage(container, ctx = {}) {
  const api = ctx.api || defaultApi;
  const toast = ctx.toast || ((m) => console.log('[agents]', m));
  const copyText = ctx.copy || (async (text) => {
    try {
      await navigator.clipboard.writeText(text);
      toast('已复制到剪贴板');
    } catch {
      prompt('请复制以下内容', text);
    }
  });
  const getService = () => {
    const st = ctx.getState ? ctx.getState() : {};
    const port = st.port || 18198;
    const baseHost = (typeof location !== 'undefined' && (location.protocol === 'http:' || location.protocol === 'https:'))
      ? location.origin
      : `http://127.0.0.1:${port}`;
    return {
      port,
      running: Boolean(st.running),
      modelId: state.modelId || st.modelId || st.activeModel || '当前未加载模型',
      baseHost,
    };
  };

  const state = createState();

  async function refreshClients() {
    state.loading = true;
    state.error = '';
    render();
    try {
      const [res, ecoRes] = await Promise.all([
        api('/api/agent/status'),
        api('/api/clients').catch(() => null),
      ]);
      if (Array.isArray(ecoRes?.clients)) {
        state.ecoClients = ecoRes.clients;
      }
      const targets = res?.targets || { dsh: res?.dsh, wb: res?.workbuddy };
      state.modelId = res?.model_id;
      for (const meta of CLIENT_META) {
        const found = targets[meta.id];
        if (found) {
          const readbackUrl = found.configured_url || found.readback_base_url || '';
          const readbackModel = found.configured_model_id || found.readback_model || '';
          const detail = translateBridgeDetail(found.detail || '');
          const lastParts = [];
          if (found.error) lastParts.push(found.error);
          else if (detail) lastParts.push(detail);
          if (readbackUrl) lastParts.push(`地址: ${readbackUrl}`);
          if (readbackModel) lastParts.push(`模型: ${readbackModel}`);
          const rawStatus = found.status || (found.installed ? 'disconnected' : 'not_installed');
          state.clients[meta.id] = {
            installed: Boolean(found.installed),
            version: found.version || null,
            state: STATE_LABEL[rawStatus] ? rawStatus : (found.installed ? 'disconnected' : 'not_installed'),
            backupAvailable: Boolean(found.backup_available ?? (found.backup_count > 0)),
            lastMessage: lastParts.join(' · '),
            configPath: found.config_path || '',
          };
        }
      }
    } catch (err) {
      state.error = `读取客户端状态失败：${err.message}`;
    } finally {
      state.loading = false;
      render();
    }
  }

  async function clientAction(id, action) {
    const svc = getService();
    state.busyId = `${id}:${action}`;
    state.error = '';
    render();
    try {
      const pathMap = {
        connect: '/api/agent/connect',
        disconnect: '/api/agent/disconnect',
        restore: '/api/agent/restore',
        test: '/api/agent/readback',
      };
      const payload = action === 'connect'
        ? { target: id, protocol: state.tab }
        : { target: id };
      const res = await api(pathMap[action], { method: 'POST', body: payload });
      if (action === 'test') {
        const client = res?.client || {};
        const cfgUrl = String(client.configured_url || client.readback_base_url || '').replace(/\/+$/, '');
        const cfgModel = String(client.configured_model_id || client.readback_model || '');
        const wantUrl = (state.tab === 'openai' ? `${svc.baseHost}/v1` : svc.baseHost).replace(/\/+$/, '');
        const wantModel = svc.running ? String(svc.modelId || '') : '';
        const urlOk = Boolean(cfgUrl) && (cfgUrl === wantUrl || cfgUrl === svc.baseHost.replace(/\/+$/, ''));
        const modelOk = !wantModel || cfgModel === wantModel;
        const ok = Boolean(res?.matches_current ?? (res?.ok && urlOk && modelOk));
        const text = res?.message || (ok
          ? `配置回读一致 (${cfgUrl || '已匹配'}${cfgModel ? ` · ${cfgModel}` : ''})`
          : cfgUrl
            ? `配置不一致：已写入 ${cfgUrl}${cfgModel ? ` / ${cfgModel}` : ''}，当前为 ${wantUrl}${wantModel ? ` / ${wantModel}` : ''}`
            : (translateBridgeDetail(client.detail) || '未检测到已写入的 MaxNova 配置'));
        state.clientTest[id] = { ok, text };
        toast(text);
      } else {
        const meta = CLIENT_META.find((m) => m.id === id);
        toast(res?.message || `${meta ? meta.name : id} 操作完成`);
        await refreshClients();
        return;
      }
    } catch (err) {
      const meta = CLIENT_META.find((m) => m.id === id);
      const actLabel = ACTION_ZH[action] || action;
      const msg = `${meta ? meta.name : id} ${actLabel}失败：${err.message}`;
      if (action === 'test') {
        state.clientTest[id] = { ok: false, text: msg };
      } else {
        state.error = msg;
      }
      toast(msg);
    } finally {
      state.busyId = null;
      render();
    }
  }

  async function runLiveTest() {
    const svc = getService();
    const endpoint = state.tab === 'openai' ? `${svc.baseHost}/v1/models` : `${svc.baseHost}/v1/messages`;
    state.testResult = { ok: null, text: '正在检测本地接口…', latencyMs: null, endpoint };
    render();
    const t0 = performance.now();
    try {
      const res = await api('/api/agent/test', {
        method: 'POST',
        body: { protocol: state.tab },
      });
      const latencyMs = res?.latency_ms ?? Math.round(performance.now() - t0);
      const ok = Boolean(res?.ok);
      const statusPart = res?.http_status != null ? `HTTP ${res.http_status}` : '';
      const latPart = latencyMs != null ? `${latencyMs} ms` : '';
      const meta = [statusPart, latPart].filter(Boolean).join(', ');
      state.testResult = {
        ok,
        text: ok
          ? `连接正常${meta ? ` (${meta})` : ''}`
          : `连接失败: ${res?.error || res?.message || (meta ? `状态异常 (${meta})` : '接口返回异常')}`,
        latencyMs,
        endpoint,
      };
    } catch (err) {
      const latencyMs = Math.round(performance.now() - t0);
      state.testResult = { ok: false, text: `检测失败：${err.message}`, latencyMs, endpoint };
    }
    render();
  }

  function renderClientCard(meta) {
    const info = state.clients[meta.id];
    const st = STATE_LABEL[info.state] || STATE_LABEL['not-installed'];
    const busy = state.busyId?.startsWith(`${meta.id}:`);
    const tRes = state.clientTest[meta.id];
    const verText = info.installed ? `版本 ${info.version || '已检测到（未知版本）'}` : '未检测到本地安装';

    let primaryBtn = '';
    if (info.state === 'connected') {
      primaryBtn = `<button class="danger" data-action="disconnect" data-id="${meta.id}" ${busy ? 'disabled' : ''}>断开接入</button>`;
    } else if (info.state === 'stale' || info.state === 'stale_config') {
      primaryBtn = `<button class="primary" data-action="connect" data-id="${meta.id}" ${busy ? 'disabled' : ''}>重新接入</button>`;
    } else {
      primaryBtn = `<button class="primary" data-action="connect" data-id="${meta.id}" ${busy || !info.installed ? 'disabled' : ''}>一键接入 ${esc(meta.short)}</button>`;
    }

    return `
      <article class="quick" style="display:flex;flex-direction:column">
        <div class="bar">
          <div class="row">
            <span class="bubble">
              ${(window.MN_ICONS?.svg ? window.MN_ICONS.svg('agents', 20) : '<svg class="mn-icon" width="20" height="20" viewBox="0 0 24 24" stroke="currentColor" fill="none" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M8 5H5v6h14V5h-3M12 2v5m-5 4v3a5 5 0 0010 0v-3M12 19v3"/></svg>')}
            </span>
            <div>
              <h2>${esc(meta.name)} <small class="muted">(${esc(meta.short)})</small></h2>
              <small>${esc(verText)}</small>
            </div>
          </div>
          <span class="tag ${st.cls}">${esc(st.text)}</span>
        </div>
        <p>${esc(meta.desc)}</p>
        ${info.configPath ? `<p class="muted" style="margin-top:2px;overflow-wrap:anywhere"><code>${esc(info.configPath)}</code></p>` : ''}
        ${info.lastMessage ? `<p class="muted">${esc(info.lastMessage)}</p>` : ''}
        ${tRes ? `<p class="${tRes.ok ? 'accent' : 'warm'}">${esc(tRes.text)}</p>` : ''}
        <div class="bar" style="margin-top:auto;padding-top:14px">
          <div class="row compact">
            ${primaryBtn}
            <button data-action="test" data-id="${meta.id}" ${busy || !info.installed ? 'disabled' : ''}>核对配置</button>
          </div>
          <button class="small" data-action="restore" data-id="${meta.id}" ${busy || !info.backupAvailable ? 'disabled' : ''}>恢复备份</button>
        </div>
      </article>
    `;
  }

  function render() {
    const svc = getService();
    const baseUrl = state.tab === 'openai' ? `${svc.baseHost}/v1` : svc.baseHost;
    const snippetObj = state.tab === 'openai'
      ? { base_url: baseUrl, api_key: 'maxnova-local', model: svc.modelId, stream: true }
      : { anthropic_base_url: baseUrl, anthropic_auth_token: 'maxnova-local', model: svc.modelId };
    const snippetText = JSON.stringify(snippetObj, null, 2);

    container.innerHTML = `
      <div class="grid">
        ${CLIENT_META.map(renderClientCard).join('')}
      </div>
      ${state.error ? `<div class="note warm">${esc(state.error)}</div>` : ''}
      <div class="bar">
        <small>所有一键接入操作均调用本机 Rust 服务，修改前自动创建配置备份，支持随时恢复。</small>
        <button class="small" data-action="refresh" ${state.loading ? 'disabled' : ''}>${state.loading ? '检测中…' : '重新检测客户端'}</button>
      </div>
      <article>
        <div class="bar">
          <h2>接入本地服务</h2>
          <nav>
            <button class="${state.tab === 'openai' ? 'on' : ''}" data-tab="openai">OpenAI 兼容</button>
            <button class="${state.tab === 'anthropic' ? 'on' : ''}" data-tab="anthropic">Anthropic 兼容</button>
          </nav>
        </div>
        <div class="pair setting" style="flex-wrap:wrap">
          <div style="min-width:0"><h3>服务地址 (Base URL)</h3><p>仅限本机 127.0.0.1 访问，不暴露公网</p></div>
          <div class="row compact" style="min-width:0;max-width:100%"><code style="overflow-wrap:anywhere">${esc(baseUrl)}</code><button class="small" data-copy="${esc(baseUrl)}">复制地址</button></div>
        </div>
        <div class="pair setting" style="flex-wrap:wrap">
          <div style="min-width:0"><h3>模型 ID</h3><p>${svc.running ? '当前运行模型' : '服务未启动（启动后可用）'}</p></div>
          <div class="row compact" style="min-width:0;max-width:100%"><code style="overflow-wrap:anywhere">${esc(svc.modelId)}</code><button class="small" data-copy="${esc(svc.modelId)}">复制模型名</button></div>
        </div>
        <div class="pair setting" style="flex-wrap:wrap">
          <div style="min-width:0">
            <h3>本机服务接口自检（层级 1）</h3>
            <p>${state.testResult ? `<span class="${state.testResult.ok ? 'accent' : 'warm'}">${esc(state.testResult.text)}</span>` : '仅检测 MaxNova 自身本地接口；客户端安装/配置/真实请求请使用下方六层验证'}</p>
          </div>
          <button data-action="probe">检测连接</button>
        </div>
      </article>
      <article>
        <div class="bar">
          <h2>8 大客户端生态接入（检测 / 预览 / 备份写入 / 恢复 / 六层验证）</h2>
          <button class="small" data-action="eco-refresh">重新探测 8 端</button>
        </div>
        <div class="diag-grid" style="margin-top:10px" id="mn-eco-grid">
          ${(Array.isArray(state.ecoClients) && state.ecoClients.length ? state.ecoClients : [
            { client_id: 'dsh', display_name: 'DeepSeek Harness', protocol: 'openai_chat', installed: false },
            { client_id: 'workbuddy', display_name: 'WorkBuddy', protocol: 'openai_chat', installed: false },
            { client_id: 'alma', display_name: 'Alma', protocol: 'openai_chat', installed: false },
            { client_id: 'cherry_studio', display_name: 'Cherry Studio', protocol: 'openai_chat', installed: false },
            { client_id: 'openclaw', display_name: 'OpenClaw', protocol: 'openai_chat', installed: false },
            { client_id: 'cline', display_name: 'Cline', protocol: 'openai_chat', installed: false },
            { client_id: 'roo_code', display_name: 'Roo Code', protocol: 'openai_chat', installed: false },
            { client_id: 'claude_code', display_name: 'Claude Code', protocol: 'anthropic_messages', installed: false },
          ]).map((c) => {
            const cid = c.client_id;
            const tiers = state.ecoTiers?.[cid];
            const tierHtml = tiers ? `
              <div class="row compact" style="flex-wrap:wrap;gap:4px;margin-top:6px">
                ${[
                  ['service_healthy', '1.服务'],
                  ['client_installed', '2.安装'],
                  ['config_valid', '3.配置'],
                  ['config_reloaded', '4.读回'],
                  ['real_request_ok', '5.推理'],
                  ['multiturn_stream_tools_ok', '6.多轮工具'],
                ].map(([k, lbl]) => `<span class="tag ${tiers[k] ? '' : 'gray'}" style="font-size:10px">${tiers[k] ? '✓' : '·'} ${lbl}</span>`).join('')}
              </div>` : '';
            return `
              <div class="diag-item" style="flex-direction:column;align-items:stretch;gap:6px">
                <div class="bar">
                  <div>
                    <h4>${esc(c.display_name || cid)} ${c.version ? `<small class="muted">v${esc(c.version)}</small>` : ''}</h4>
                    <p>${c.installed ? '已检测到本机安装' : '未检测到本机安装'}${c.port_mismatch ? ' · <span class="warm">端口不一致！</span>' : ''}</p>
                    ${c.config_path ? `<small style="word-break:break-all"><code>${esc(c.config_path)}</code></small>` : ''}
                  </div>
                  <span class="tag ${c.installed ? (c.port_mismatch ? 'warm' : '') : 'gray'}">${esc(c.protocol || 'openai')}</span>
                </div>
                ${tierHtml}
                <div class="row compact" style="flex-wrap:wrap;gap:6px;margin-top:4px">
                  <button class="small" data-eco-act="preview" data-eco-id="${esc(cid)}" data-eco-path="${esc(c.config_path || '')}">预览差异</button>
                  <button class="small primary" data-eco-act="apply" data-eco-id="${esc(cid)}" data-eco-path="${esc(c.config_path || '')}">备份接入</button>
                  <button class="small" data-eco-act="restore" data-eco-id="${esc(cid)}" ${state.ecoReceipts?.[cid] ? '' : 'disabled'}>恢复备份</button>
                  <button class="small" data-eco-act="verify" data-eco-id="${esc(cid)}">六层验证</button>
                </div>
              </div>`;
          }).join('')}
        </div>
      </article>
      <article>
        <div class="bar">
          <h2>客户端配置示例 (${state.tab === 'openai' ? 'OpenAI' : 'Anthropic'})${svc.running ? '' : ' <small class="muted">（未启动，模型为占位）</small>'}</h2>
          <button class="small" data-copy-snippet="1">复制 JSON</button>
        </div>
        <pre id="mn-agent-snippet">${esc(snippetText)}</pre>
      </article>
    `;

    container.querySelectorAll('[data-tab]').forEach((el) => {
      el.addEventListener('click', () => {
        state.tab = el.dataset.tab;
        state.testResult = null;
        render();
      });
    });
    container.querySelectorAll('[data-action]').forEach((el) => {
      el.addEventListener('click', () => {
        const act = el.dataset.action;
        if (act === 'refresh') refreshClients();
        else if (act === 'eco-refresh') {
          api('/api/clients').then((res) => {
            state.ecoClients = Array.isArray(res?.clients) ? res.clients : [];
            toast(`已完成 8 大客户端探测（共 ${state.ecoClients.length} 项）`);
            render();
          }).catch((e) => toast(`探测 8 端失败：${e.message}`));
        }
        else if (act === 'probe') runLiveTest();
        else clientAction(el.dataset.id, act);
      });
    });
    container.querySelectorAll('[data-eco-act]').forEach((el) => {
      el.addEventListener('click', async () => {
        const act = el.dataset.ecoAct;
        const cid = el.dataset.ecoId;
        const defPath = el.dataset.ecoPath || '';
        try {
          if (act === 'preview') {
            const cfgPath = prompt(`输入 ${cid} 配置文件路径（支持隔离沙盒路径）：`, defPath);
            if (!cfgPath) return;
            const res = await api('/api/clients/preview', { method: 'POST', body: { client_id: cid, config_path: cfgPath.trim() } });
            const lines = (res?.preview?.diff_lines || []).join('\n') || '(无差异)';
            if (window.MN?.popup) {
              window.MN.popup(`${cid} 配置差异预览`, `<pre>${esc(lines)}</pre>`, `<button class="primary" onclick="MN.closeM()">关闭</button>`);
            } else {
              toast(`已生成 ${cid} 差异预览`);
            }
          } else if (act === 'apply') {
            const cfgPath = prompt(`确认备份并写入 ${cid} 配置文件路径：`, defPath);
            if (!cfgPath || !confirm(`确定备份并写入 ${cfgPath}？`)) return;
            const res = await api('/api/clients/apply', { method: 'POST', body: { client_id: cid, config_path: cfgPath.trim(), confirmed: true } });
            state.ecoReceipts = { ...(state.ecoReceipts || {}), [cid]: res?.receipt };
            toast(`${cid} 已备份并完成接入`);
            render();
          } else if (act === 'restore') {
            const receipt = state.ecoReceipts?.[cid];
            if (!receipt) throw new Error('暂无可恢复的备份收据');
            if (!confirm(`确定从备份收据恢复 ${cid} 原始配置？`)) return;
            await api('/api/clients/restore', { method: 'POST', body: { receipt } });
            toast(`${cid} 已无损恢复原始配置`);
            render();
          } else if (act === 'verify') {
            const res = await api('/api/clients/verify', { method: 'POST', body: { client_id: cid } });
            state.ecoTiers = { ...(state.ecoTiers || {}), [cid]: res?.tiers || null };
            toast(res?.tiers?.note || `${cid} 六层验证完成`);
            render();
          }
        } catch (err) {
          toast(`${cid} 操作失败：${err.message}`);
        }
      });
    });
    container.querySelectorAll('[data-copy]').forEach((el) => {
      el.addEventListener('click', () => copyText(el.dataset.copy));
    });
    const copySnip = container.querySelector('[data-copy-snippet]');
    if (copySnip) copySnip.addEventListener('click', () => {
      if (!svc.running) {
        toast('服务未启动或模型未加载，请先启动服务后再复制配置');
        return;
      }
      copyText(snippetText);
    });
  }

  render();
  refreshClients();
  return { refresh: refreshClients, destroy() {} };
}

window.MaxNovaPages = window.MaxNovaPages || {};
window.MaxNovaPages.agents = mountAgentsPage;
