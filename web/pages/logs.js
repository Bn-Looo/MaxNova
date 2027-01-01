// MaxNova v6.1 - Page 6: Logs & Sanitized Diagnostic Export

const ESC_MAP = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' };
const esc = (s) => String(s ?? '').replace(/[&<>"]/g, (c) => ESC_MAP[c]);

const CATEGORIES = ['全部', '服务', '模型', '请求', '设备', '配置', '错误', '回退'];

const CATEGORY_MAP = {
  all: '全部',
  server: '服务',
  service: '服务',
  system: '服务',
  model: '模型',
  engine: '模型',
  request: '请求',
  http: '请求',
  api: '请求',
  device: '设备',
  gpu: '设备',
  igpu: '设备',
  egpu: '设备',
  dgpu: '设备',
  hardware: '设备',
  config: '配置',
  profile: '配置',
  tuning: '配置',
  settings: '配置',
  error: '错误',
  err: '错误',
  fail: '错误',
  fatal: '错误',
  panic: '错误',
  fallback: '回退',
  warn: '回退',
  warning: '回退',
  degrade: '回退',
};

function normalizeCategory(raw, fallback = '服务') {
  const s = String(raw ?? '').trim();
  if (!s) return fallback;
  if (CATEGORIES.includes(s)) return s;
  return CATEGORY_MAP[s.toLowerCase()] || fallback;
}

function pad2(n) {
  return String(n).padStart(2, '0');
}

function formatLocalDateTime(d) {
  if (!(d instanceof Date) || Number.isNaN(d.getTime())) return '';
  return `${d.getFullYear()}-${pad2(d.getMonth() + 1)}-${pad2(d.getDate())} ${pad2(d.getHours())}:${pad2(d.getMinutes())}:${pad2(d.getSeconds())}`;
}

function parseTimestamp(raw) {
  if (raw == null || raw === '') return { text: '', ms: null, secOfDay: null };
  if (typeof raw === 'number' && Number.isFinite(raw)) {
    const ms = raw > 0 && raw < 1e12 ? raw * 1000 : raw;
    const d = new Date(ms);
    if (!Number.isNaN(d.getTime())) {
      return { text: formatLocalDateTime(d), ms: d.getTime(), secOfDay: null };
    }
    return { text: '', ms: null, secOfDay: null };
  }
  const s = String(raw).trim();
  if (!s) return { text: '', ms: null, secOfDay: null };
  if (/^\d{10,13}(?:\.\d+)?$/.test(s)) {
    const num = Number(s);
    const ms = num < 1e12 ? num * 1000 : num;
    const d = new Date(ms);
    if (!Number.isNaN(d.getTime())) {
      return { text: formatLocalDateTime(d), ms: d.getTime(), secOfDay: null };
    }
  }
  const mTimeOnly = s.match(/^(\d{2}):(\d{2}):(\d{2})(?:\.(\d+))?$/);
  if (mTimeOnly) {
    const sec = Number(mTimeOnly[1]) * 3600 + Number(mTimeOnly[2]) * 60 + Number(mTimeOnly[3]) + (mTimeOnly[4] ? Number(`0.${mTimeOnly[4]}`) : 0);
    return { text: s, ms: null, secOfDay: sec };
  }
  const normalizedIso = s.replace(' ', 'T');
  const parsed = Date.parse(normalizedIso);
  if (!Number.isNaN(parsed)) {
    const d = new Date(parsed);
    return { text: formatLocalDateTime(d), ms: d.getTime(), secOfDay: null };
  }
  return { text: s, ms: null, secOfDay: null };
}

const SECRET_PATTERNS = [
  /(authorization\s*[:=]\s*bearer\s+)[^\s"',}]+/gi,
  /(api[_-]?key\s*[:=]\s*["']?)[^\s"',}]+/gi,
  /(token\s*[:=]\s*["']?)[^\s"',}]+/gi,
  /(password\s*[:=]\s*["']?)[^\s"',}]+/gi,
  /sk-[a-zA-Z0-9_-]{12,}/g,
];

function sanitizeText(text) {
  let out = String(text ?? '');
  for (const re of SECRET_PATTERNS) {
    out = out.replace(re, (m, p1) => (p1 ? `${p1}[已脱敏]` : '[已脱敏]'));
  }
  out = out
    .replace(/\bcommit_available\s*=\s*Some\(([^)]+)\)/g, '可提交状态=$1')
    .replace(/\bcommit_available\s*=\s*None\b/g, '可提交状态=未知');
  return out;
}

function sanitizeEntry(entry) {
  const { prompt, messages, response, body, raw_body, ...rest } = entry || {};
  return {
    ...rest,
    message: sanitizeText(rest.message || rest.text || ''),
  };
}

function defaultApi(path, opts = {}) {
  return fetch(path, opts).then(async (r) => {
    const data = await r.json().catch(() => null);
    if (!r.ok) {
      const msg = (data && (data.error || data.message)) || `HTTP ${r.status}`;
      throw new Error(msg);
    }
    return data;
  });
}

function downloadJson(data, filename) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' }));
  a.download = filename;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
}

export function mountLogsPage(container, ctx = {}) {
  const api = ctx.api || defaultApi;
  const toast = ctx.toast || ((m) => console.log('[logs]', m));

  const state = {
    category: '全部',
    keyword: '',
    logs: [],
    rotation: { count: 0, maxEntries: null, maxSizeMb: null },
    autoRefresh: false,
    timer: null,
    error: '',
  };

  function stopTimer() {
    if (state.timer) {
      clearInterval(state.timer);
      state.timer = null;
    }
  }

  function classifyLog(rawText, fallbackCat = '服务') {
    const t = String(rawText || '').toLowerCase();
    if (/error|fail|exception|panic|报错|失败|错误/.test(t)) return '错误';
    if (/fallback|degrade|降级|回退/.test(t)) return '回退';
    if (/gpu|igpu|egpu|dgpu|device|vram|显存|设备/.test(t)) return '设备';
    if (/config|profile|tuning|settings|配置/.test(t)) return '配置';
    if (/chatcmpl|post \/v1|\/v1\/|request|请求/.test(t)) return '请求';
    if (/load|unload|model|模型|exl3|gguf/.test(t)) return '模型';
    return fallbackCat;
  }

  function parseRawLog(line, source, origIdx = 0) {
    const src = source === 'engine' ? 'engine' : 'server';
    const fallbackCat = src === 'engine' ? '模型' : '服务';
    if (typeof line !== 'string') {
      const msg = String(line?.message ?? line?.text ?? '');
      const rawCat = line?.category ?? line?.type;
      const cat = rawCat ? normalizeCategory(rawCat, classifyLog(msg, fallbackCat)) : classifyLog(msg, fallbackCat);
      const rawTs = line?.timestamp ?? line?.time ?? '';
      const tsInfo = parseTimestamp(rawTs);
      return {
        ...line,
        source: line?.source || src,
        category: cat,
        message: msg,
        timestamp: tsInfo.text,
        _tsMs: tsInfo.ms,
        _secOfDay: tsInfo.secOfDay,
        _idx: origIdx,
      };
    }
    let rawTs = '';
    let msg = line.trim();
    const mBracket = msg.match(/^\[(\d{2}:\d{2}:\d{2}(?:\.\d+)?)\]\s*/);
    const mIso = !mBracket && msg.match(/^(\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?)\s+/);
    if (mBracket) {
      rawTs = mBracket[1];
      msg = msg.slice(mBracket[0].length);
    } else if (mIso) {
      rawTs = mIso[1];
      msg = msg.slice(mIso[0].length);
    }
    const tsInfo = parseTimestamp(rawTs);
    const category = classifyLog(msg, fallbackCat);
    return {
      timestamp: tsInfo.text,
      _tsMs: tsInfo.ms,
      _secOfDay: tsInfo.secOfDay,
      _idx: origIdx,
      source: src,
      category,
      message: msg,
    };
  }

  async function fetchLogs() {
    try {
      const q = new URLSearchParams();
      q.set('source', 'all');
      if (state.category !== '全部') q.set('category', state.category);
      if (state.keyword.trim()) q.set('q', state.keyword.trim());
      q.set('limit', '250');
      const res = await api(`/api/logs?${q.toString()}`);
      const rawEntries = Array.isArray(res?.entries) ? res.entries : null;
      if (rawEntries) {
        state.logs = rawEntries.map((e, i) => parseRawLog(e, e?.source || 'server', i));
      } else {
        let idx = 0;
        state.logs = ['server', 'engine'].flatMap((source) =>
          (Array.isArray(res?.[source]) ? res[source] : []).map((line) => parseRawLog(line, source, idx++))
        );
      }
      state.logs.sort((a, b) => {
        if (a._tsMs != null && b._tsMs != null && a._tsMs !== b._tsMs) return b._tsMs - a._tsMs;
        if (a._tsMs != null && b._tsMs == null) return -1;
        if (a._tsMs == null && b._tsMs != null) return 1;
        if (a._secOfDay != null && b._secOfDay != null && a._secOfDay !== b._secOfDay) return b._secOfDay - a._secOfDay;
        if (a._secOfDay != null && b._secOfDay == null) return -1;
        if (a._secOfDay == null && b._secOfDay != null) return 1;
        return a._idx - b._idx;
      });
      state.rotation = {
        count: res?.total ?? res?.total_entries ?? state.logs.length,
        fetched: state.logs.length,
        maxEntries: res?.max_entries ?? null,
        maxSizeMb: res?.max_size_mb ?? null,
      };
      state.error = '';
    } catch (err) {
      state.error = `读取运行记录失败：${err.message}`;
    }
    updateListOnly();
  }

  function exportSanitized() {
    const cleanLogs = getFiltered().map((entry) => {
      const { _tsMs, _secOfDay, _idx, ...clean } = sanitizeEntry(entry);
      return clean;
    });
    const payload = {
      exported_at: new Date().toISOString(),
      sanitized: true,
      note: '已自动脱敏：不含个人用户名路径、完整对话内容、API Key、Token 或密码。',
      rotation: state.rotation,
      logs: cleanLogs,
    };
    if (window.MN?.popup) {
      window.__MN_LOG_EXPORT__ = payload;
      window.MN.popup(
        '预览并导出脱敏诊断日志',
        `<p style="margin-bottom:8px">以下内容已剥离个人用户名路径、API Key、Bearer 令牌与对话正文，确认无误后可导出：</p>` +
        `<pre style="max-height:300px;font-size:11.5px">${esc(JSON.stringify(payload, null, 2))}</pre>`,
        `<button type="button" onclick="MN.closeM()">取消</button>` +
        `<button type="button" class="primary" onclick="MN.saveJSON(window.__MN_LOG_EXPORT__, 'MaxNova-Diagnostic-Logs.json');MN.toast('已导出脱敏诊断日志');MN.closeM()">确认导出 JSON</button>`,
        true
      );
    } else {
      downloadJson(payload, `MaxNova-Diagnostic-Logs-${Date.now()}.json`);
      toast('已导出脱敏诊断日志');
    }
  }

  function getFiltered() {
    const kw = state.keyword.trim().toLowerCase();
    return state.logs.filter((entry) => {
      if (state.category !== '全部' && entry.category !== state.category) return false;
      if (!kw) return true;
      const hay = `${entry.category || ''} ${entry.message || ''} ${entry.timestamp || ''}`.toLowerCase();
      return hay.includes(kw);
    });
  }

  function buildRotText() {
    const truncated = state.rotation.fetched != null && state.rotation.fetched >= 250;
    const base = state.rotation.maxSizeMb != null
      ? `当前 ${state.rotation.count} 条 · 轮转上限 ${state.rotation.maxSizeMb} MB`
      : state.rotation.maxEntries != null
        ? `当前 ${state.rotation.count} / ${state.rotation.maxEntries} 条`
        : `当前 ${state.rotation.count} 条`;
    return truncated ? `${base}（仅显示最近 250 条）` : base;
  }

  function renderRowsHtml(rows) {
    if (!rows.length) return `<p>暂无符合条件的运行记录。</p>`;
    return rows.map((l) => {
      const cat = l.category || '服务';
      const isErr = cat === '错误';
      const isWarn = cat === '回退';
      const tsText = l.timestamp || (l.source === 'engine' ? '引擎' : '服务');
      return `
        <div class="row setting" style="align-items:flex-start;flex-wrap:wrap;gap:6px 10px;min-width:0">
          <small style="flex:0 0 auto;min-width:74px;white-space:nowrap">${esc(tsText)}</small>
          <span class="tag ${isErr || isWarn ? '' : 'gray'}" style="flex:0 0 auto">${esc(cat)}</span>
          <span style="flex:1 1 200px;min-width:0;word-break:break-word;overflow-wrap:anywhere">${esc(sanitizeText(l.message || ''))}</span>
        </div>
      `;
    }).join('');
  }

  function updateListOnly() {
    const rotEl = container.querySelector('#mn-log-rot');
    const errEl = container.querySelector('#mn-log-err');
    const listEl = container.querySelector('#mn-log-list');
    const autoBtn = container.querySelector('[data-action="toggle-auto"]');
    if (!listEl) {
      render();
      return;
    }
    if (rotEl) rotEl.textContent = buildRotText();
    if (errEl) {
      errEl.style.display = state.error ? '' : 'none';
      errEl.textContent = state.error;
    }
    if (autoBtn) autoBtn.textContent = state.autoRefresh ? '暂停自动刷新' : '自动刷新';
    listEl.innerHTML = renderRowsHtml(getFiltered());
  }

  function render() {
    const rows = getFiltered();
    container.innerHTML = `
      <article style="min-width:0">
        <div class="bar" style="flex-wrap:wrap;gap:8px;min-width:0">
          <div class="row compact" style="flex-wrap:wrap;gap:8px;min-width:0;flex:1 1 260px">
            <select id="mn-log-cat" aria-label="记录类型" style="flex:0 0 auto">
              ${CATEGORIES.map((c) => `<option value="${esc(c)}" ${state.category === c ? 'selected' : ''}>${esc(c)}</option>`).join('')}
            </select>
            <div class="input-wrap" style="flex:1 1 180px;min-width:140px;max-width:280px">
              ${window.MN_ICONS?.svg ? window.MN_ICONS.svg('search', 15) : ''}
              <input id="mn-log-search" type="search" placeholder="搜索关键词…" value="${esc(state.keyword)}" aria-label="搜索运行记录">
            </div>
          </div>
          <div class="row compact" style="flex-wrap:wrap;gap:8px;min-width:0;align-items:center">
            <small id="mn-log-rot" class="muted" style="white-space:nowrap">${esc(buildRotText())}</small>
            <button class="small" data-action="toggle-auto">${state.autoRefresh ? '暂停自动刷新' : '自动刷新'}</button>
            <button class="small" data-action="refresh">刷新</button>
            <button class="small primary" data-action="export">导出脱敏日志</button>
          </div>
        </div>
        <div id="mn-log-err" class="note warm" style="margin-top:12px;${state.error ? '' : 'display:none'}">${esc(state.error)}</div>
        <hr>
        <div id="mn-log-list" style="overflow-x:auto;min-width:0">${renderRowsHtml(rows)}</div>
      </article>
      <small>导出诊断日志时会自动剔除完整对话正文与密钥/令牌字段。</small>
    `;

    container.querySelector('#mn-log-cat')?.addEventListener('change', (e) => {
      state.category = e.target.value;
      fetchLogs();
    });
    const searchEl = container.querySelector('#mn-log-search');
    if (searchEl) {
      searchEl.addEventListener('input', (e) => {
        state.keyword = e.target.value;
        updateListOnly();
      });
    }
    container.querySelector('[data-action="refresh"]')?.addEventListener('click', fetchLogs);
    container.querySelector('[data-action="export"]')?.addEventListener('click', exportSanitized);
    container.querySelector('[data-action="toggle-auto"]')?.addEventListener('click', () => {
      state.autoRefresh = !state.autoRefresh;
      stopTimer();
      if (state.autoRefresh) state.timer = setInterval(fetchLogs, 3000);
      updateListOnly();
    });
  }

  render();
  fetchLogs();
  return { refresh: fetchLogs, destroy: stopTimer };
}

window.MaxNovaPages = window.MaxNovaPages || {};
window.MaxNovaPages.logs = mountLogsPage;
