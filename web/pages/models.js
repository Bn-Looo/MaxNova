// Page 2: Model Library, Scan, Import & Multi-Mirror Download Manager
// MaxNova v6.1 — 100% real backend integration (ZERO fake models, ZERO fake downloads)

const FORMAT_TABS = ['全部', 'EXL3', 'GGUF', 'Basalt', 'HGN'];

const MIRRORS = [
  { id: 'modelscope', label: 'ModelScope（魔搭）' },
  { id: 'huggingface', label: 'Hugging Face（官方）' },
];

const SVG_PATHS = {
  box: 'M2 7l10-5 10 5-10 5zM2 12l10 5 10-5M2 17l10 5 10-5',
  search: 'M11 4a7 7 0 100 14 7 7 0 000-14zM20 20l-4-4',
  refresh: 'M20 11a8 8 0 10-2.3 5.7M20 4v7h-7',
  folder: 'M3 6h6l2 2h10v11H3z',
  upload: 'M12 16V4m0 0l-4 4m4-4l4 4M4 17v3h16v-3',
  download: 'M12 4v12m0 0l-4-4m4 4l4-4M4 17v3h16v-3',
  shield: 'M12 3l8 4v5c0 5-3.5 8.5-8 10-4.5-1.5-8-5-8-10V7l8-4z',
  check: 'M5 12l5 5L20 7',
  bench: 'M3 18a10 10 0 1118 0M12 14l5-6M5 18h14',
  play: 'M7 4l13 8-13 8z',
  stop: 'M6 6h12v12H6z',
  pause: 'M7 5h3v14H7zM14 5h3v14h-3z',
  trash: 'M4 7h16M9 7V4h6v3M6 7l1 13h10l1-13',
  close: 'M5 5l14 14M19 5L5 19',
  plus: 'M12 5v14M5 12h14',
};

function esc(value) {
  return String(value ?? '')
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;')
    .replaceAll("'", '&#39;');
}

function icon(name, size = 16) {
  const path = SVG_PATHS[name] || SVG_PATHS.box;
  return `<svg width="${size}" height="${size}" viewBox="0 0 24 24" stroke="currentColor" fill="none" stroke-linecap="round" stroke-linejoin="round" stroke-width="1.7"><path d="${path}"/></svg>`;
}

function formatBytes(bytes) {
  const n = Number(bytes);
  if (!Number.isFinite(n) || n <= 0) return '0 B';
  const units = ['B', 'KB', 'MB', 'GB', 'TB'];
  let idx = 0;
  let val = n;
  while (val >= 1024 && idx < units.length - 1) {
    val /= 1024;
    idx += 1;
  }
  return `${val >= 100 || idx === 0 ? val.toFixed(0) : val.toFixed(val >= 10 ? 1 : 2)} ${units[idx]}`;
}

function formatSpeed(bps) {
  const n = Number(bps);
  if (!Number.isFinite(n) || n <= 0) return '0 B/s';
  return `${formatBytes(n)}/s`;
}

// Strict real backend format classification.
// NEVER label plain safetensors as EXL3.
function classifyFormat(model) {
  const rawFormat = String(
    model?.backend_format || model?.format || model?.engine_format || ''
  ).trim().toLowerCase();
  const rawKind = String(model?.kind || model?.classification || '').trim().toLowerCase();
  const path = String(model?.path || model?.file || model?.name || '').toLowerCase();

  if (rawFormat === 'exl3' || rawKind === 'exl3' || model?.is_exl3 === true) {
    return { key: 'EXL3', label: 'EXL3', isPlainSafetensors: false };
  }
  if (rawFormat === 'gguf' || rawKind === 'gguf' || path.endsWith('.gguf')) {
    return { key: 'GGUF', label: 'GGUF', isPlainSafetensors: false };
  }
  if (rawFormat === 'basalt' || rawKind === 'basalt' || path.endsWith('.basalt')) {
    return { key: 'Basalt', label: 'Basalt', isPlainSafetensors: false };
  }
  if (rawFormat === 'hgn' || rawKind === 'hgn' || path.endsWith('.hgn')) {
    return { key: 'HGN', label: 'HGN', isPlainSafetensors: false };
  }
  if (
    rawFormat === 'safetensors' ||
    rawFormat === 'hf_safetensors' ||
    rawKind === 'safetensors' ||
    path.endsWith('.safetensors')
  ) {
    return { key: 'Safetensors', label: 'Safetensors（未量化/非EXL3）', isPlainSafetensors: true };
  }
  return {
    key: '未知',
    label: '待识别',
    isPlainSafetensors: false,
  };
}

function getIntegrityInfo(model) {
  const key = model?.id || model?.path;
  const cached = key ? local.integrityResults.get(String(key)) : null;
  if (cached) {
    if (cached.ok === true) {
      const detail = cached.message || (cached.sha256 ? `SHA-256: ${cached.sha256}` : '完整性校验通过');
      return { label: '校验通过', cls: '', title: detail };
    }
    if (cached.ok === false) {
      return { label: '校验失败', cls: 'warm', title: cached.message || '完整性校验未通过' };
    }
  }
  const raw = model?.integrity;
  const status = String(
    (typeof raw === 'object' ? raw?.status : raw) || model?.integrity_status || 'unknown'
  ).toLowerCase();
  if (status === 'verified' || status === 'ok' || status === 'passed' || status === 'valid') {
    return { label: '校验通过', cls: '', title: typeof raw === 'object' ? raw?.message || 'SHA-256 校验通过' : '完整性校验通过' };
  }
  if (status === 'verifying' || status === 'running' || status === 'checking') {
    return { label: '校验中', cls: 'gray', title: '正在校验分片完整性' };
  }
  if (status === 'failed' || status === 'corrupt' || status === 'mismatch' || status === 'error') {
    return { label: '校验失败', cls: 'warm', title: typeof raw === 'object' ? raw?.message || '文件哈希不匹配' : '校验未通过' };
  }
  if (status === 'missing' || status === 'incomplete' || status === 'partial') {
    return { label: '分片缺失', cls: 'warm', title: typeof raw === 'object' ? raw?.message || '检测到缺失分片' : '分片不完整' };
  }
  return { label: '未校验', cls: 'gray', title: '点击右侧校验按钮执行完整性检查' };
}

function getHardwareMatch(model, statusObj) {
  const backendMatch = model?.hw_match || model?.hardware_match || model?.compatibility;
  const st = statusObj?.status || statusObj || {};
  const hasDgpu = Boolean(
    st?.egpu_available ?? st?.show_dgpu_metrics ?? st?.hardware_summary?.dgpu_present ?? st?.dual_gpu ?? st?.hardware?.has_dgpu ?? st?.hardware?.dgpu_connected
  );
  const fmt = classifyFormat(model);

  if (fmt.key === 'HGN' || model?.loadable === false) {
    return {
      ok: false,
      label: fmt.key === 'HGN' ? '辅助/草稿权重' : (model?.note || '暂不支持独立加载'),
      cls: 'gray',
    };
  }
  if (backendMatch && typeof backendMatch === 'object') {
    const ok = backendMatch.compatible !== false;
    const label = backendMatch.label || (ok ? '硬件兼容' : '不兼容');
    return { ok, label, cls: ok ? '' : 'gray' };
  }
  if (typeof backendMatch === 'string' && backendMatch.trim()) {
    const lower = backendMatch.toLowerCase();
    const ok = !lower.includes('incompatible') && !lower.includes('need') && !lower.includes('需双卡');
    const zhLabel = /[\u4e00-\u9fa5]/.test(backendMatch)
      ? backendMatch
      : (ok ? '硬件兼容' : '不兼容');
    return { ok, label: zhLabel, cls: ok ? '' : 'gray' };
  }
  if (fmt.key === 'Basalt' && !hasDgpu) {
    return { ok: false, label: '需双卡协同', cls: 'gray' };
  }
  if (fmt.isPlainSafetensors) {
    return { ok: false, label: '仅普通权重（需转换）', cls: 'gray' };
  }
  if (fmt.key === 'EXL3' || fmt.key === 'GGUF') {
    return { ok: true, label: hasDgpu ? '双卡/核显可用' : '纯核显兼容', cls: '' };
  }
  return { ok: true, label: '待后端匹配', cls: 'gray' };
}

function isModelActive(model, statusObj) {
  const st = statusObj?.status || statusObj || {};
  const activeId = st?.active_model?.id || st?.model_id || st?.current_model?.id || '';
  const activePath = st?.active_model?.path || st?.model_path || st?.current_model?.path || '';
  if (!activeId && !activePath) return false;
  if (model?.id && activeId && String(model.id) === String(activeId)) return true;
  if (model?.path && activePath && String(model.path) === String(activePath)) return true;
  return false;
}

const local = {
  filter: '全部',
  search: '',
  models: [],
  dirs: [],
  downloads: [],
  loading: false,
  scanning: false,
  verifyingId: null,
  integrityResults: new Map(),
  actionId: null,
  error: null,
  pollTimer: null,
  root: null,
  ctx: null,
  modalType: null, // 'dirs' | 'import' | 'downloads' | null
};

async function apiRequest(ctx, method, path, body) {
  const api = ctx?.api;
  if (api) {
    const m = method.toLowerCase();
    if (typeof api[m] === 'function') {
      return api[m](path, body);
    }
    if (typeof api.request === 'function') {
      return api.request(path, { method, body });
    }
  }
  const init = {
    method,
    headers: { Accept: 'application/json' },
  };
  if (body !== undefined) {
    init.headers['Content-Type'] = 'application/json';
    init.body = JSON.stringify(body);
  }
  const resp = await fetch(path, init);
  const text = await resp.text();
  let data = null;
  try {
    data = text ? JSON.parse(text) : null;
  } catch {
    data = { message: text };
  }
  if (!resp.ok) {
    const msg = data?.error || data?.message || `请求失败 (${resp.status})`;
    throw new Error(msg);
  }
  return data;
}

function notify(ctx, msg, kind = 'info') {
  if (typeof ctx?.toast === 'function') return ctx.toast(msg, kind);
  if (typeof window?.toast === 'function') return window.toast(msg, kind);
  const el = document.getElementById('toast');
  if (!el) return;
  el.textContent = msg;
  el.hidden = false;
  clearTimeout(notify._t);
  notify._t = setTimeout(() => { el.hidden = true; }, 2800);
}

function normalizeModels(data) {
  if (Array.isArray(data)) return data;
  if (Array.isArray(data?.models)) return data.models;
  if (Array.isArray(data?.items)) return data.items;
  return [];
}

function normalizeDirs(data) {
  if (Array.isArray(data)) return data;
  if (Array.isArray(data?.dirs)) return data.dirs;
  if (Array.isArray(data?.directories)) return data.directories;
  if (Array.isArray(data?.items)) return data.items;
  return [];
}

function normalizeDownloads(data) {
  if (Array.isArray(data)) return data;
  if (Array.isArray(data?.tasks)) return data.tasks;
  if (Array.isArray(data?.downloads)) return data.downloads;
  if (Array.isArray(data?.items)) return data.items;
  return [];
}

function getFilteredModels() {
  const q = local.search.trim().toLowerCase();
  return local.models.filter((m) => {
    const fmt = classifyFormat(m);
    if (local.filter !== '全部' && fmt.key.toLowerCase() !== local.filter.toLowerCase()) {
      return false;
    }
    if (!q) return true;
    const hay = [
      m?.name,
      m?.display_name,
      m?.id,
      m?.path,
      m?.quant,
      m?.quantization,
      m?.params,
      m?.parameter_count,
      fmt.label,
    ]
      .filter(Boolean)
      .join(' ')
      .toLowerCase();
    return hay.includes(q);
  });
}

async function fetchModels(ctx, { silent = false } = {}) {
  if (!silent) {
    local.loading = true;
    local.error = null;
    paint();
  }
  try {
    const data = await apiRequest(ctx, 'GET', '/api/models');
    local.models = normalizeModels(data);
    local.error = null;
  } catch (err) {
    local.error = err?.message || '无法读取模型列表';
  } finally {
    local.loading = false;
    paint();
  }
}

async function fetchDirs(ctx) {
  const data = await apiRequest(ctx, 'GET', '/api/models/dirs');
  local.dirEditable = data.editable !== false;
  local.dirs = normalizeDirs(data);
  return local.dirs;
}

async function fetchDownloads(ctx) {
  try {
    const [data, catData] = await Promise.all([
      apiRequest(ctx, 'GET', '/api/models/downloads'),
      local.downloadCatalog ? Promise.resolve({ catalog: local.downloadCatalog }) : apiRequest(ctx, 'GET', '/api/downloads/catalog').catch(() => ({ catalog: [] })),
    ]);
    local.downloads = normalizeDownloads(data);
    if (Array.isArray(catData?.catalog)) local.downloadCatalog = catData.catalog;
    local.downloadPollError = '';
    const completedCount = local.downloads.filter(
      (t) => String(t?.phase || t?.state || t?.status || '').toLowerCase() === 'completed'
    ).length;
    if (completedCount > (local.lastCompletedCount || 0)) {
      local.lastCompletedCount = completedCount;
      fetchModels(ctx, { silent: true });
    } else {
      local.lastCompletedCount = completedCount;
    }
  } catch (err) {
    local.downloadPollError = err?.message || '轮询下载状态失败';
  }
  if (local.modalType === 'downloads') {
    paintDownloadsModal();
  }
}

async function handleRescan(ctx) {
  if (local.scanning) return;
  local.scanning = true;
  paint();
  try {
    const res = await apiRequest(ctx, 'POST', '/api/models/scan', {});
    const found = Array.isArray(res?.models) ? res.models : null;
    if (found) {
      local.models = found;
    } else {
      await fetchModels(ctx, { silent: true });
    }
    notify(ctx, `扫描完成，共发现 ${local.models.length} 个模型`);
  } catch (err) {
    notify(ctx, `扫描失败：${err.message}`, 'error');
  } finally {
    local.scanning = false;
    paint();
  }
}

async function handleVerifyModel(ctx, model) {
  const id = model?.id || model?.path;
  if (!id || local.verifyingId) return;
  local.verifyingId = id;
  paint();
  try {
    const res = await apiRequest(ctx, 'POST', '/api/models/integrity', {
      model_id: model?.id || id,
    });
    const ok = res?.ok !== false && !['failed', 'mismatch', 'error', 'corrupt'].includes(String(res?.status || res?.integrity?.status || '').toLowerCase());
    const entry = {
      ok,
      check_level: res?.check_level || '',
      message: res?.message || res?.integrity?.message || '',
      sha256: res?.sha256 || res?.integrity?.sha256 || '',
    };
    local.integrityResults.set(String(id), entry);
    if (model?.path) local.integrityResults.set(String(model.path), entry);
    if (ok) {
      notify(ctx, entry.message ? `完整性校验通过：${entry.message}` : '完整性校验通过');
    } else {
      notify(ctx, `校验失败：${entry.message || '检测到异常分片'}`, 'error');
    }
  } catch (err) {
    const entry = { ok: false, message: err?.message || '请求失败' };
    local.integrityResults.set(String(id), entry);
    if (model?.path) local.integrityResults.set(String(model.path), entry);
    notify(ctx, `校验失败：${err.message}`, 'error');
  } finally {
    local.verifyingId = null;
    paint();
  }
}

async function handleLoadOrSwitch(ctx, model) {
  const id = model?.id || model?.path;
  if (!id || local.actionId) return;
  local.actionId = id;
  paint();
  try {
    const activeProfileId =
      ctx?.status?.active_profile_id ||
      ctx?.state?.active_profile_id ||
      '';
    if (!activeProfileId) {
      notify(ctx, '当前配置尚未就绪，请先刷新服务状态后再加载模型', 'error');
      return;
    }
    const fmt = String(model?.format || '').toLowerCase();
    const inferredMode =
      fmt === 'exl3'
        ? 'exl3'
        : (ctx?.status?.mode && ctx.status.mode !== 'exl3'
            ? ctx.status.mode
            : 'igpu');
    await apiRequest(ctx, 'POST', '/api/load', {
      model: model?.path,
      mode: inferredMode,
      expected_profile_id: activeProfileId,
    });
    notify(ctx, `已请求加载：${model?.name || model?.id}`);
    if (typeof ctx?.refresh === 'function') await ctx.refresh();
    await fetchModels(ctx, { silent: true });
  } catch (err) {
    notify(ctx, `加载失败：${err.message}`, 'error');
  } finally {
    local.actionId = null;
    paint();
  }
}

async function handleUnload(ctx, model) {
  const id = model?.id || model?.path;
  if (!id || local.actionId) return;
  local.actionId = id;
  paint();
  try {
    const res = await apiRequest(ctx, 'POST', '/api/models/unload', {
      id: model?.id,
      path: model?.path,
    });
    if (res?.ok === false) {
      throw new Error(res?.error || res?.message || '后端拒绝卸载');
    }
    notify(ctx, `已卸载模型：${model?.name || model?.id}`);
    if (typeof ctx?.refresh === 'function') await ctx.refresh();
    await fetchModels(ctx, { silent: true });
  } catch (err) {
    notify(ctx, `卸载失败：${err.message}`, 'error');
  } finally {
    local.actionId = null;
    paint();
  }
}

function goBench(ctx, model) {
  if (ctx?.state) {
    ctx.state.bench_model_id = model?.id || model?.path || null;
  }
  if (typeof ctx?.navigate === 'function') return ctx.navigate('bench');
  if (typeof ctx?.go === 'function') return ctx.go(4);
}

function openDialog(ctx, title, bodyHtml, footerHtml = '', wide = false) {
  if (typeof ctx?.popup === 'function') {
    ctx.popup(title, bodyHtml, footerHtml, wide);
    return document.getElementById('modal');
  }
  const dlg = document.getElementById('modal');
  if (!dlg) return null;
  dlg.className = wide ? 'wide' : '';
  dlg.innerHTML = `<div class="bar"><h2>${title}</h2><button class="flat" data-close-modal aria-label="关闭">${icon('close', 18)}</button></div><hr>${bodyHtml}${footerHtml ? `<div class="row end">${footerHtml}</div>` : ''}`;
  dlg.querySelector('[data-close-modal]')?.addEventListener('click', () => closeDialog(ctx));
  if (!dlg.open) dlg.showModal();
  return dlg;
}

function closeDialog(ctx) {
  local.modalType = null;
  stopDownloadPoll();
  if (typeof ctx?.closeModal === 'function') {
    ctx.closeModal();
    return;
  }
  const dlg = document.getElementById('modal');
  if (dlg?.open) dlg.close();
}

function startDownloadPoll(ctx) {
  stopDownloadPoll();
  local.pollTimer = setInterval(() => {
    if (local.modalType !== 'downloads') {
      stopDownloadPoll();
      return;
    }
    fetchDownloads(ctx);
  }, 2000);
}

function stopDownloadPoll() {
  if (local.pollTimer) {
    clearInterval(local.pollTimer);
    local.pollTimer = null;
  }
}

// --- Modal: Manage Directories ---
async function openDirsModal(ctx) {
  local.modalType = 'dirs';
  local.dirsError = null;
  try {
    await fetchDirs(ctx);
  } catch (err) {
    local.dirsError = err?.message || '读取目录列表失败';
    notify(ctx, `读取目录列表失败：${local.dirsError}`, 'error');
  }
  paintDirsModal(ctx);
}

function paintDirsModal(ctx) {
  const rows = local.dirsError
    ? `<div class="note warm">读取目录列表失败：${esc(local.dirsError)}</div>`
    : local.dirs.length
    ? local.dirs
        .map((d) => {
          const p = typeof d === 'string' ? d : d?.path || '';
          const count = typeof d === 'object' && Number.isFinite(d?.model_count) ? `${d.model_count} 个模型` : '';
          const onlineTxt = typeof d === 'object' && d?.online === false ? '离线' : '在线';
          return `<div class="pair setting"><div style="min-width:0"><code style="word-break:break-all">${esc(p)}</code><p>${esc([onlineTxt, count].filter(Boolean).join(' · '))}</p></div><div class="row compact"><button class="small" data-relocate-dir="${esc(p)}">重定位</button><button class="danger small" data-remove-dir="${esc(p)}">${icon('trash', 14)}移除</button></div></div>`;
        })
        .join('')
    : '<div class="note">暂无已配置扫描目录。</div>';

  const body = `
    <div class="list" id="mn-dir-list">${rows}</div>
    <hr>
    <div class="row" style="flex-wrap:wrap;gap:8px">
      <input id="mn-dir-input" type="text" placeholder="输入模型目录绝对路径，例如 D:\\Models" style="flex:1 1 180px;min-width:0">
      <button class="primary" id="mn-dir-add">${icon('plus', 15)}添加目录</button>
    </div>
    <p class="muted" style="margin-top:8px">移除目录仅解除索引关联，不会删除磁盘上的权重文件。</p>
  `;
  const footer = `<button id="mn-dir-rescan">${icon('refresh', 15)}立即扫描</button><button class="primary" id="mn-dir-done">完成</button>`;
  const dlg = openDialog(ctx, '管理模型目录', body, footer, false);
  if (!dlg) return;

  if (!local.dirEditable) {
    dlg.querySelectorAll('[data-remove-dir],#mn-dir-add,#mn-dir-input').forEach(el=>el.disabled=true);
    const dirInput = dlg.querySelector('#mn-dir-input');
    if (dirInput) dirInput.placeholder='当前后端仅支持只读目录';
  }
  dlg.querySelector('#mn-dir-add')?.addEventListener('click', async () => {
    const input = dlg.querySelector('#mn-dir-input');
    const path = input?.value?.trim();
    if (!path) return notify(ctx, '请输入有效目录路径', 'error');
    try {
      await apiRequest(ctx, 'POST', '/api/models/dirs', { action: 'add', path });
      await fetchDirs(ctx);
      paintDirsModal(ctx);
      notify(ctx, '目录已添加');
    } catch (err) {
      notify(ctx, `添加目录失败：${err.message}`, 'error');
    }
  });

  dlg.querySelectorAll('[data-relocate-dir]').forEach((btn) => {
    btn.addEventListener('click', async () => {
      const oldPath = btn.getAttribute('data-relocate-dir');
      const newPath = prompt(`将目录重定位至新路径（原：${oldPath}）：`, oldPath);
      if (!newPath || newPath.trim() === oldPath) return;
      try {
        await apiRequest(ctx, 'POST', '/api/models/dirs', { action: 'relocate', path: `${oldPath}->${newPath.trim()}` });
        await fetchDirs(ctx);
        paintDirsModal(ctx);
        notify(ctx, '目录已重定位并触发重扫');
      } catch (err) {
        notify(ctx, `重定位失败：${err.message}`, 'error');
      }
    });
  });

  dlg.querySelectorAll('[data-remove-dir]').forEach((btn) => {
    btn.addEventListener('click', async () => {
      const path = btn.getAttribute('data-remove-dir');
      try {
        await apiRequest(ctx, 'POST', '/api/models/dirs', { action: 'remove', path });
        await fetchDirs(ctx);
        paintDirsModal(ctx);
        notify(ctx, '目录已移除');
      } catch (err) {
        notify(ctx, `移除目录失败：${err.message}`, 'error');
      }
    });
  });

  dlg.querySelector('#mn-dir-rescan')?.addEventListener('click', async () => {
    await handleRescan(ctx);
    closeDialog(ctx);
  });
  dlg.querySelector('#mn-dir-done')?.addEventListener('click', () => closeDialog(ctx));
}

// --- Modal: Import File / Directory ---
function openImportModal(ctx) {
  local.modalType = 'import';
  const body = `
    <div class="pair setting">
      <div><h3>本地路径导入</h3><p>输入模型文件（.gguf / .basalt / .hgn）或包含 config.json / 分片的模型目录路径</p></div>
    </div>
    <div class="row" style="margin-top:10px;flex-wrap:wrap;gap:8px">
      <input id="mn-import-path" type="text" placeholder="例如 C:\\Models\\Qwen4-35B-A3B.gguf 或目录路径" style="flex:1;min-width:0">
    </div>
    <p class="note" style="margin-top:12px">导入操作由后端执行真实格式识别与分片检查；普通 safetensors 权重不会被错误标记为 EXL3。</p>
  `;
  const footer = `<button id="mn-import-cancel">取消</button><button class="primary" id="mn-import-submit">${icon('upload', 15)}导入并识别</button>`;
  const dlg = openDialog(ctx, '导入本地模型', body, footer, false);
  if (!dlg) return;

  dlg.querySelector('#mn-import-cancel')?.addEventListener('click', () => closeDialog(ctx));
  dlg.querySelector('#mn-import-submit')?.addEventListener('click', async () => {
    const path = dlg.querySelector('#mn-import-path')?.value?.trim();
    if (!path) return notify(ctx, '请输入文件或目录路径', 'error');
    const submitBtn = dlg.querySelector('#mn-import-submit');
    if (submitBtn) submitBtn.disabled = true;
    try {
      await apiRequest(ctx, 'POST', '/api/models/import', { path });
      notify(ctx, '导入成功，已刷新模型列表');
      closeDialog(ctx);
      await fetchModels(ctx, { silent: true });
    } catch (err) {
      notify(ctx, `导入失败：${err.message}`, 'error');
      if (submitBtn) submitBtn.disabled = false;
    }
  });
}

// --- Modal: Multi-Mirror Download Manager ---
async function openDownloadsModal(ctx) {
  local.modalType = 'downloads';
  await fetchDownloads(ctx);
  paintDownloadsModal();
  startDownloadPoll(ctx);
}

function paintDownloadsModal() {
  const ctx = local.ctx;
  if (!ctx || local.modalType !== 'downloads') return;

  const taskRows = local.downloads.length
    ? local.downloads
        .map((t) => {
          const id = t?.download_id || t?.id || t?.task_id || '';
          const status = String(t?.phase || t?.state || t?.status || 'queued').toLowerCase();
          const downloaded = Number(t?.downloaded_bytes || 0);
          const total = Number(t?.total_bytes || 0);
          const pct = total > 0 ? Math.min(100, Math.round((downloaded / total) * 100)) : Number(t?.progress || 0);
          const statusLabel = {
            queued: '排队中',
            pending: '等待中',
            downloading: '下载中',
            running: '下载中',
            retrying: '重试中',
            stalled: '停滞',
            paused: '已暂停',
            succeeded: '已完成',
            completed: '已完成',
            done: '已完成',
            failed: '失败',
            error: '失败',
            cancelled: '已取消',
            canceled: '已取消',
            verifying: '校验中',
          }[status] || '未知状态';

          const canPause = ['downloading', 'running', 'retrying'].includes(status);
          const canResume = ['paused', 'failed', 'error', 'stalled'].includes(status);
          const canCancel = !['succeeded', 'completed', 'done', 'cancelled'].includes(status);
          const etaLabel = Number.isFinite(Number(t?.eta_secs)) && Number(t.eta_secs) > 0
            ? ` · 剩余 ${Math.ceil(Number(t.eta_secs))}s`
            : '';

          return `
            <article class="metric" style="padding:13px 15px">
              <div class="bar">
                <div style="min-width:0">
                  <h3>${esc(t?.repo_id || t?.name || id)}</h3>
                  <small>${esc(t?.filename || t?.target_path || '')}</small>
                </div>
                <span class="tag ${status === 'failed' || status === 'error' ? 'warm' : status === 'succeeded' || status === 'completed' || status === 'done' ? '' : 'gray'}">${esc(statusLabel)}</span>
              </div>
              <div class="track" style="margin:9px 0 6px"><i style="width:${pct}%"></i></div>
              <div class="bar">
                <small>${formatBytes(downloaded)}${total > 0 ? ` / ${formatBytes(total)}` : ''} (${pct}%) · ${formatSpeed(t?.speed_bps || 0)}${etaLabel}</small>
                <div class="row compact">
                  ${canPause ? `<button class="small" data-dl-act="pause" data-dl-id="${esc(id)}">暂停</button>` : ''}
                  ${canResume ? `<button class="small primary" data-dl-act="resume" data-dl-id="${esc(id)}">继续</button>` : ''}
                  ${canCancel ? `<button class="danger small" data-dl-act="cancel" data-dl-id="${esc(id)}">${icon('close', 13)}取消</button>` : ''}
                </div>
              </div>
              ${t?.error ? `<p class="warm" style="margin-top:6px">${esc(t.error)}</p>` : ''}
            </article>
          `;
        })
        .join('')
    : '<div class="note">当前没有进行中或历史下载任务。填写上方仓库信息后点击“开始下载”才会发起真实联网下载。</div>';

  const catalogItems = Array.isArray(local.downloadCatalog) ? local.downloadCatalog : [];
  const catalogHtml = catalogItems.length
    ? `<div style="margin-bottom:12px">
        <div class="bar" style="margin-bottom:6px"><h3>硬件适配推荐模型</h3><small class="muted">按当前系统容量与设备组合自动过滤</small></div>
        <div class="list">${catalogItems.map((it, idx) => `
          <div class="bar metric" style="padding:8px 12px">
            <div style="min-width:0">
              <strong>${esc(it.display_name || it.id)}</strong>
              <small class="muted" style="display:block">${esc(it.license || '')} · 体积 ${formatBytes(it.total_size_bytes || 0)} · 需空闲磁盘 ${formatBytes(it.required_free_disk_bytes || 0)}</small>
            </div>
            <button class="small" data-cat-pick="${idx}">填入</button>
          </div>`).join('')}</div>
      </div>`
    : '';
  const pollErrHtml = local.downloadPollError
    ? `<div class="note warm" style="margin-bottom:8px">状态同步提示：${esc(local.downloadPollError)}</div>`
    : '';
  const body = `
    ${pollErrHtml}
    ${catalogHtml}
    <div class="grid" style="grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:10px">
      <div>
        <label class="muted" style="display:block;margin-bottom:4px">下载源（镜像）</label>
        <select id="mn-dl-mirror" style="width:100%">
          ${MIRRORS.map((m) => `<option value="${esc(m.id)}">${esc(m.label)}</option>`).join('')}
        </select>
      </div>
      <div>
        <label class="muted" style="display:block;margin-bottom:4px">仓库 ID</label>
        <input id="mn-dl-repo" type="text" placeholder="例如 Qwen/Qwen3-30B-A3B-GGUF" style="width:100%">
      </div>
      <div>
        <label class="muted" style="display:block;margin-bottom:4px">文件名 / 量化匹配（可选）</label>
        <input id="mn-dl-file" type="text" placeholder="例如 *Q4_K_M*.gguf" style="width:100%">
      </div>
      <div>
        <label class="muted" style="display:block;margin-bottom:4px">保存目录（可选）</label>
        <input id="mn-dl-dest" type="text" placeholder="留空使用默认模型目录" style="width:100%">
      </div>
    </div>
    <div class="row" style="justify-content:flex-end;margin-top:12px">
      <button class="primary" id="mn-dl-start">${icon('download', 15)}开始下载</button>
    </div>
    <hr>
    <div class="bar" style="margin-bottom:10px">
      <h3>下载任务</h3>
      <button class="small" id="mn-dl-refresh">${icon('refresh', 13)}刷新</button>
    </div>
    <div class="list">${taskRows}</div>
  `;
  const footer = `<button id="mn-dl-close">关闭</button>`;
  const dlg = openDialog(ctx, '模型下载管理（多镜像）', body, footer, true);
  if (!dlg) return;

  dlg.querySelector('#mn-dl-close')?.addEventListener('click', () => closeDialog(ctx));
  dlg.querySelector('#mn-dl-refresh')?.addEventListener('click', () => fetchDownloads(ctx));
  dlg.querySelectorAll('[data-cat-pick]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const it = catalogItems[Number(btn.getAttribute('data-cat-pick'))];
      const srcEntry = Array.isArray(it?.sources) ? it.sources[0] : null;
      if (!it || !srcEntry) return;
      const mirrorEl = dlg.querySelector('#mn-dl-mirror');
      const repoEl = dlg.querySelector('#mn-dl-repo');
      const fileEl = dlg.querySelector('#mn-dl-file');
      if (mirrorEl && srcEntry.source) mirrorEl.value = srcEntry.source === 'hf_mirror' ? 'hf-mirror' : srcEntry.source;
      if (repoEl) repoEl.value = srcEntry.url || it.id;
      if (fileEl && srcEntry.filename) fileEl.value = srcEntry.filename;
      notify(ctx, `已填入推荐模型：${it.display_name || it.id}`);
    });
  });

  dlg.querySelector('#mn-dl-start')?.addEventListener('click', async () => {
    const source = dlg.querySelector('#mn-dl-mirror')?.value || 'modelscope';
    const repo_id = dlg.querySelector('#mn-dl-repo')?.value?.trim();
    const filename = dlg.querySelector('#mn-dl-file')?.value?.trim() || undefined;
    const target_dir = dlg.querySelector('#mn-dl-dest')?.value?.trim() || '';
    if (!repo_id) return notify(ctx, '请输入仓库 ID', 'error');
    if (!confirm(`确认从 ${source} 下载 ${repo_id}${filename ? ` (${filename})` : ''}？`)) return;
    try {
      await apiRequest(ctx, 'POST', '/api/downloads/start', {
        source,
        repo_id,
        filename,
        target_dir,
        user_confirmed: true,
      });
      notify(ctx, `已提交下载任务：${repo_id}`);
      await fetchDownloads(ctx);
    } catch (err) {
      notify(ctx, `启动下载失败：${err.message}`, 'error');
    }
  });

  dlg.querySelectorAll('[data-dl-act="pause"]').forEach((btn) => {
    btn.addEventListener('click', async () => {
      const task_id = btn.getAttribute('data-dl-id');
      if (!task_id) return;
      btn.disabled = true;
      try {
        await apiRequest(ctx, 'POST', '/api/downloads/pause', { task_id });
        notify(ctx, '已暂停下载任务');
        await fetchDownloads(ctx);
      } catch (err) {
        notify(ctx, `暂停失败：${err.message}`, 'error');
        btn.disabled = false;
      }
    });
  });

  dlg.querySelectorAll('[data-dl-act="resume"]').forEach((btn) => {
    btn.addEventListener('click', async () => {
      const task_id = btn.getAttribute('data-dl-id');
      if (!task_id) return;
      btn.disabled = true;
      try {
        await apiRequest(ctx, 'POST', '/api/downloads/resume', { task_id });
        notify(ctx, '已恢复断点续传');
        await fetchDownloads(ctx);
      } catch (err) {
        notify(ctx, `继续失败：${err.message}`, 'error');
        btn.disabled = false;
      }
    });
  });

  dlg.querySelectorAll('[data-dl-act="cancel"]').forEach((btn) => {
    btn.addEventListener('click', async () => {
      const download_id = btn.getAttribute('data-dl-id');
      if (!download_id) return;
      btn.disabled = true;
      try {
        await apiRequest(ctx, 'POST', '/api/downloads/cancel', { task_id: download_id, download_id });
        notify(ctx, '已取消下载任务');
        await fetchDownloads(ctx);
      } catch (err) {
        notify(ctx, `取消失败：${err.message}`, 'error');
        btn.disabled = false;
      }
    });
  });
}

function renderCard(model, ctx) {
  const fmt = classifyFormat(model);
  const integrity = getIntegrityInfo(model);
  const hw = getHardwareMatch(model, ctx?.status);
  const active = Boolean(ctx?.status?.ready) && isModelActive(model, ctx?.status);
  const id = model?.id || model?.path || '';
  const name = model?.display_name || model?.name || id;
  const params = model?.params || model?.parameter_count || '';
  const quant = model?.quant || model?.quantization || '';
  const rawBytes = Number(model?.total_bytes || model?.size_bytes || model?.size || 0);
  const totalBytes = rawBytes > 0 ? rawBytes : (Number(model?.size_gb) > 0 ? Number(model.size_gb) * 1073741824 : 0);
  const shardCount = Number(model?.shard_count ?? (Array.isArray(model?.shards) ? model.shards.length : model?.shards)) || 1;
  const isBusy = local.actionId === id;
  const isVerifying = local.verifyingId === id;
  const rawRole = String(model?.role || model?.kind || model?.classification || '').toLowerCase();
  const isAux =
    fmt.key === 'HGN' ||
    rawRole === 'auxiliary' ||
    rawRole === 'draft' ||
    /\.hgn$/i.test(String(model?.path || model?.file_name || ''));

  return `
    <article class="bar ${active ? 'selected' : ''}" data-model-card="${esc(id)}" style="flex-wrap:wrap;gap:10px">
      <div class="row" style="min-width:0;flex:1 1 260px">
        <div class="bubble">${icon('box', 22)}</div>
        <div style="min-width:0;flex:1">
          <div class="row compact" style="flex-wrap:wrap">
            <h2 style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;max-width:100%">${esc(name)}</h2>
            <span class="tag ${fmt.isPlainSafetensors ? 'gray' : ''}">${esc(fmt.label)}</span>
            ${quant ? `<span class="tag gray">${esc(quant)}</span>` : ''}
            ${active ? '<span class="tag pill">运行中</span>' : ''}
          </div>
          <p style="overflow-wrap:anywhere;word-break:break-word">
            ${params ? `${esc(params)}　·　` : ''}
            ${totalBytes > 0 ? formatBytes(totalBytes) : (typeof model?.size === 'string' && model.size ? esc(model.size) : '0 B')}　·　${shardCount} 分片${Number(model?.context_length) > 0 ? `　·　上下文 ${Math.round(Number(model.context_length) / 1024)}K` : ''}
            ${model?.path ? `　·　<span title="${esc(model.path)}">${esc(model.path)}</span>` : ''}
          </p>
          <div class="row compact" style="margin-top:8px;flex-wrap:wrap">
            <span class="tag ${integrity.cls}" title="${esc(integrity.title)}">${esc(integrity.label)}</span>
            <span class="tag ${hw.cls}">${esc(hw.label)}</span>
          </div>
        </div>
      </div>
      <div class="row compact" style="flex-wrap:wrap">
        <button class="small" data-verify-id="${esc(id)}" ${isVerifying ? 'disabled' : ''}>
          ${icon('shield', 14)}${isVerifying ? '校验中' : '校验'}
        </button>
        <button class="small" data-bench-id="${esc(id)}">
          ${icon('bench', 14)}跑分
        </button>
        ${fmt.key === 'GGUF' ? `<button class="small" data-bind-mmproj="${esc(model?.path || '')}">绑定视觉</button>` : ''}
        ${
          active
            ? `<button class="danger small" data-unload-id="${esc(id)}" ${isBusy ? 'disabled' : ''}>${icon('stop', 14)}${isBusy ? '卸载中' : '卸载'}</button>`
            : isAux
              ? `<button class="small" disabled title="辅助/草稿权重，暂不支持独立加载">辅助权重</button>`
              : !hw.ok
                ? `<button class="small" disabled title="${esc(hw.label)}">${esc(hw.label)}</button>`
                : `<button class="primary small" data-load-id="${esc(id)}" ${isBusy ? 'disabled' : ''}>${icon('play', 14)}${isBusy ? '加载中' : '加载'}</button>`
        }
      </div>
    </article>
  `;
}

function paint() {
  const root = local.root;
  const ctx = local.ctx;
  if (!root || !ctx) return;

  const filtered = getFilteredModels();
  const listHtml = local.loading
    ? '<article class="note">正在从后端读取本地模型列表…</article>'
    : local.error
      ? `<article class="note"><div class="bar"><span class="warm">读取模型列表失败：${esc(local.error)}</span><button class="small" id="mn-retry-load">重试</button></div></article>`
      : filtered.length
        ? filtered.map((m) => renderCard(m, ctx)).join('')
        : `<article class="note">${local.models.length ? '当前筛选/搜索条件下没有匹配的模型。' : '暂无本地模型。请点击“扫描目录”刷新、点击“导入模型”添加本地权重，或点击“＋ 下载模型”拉取模型。'}</article>`;

  root.innerHTML = `
    <div class="bar" style="gap:10px;flex-wrap:wrap">
      <nav aria-label="模型格式筛选" style="flex-wrap:wrap">
        ${FORMAT_TABS.map(
          (tab) => `<button class="${local.filter === tab ? 'on' : ''}" data-filter-tab="${esc(tab)}">${esc(tab)}</button>`
        ).join('')}
      </nav>
      <div class="row compact" style="flex:1 1 260px;justify-content:flex-end;min-width:0;flex-wrap:wrap;gap:8px">
        <input id="mn-model-search" type="search" placeholder="搜索名称、量化或路径" value="${esc(local.search)}" style="min-width:165px;flex:1 1 165px;max-width:280px;width:100%">
        <button id="mn-rescan-btn" ${local.scanning ? 'disabled' : ''}>${icon('refresh', 15)}${local.scanning ? '扫描中' : '扫描目录'}</button>
        <button id="mn-dirs-btn">${icon('folder', 15)}管理目录</button>
        <button id="mn-import-btn">${icon('upload', 15)}导入模型</button>
        <button class="primary" id="mn-download-btn">${icon('download', 15)}下载模型</button>
      </div>
    </div>
    <div class="list" id="mn-model-list">${listHtml}</div>
    <small>模型库完全由后端实时扫描驱动；普通 safetensors 权重按实际后端分类显示，不会误标为 EXL3。</small>
  `;

  root.querySelectorAll('[data-filter-tab]').forEach((btn) => {
    btn.addEventListener('click', () => {
      local.filter = btn.getAttribute('data-filter-tab') || '全部';
      paint();
    });
  });

  const searchInput = root.querySelector('#mn-model-search');
  if (searchInput) {
    searchInput.addEventListener('input', (e) => {
      local.search = e.target.value;
      const pos = e.target.selectionStart;
      paint();
      const next = root.querySelector('#mn-model-search');
      if (next) {
        next.focus();
        try { next.setSelectionRange(pos, pos); } catch {}
      }
    });
  }

  root.querySelector('#mn-rescan-btn')?.addEventListener('click', () => handleRescan(ctx));
  root.querySelector('#mn-dirs-btn')?.addEventListener('click', () => openDirsModal(ctx));
  root.querySelector('#mn-import-btn')?.addEventListener('click', () => openImportModal(ctx));
  root.querySelector('#mn-download-btn')?.addEventListener('click', () => openDownloadsModal(ctx));
  root.querySelector('#mn-retry-load')?.addEventListener('click', () => fetchModels(ctx));

  const byId = (id) => local.models.find((m) => String(m?.id || m?.path || '') === id);

  root.querySelectorAll('[data-verify-id]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const m = byId(btn.getAttribute('data-verify-id'));
      if (m) handleVerifyModel(ctx, m);
    });
  });

  root.querySelectorAll('[data-load-id]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const m = byId(btn.getAttribute('data-load-id'));
      if (m) handleLoadOrSwitch(ctx, m);
    });
  });

  root.querySelectorAll('[data-unload-id]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const m = byId(btn.getAttribute('data-unload-id'));
      if (m) handleUnload(ctx, m);
    });
  });

  root.querySelectorAll('[data-bench-id]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const m = byId(btn.getAttribute('data-bench-id'));
      if (m) goBench(ctx, m);
    });
  });

  root.querySelectorAll('[data-bind-mmproj]').forEach((btn) => {
    btn.addEventListener('click', async () => {
      const model_path = btn.getAttribute('data-bind-mmproj');
      if (!model_path) return;
      const mmproj_path = prompt(`请输入为该模型绑定的视觉投影文件 (.gguf) 绝对路径：`, '');
      if (!mmproj_path || !mmproj_path.trim()) return;
      try {
        const res = await apiRequest(ctx, 'POST', '/api/models/sidecar/bind', {
          model_path,
          mmproj_path: mmproj_path.trim(),
        });
        notify(ctx, `已生成托管 SHA-256 视觉侧车清单：${res?.manifest_path || 'ok'}`);
      } catch (err) {
        notify(ctx, `绑定视觉投影失败：${err.message}`, 'error');
      }
    });
  });
}

export function renderModels(ctx) {
  stopDownloadPoll();
  local.ctx = ctx;
  const container = ctx?.container || ctx?.root || document.getElementById('view');
  if (!container) return '';
  local.root = container;
  paint();
  const modal = document.getElementById('modal');
  if (modal) modal.addEventListener('close',onClose);
  fetchModels(ctx);
  return '';
}

function onClose(){local.modalType=null;stopDownloadPoll();}
export function destroyModels() {
  document.getElementById('modal')?.removeEventListener('close',onClose);
  local.root = null;
  stopDownloadPoll();
  local.modalType = null;
}

export default renderModels;
