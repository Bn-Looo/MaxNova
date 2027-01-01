// MaxNova v6.1 — Page 1: Service Overview, Live Charts & 4x2 Real Monitor Layout
// Strictly matches MaxNova-V5.html Page 1 compact layout and API-CONTRACT-V61.md.
// Zero simulated curves, zero Math.sin/Math.cos, zero hardcoded hardware names.

const ICONS = {
  model: 'M2 7l10-5 10 5-10 5zM2 12l10 5 10-5M2 17l10 5 10-5',
  device: 'M4 4h16v16H4zM8 8h8v8H8zM8 1v3m8-3v3M8 20v3m8-3v3M1 8h3m-3 8h3m16-8h3m-3 8h3',
  copy: 'M8 8h12v13H8zM5 16H3V3h12v2',
};

const DEFAULT_CTX_TOKENS = [32768, 65536, 131072, 262144, 524288, 1048576];

function esc(value) {
  return String(value ?? '')
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;')
    .replaceAll("'", '&#39;');
}

function ico(name, size = 18) {
  if (typeof window !== 'undefined' && window.MN_ICONS?.svg) {
    return window.MN_ICONS.svg(name, size);
  }
  const path = ICONS[name] || '';
  return `<svg class="mn-icon" width="${size}" height="${size}" viewBox="0 0 24 24" stroke="currentColor" fill="none" stroke-linecap="round" stroke-linejoin="round" stroke-width="1.8" aria-hidden="true"><path d="${path}"/></svg>`;
}

function isFiniteNum(v) {
  return typeof v === 'number' && Number.isFinite(v);
}

function clampPct(v) {
  if (!isFiniteNum(v)) return 0;
  return Math.max(0, Math.min(100, v));
}

const BACKEND_LABELS = {
  crucible_exl3_win: '原生 EXL3 · gfx1151',
  crucible_exl3: '原生 EXL3 · gfx1151',
  exl3: '原生 EXL3',
  maxnova_fusion_v5: '融合核显引擎',
  maxnova_fusion: '融合核显引擎',
  igpu_hip: '核显 HIP 引擎',
  igpu: '纯核显引擎',
  basalt_egpu: '独显协同引擎',
  basalt_cuda: '独显 CUDA 引擎',
  basalt: '独显协同引擎',
  dual_gguf: '双卡协同引擎',
  dual_gpu: '双卡协同引擎',
  egpu: '独显引擎',
};

const DRAFT_MODE_LABELS = {
  mtp: '多词预测',
  mtp2: '多词预测 2',
  mtp3: '多词预测 3',
  dflash: '闪电草稿',
  dflash2: '闪电草稿 2',
  speculative: '投机解码',
  eagle: '鹰眼投机',
  off: '未启用',
  none: '未启用',
};

function formatBackendLabel(raw) {
  const key = String(raw || '').trim();
  if (!key) return '';
  const mapped = BACKEND_LABELS[key.toLowerCase()];
  if (mapped) return mapped;
  return /[\u4e00-\u9fa5]/.test(key) ? key : '本地推理引擎';
}

function formatDraftModeLabel(raw) {
  const key = String(raw || '').trim();
  if (!key) return '投机';
  const mapped = DRAFT_MODE_LABELS[key.toLowerCase()];
  if (mapped) return mapped;
  return /[\u4e00-\u9fa5]/.test(key) ? key : '投机解码';
}

function formatPctLabel(v) {
  const fixed = Number(v).toFixed(1);
  return fixed.endsWith('.0') ? `${fixed.slice(0, -2)}%` : `${fixed}%`;
}

// Per-session live prefill buffer so the blue curve, big number, and status stay 100% in sync.
const livePrefillState = {
  key: '',
  samples: [],
};

function syncLivePrefillSeries(baseSeries, activeReq, isPrefill, prefillNow) {
  const reqKey = activeReq?.active
    ? `${activeReq.request_id ?? activeReq.id ?? ''}|${activeReq.prompt_tokens ?? activeReq.prefill_total ?? 0}|${activeReq.start_ms ?? ''}`
    : '';
  if (isPrefill) {
    if (reqKey && livePrefillState.key !== reqKey) {
      livePrefillState.key = reqKey;
      livePrefillState.samples = [];
    }
    if (isFiniteNum(prefillNow) && prefillNow >= 0) {
      const last = livePrefillState.samples[livePrefillState.samples.length - 1];
      if (last === undefined || Math.abs(last - prefillNow) > 0.01) {
        livePrefillState.samples.push(prefillNow);
        if (livePrefillState.samples.length > 60) livePrefillState.samples.shift();
      }
    }
    if (livePrefillState.samples.length > 0) return livePrefillState.samples.slice();
    return baseSeries;
  }
  if (!activeReq?.active && livePrefillState.key) {
    livePrefillState.key = '';
    livePrefillState.samples = [];
  }
  return baseSeries;
}

function formatCtxLabel(tokens) {
  if (!isFiniteNum(tokens) || tokens <= 0) return '自动';
  if (tokens >= 1048576 && tokens % 1048576 === 0) return `${tokens / 1048576}M`;
  if (tokens >= 1024) return `${Math.round(tokens / 1024)}K`;
  return String(tokens);
}

function getStatus(ctx = {}) {
  return ctx.status || ctx.service || ctx || {};
}

function getTelemetry(ctx = {}) {
  return ctx.telemetry || {};
}

function getDeviceState(ctx = {}) {
  const st = getStatus(ctx);
  const tel = getTelemetry(ctx);
  const hw = st.hardware_summary || {};
  const hwReady = Boolean(ctx.status && typeof ctx.status === 'object' && Object.keys(ctx.status).length > 0);
  const nvidiaList = Array.isArray(tel.nvidia_gpus) ? tel.nvidia_gpus : [];
  const dgpuPresent = Boolean(
    hw.dgpu_present ||
    st.egpu_available ||
    st.dgpu_present ||
    tel.egpu?.present ||
    nvidiaList.length > 0
  );
  const smartSwitch = Boolean(st.smart_hw_switch ?? true);
  // NEVER show dGPU active when undocked / not present
  const isDual = dgpuPresent && st.device_mode === 'dual_gpu';
  const igpuName = hw.igpu_name || tel.igpu?.name || '核显';
  const dgpuName = hw.dgpu_name || tel.egpu?.name || nvidiaList[0]?.name || '独显';
  const fmtHint = [
    st.engine_backend,
    st.mode,
    st.model_name,
    st.active_model_path,
  ].filter(Boolean).join(' ').toLowerCase();
  const isExl3 = fmtHint.includes('exl3') || fmtHint.includes('crucible');
  const dualDisabled = !dgpuPresent || isExl3;
  const dualDisabledReason = !hwReady && !dgpuPresent
    ? '正在检测独显硬件…'
    : !dgpuPresent
      ? '当前未检测到独显扩展坞（不可暗退纯核显冒充双卡）'
      : isExl3
        ? `已就绪 ${dgpuName} · 当前 EXL3 为纯核显专属（切换 Basalt 模型可开启双卡）`
        : '';
  const dualCardDesc = dualDisabledReason || `已就绪 ${dgpuName} · 手动开启异构协同，双卡分担专家/长上下文加速`;
  return {
    hwReady,
    dgpuPresent,
    smartSwitch,
    isDual,
    isExl3,
    dualDisabled,
    dualCardDesc,
    dgpuName,
    modeLabel: isDual ? '双卡协同' : '纯核显',
    deviceDetail: isDual ? `${igpuName} + ${dgpuName}` : igpuName,
    switchReason: st.mode_switch_reason || '',
  };
}

function getServiceState(ctx = {}) {
  const st = getStatus(ctx);
  const raw = String(st.service_state || st.status || (st.ready ? 'running' : 'stopped')).toLowerCase();
  const isRunning = Boolean(st.ready) || raw === 'running' || raw === 'ready';
  const isLoading = raw === 'loading' || raw === 'starting' || raw === 'warming';
  const eff = st.effective_state || {};
  const cfgProfId = st.configured_profile_id || st.active_profile_id || '';
  const runProfId = st.running_profile_id || '';
  const profileMismatch = Boolean(runProfId && cfgProfId && runProfId !== cfgProfId);
  const ctxMismatch = Boolean(isFiniteNum(st.running_ctx) && isFiniteNum(st.configured_ctx) && st.running_ctx !== st.configured_ctx);
  const needsReload = Boolean(isRunning && (eff.needs_reload || profileMismatch || ctxMismatch));
  return { raw, isRunning, isLoading, needsReload, profileMismatch, ctxMismatch, cfgProfId, runProfId, degraded: Boolean(eff.degraded) };
}

function buildGraphCard(index) {
  const isPrefill = index === 1;
  const color = isPrefill ? 'var(--blue)' : 'var(--a)';
  const title = isPrefill ? '预填充速度' : '解码速度';
  return `<article class="graph">
    <div class="bar"><h3>${title}</h3><small id="extra${index}">待机</small></div>
    <div class="big" style="color:${color}"><span id="num${index}">—</span> <small id="unit${index}">tok/s</small></div>
    <div class="plot-wrap">
      <svg class="plot" viewBox="0 0 500 110" preserveAspectRatio="none" role="img" aria-label="${title}实时曲线">
        <defs>
          <linearGradient id="g${index}" x2="0" y2="1">
            <stop stop-color="${color}" stop-opacity=".29"/>
            <stop offset="100%" stop-color="${color}" stop-opacity=".01"/>
          </linearGradient>
        </defs>
        <path d="M0 8H500 M0 40H500 M0 72H500 M0 105H500" stroke="var(--border)" stroke-dasharray="4 4" vector-effect="non-scaling-stroke"/>
        <path id="fill${index}" fill="url(#g${index})" d="M0 105H500L500 105H0Z"/>
        <path id="path${index}" fill="none" stroke="${color}" stroke-width="2.3" stroke-linejoin="round" vector-effect="non-scaling-stroke" d="M0 105L500 105"/>
      </svg>
      <div class="plot-empty" id="empty${index}">${ico('info', 14)}<span>暂无采样数据（引擎未运行）</span></div>
    </div>
    <div class="foot"><span>60 秒前</span><span>30 秒前</span><span>现在</span></div>
  </article>`;
}

export function renderOverview(ctx = {}) {
  const st = getStatus(ctx);
  const { isDual, modeLabel, deviceDetail, switchReason, dualDisabled, dualCardDesc } = getDeviceState(ctx);
  const { isRunning, isLoading, needsReload, degraded } = getServiceState(ctx);

  const modelName = st.model_name || '未选择模型';
  const backendTag = formatBackendLabel(st.engine_backend || st.mode || '');
  const presetLabel = st.v5_mode_label || st.active_profile_name || '智能推荐';
  const maxConcurrency = st.parallel_slots ?? getTelemetry(ctx).requests?.max_concurrency ?? 1;
  const ctxOptions = Array.isArray(st.ctx_quick_options) && st.ctx_quick_options.length
    ? st.ctx_quick_options
    : DEFAULT_CTX_TOKENS;
  const currentCtx = isFiniteNum(st.configured_ctx) ? st.configured_ctx : (st.running_ctx ?? 0);
  const defaultOrigin = (typeof location !== 'undefined' && (location.protocol === 'http:' || location.protocol === 'https:'))
    ? location.origin
    : `http://127.0.0.1:${st.port ?? 18198}`;
  const apiUrl = st.api_endpoints?.openai_base_url || st.api_base_url || `${defaultOrigin}/v1`;

  const actionBtn = isLoading
    ? `<button class="danger" data-ov="action-btn" data-action="cancel-load">${ico('stop', 14)}<span>取消加载</span></button>`
    : isRunning
      ? `<button class="danger" data-ov="action-btn" data-action="stop-service">${ico('stop', 14)}<span>停止服务</span></button>`
      : `<button class="primary" data-ov="action-btn" data-action="start-service">${ico('play', 14)}<span>启动服务</span></button>`;

  const ctxSelectHtml = (currentCtx && !ctxOptions.includes(currentCtx) ? [currentCtx,...ctxOptions] : ctxOptions)
    .map((tokens) => `<option value="${esc(tokens)}"${Number(tokens) === Number(currentCtx) ? ' selected' : ''}>${esc(formatCtxLabel(Number(tokens)))}</option>`)
    .join('');

  const statusTags = [
    backendTag ? `<span class="tag">${esc(backendTag)}</span>` : '',
    needsReload ? `<span class="tag warn">待重启</span>` : '',
    degraded ? `<span class="tag warn">自动降级</span>` : '',
  ].filter(Boolean).join('');

  const hasModel = Boolean(st.model_name);
  const showWizard = !isRunning || !hasModel;
  const wizardHtml = showWizard ? `
    <div class="mn-wizard" role="region" aria-label="新手入门向导">
      <div class="row compact" style="gap:6px">${ico('sparkles', 15)}<small><b>快速上手</b></small></div>
      <div class="mn-wizard-steps">
        <button type="button" class="mn-step active" data-action="open-diag"><b>1</b><span>环境自检</span></button>
        <button type="button" class="mn-step ${hasModel ? 'done' : 'active'}" data-action="switch-model"><b>2</b><span>导入/下载模型</span></button>
        <button type="button" class="mn-step" data-action="goto-tune"><b>3</b><span>应用推荐参数</span></button>
        <button type="button" class="mn-step ${isRunning ? 'done' : ''}" data-action="${isRunning ? 'stop-service' : 'start-service'}"><b>4</b><span>启动引擎</span></button>
        <button type="button" class="mn-step" data-action="goto-agent"><b>5</b><span>一键接入客户端</span></button>
        <button type="button" class="mn-step" data-action="open-diag"><b>6</b><span>验证真实连通</span></button>
      </div>
    </div>` : '';

  return `
    ${wizardHtml}
    <article class="intro">
      <div class="bar">
        <div class="row">
          <span class="bubble">${ico('model', 22)}</span>
          <div>
            <div class="row">
              <h2 data-ov="model-name">${esc(modelName)}</h2>
              <span class="row compact" data-ov="tags">${statusTags}</span>
            </div>
            <p data-ov="meta">${esc(presetLabel)}　 ·　${esc(maxConcurrency)} 路并发</p>
          </div>
        </div>
        <div class="row">
          <button data-action="open-diag">${ico('shield', 15)}<span>自检中心</span></button>
          <button data-action="switch-model">${ico('models', 15)}<span>切换模型</span></button>
          ${actionBtn}
        </div>
      </div>
      <div class="mn-hw-grid" data-ov="device-row" title="${esc(switchReason)}">
        <button type="button" class="mn-hw-card ${!isDual ? 'selected' : ''}" data-ov="igpu-card" data-action="manual-device-mode" data-mode="igpu_only">
          ${ico('cpu', 18)}
          <div class="mn-hw-body">
            <span class="mn-hw-title">纯核显模式 <span class="tag live" data-ov="igpu-badge"${isDual ? ' hidden' : ''}>当前</span></span>
            <span class="mn-hw-desc" data-ov="device-detail">${esc(deviceDetail)} · 适合无显卡坞/日常低功耗运行</span>
          </div>
        </button>
        <button type="button" class="mn-hw-card ${isDual ? 'selected' : ''}" data-ov="dual-card" data-action="manual-device-mode" data-mode="dual_gpu" ${dualDisabled ? 'disabled' : ''}>
          ${ico('dual', 18)}
          <div class="mn-hw-body">
            <span class="mn-hw-title">核显＋独显双卡协同 <span class="tag ${isDual ? 'live' : 'gray'}" data-ov="dual-badge"${!isDual && !dualDisabled ? ' hidden' : ''}>${isDual ? '当前' : '不可用'}</span></span>
            <span class="mn-hw-desc" data-ov="dual-desc">${esc(dualCardDesc)}</span>
          </div>
        </button>
      </div>
      <div class="bar">
        <div class="row compact">
          ${ico('device', 16)}
          <span data-ov="mode-label">${esc(modeLabel)}</span>
          <small>手动选择，不自动暗切</small>
        </div>
        <div class="row compact">
          <small>上下文</small>
          <select aria-label="上下文" data-action="quick-context">${ctxSelectHtml}</select>
          <button class="action" data-action="goto-tune">调优 ${ico('chevronRight', 14)}</button>
        </div>
      </div>
    </article>
    <div class="grid">
      ${buildGraphCard(0)}
      ${buildGraphCard(1)}
    </div>
    <div class="bar">
      <h3>资源监控</h3>
      <small id="reqSummary">${isRunning ? `0 / ${esc(maxConcurrency)} 请求　 ·　排队 0` : isLoading ? '模型加载中…' : '无活跃请求'}</small>
    </div>
    <div class="four" id="mon"></div>
    <article class="bar api">
      <div class="row">
        <small>本地 API</small>
        <code id="overviewApiUrl">${esc(apiUrl)}</code>
        <button class="small" data-action="copy-api">${ico('copy', 15)}<span>复制</span></button>
      </div>
      <button class="flat" data-action="goto-agent"><span>Agent 接入</span>${ico('chevronRight', 14)}</button>
    </article>
  `;
}

function buildFallbackPool(t, st) {
  const pool = [];
  const speeds = t.speeds || {};
  const ram = t.ram || {};
  const req = t.requests || {};
  const activeReq = t.active_request || {};
  const activePhase = String(speeds.active_phase || (activeReq.active ? (activeReq.phase || 'prefill') : 'idle')).toLowerCase();
  const isActive = Boolean(activeReq.active) || (isFiniteNum(req.active_count) && req.active_count > 0) || activePhase !== 'idle';
  const activeElapsedS = isFiniteNum(t.active_elapsed_s)
    ? t.active_elapsed_s
    : (isFiniteNum(speeds.active_elapsed_s)
        ? speeds.active_elapsed_s
        : (activeReq.active && isFiniteNum(activeReq.elapsed_ms) ? activeReq.elapsed_ms / 1000 : null));
  const cacheHitRaw = isFiniteNum(activeReq.kv_hit_pct)
    ? activeReq.kv_hit_pct
    : (isFiniteNum(speeds.cache_hit_pct) ? speeds.cache_hit_pct : null);

  if (cacheHitRaw !== null) {
    pool.push({ label: 'KV 缓存命中', value: formatPctLabel(cacheHitRaw), pct: cacheHitRaw, sub: isActive ? '本轮' : '上次' });
  } else if (isActive) {
    pool.push({ label: 'KV 缓存命中', value: '—', pct: 0, sub: '计算中' });
  }
  if (isFiniteNum(req.active_count) && isFiniteNum(req.max_concurrency) && req.max_concurrency > 0) {
    pool.push({ label: '活跃槽位', value: `${req.active_count} / ${req.max_concurrency}`, pct: (req.active_count / req.max_concurrency) * 100, sub: '并发' });
  }
  if (isFiniteNum(ram.available_gb)) {
    const total = isFiniteNum(ram.total_gb) && ram.total_gb > 0 ? ram.total_gb : 0;
    pool.push({ label: '主机可用内存', value: `${ram.available_gb.toFixed(1)} GB`, pct: total ? (ram.available_gb / total) * 100 : 0, sub: '空闲' });
  }
  if (isFiniteNum(req.queued_count)) {
    pool.push({ label: '排队请求', value: `${req.queued_count}`, pct: Math.min(100, req.queued_count * 20), sub: '实时' });
  }
  if (isActive && activeElapsedS !== null) {
    pool.push({ label: '本轮已耗时', value: `${Math.round(activeElapsedS)} s`, pct: 0, sub: '实时' });
  } else if (isFiniteNum(t.idle_seconds)) {
    pool.push({ label: '空闲时长', value: `${Math.round(t.idle_seconds)} s`, pct: 0, sub: '后端' });
  }
  const ready = Boolean(st.ready);
  const defaults = [
    { label: 'KV 缓存命中', value: '—', pct: 0, sub: '待请求' },
    { label: '活跃槽位', value: `0 / ${st.parallel_slots ?? 1}`, pct: 0, sub: '并发' },
    { label: '排队请求', value: '0', pct: 0, sub: '实时' },
    { label: '服务状态', value: ready ? '运行中' : '已停止', pct: ready ? 100 : 0, sub: '后端' },
    { label: '主机可用内存', value: '—', pct: 0, sub: '空闲' },
    { label: isActive ? '本轮已耗时' : '空闲时长', value: isActive && activeElapsedS !== null ? `${Math.round(activeElapsedS)} s` : '0 s', pct: 0, sub: isActive ? '实时' : '后端' },
    { label: '预填速度', value: '—', pct: 0, sub: '待请求' },
    { label: '解码速度', value: '—', pct: 0, sub: '待请求' },
  ];
  for (const d of defaults) {
    if (pool.length >= 8) break;
    if (!pool.some((item) => item.label === d.label)) pool.push(d);
  }
  return pool;
}

function buildMonitorCards(t, isDual, st) {
  const cpu = t.cpu || {};
  const ram = t.ram || {};
  const igpu = t.igpu || {};
  const egpu = t.egpu || {};
  const speeds = t.speeds || {};
  const hw = st.hardware_summary || {};
  const fallbacks = buildFallbackPool(t, st);
  let fbIdx = 0;
  const pickFallback = () => fallbacks[fbIdx++ % fallbacks.length];
  const slot = (metric) => metric || pickFallback();

  const ramTotal = isFiniteNum(ram.total_gb) && ram.total_gb > 0 ? ram.total_gb : 0;
  const cpuThreads = isFiniteNum(cpu.threads) ? `${cpu.threads} 线程` : (isFiniteNum(hw.cpu_threads) ? `${hw.cpu_threads} 线程` : 'CPU');
  const ctxUsed = isFiniteNum(t.context_used) ? t.context_used : null;
  const ctxMax = isFiniteNum(t.context_max) && t.context_max > 0 ? t.context_max : (isFiniteNum(st.configured_ctx) ? st.configured_ctx : 0);

  const cpuCard = isFiniteNum(cpu.util_pct)
    ? { label: 'CPU 占用', value: `${Math.round(cpu.util_pct)}%`, pct: cpu.util_pct, sub: cpuThreads }
    : null;

  const ramCard = isFiniteNum(ram.used_gb)
    ? {
        label: '系统内存',
        value: `${ram.used_gb.toFixed(1)} GB`,
        pct: ramTotal ? (ram.used_gb / ramTotal) * 100 : (isFiniteNum(ram.util_pct) ? ram.util_pct : 0),
        sub: ramTotal ? `${ramTotal.toFixed(1)} GB` : '已用',
      }
    : null;

  const ctxCard = ctxUsed !== null
    ? {
        label: '上下文占用',
        value: `${(ctxUsed / 1024).toFixed(1)}K`,
        pct: ctxMax > 0 ? (ctxUsed / ctxMax) * 100 : 0,
        sub: ctxMax > 0 ? formatCtxLabel(ctxMax) : '上下文',
      }
    : null;

  if (isDual) {
    const dgpuLabel = egpu.name || hw.dgpu_name || '独显';
    const dgpuVramTotalGb = isFiniteNum(egpu.vram_total_mib) && egpu.vram_total_mib > 0 ? egpu.vram_total_mib / 1024 : 0;
    const dgpuVramUsedGb = isFiniteNum(egpu.vram_used_mib) ? egpu.vram_used_mib / 1024 : null;
    return [
      slot(cpuCard),
      slot(ramCard),
      slot(isFiniteNum(egpu.temp_c) ? { label: '独显温度', value: `${Math.round(egpu.temp_c)} °C`, pct: egpu.temp_c, sub: dgpuLabel } : null),
      slot(ctxCard),
      slot(isFiniteNum(egpu.util_pct) ? { label: '独显占用', value: `${Math.round(egpu.util_pct)}%`, pct: egpu.util_pct, sub: '实时' } : null),
      slot(dgpuVramUsedGb !== null ? { label: '独显显存', value: `${dgpuVramUsedGb.toFixed(1)} GB`, pct: dgpuVramTotalGb ? (dgpuVramUsedGb / dgpuVramTotalGb) * 100 : 0, sub: dgpuVramTotalGb ? `${dgpuVramTotalGb.toFixed(0)} GB` : '已用' } : null),
      slot(isFiniteNum(egpu.power_w) ? { label: '独显功耗', value: `${Math.round(egpu.power_w)} W`, pct: (egpu.power_w / 300) * 100, sub: '实时' } : null),
      slot(isFiniteNum(speeds.expert_hit_pct) ? { label: '专家命中率', value: `${Math.round(speeds.expert_hit_pct)}%`, pct: speeds.expert_hit_pct, sub: 'MoE' } : null),
    ];
  }

  // Pure iGPU mode: obey API-CONTRACT-V61.md power_kind rule
  const igpuTempSub = isFiniteNum(cpu.temp_c) ? `CPU ${Math.round(cpu.temp_c)}°C` : (igpu.name || hw.igpu_name || '核显');
  const isPkgPower = igpu.power_kind === 'apu_package';
  const powerLabel = isPkgPower ? '整包功耗 (APU)' : '核显功耗';
  const powerValue = isPkgPower && isFiniteNum(igpu.apu_package_power_w)
    ? igpu.apu_package_power_w
    : (isFiniteNum(igpu.power_w) ? igpu.power_w : null);
  const powerSub = !isPkgPower && isFiniteNum(igpu.apu_package_power_w)
    ? `整包 ${Math.round(igpu.apu_package_power_w)}W`
    : (isPkgPower ? '整包' : '核显');

  return [
    slot(cpuCard),
    slot(ramCard),
    slot(isFiniteNum(igpu.temp_c) ? { label: '核显温度', value: `${Math.round(igpu.temp_c)} °C`, pct: igpu.temp_c, sub: igpuTempSub } : null),
    slot(ctxCard),
    slot(isFiniteNum(igpu.util_pct) ? { label: '核显占用', value: `${Math.round(igpu.util_pct)}%`, pct: igpu.util_pct, sub: '实时' } : null),
    slot(isFiniteNum(igpu.shared_mem_used_gb) ? { label: '核显内存', value: `${igpu.shared_mem_used_gb.toFixed(1)} GB`, pct: ramTotal ? (igpu.shared_mem_used_gb / ramTotal) * 100 : 0, sub: '共享' } : null),
    slot(powerValue !== null ? { label: powerLabel, value: `${Math.round(powerValue)} W`, pct: (powerValue / 120) * 100, sub: powerSub } : null),
    slot(isFiniteNum(speeds.draft_accept_pct) ? { label: '预测接受率', value: `${Math.round(speeds.draft_accept_pct)}%`, pct: speeds.draft_accept_pct, sub: formatDraftModeLabel(st.draft_mode) } : null),
  ];
}

function extractTokSeries(arr) {
  if (!Array.isArray(arr)) return [];
  const out = [];
  for (const item of arr) {
    if (isFiniteNum(item)) out.push(Math.max(0, item));
    else if (item && isFiniteNum(item.tok_s)) out.push(Math.max(0, item.tok_s));
  }
  return out;
}

function updateSvgSeries(index, series, currentValue, extraText, isRunning, emptyText = null) {
  const pathEl = document.getElementById(`path${index}`);
  const fillEl = document.getElementById(`fill${index}`);
  const numEl = document.getElementById(`num${index}`);
  const unitEl = document.getElementById(`unit${index}`);
  const extraEl = document.getElementById(`extra${index}`);
  if (!pathEl || !fillEl || !numEl || !extraEl) return;

  if (!series.length) {
    pathEl.setAttribute('d', 'M0 105L500 105');
    fillEl.setAttribute('d', 'M0 105L500 105L500 105H0Z');
  } else {
    const floor = index === 1 ? 10 : 1;
    const maxVal = Math.max(floor, ...series, isFiniteNum(currentValue) ? currentValue : 0);
    const scale = 96 / maxVal;
    const denom = Math.max(1, series.length - 1);
    const d = series.length === 1
      ? `M0 ${(105 - series[0] * scale).toFixed(1)} L500 ${(105 - series[0] * scale).toFixed(1)}`
      : series
          .map((v, i) => `${i ? 'L' : 'M'}${((i * 500) / denom).toFixed(1)} ${(105 - v * scale).toFixed(1)}`)
          .join(' ');
    pathEl.setAttribute('d', d);
    fillEl.setAttribute('d', `${d}L500 105H0Z`);
  }

  const emptyEl = document.getElementById(`empty${index}`);
  if (emptyEl) {
    if (!isRunning) {
      emptyEl.hidden = false;
      const span = emptyEl.querySelector('span');
      if (span) span.textContent = '暂无采样数据（引擎未运行）';
    } else if (!series.length) {
      emptyEl.hidden = false;
      const span = emptyEl.querySelector('span');
      if (span) span.textContent = '等待真实采样…';
    } else {
      emptyEl.hidden = true;
    }
  }

  if (!isRunning) {
    numEl.textContent = '—';
    if (unitEl) unitEl.style.display = 'none';
  } else if (emptyText !== null && !isFiniteNum(currentValue)) {
    numEl.textContent = emptyText;
    if (unitEl) unitEl.style.display = 'none';
  } else if (index === 1) {
    numEl.textContent = isFiniteNum(currentValue) ? Math.round(currentValue).toLocaleString('en-US') : '—';
    if (unitEl) unitEl.style.display = isFiniteNum(currentValue) ? '' : 'none';
  } else {
    numEl.textContent = isFiniteNum(currentValue) ? currentValue.toFixed(1) : '—';
    if (unitEl) unitEl.style.display = isFiniteNum(currentValue) ? '' : 'none';
  }
  extraEl.textContent = extraText;
}

export function updateOverviewTelemetry(ctx = {}) {
  const intro = document.querySelector('#view .intro');
  if (intro && ctx.status) {
    const st0 = getStatus(ctx);
    const dev0 = getDeviceState(ctx);
    const svc0 = getServiceState(ctx);

    const modelEl = intro.querySelector('[data-ov="model-name"]');
    const nextModel = st0.model_name || '未选择模型';
    if (modelEl && modelEl.textContent !== nextModel) modelEl.textContent = nextModel;

    const tagsEl = intro.querySelector('[data-ov="tags"]');
    if (tagsEl) {
      const backendTag = formatBackendLabel(st0.engine_backend || st0.mode || '');
      const nextTags = [
        backendTag ? `<span class="tag">${esc(backendTag)}</span>` : '',
        svc0.needsReload ? `<span class="tag gray">待重启</span>` : '',
        svc0.degraded ? `<span class="tag gray">自动降级</span>` : '',
      ].filter(Boolean).join('');
      if (tagsEl.innerHTML !== nextTags) tagsEl.innerHTML = nextTags;
    }

    const metaEl = intro.querySelector('[data-ov="meta"]');
    if (metaEl) {
      const presetLabel = st0.v5_mode_label || st0.active_profile_name || '智能推荐';
      const maxConc = st0.parallel_slots ?? getTelemetry(ctx).requests?.max_concurrency ?? 1;
      const mismatchNote = svc0.profileMismatch
        ? `　·　运行方案 ${svc0.runProfId} → 待重启切换 ${svc0.cfgProfId}`
        : (svc0.ctxMismatch ? `　·　运行上下文 ${formatCtxLabel(st0.running_ctx)} → 待重启切换 ${formatCtxLabel(st0.configured_ctx)}` : '');
      const nextMeta = `${presetLabel}　 ·　${maxConc} 路并发${mismatchNote}`;
      if (metaEl.textContent !== nextMeta) metaEl.textContent = nextMeta;
    }

    const actionEl = intro.querySelector('[data-ov="action-btn"]');
    if (actionEl) {
      const wantAction = svc0.isLoading ? 'cancel-load' : svc0.isRunning ? 'stop-service' : 'start-service';
      const wantClass = svc0.isLoading || svc0.isRunning ? 'danger' : 'primary';
      const wantHtml = svc0.isLoading
        ? `${ico('stop', 14)}<span>取消加载</span>`
        : svc0.isRunning
          ? `${ico('stop', 14)}<span>停止服务</span>`
          : `${ico('play', 14)}<span>启动服务</span>`;
      if (actionEl.dataset.action !== wantAction) actionEl.dataset.action = wantAction;
      if (actionEl.className !== wantClass) actionEl.className = wantClass;
      if (actionEl.innerHTML !== wantHtml) actionEl.innerHTML = wantHtml;
    }

    const devRow = intro.querySelector('[data-ov="device-row"]');
    if (devRow && devRow.title !== dev0.switchReason) devRow.title = dev0.switchReason;
    const modeEl = intro.querySelector('[data-ov="mode-label"]');
    if (modeEl && modeEl.textContent !== dev0.modeLabel) modeEl.textContent = dev0.modeLabel;
    const detailEl = intro.querySelector('[data-ov="device-detail"]');
    const wantIgpuDesc = `${dev0.deviceDetail} · 适合无显卡坞/日常低功耗运行`;
    if (detailEl && detailEl.textContent !== wantIgpuDesc) detailEl.textContent = wantIgpuDesc;

    const igpuCard = intro.querySelector('[data-ov="igpu-card"]');
    if (igpuCard) igpuCard.classList.toggle('selected', !dev0.isDual);
    const igpuBadge = intro.querySelector('[data-ov="igpu-badge"]');
    if (igpuBadge) igpuBadge.hidden = dev0.isDual;

    const dualCard = intro.querySelector('[data-ov="dual-card"]');
    if (dualCard) {
      dualCard.classList.toggle('selected', dev0.isDual);
      dualCard.disabled = dev0.dualDisabled;
    }
    const dualBadge = intro.querySelector('[data-ov="dual-badge"]');
    if (dualBadge) {
      dualBadge.hidden = !dev0.isDual && !dev0.dualDisabled;
      dualBadge.className = `tag ${dev0.isDual ? 'live' : 'gray'}`;
      dualBadge.textContent = dev0.isDual ? '当前' : '不可用';
    }
    const dualDesc = intro.querySelector('[data-ov="dual-desc"]');
    if (dualDesc && dualDesc.textContent !== dev0.dualCardDesc) dualDesc.textContent = dev0.dualCardDesc;

    const ctxSel = intro.querySelector('select[data-action="quick-context"]');
    if (ctxSel && document.activeElement !== ctxSel) {
      const curCtx = isFiniteNum(st0.configured_ctx) ? st0.configured_ctx : (st0.running_ctx ?? 0);
      if (curCtx > 0 && ctxSel.value !== String(curCtx)) {
        const hasOpt = Array.from(ctxSel.options).some((o) => o.value === String(curCtx));
        if (hasOpt) ctxSel.value = String(curCtx);
      }
    }

    const devSel = intro.querySelector('select[data-action="manual-device-mode"]');
    if (devSel && document.activeElement !== devSel) {
      const wantDev = dev0.isDual ? 'dual_gpu' : 'igpu_only';
      if (devSel.value !== wantDev) devSel.value = wantDev;
    }
  }
  const monEl = document.getElementById('mon');
  if (!monEl) return;

  const st = getStatus(ctx);
  const t = getTelemetry(ctx);
  const speeds = t.speeds || {};
  const req = t.requests || {};
  const { isDual } = getDeviceState(ctx);
  const { isRunning, isLoading } = getServiceState(ctx);

  const activeReq = t.active_request || {};
  const lastTimings = t.last_timings || {};
  const activePhase = String(speeds.active_phase || (activeReq.active ? (activeReq.phase || 'prefill') : 'idle')).toLowerCase();

  // Strictly real backend ring buffer (speeds.decode_history / speeds.prefill_history)
  const decodeSeries = extractTokSeries(speeds.decode_history);
  const rawPrefillSeries = extractTokSeries(speeds.prefill_history);

  const decodeNow = isFiniteNum(speeds.decode_tok_s)
    ? speeds.decode_tok_s
    : (isFiniteNum(activeReq.live_tg_tok_s) ? activeReq.live_tg_tok_s : (decodeSeries.length ? decodeSeries[decodeSeries.length - 1] : 0));

  // BUG-1: keep prefillNow as null when unknown during active prefill so UI shows "预填中..." instead of 0
  const prefillNow = isFiniteNum(activeReq.prefill_tok_s)
    ? activeReq.prefill_tok_s
    : (isFiniteNum(speeds.prefill_tok_s)
        ? speeds.prefill_tok_s
        : (activePhase === 'prefill' ? null : (rawPrefillSeries.length ? rawPrefillSeries[rawPrefillSeries.length - 1] : null)));

  // BUG-2: keep blue line, big number, and status 100% synced during active prefill
  const prefillSeries = syncLivePrefillSeries(rawPrefillSeries, activeReq, activePhase === 'prefill', prefillNow);

  // BUG-3: peak must never be smaller than current value or series max
  const backendPeak = isFiniteNum(speeds.decode_peak_tok_s) ? speeds.decode_peak_tok_s : 0;
  const lastPeak = isFiniteNum(lastTimings.decode_peak_tok_s) ? lastTimings.decode_peak_tok_s : backendPeak;
  const decodePeak = Math.max(
    backendPeak,
    isFiniteNum(decodeNow) ? decodeNow : 0,
    decodeSeries.length ? Math.max(...decodeSeries, 0) : 0
  );

  // BUG-6: strictly isolate active_request (current round) vs last_timings / last_ttft_s (previous round)
  const currentTtftS = isFiniteNum(activeReq.ttft_ms)
    ? activeReq.ttft_ms / 1000
    : (activePhase === 'decode' && isFiniteNum(speeds.ttft_s) ? speeds.ttft_s : null);
  const lastTtftS = isFiniteNum(speeds.last_ttft_s)
    ? speeds.last_ttft_s
    : (isFiniteNum(lastTimings.ttft_ms) ? lastTimings.ttft_ms / 1000 : (isFiniteNum(speeds.ttft_s) ? speeds.ttft_s : null));

  const activeElapsedS = isFiniteNum(t.active_elapsed_s)
    ? t.active_elapsed_s
    : (isFiniteNum(speeds.active_elapsed_s)
        ? speeds.active_elapsed_s
        : (activeReq.active && isFiniteNum(activeReq.elapsed_ms) ? activeReq.elapsed_ms / 1000 : 0));
  const activePromptTok = isFiniteNum(speeds.active_prompt_tokens)
    ? speeds.active_prompt_tokens
    : (activeReq.prompt_tokens || activeReq.prefill_total || 0);

  const idlePeak = Math.max(lastPeak, decodePeak);
  const decodeExtra = !isRunning
    ? (isLoading ? '加载中' : '待机')
    : activePhase === 'decode'
      ? (decodePeak > 0 ? `实时 · 峰值 ${Math.round(decodePeak)} tok/s` : '实时解码中')
      : activePhase === 'prefill'
        ? '等待首字'
        : idlePeak > 0
          ? `上次 · 峰值 ${Math.round(idlePeak)} tok/s`
          : '待机';

  const prefillExtra = !isRunning
    ? (isLoading ? '加载中' : '待机')
    : activePhase === 'prefill'
      ? `预填充中 ${activeElapsedS.toFixed(1)} s${activePromptTok > 0 ? ` · ${(activePromptTok / 1024).toFixed(1)}K` : ''}`
      : activePhase === 'decode'
        ? (currentTtftS !== null ? `本轮 · 首字 ${currentTtftS.toFixed(2)} s` : '预填完成')
        : lastTtftS !== null
          ? `上次 · 首字 ${lastTtftS.toFixed(2)} s`
          : '待机';

  updateSvgSeries(0, decodeSeries, decodeNow, decodeExtra, isRunning);
  updateSvgSeries(1, prefillSeries, prefillNow, prefillExtra, isRunning, activePhase === 'prefill' ? '预填中...' : '—');

  const apiUrlEl = document.getElementById('overviewApiUrl');
  if (apiUrlEl) {
    const defOrigin = (typeof location !== 'undefined' && (location.protocol === 'http:' || location.protocol === 'https:'))
      ? location.origin
      : `http://127.0.0.1:${st.port ?? 18198}`;
    const liveApiUrl = st.api_endpoints?.openai_base_url || st.api_base_url || `${defOrigin}/v1`;
    if (apiUrlEl.textContent !== liveApiUrl) apiUrlEl.textContent = liveApiUrl;
  }

  const reqSummaryEl = document.getElementById('reqSummary');
  if (reqSummaryEl) {
    const active = isFiniteNum(req.active_count) ? req.active_count : 0;
    const queued = isFiniteNum(req.queued_count) ? req.queued_count : 0;
    const maxConc = isFiniteNum(req.max_concurrency) ? req.max_concurrency : (st.parallel_slots ?? 1);
    reqSummaryEl.textContent = isRunning
      ? `${active} / ${maxConc} 请求　 ·　排队 ${queued}`
      : isLoading
        ? '模型加载中…'
        : '无活跃请求';
  }

  const cards = buildMonitorCards(t, isDual, st).filter(Boolean);
  monEl.innerHTML = cards
    .map(
      (m) => `<article class="metric">
        <div class="pair"><small>${esc(m.label)}</small><small>${esc(m.sub)}</small></div>
        <b>${esc(m.value)}</b>
        <div class="track"><i style="width:${clampPct(m.pct).toFixed(1)}%"></i></div>
      </article>`
    )
    .join('');
}

export function bindOverviewEvents(root, handlers = {}) {
  if (!root || typeof root.addEventListener !== 'function') return;

  root.addEventListener('click', (ev) => {
    const target = ev.target.closest('[data-action]');
    if (!target) return;
    const action = target.dataset.action;
    if (action === 'copy-api') {
      const url = document.getElementById('overviewApiUrl')?.textContent || '';
      if (handlers.onCopyApi) handlers.onCopyApi(url);
      else if (navigator.clipboard?.writeText) navigator.clipboard.writeText(url).catch(() => {});
      return;
    }
    if (action === 'open-diag') {
      if (typeof handlers.openDiagnostics === 'function') handlers.openDiagnostics();
      else if (window.MN?.openDiagnostics) window.MN.openDiagnostics();
      return;
    }
    if (action === 'manual-device-mode' && target.dataset.mode && typeof handlers.onManualDeviceMode === 'function') {
      if (!target.disabled) handlers.onManualDeviceMode(target.dataset.mode);
      return;
    }
    const map = {
      'start-service': handlers.onStart,
      'stop-service': handlers.onStop,
      'cancel-load': handlers.onCancelLoad,
      'switch-model': handlers.onSwitchModel,
      'toggle-smart-switch': handlers.onToggleSmartSwitch,
      'goto-tune': handlers.onGotoTune,
      'goto-agent': handlers.onGotoAgent,
    };
    if (typeof map[action] === 'function') map[action](ev);
  });

  root.addEventListener('change', (ev) => {
    const target = ev.target.closest('[data-action]');
    if (!target) return;
    const action = target.dataset.action;
    if (action === 'manual-device-mode' && typeof handlers.onManualDeviceMode === 'function') {
      handlers.onManualDeviceMode(target.value);
    } else if (action === 'quick-context' && typeof handlers.onQuickContext === 'function') {
      target.blur(); handlers.onQuickContext(Number(target.value));
    }
  });
}
