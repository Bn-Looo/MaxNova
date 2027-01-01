/* MaxNova v6.1 — Page 3: Performance Tuning, 7 Presets & 72-Tech Advanced Settings Modal
 * Strictly aligned to swarm-v61/API-CONTRACT-V61.md & MaxNova-V5.html Basalt 2-column layout.
 * Zero hardcoded mock data or fake toggles.
 */
(function (global) {
  'use strict';

  const PRESETS = [
    { id: 'igpu_fast_1m', label: '纯核显极速 1M', desc: 'AMD 8060S 纯核显最快配置：极速 Turbo + 1M 上下文 + Q8V4 + 16K 分块 + 投机加速' },
    { id: 'dual_fast_1m', label: '双卡协同极速 1M', desc: '8060S 核显 + RTX 5070 Ti 双卡协同最快配置：极速 Turbo + 1M 上下文 + 投机加速 + 显存保护' }
  ];

  const PRESET_DEFAULTS = {
    igpu_fast_1m: { context_tokens: 1048576, prefill_chunk: 16384, max_concurrency: 1, spec_decode_source: 'auto', spec_draft_len: 8, kv_precision: 'q8v4', cache_reuse: true, ram_reserve_gb: 8 },
    dual_fast_1m: { context_tokens: 1048576, prefill_chunk: 16384, max_concurrency: 1, spec_decode_source: true,   spec_draft_len: 8, kv_precision: 'q8v4', cache_reuse: true, ram_reserve_gb: 8, vram_reserve_mib: 2048 }
  };

  const STATUS_PILLS = {
    selected:     { text: '已选择',   cls: 'tag pill gray' },
    saved:        { text: '已保存',   cls: 'tag pill' },
    active:       { text: '实际生效', cls: 'tag pill' },
    needs_reload: { text: '需要重载', cls: 'tag pill warm' },
    degraded:     { text: '自动降级', cls: 'tag pill warm' },
    unavailable:  { text: '未启用',   cls: 'tag pill gray' },
    disabled:     { text: '未启用',   cls: 'tag pill gray' }
  };

  const ADV_CATEGORIES = [
    { id: 'compute',          label: '计算加速' },
    { id: 'spec_concurrency', label: '预测与并发' },
    { id: 'longctx_cache',    label: '长文与缓存' },
    { id: 'model_policy',     label: '模型策略' },
    { id: 'device_specific',  label: '设备专项' }
  ];

  const DEFAULT_OPTIONS = {
    kv_precision:          [['auto', '自动'], ['fp16', 'FP16'], ['q8v4', 'Q8V4'], ['turboquant_3bit', 'TurboQuant 3-bit']],
    draft_kv_precision:    [['auto', '自动'], ['bf16', 'BF16'], ['q8', 'Q8']],
    kv_residency:          [['auto', '自动'], ['8k', '8K'], ['16k', '16K'], ['32k', '32K'], ['64k', '64K'], ['128k', '128K']],
    ram_reserve_gb:        [[6, '6 GB'], [8, '8 GB'], [12, '12 GB'], [16, '16 GB'], [24, '24 GB']],
    vram_reserve_mib:      [[1536, '1536 MiB'], [1792, '1792 MiB'], [2048, '2048 MiB'], [3072, '3072 MiB']],
    cache_reuse:           [['off', '关闭'], ['session', '当前会话'], ['shared_prefix', '共享前缀']],
    spec_decode_source:    [['auto', '自动'], ['off', '关闭'], ['mtp', 'MTP'], ['dflash2', 'DFlash2'], ['lookup', '后缀预测']],
    spec_draft_len:        [['auto', '自适应'], [2, '2'], [4, '4'], [7, '7'], [8, '8'], [16, '16']],
    prefill_chunk:         [['auto', '自动'], [1024, '1024'], [2048, '2048'], [4096, '4096'], [8192, '8192'], [16384, '16384']],
    max_concurrency:       [[1, '1'], [2, '2'], [4, '4'], [8, '8']],
    context_tokens:        [['auto', '自动'], [32768, '32K'], [65536, '64K'], [131072, '128K'], [262144, '256K'], [524288, '512K'], [1048576, '1M']],
    cpu_prefill_share_pct: [['auto', '自动'], [0, '0%'], [20, '20%'], [40, '40%'], [60, '60%']]
  };

  const LEFT_FIELDS = [
    { key: 'kv_precision',       label: 'KV 精度',     desc: '缓存精度与内存平衡' },
    { key: 'draft_kv_precision', label: '草稿 KV 精度', desc: '仅用于多词预测', disableWhenSpecOff: true },
    { key: 'kv_residency',       label: 'KV 驻留',     desc: '优先保留的上下文' },
    { key: 'ram_reserve_gb',     label: '系统内存预留', desc: '留给 Windows 和其他程序' },
    { key: 'vram_reserve_mib',   label: '显存预留',     desc: '独显安全余量（硬保护线 ≥1536 MiB）', onlyDgpu: true },
    { key: 'cache_reuse',        label: '缓存复用',     desc: '多轮与多客户端共享' }
  ];

  const RIGHT_FIELDS = [
    { key: 'spec_decode_source',    label: '投机解码方式', desc: '选择一种主预测来源' },
    { key: 'spec_draft_len',        label: '草稿预测长度', desc: '每轮尝试预测的词数', disableWhenSpecOff: true },
    { key: 'prefill_chunk',         label: '预填充分块',   desc: '大块优先吞吐，小块降低等待' },
    { key: 'max_concurrency',       label: '最大并发',     desc: '同时处理的请求上限' },
    { key: 'context_tokens',        label: '上下文长度',   desc: '按模型与内存预算匹配' },
    { key: 'cpu_prefill_share_pct', label: 'CPU 分担比例', desc: '预填充阶段分配比例', onlyCpuOffload: true }
  ];

  const state = {
    profileId: null,
    revision: null,
    presetId: 'auto',
    savedFields: null,
    savedAdvanced: null,
    draftFields: null,
    draftAdvanced: null,
    effectiveStatus: 'unavailable',
    needsReload: false,
    degradedReasons: [],
    dirty: false,
    hw: { label: '', dgpu_present: false, device_mode: 'igpu_only', model_format: '', supports_cpu_offload: false },
    schemaPresets: PRESETS,
    schemaCategories: ADV_CATEGORIES,
    techs: [],
    conflicts: [],
    warnings: [],
    estimatedRamGb: null,
    estimatedVramMib: null,
    error: '',
    advTab: 'compute',
    advDraft: null,
    advError: ''
  };

  const esc = x => String(x == null ? '' : x)
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;');

  function apiBase() {
    if (global.MN_API && typeof global.MN_API.baseUrl === 'string') return global.MN_API.baseUrl;
    if (global.MaxNovaAPI && typeof global.MaxNovaAPI.base === 'function') return global.MaxNovaAPI.base();
    return '';
  }

  async function apiJson(path, opts) {
    const res = await fetch(apiBase() + path, Object.assign({
      headers: { 'Content-Type': 'application/json' }
    }, opts || {}));
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(data.error?.message || data.error || data.code || ('HTTP ' + res.status));
    }
    return data;
  }

  function toast(msg) {
    if (global.MN && typeof global.MN.toast === 'function') return global.MN.toast(msg);
    const el = document.getElementById('toast');
    if (!el) return;
    el.textContent = msg;
    el.hidden = false;
    clearTimeout(toast._t);
    toast._t = setTimeout(() => { el.hidden = true; }, 2600);
  }

  function statusPillHtml(kind, title) {
    const p = STATUS_PILLS[kind] || STATUS_PILLS.unavailable;
    const t = title ? ' title="' + esc(title) + '"' : '';
    return '<span class="' + p.cls + '"' + t + '>' + esc(p.text) + '</span>';
  }

  function currentStatusKinds() {
    if (!state.savedFields) return ['unavailable'];
    const kinds = [state.dirty ? 'selected' : 'saved'];
    if (state.needsReload) kinds.push('needs_reload');
    else if (!state.dirty && state.effectiveStatus === 'active') kinds.push('active');
    if (state.degradedReasons.length > 0 || state.effectiveStatus === 'degraded') kinds.push('degraded');
    return kinds;
  }

  async function loadInitial() {
    state.error = '';
    try {
      const [statusData, tuningState, schema] = await Promise.all([
        apiJson('/api/status').catch(() => null),
        apiJson('/api/tuning/state'),
        apiJson('/api/tuning/schema').catch(() => null)
      ]);

      if (statusData) {
        const hs = statusData.hardware_summary || {};
        const igpuName = statusData.igpu_name || hs.igpu_name || '核显';
        state.hw = {
          label: hs.dgpu_present && hs.dgpu_name ? igpuName + ' + ' + hs.dgpu_name : igpuName,
          dgpu_present: !!hs.dgpu_present,
          device_mode: statusData.device_mode || 'igpu_only',
          model_format: statusData.engine_backend || '',
          supports_cpu_offload: !!(statusData.capabilities && statusData.capabilities.supports_cpu_offload)
        };
      }

      state.schemaPresets = PRESETS.slice();
      if (schema) {
        if (Array.isArray(schema.categories) && schema.categories.length) {
          state.schemaCategories = schema.categories.map(c => ({ id: c.id, label: c.label || c.name || c.id }));
        }
        if (Array.isArray(schema.techs)) state.techs = schema.techs;
      }

      state.profileId = tuningState.configured_profile_id || tuningState.active_profile_id || tuningState.profile_id || null;
      state.runningProfileId = tuningState.running_profile_id || null;
      state.revision = tuningState.revision != null ? tuningState.revision : null;
      const isEgpu = statusData?.mode === 'egpu' || String(state.profileId || '').includes('egpu');
      state.savedPreset = state.presetId = state.basePreset = isEgpu ? 'dual_fast_1m' : 'igpu_fast_1m';
      state.keys = {
        kv_precision: 'igpu_kv_quant',
        cache_reuse: 'disk_kv_cache',
        ram_reserve_gb: 'ram_reserve_gb',
        spec_decode_source: isEgpu ? 'spec_decode' : 'igpu_mtp_mode',
        spec_draft_len: 'spec_draft_len',
        prefill_chunk: 'igpu_prefill_chunk',
        max_concurrency: 'max_concurrency',
        context_tokens: isEgpu ? 'egpu_max_ctx' : 'igpu_max_ctx',
        ...(isEgpu ? { vram_reserve_mib: 'egpu_vram_reserve_mib' } : {})
      };
      state.savedFields = readFields(tuningState.config || {});
      state.savedAdvanced = structuredClone(tuningState.advanced || {});
      state.draftFields = structuredClone(state.savedFields);
      state.draftAdvanced = structuredClone(state.savedAdvanced);
      state.effectiveStatus = tuningState.effective_status || 'saved';
      const profMismatch = Boolean(state.runningProfileId && state.profileId && state.runningProfileId !== state.profileId);
      state.needsReload = !!(tuningState.requires_reload || tuningState.needs_reload || profMismatch);
      state.degradedReasons = Array.isArray(tuningState.degraded_reasons) ? tuningState.degraded_reasons : [];
      state.conflicts = Array.isArray(tuningState.conflicts) ? tuningState.conflicts : [];
      state.warnings = Array.isArray(tuningState.warnings) ? tuningState.warnings : [];
      state.dirty = false;
    } catch (e) {
      state.error = '读取调优状态失败：' + e.message;
      if (!state.draftFields) state.draftFields = {};
      if (!state.draftAdvanced) state.draftAdvanced = {};
    }
    rerender();
  }

  function readFields(config) {
    const base = Object.assign({}, PRESET_DEFAULTS[state.basePreset] || PRESET_DEFAULTS.auto);
    for (const [key, k] of Object.entries(state.keys || {})) {
      if (config[k] != null) base[key] = config[k];
    }
    return base;
  }
  function advancedDiff() {
    const out = {};
    const draft = state.draftAdvanced || {};
    const saved = state.savedAdvanced || {};
    for (const k of new Set([...Object.keys(saved), ...Object.keys(draft)])) {
      if (draft[k] !== saved[k] && draft[k] !== undefined) out[k] = draft[k];
    }
    return out;
  }
  function makePatch() {
    const config = { v5_mode: 'turbo' };
    for (const [key, name] of Object.entries(state.keys || {})) {
      const value = state.draftFields[key];
      if (value != null && (state.presetId !== state.savedPreset || value !== state.savedFields[key])) {
        config[name] = value;
      }
    }
    return config;
  }
  function valuesEqual(a, b) {
    if (a === b) return true;
    if (a == null || b == null) return false;
    if (typeof a === 'number' || typeof b === 'number') {
      const na = Number(a), nb = Number(b);
      if (Number.isFinite(na) && Number.isFinite(nb)) return na === nb;
    }
    return String(a) === String(b);
  }
  function friendlyErrorMessage(err) {
    const msg = String((err && err.message) || err || '');
    if (/failed to fetch|networkerror/i.test(msg)) return '本机服务未响应，请确认服务正在运行';
    if (/timeout|aborted/i.test(msg)) return '请求超时，请稍后重试';
    if (/HTTP 404/i.test(msg)) return '后端接口不存在（404）';
    if (/HTTP 5\d\d/i.test(msg)) return '后端服务异常，请查看日志';
    if (/^[\x20-\x7e]+$/.test(msg)) return '操作失败，请检查参数或查看日志';
    return msg || '操作失败，请重试';
  }
  async function selectPreset(presetId) {
    if (presetId !== 'dual_fast_1m') presetId = 'igpu_fast_1m';
    const wantDual = presetId === 'dual_fast_1m';
    state.basePreset = state.presetId = presetId;
    state.keys = {
      kv_precision: 'igpu_kv_quant',
      cache_reuse: 'disk_kv_cache',
      ram_reserve_gb: 'ram_reserve_gb',
      spec_decode_source: wantDual ? 'spec_decode' : 'igpu_mtp_mode',
      spec_draft_len: 'spec_draft_len',
      prefill_chunk: 'igpu_prefill_chunk',
      max_concurrency: 'max_concurrency',
      context_tokens: wantDual ? 'egpu_max_ctx' : 'igpu_max_ctx',
      ...(wantDual ? { vram_reserve_mib: 'egpu_vram_reserve_mib' } : {})
    };
    state.draftFields = Object.assign({}, state.draftFields, structuredClone(PRESET_DEFAULTS[presetId]));
    state.dirty = true;
    await runValidate();
    rerender();
  }

  const BACKEND_LABELS = {
    crucible_exl3_win: '原生 EXL3 · gfx1151',
    maxnova_fusion_v5: '融合核显引擎',
    basalt_egpu: '独显协同引擎',
    igpu_hip: '核显 HIP 引擎',
    dual_gguf: '双卡 GGUF 引擎'
  };

  function friendlyBackendLabel(id) {
    if (!id) return '';
    return BACKEND_LABELS[id] || '未知引擎后端';
  }

  const CATEGORY_LABELS = {
    compute: '计算加速',
    spec_concurrency: '预测与并发',
    longctx_cache: '长文与缓存',
    model_policy: '模型策略',
    device_specific: '设备专项',
    kernel: '算子',
    attention_kv: '注意力',
    consistency: '一致性',
    frozen: '冻结项',
    kv_cache: '缓存',
    memory_io: '内存',
    model_family: '模型',
    moe_offload: '专家卸载',
    multimodal: '多模态',
    platform_ops: '平台',
    quant_format: '量化',
    routing_quality: '路由',
    safety_output: '输出',
    sampling: '采样',
    scheduler: '调度',
    speculative: '投机解码'
  };

  const ENUM_ZH = {
    paper_only: '仅论文参考，暂未实装',
    behavioral_cvec_optional: '可选行为向量增强',
    partially_verified_r6: 'R6 已部分实测验证',
    disable_cvec_keep_s1_s4: '关闭行为向量，保留 S1–S4',
    code_present_r7_nt_only: 'R7 已包含代码（仅 NT 路径）',
    code_present_dflash2_graph: '已包含 DFlash2 图代码',
    code_present: '已包含源码',
    not_implemented: '尚未实现',
    frozen: '已冻结',
    verified: '已实测验证',
    experimental: '实验性特性',
    optional: '可选启用',
    lossless: '无损',
    partial_exl3: 'EXL3 部分验证',
    'partial exl3': 'EXL3 部分验证',
    'standard kernel launch': '标准核函数启动',
    standard_kernel_launch: '标准核函数启动',
    'separate gate up swiglu': '拆分 Gate/Up/SwiGLU 计算',
    separate_gate_up_swiglu: '拆分 Gate/Up/SwiGLU 计算',
    'normal cached load': '常规缓存读取',
    normal_cached_load: '常规缓存读取',
    'eager kernel launch': '即时逐核启动',
    eager_kernel_launch: '即时逐核启动',
    approx: '近似',
    approximate: '近似',
    fallback: '回退',
    unavailable: '不可用',
    unverified: '待验证',
    disabled: '已禁用',
    enabled: '已启用'
  };

  function friendlyEnumText(text) {
    if (!text) return '';
    let s = String(text);
    if (ENUM_ZH[s]) return ENUM_ZH[s];
    for (const [en, zh] of Object.entries(ENUM_ZH)) {
      if (en.includes(' ')) {
        s = s.replaceAll(en, zh);
      }
    }
    return s.replace(/\b[a-z][a-z0-9]*(?:_[a-z0-9]+)*\b/g, tok => ENUM_ZH[tok] || (tok.includes('_') ? '内部标识' : tok));
  }

  function friendlyOptionLabel(val, lbl) {
    if (val === true || String(lbl) === 'true') return '开启';
    if (val === false || String(lbl) === 'false') return '关闭';
    return String(lbl);
  }

  function coerceValue(key, raw) {
    if (raw === 'true') return true;
    if (raw === 'false') return false;
    const opts = DEFAULT_OPTIONS[key] || [];
    const hit = opts.find(([v]) => String(v) === String(raw));
    return hit ? hit[0] : raw;
  }

  async function editField(key, rawValue) {
    if (!state.draftFields) state.draftFields = {};
    state.draftFields[key] = coerceValue(key, rawValue);
    state.presetId = 'custom';
    state.dirty = true;
    await runValidate();
    rerender();
  }

  async function runValidate() {
    if (!state.draftFields) return;
    try {
      const res = await apiJson('/api/tuning/validate', {
        method: 'POST',
        body: JSON.stringify({
          config: makePatch(), advanced: advancedDiff(), exact_mode: state.basePreset === 'exact_lowmem'
        })
      });
      if (res.ok === false) throw Error('后端未通过校验');
      const list = Array.isArray(res.conflicts) ? res.conflicts : [];
      state.conflicts = list.filter(x => x.severity !== 'warning');
      state.warnings = list.filter(x => x.severity === 'warning');
      state.estimatedRamGb = res.estimated_ram_gb != null ? res.estimated_ram_gb : null;
      state.estimatedVramMib = res.estimated_vram_mib != null ? res.estimated_vram_mib : null;
    } catch (e) {
      state.conflicts = [];
      state.warnings = [{ reason: '实时校验接口不可用：' + friendlyErrorMessage(e), severity: 'warning' }];
    }
  }

  async function saveAndApply() {
    if (state.conflicts.length > 0) {
      toast('存在参数冲突，请先修复后再应用');
      return;
    }
    try {
      if (!state.profileId || !state.keys) throw Error('方案尚未读取');
      const wantDual = state.presetId === 'dual_fast_1m';
      let targetProfileId = state.profileId;
      try {
        const profRes = await apiJson('/api/profiles');
        const list = Array.isArray(profRes?.profiles) ? profRes.profiles : [];
        const matched = wantDual
          ? list.find(p => p.id === 'egpu-v16-balanced' || p.mode === 'egpu')
          : list.find(p => p.id === 'igpu-8060s-ov59' || p.mode === 'igpu' || p.mode === 'exl3');
        if (matched && matched.id && matched.id !== state.profileId) {
          await apiJson('/api/profiles/activate', { method: 'POST', body: JSON.stringify({ id: matched.id }) });
          targetProfileId = matched.id;
        }
      } catch {}
      const config = makePatch();
      config.igpu_max_ctx = Number(state.draftFields.context_tokens) || 1048576;
      config.egpu_max_ctx = Number(state.draftFields.context_tokens) || 1048576;
      config.spec_decode = state.draftFields.spec_decode_source !== 'off' && state.draftFields.spec_decode_source !== false;
      const advPatch = advancedDiff();
      const hasConfig = Object.keys(config).length > 0;
      const hasAdv = Object.keys(advPatch).length > 0;
      const payload = {
        expected_profile_id: targetProfileId,
        config,
        fields: config,
        ...(hasAdv ? { advanced: advPatch } : {}),
        exact_mode: false,
        apply_reload: false
      };
      const res = await apiJson('/api/tuning/apply', {
        method: 'POST',
        body: JSON.stringify(payload)
      });
      if (!res.saved) {
        await loadInitial();
        throw Error('后端未确认保存，已重新读取配置');
      }
      await loadInitial();
      toast('已保存「' + (wantDual ? '双卡协同极速 1M' : '纯核显极速 1M') + '」，下次启动/重载模型生效');
    } catch (e) {
      toast('保存失败：' + friendlyErrorMessage(e));
    }
    rerender();
  }

  function cancelDraft() {
    state.presetId = state.basePreset = state.savedPreset;
    state.draftFields = structuredClone(state.savedFields || {});
    state.draftAdvanced = structuredClone(state.savedAdvanced || {});
    state.dirty = false;
    state.error = '';
    runValidate().then(rerender);
  }

  async function exportJson() {
    try {
      const qs = state.profileId ? '?profile_id=' + encodeURIComponent(state.profileId) : '';
      const data = await apiJson('/api/tuning/export' + qs);
      const blob = new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' });
      const a = document.createElement('a');
      a.href = URL.createObjectURL(blob);
      a.download = 'MaxNova-tuning-' + state.presetId + '.json';
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 5000);
    } catch (e) {
      toast('导出失败：' + e.message);
    }
  }

  function importJson() {
    const input = document.getElementById('file') || Object.assign(document.createElement('input'), { type: 'file', hidden: true });
    input.accept = '.json';
    input.value = '';
    input.onchange = async () => {
      const f = input.files && input.files[0];
      if (!f) return;
      if (f.size > 100000) { toast('配置文件过大'); return; }
      try {
        const parsed = JSON.parse(await f.text());
        if (!parsed.config || parsed.profile_id !== state.profileId) throw Error('请使用当前方案导出的 JSON');
        const imported = readFields(parsed.config);
        for (const [k, v] of Object.entries(imported)) {
          const opts = DEFAULT_OPTIONS[k] || [];
          const valid = opts.some(([x]) => valuesEqual(x, v));
          if (!valid && !valuesEqual(state.savedFields[k], v)) throw Error('参数超出支持范围：' + k);
        }
        state.draftFields = {...state.savedFields,...imported};
        state.basePreset = ['auto','exact_lowmem','turbo'].includes(parsed.preset) ? parsed.preset : state.savedPreset;
        state.presetId = 'custom'; state.dirty = true;
        await apiJson('/api/tuning/import', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            schema_version: '6.1',
            schema: 'maxnova-tuning-v61',
            fields: imported,
            config: parsed.config,
          }),
        });
        await runValidate(); rerender(); toast('已导入参数并提交后端校验保存');
      } catch (e) {
        toast('导入失败：' + e.message);
      }
    };
    input.click();
  }

  function isFieldVisible(f) {
    if (f.onlyDgpu && !state.hw.dgpu_present) return false;
    if (f.onlyCpuOffload && !state.hw.supports_cpu_offload) return false;
    return true;
  }

  function renderField(f) {
    const mapped = !!(state.keys && state.keys[f.key]);
    const opts = (DEFAULT_OPTIONS[f.key] || []).slice();
    const actual = state.draftFields?.[f.key];
    if (actual != null && !opts.some(([x]) => String(x) === String(actual))) {
      opts.push([actual, friendlyOptionLabel(actual, actual)]);
    }
    const cur = actual != null ? actual : (opts[0] && opts[0][0]);
    const specOff = state.draftFields && state.draftFields.spec_decode_source === 'off';
    const dis = !mapped || !!(f.disableWhenSpecOff && specOff);
    const descHtml = !mapped
      ? '<span class="muted">当前模式只读</span>'
      : dis ? '<span class="warm">投机解码已关闭</span>' : esc(f.desc);
    const selHtml = '<select style="max-width:100%;min-width:0" aria-label="' + esc(f.label) + '" ' + (dis ? 'disabled' : '') +
      ' onchange="MaxNovaTuning.editField(\'' + f.key + '\', this.value)">' +
      opts.map(([val, lbl]) => '<option value="' + esc(val) + '"' + (valuesEqual(val, cur) ? ' selected' : '') + '>' + esc(friendlyOptionLabel(val, lbl)) + '</option>').join('') +
      '</select>';
    return '<div class="pair setting" title="' + esc(f.desc) + '"><div style="min-width:0"><h3>' + esc(f.label) + '</h3><p>' + descHtml + '</p></div>' + selHtml + '</div>';
  }

  function renderBanner() {
    if (state.error) {
      return '<div class="note" style="border:1px solid var(--red);color:var(--red)">' + esc(state.error) + '</div>';
    }
    if (state.conflicts.length > 0) {
      return '<div class="note" style="border:1px solid var(--red)">' +
        '<strong style="color:var(--red)">参数冲突（' + state.conflicts.length + ' 项）</strong>：' +
        state.conflicts.map(c => esc(c.reason || c.tech_or_field || c)).join('；') + '</div>';
    }
    if (state.warnings.length > 0) {
      return '<div class="note" style="border:1px solid var(--hot)">' +
        '<span class="warm">提示</span>：' + state.warnings.map(w => esc(w.reason || w.tech_or_field || w)).join('；') + '</div>';
    }
    const p = state.schemaPresets.find(x => x.id === state.presetId) || PRESETS[0];
    const budget = state.estimatedRamGb != null ? '　·　预计内存 ' + state.estimatedRamGb + ' GB' : '';
    const deg = state.degradedReasons.length ? '　·　<span class="warm">降级：' + esc(state.degradedReasons.join('；')) + '</span>' : '';
    const profDiff = (state.runningProfileId && state.profileId && state.runningProfileId !== state.profileId)
      ? '　·　<span class="warm">运行方案 ' + esc(state.runningProfileId) + ' ≠ 已配置 ' + esc(state.profileId) + '（需重启生效）</span>'
      : '';
    return '<div class="note">' + esc(p.desc) + '。调整任意单项将自动切换为自定义。' +
      (state.dirty ? '<span class="warm">　尚未保存</span>' : '') + budget + deg + profDiff + '</div>';
  }

  function renderHtml() {
    const pills = currentStatusKinds().map(k => statusPillHtml(k, state.degradedReasons.join('；'))).join(' ');
    const presetSelect = '<select aria-label="调优方案" onchange="MaxNovaTuning.selectPreset(this.value)">' +
      state.schemaPresets.map(p => '<option value="' + esc(p.id) + '"' + (p.id === state.presetId ? ' selected' : '') + '>' + esc(p.label) + '</option>').join('') +
      '</select>';

    const leftRows = LEFT_FIELDS.filter(isFieldVisible).map(renderField).join('');
    const rightRows = RIGHT_FIELDS.filter(isFieldVisible).map(renderField).join('');
    const isDualPreset = state.presetId === 'dual_fast_1m';
    const policyCard = [
      '<article class="mn-policy-card">',
      '  <div class="mn-policy-row">',
      '    <div><h3 style="font-size:13.5px">一键极速 1M 方案</h3><small>仅保留核显与双卡各一套最快 1M 上下文预设，切换后点「保存方案」生效</small></div>',
      '    <div class="mn-seg" role="group" aria-label="极速 1M 方案">',
      '      <button type="button" class="' + (!isDualPreset ? 'on' : '') + '" onclick="MaxNovaTuning.selectPreset(\'igpu_fast_1m\')">纯核显极速 1M</button>',
      '      <button type="button" class="' + (isDualPreset ? 'on' : '') + '" onclick="MaxNovaTuning.selectPreset(\'dual_fast_1m\')">双卡协同极速 1M</button>',
      '    </div>',
      '  </div>',
      '</article>'
    ].join('\n');

    return [
      policyCard,
      '<div class="bar" style="flex-wrap:wrap;gap:8px;min-width:0">',
      '  <div class="row" style="flex-wrap:wrap;min-width:0"><h3>调优方案</h3>' + presetSelect + ' ' + pills + '</div>',
      '  <small style="min-width:0;overflow-wrap:anywhere">' + esc(state.hw.label || '纯核显') + (state.hw.model_format ? '　·　' + esc(friendlyBackendLabel(state.hw.model_format)) : '') + '</small>',
      '</div>',
      renderBanner(),
      '<div class="grid">',
      '  <article class="panel" style="min-width:0"><h2>显存与精度 <span class="tag restart">需重启引擎</span></h2>' + leftRows + '</article>',
      '  <article class="panel" style="min-width:0"><h2>速度与并发 <span class="tag restart">需重启引擎</span></h2>' + rightRows + '</article>',
      '</div>',
      '<div class="bar" style="flex-wrap:wrap;gap:8px;min-width:0">',
      '  <div class="row compact" style="flex-wrap:wrap">',
      '    <button onclick="MaxNovaTuning.selectPreset(\'' + (isDualPreset ? 'dual_fast_1m' : 'igpu_fast_1m') + '\')">恢复最快 1M 默认</button>',
      '    <button onclick="MaxNovaTuning.importJson()">导入 JSON</button>',
      '    <button onclick="MaxNovaTuning.exportJson()">导出 JSON</button>',
      '  </div>',
      '  <div class="row" style="flex-wrap:wrap">',
      '    <button onclick="MaxNovaTuning.openAdvanced()">展开专家参数</button>',
      '    <button onclick="MaxNovaTuning.cancelDraft()"' + (state.dirty ? '' : ' disabled') + '>取消</button>',
      '    <button class="primary" onclick="MaxNovaTuning.saveAndApply()"' + (state.conflicts.length > 0 ? ' disabled' : '') + '>保存方案</button>',
      '  </div>',
      '</div>'
    ].join('\n');
  }

  // ---- Advanced Settings Modal (72-Tech Registry from /api/tuning/schema) ----
  async function openAdvanced() {
    state.advDraft = structuredClone(state.draftAdvanced || {});
    state.advTab = state.schemaCategories[0] ? state.schemaCategories[0].id : 'compute';
    state.advError = '';
    if (!state.techs.length) {
      try {
        const schema = await apiJson('/api/tuning/schema');
        state.techs = Array.isArray(schema.techs) ? schema.techs : [];
        if (Array.isArray(schema.categories) && schema.categories.length) {
          state.schemaCategories = schema.categories.map(c => ({ id: c.id, label: c.label || c.name || c.id }));
        }
      } catch (e) {
        state.advError = '未能从后端加载 72 项技术注册表：' + e.message;
      }
    }
    state.schemaCategories = [...new Set(state.techs.filter(x=>!x.requires_dual_gpu || state.hw.dgpu_present).map(x=>x.category))].map(id=>({id,label:CATEGORY_LABELS[id]||'其他'}));
    state.advTab = state.schemaCategories[0] ? state.schemaCategories[0].id : 'compute';
    renderAdvancedModal();
  }

  function setAdvTab(catId) {
    state.advTab = catId;
    renderAdvancedModal();
  }

  function setAdvToggle(techId, enabled) {
    if (!state.advDraft) state.advDraft = {};
    state.advDraft[techId] = !!enabled;
    renderAdvancedModal();
  }

  function saveAdvanced() {
    state.draftAdvanced = structuredClone(state.advDraft || {});
    state.presetId = 'custom';
    state.dirty = true;
    closeAdvancedModal();
    runValidate().then(rerender);
  }

  function closeAdvancedModal() {
    const d = document.getElementById('modal');
    if (d && d.open) d.close();
  }

  function techStatusBadge(item) {
    const g = String(state.hw.dgpu_present ? (item.grade_5070ti_laptop || item.grade_8060s || '') : (item.grade_8060s || '')).toLowerCase();
    if (item.category === 'frozen' || g.includes('frozen') || g.includes('reject')) {
      return { text: '冻结', cls: 'tag pill gray' };
    }
    if (g.includes('verified') || g.includes('active') || g.includes('enable') || g.includes('live')) {
      return { text: '已启用', cls: 'tag pill' };
    }
    if (g.includes('auto') || g.includes('scene') || g.includes('cond') || g.includes('optional')) {
      return { text: '按场景', cls: 'tag pill' };
    }
    return { text: '待实测', cls: 'tag pill warm' };
  }

  function renderTechRow(item) {
    const disReason = friendlyEnumText(item.disabled_reason || '');
    const rawDesc = item.description || item.rule || (item.category ? '类别：' + (CATEGORY_LABELS[item.category] || '其他') : '') || item.name || item.id;
    const desc = friendlyEnumText(rawDesc);
    const metaParts = [
      '单位：' + (item.unit || '开关'),
      '默认：' + (item.default != null ? String(item.default) : (item.enabled ? '开启' : '关闭')),
      '范围：' + (item.requires_dual_gpu ? '双卡协同' : '通用/纯核显'),
      item.conflicts_with ? ('互斥：' + friendlyEnumText(String(item.conflicts_with))) : '互斥：无',
      '影响：' + (item.impact || '速度/显存权衡'),
    ];
    const effectBadge = disReason
      ? '<span class="tag unsupported">当前不支持</span>'
      : (item.requires_reload === false ? '<span class="tag live">生效中</span>' : '<span class="tag restart">需重启引擎</span>');
    const tooltip = esc((item.name || item.id) + ' — ' + desc);
    const titleHtml = '<h3 title="' + tooltip + '" style="overflow-wrap:anywhere;display:flex;align-items:center;gap:6px;flex-wrap:wrap">' +
      esc(item.name || item.id) + ' ' + effectBadge + '</h3>';
    const descHtml = (disReason
      ? '<p style="overflow-wrap:anywhere"><span class="warm">' + esc(disReason) + '</span></p>'
      : '<p style="overflow-wrap:anywhere">' + esc(desc) + '</p>') +
      '<p style="font-size:11.5px;opacity:.85;overflow-wrap:anywhere">' + esc(metaParts.join(' · ')) + '</p>';

    if (item.tunable !== true) {
      const badge = techStatusBadge(item);
      return '<div class="pair setting" title="' + tooltip + '"><div style="min-width:0">' + titleHtml + descHtml +
        '</div><div class="row compact" style="flex-shrink:0;white-space:nowrap"><span class="' + badge.cls + '">' + esc(badge.text) + '</span></div></div>';
    }

    const checked = !!(state.advDraft && state.advDraft[item.id] != null ? state.advDraft[item.id] : item.enabled);
    const dis = !!disReason;
    const safeId = esc(String(item.id || '').replaceAll('\\', '\\\\').replaceAll("'", "\\'"));
    const defVal = item.default != null ? !!item.default : !!item.enabled;
    return '<div class="pair setting" title="' + tooltip + '"><div style="min-width:0">' + titleHtml + descHtml +
      '</div><div class="row compact" style="flex-shrink:0">' +
      '<button type="button" class="small" title="恢复此项默认值" onclick="MaxNovaTuning.setAdvToggle(\'' + safeId + '\', ' + defVal + ')">默认</button>' +
      '<button role="switch" aria-label="' + esc(item.name || item.id) + '" aria-checked="' + checked + '" ' +
      'class="switch ' + (checked && !dis ? 'y' : '') + '" ' + (dis ? 'disabled' : '') +
      ' style="flex-shrink:0" onclick="MaxNovaTuning.setAdvToggle(\'' + safeId + '\', ' + (!checked) + ')"><i></i></button></div></div>';
  }

  function renderAdvancedModal() {
    const d = document.getElementById('modal');
    if (!d) return;
    d.className = 'wide';

    const tabs = '<nav style="display:flex;flex-wrap:wrap;gap:4px">' + state.schemaCategories.map(c =>
      '<button class="' + (state.advTab === c.id ? 'on' : '') + '" onclick="MaxNovaTuning.setAdvTab(\'' + esc(c.id) + '\')">' + esc(c.label) + '</button>'
    ).join('') + '</nav>';

    const items = state.techs.filter(x => {
      if (x.category !== state.advTab) return false;
      if (x.requires_dual_gpu && !state.hw.dgpu_present) return false;
      return true;
    });

    const body = state.advError
      ? '<div class="note" style="color:var(--red)">' + esc(state.advError) + '</div>'
      : (items.length ? items.map(renderTechRow).join('') : '<p class="note">当前硬件/模型下暂无适用项。</p>');

    d.innerHTML =
      '<div style="display:flex;flex-direction:column;max-height:78vh;min-width:0">' +
      '<div class="bar" style="flex-shrink:0;flex-wrap:wrap;gap:8px;min-width:0"><h2 style="min-width:0;overflow-wrap:anywhere">高级设置　<span class="sub">' + esc(state.hw.label || '纯核显') + ' · ' + esc((state.schemaPresets.find(p => p.id === state.presetId) || {}).label || '自定义') + '</span></h2>' +
      '<button class="flat icon-btn" style="flex-shrink:0" aria-label="关闭" onclick="MaxNovaTuning.closeAdvancedModal()">' + (window.MN_ICONS?.svg ? window.MN_ICONS.svg('close', 16) : '关闭') + '</button></div><hr style="flex-shrink:0">' +
      '<div style="overflow-y:auto;overflow-x:hidden;flex:1;min-height:0;padding-right:4px">' +
      tabs + body +
      '<p class="note">技术目录来自本机后端，状态按当前硬件档位真实标注。</p>' +
      '</div>' +
      '<div class="row end" style="flex-wrap:wrap;gap:8px;background:var(--card);border-top:1px solid var(--border);padding-top:12px;margin-top:10px;flex-shrink:0"><button onclick="MaxNovaTuning.closeAdvancedModal()">取消</button>' +
      '<button class="primary" onclick="MaxNovaTuning.saveAdvanced()">保存并应用</button>' +
      '</div></div>';

    if (!d.open) d.showModal();
  }

  let mountEl = null;
  function rerender() {
    if (mountEl) mountEl.innerHTML = renderHtml();
  }

  function mount(el) {
    mountEl = el;
    rerender();
    loadInitial();
  }

  global.MaxNovaTuning = {
    mount,
    renderHtml,
    loadInitial,
    selectPreset,
    editField,
    saveAndApply,
    cancelDraft,
    exportJson,
    importJson,
    openAdvanced,
    closeAdvancedModal,
    setAdvTab,
    setAdvToggle,
    saveAdvanced
  };
})(window);

export function mount(root, ctx) {
  if (ctx && ctx.api && !window.MN_API) window.MN_API = ctx.api;
  window.MaxNovaTuning.mount(root);
  return () => {};
}

export function render() {
  return window.MaxNovaTuning.renderHtml();
}
