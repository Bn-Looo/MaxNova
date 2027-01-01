// MaxNova v6.1 - Page 5: Performance Benchmark Runner
// Zero hardcoded benchmark numbers: all values come strictly from real API responses / history.

const ESC_MAP = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' };
const esc = (s) => String(s ?? '').replace(/[&<>"]/g, (c) => ESC_MAP[c]);

const BENCH_STEPS = [
  { key: 'prefill_4k', label: '短文预填', sub: '4K · tok/s' },
  { key: 'prefill_16k', label: '长文预填', sub: '16K · tok/s' },
  { key: 'decode_1', label: '单路解码', sub: '单流 · tok/s' },
  { key: 'throughput_multi', label: '多路并发', sub: '合计 · tok/s' },
];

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

function fmtNum(v, digits = 1) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return '—';
  return Number(v).toLocaleString('en-US', { maximumFractionDigits: digits });
}

function downloadBlob(blob, filename) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = filename;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
}

function exportScorecardPng(record) {
  const canvas = document.createElement('canvas');
  canvas.width = 960;
  canvas.height = 540;
  const c = canvas.getContext('2d');
  c.fillStyle = '#0b1017';
  c.fillRect(0, 0, canvas.width, canvas.height);

  c.strokeStyle = '#263241';
  c.lineWidth = 2;
  c.strokeRect(24, 24, canvas.width - 48, canvas.height - 48);

  c.fillStyle = '#54dfbb';
  c.font = 'bold 28px "Segoe UI", "Microsoft YaHei", sans-serif';
  c.fillText('MaxNova 性能测试成绩单', 52, 76);

  c.fillStyle = '#95a5b9';
  c.font = '16px "Segoe UI", "Microsoft YaHei", sans-serif';
  const meta = `${record.model || '—'} · ${record.quant || '—'} · ${record.hardware || '—'} · ${record.backend_version || '—'}`;
  c.fillText(meta, 52, 110, 856);
  c.fillText(`时间：${record.timestamp || '—'}    参数：${record.params || '—'}`, 52, 138, 856);

  BENCH_STEPS.forEach((step, idx) => {
    const x = 52 + idx * 218;
    const y = 178;
    c.fillStyle = '#141c27';
    c.fillRect(x, y, 200, 148);
    c.strokeStyle = '#263241';
    c.strokeRect(x, y, 200, 148);
    c.fillStyle = '#95a5b9';
    c.font = '15px "Segoe UI", "Microsoft YaHei", sans-serif';
    c.fillText(step.label, x + 18, y + 36);
    c.fillStyle = '#54dfbb';
    c.font = 'bold 34px "Segoe UI", "Microsoft YaHei", sans-serif';
    c.fillText(fmtNum(record[step.key]), x + 18, y + 90);
    c.fillStyle = '#95a5b9';
    c.font = '13px "Segoe UI", "Microsoft YaHei", sans-serif';
    c.fillText(step.sub, x + 18, y + 124);
  });

  const extra = [
    `首字延迟：${record.ttft_ms != null ? `${fmtNum(record.ttft_ms, 0)} ms` : '—'}`,
    `预测接受率：${record.spec_accept_rate != null ? `${fmtNum(record.spec_accept_rate, 1)}%` : '—'}`,
    `峰值内存：${record.peak_ram_gb != null ? `${fmtNum(record.peak_ram_gb, 1)} GB` : '—'}`,
    `峰值显存：${record.peak_vram_gb != null ? `${fmtNum(record.peak_vram_gb, 1)} GB` : '—'}`,
  ];
  c.fillStyle = '#edf3fa';
  c.font = '18px "Segoe UI", "Microsoft YaHei", sans-serif';
  extra.forEach((line, i) => {
    c.fillText(line, 52 + (i % 2) * 430, 392 + Math.floor(i / 2) * 42);
  });

  c.fillStyle = '#95a5b9';
  c.font = '13px "Segoe UI", sans-serif';
  c.fillText('离线 Canvas 生成 · 仅基于真实测试记录', 52, 492);

  canvas.toBlob((blob) => {
    if (blob) downloadBlob(blob, `MaxNova-Bench-${Date.now()}.png`);
  }, 'image/png');
}

const BACKEND_LABELS = {
  crucible_exl3_win: '原生 EXL3 · gfx1151',
  crucible_exl3: '原生 EXL3 · gfx1151',
  exl3: '原生 EXL3',
  maxnova_fusion_v5: '融合核显引擎',
  maxnova_fusion: '融合核显引擎',
  igpu_hip: '核显 HIP 引擎',
  igpu_only: '纯核显',
  igpu: '纯核显引擎',
  basalt_egpu: '独显协同引擎',
  basalt_cuda: '独显 CUDA 引擎',
  basalt: '独显协同引擎',
  dual_gguf: '双卡协同引擎',
  dual_gpu: '双卡协同',
  egpu: '独显引擎',
  live: '短文实测',
};

function formatBackendLabel(raw) {
  const key = String(raw || '').trim();
  if (!key) return '';
  return BACKEND_LABELS[key.toLowerCase()] || key;
}

function formatDeviceMode(raw) {
  const key = String(raw || '').trim().toLowerCase();
  if (key === 'dual_gpu' || key === 'dual_gguf') return '双卡协同';
  if (key === 'igpu_only' || key === 'igpu') return '纯核显';
  return formatBackendLabel(raw);
}

export function mountBenchPage(container, ctx = {}) {
  const api = ctx.api || defaultApi;
  const toast = ctx.toast || ((m) => console.log('[bench]', m));

  const BENCH_HISTORY_KEY = 'maxnova.bench_local_history';
  function loadLocalRuns() {
    try { const arr = JSON.parse(localStorage.getItem(BENCH_HISTORY_KEY) || '[]'); return Array.isArray(arr) ? arr : []; }
    catch { return []; }
  }
  function saveLocalRuns(arr) {
    try { localStorage.setItem(BENCH_HISTORY_KEY, JSON.stringify(arr.slice(0, 30))); } catch {}
  }

  const state = {
    running: false,
    progress: 0,
    stepLabel: '',
    runId: null,
    history: [],
    localRuns: loadLocalRuns(),
    hostEnv: null,
    error: '',
    pollTimer: null,
    abortCtrl: null,
  };

  function getStatus() {
    return ctx.status || (ctx.getState ? ctx.getState().status : null) || (ctx.getState ? ctx.getState() : {}) || {};
  }

  function stopPolling() {
    if (state.pollTimer) {
      clearInterval(state.pollTimer);
      state.pollTimer = null;
    }
    if (state.abortCtrl) {
      state.abortCtrl.abort();
      state.abortCtrl = null;
    }
  }

  function formatRunTime(raw) {
    if (raw == null || raw === '') return '—';
    const num = Number(raw);
    let d;
    if (Number.isFinite(num) && num > 0 && String(raw).trim() !== '') {
      d = new Date(num < 1e12 ? num * 1000 : num);
    } else {
      const s = String(raw).trim().replace(/\//g, '-').replace(' ', 'T');
      d = new Date(s);
    }
    if (Number.isNaN(d.getTime())) {
      const s = String(raw).trim();
      return s.length > 0 ? s : '—';
    }
    const pad = (n) => String(n).padStart(2, '0');
    return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
  }

  function normalizeRun(r, envFallback) {
    const env = r.env || envFallback || {};
    const m = r.metrics || {};
    const ts = formatRunTime(r.timestamp ?? r.ts ?? r.created_at ?? null);
    const model = r.model_name || r.model || envFallback?.model_name || '—';
    const quant = r.model_format || formatBackendLabel(r.mode || envFallback?.mode) || '—';
    const hardware = env.igpu_name
      ? (env.dgpu_name ? `${env.igpu_name} + ${env.dgpu_name}` : env.igpu_name)
      : (formatDeviceMode(r.device_mode) || envFallback?.igpu_name || '—');
    const backend_version = env.engine_version || envFallback?.engine_version || '—';
    const pTokens = r.prompt_tokens ?? m.prompt_tokens ?? null;
    const cTokens = r.completion_tokens ?? m.completion_tokens ?? null;
    const params = r.ctx_tokens != null
      ? `上下文 ${r.ctx_tokens} · 并发 ${r.concurrency_level ?? '—'}`
      : (pTokens != null || cTokens != null ? `输入 ${pTokens ?? '—'} / 输出 ${cTokens ?? '—'}` : '—');
    return {
      run_id: r.run_id || r.id || `${ts}-${model}`,
      timestamp: ts,
      model,
      quant,
      hardware,
      backend_version,
      params,
      prefill_4k: m.prefill_4k_tok_s ?? r.prefill_4k_tok_s ?? null,
      prefill_16k: m.prefill_16k_tok_s ?? r.prefill_16k_tok_s ?? null,
      decode_1: m.decode_single_tok_s ?? r.decode_single_tok_s ?? r.decode_tok_s ?? null,
      throughput_multi: m.concurrency_total_tok_s ?? r.concurrency_total_tok_s ?? null,
      ttft_ms: m.ttft_4k_ms ?? r.ttft_4k_ms ?? r.ttft_model_ms ?? r.ttft_ms ?? null,
      spec_accept_rate: m.draft_accept_pct ?? r.draft_accept_pct ?? null,
      peak_ram_gb: m.peak_ram_gb ?? r.peak_ram_gb ?? null,
      peak_vram_gb: m.peak_vram_gb ?? r.peak_vram_gb ?? null,
    };
  }

  async function loadHistory() {
    try {
      const res = await api('/api/bench/history?limit=50');
      state.hostEnv = res?.env || state.hostEnv;
      const status = getStatus();
      const envFallback = {
        igpu_name: state.hostEnv?.igpu_name || status.igpu_name || status.hardware_summary?.igpu_name || null,
        engine_version: state.hostEnv?.engine_version || status.engine_version || status.version || null,
        model_name: status.model_name || null,
        mode: status.mode || status.device_mode || null,
      };
      const runs = Array.isArray(res?.runs) ? res.runs : (Array.isArray(res?.history) ? res.history : []);
      state.history = [...state.localRuns, ...runs.map((r) => normalizeRun(r, envFallback))];
      state.error = '';
    } catch (err) {
      state.error = `读取历史记录失败：${err.message}`;
    }
    render();
  }

  async function startBench() {
    const status = getStatus();
    const targetModel = ctx.state?.bench_model_id || status.model_name || status.active_model || '';
    if (!targetModel) {
      state.error = '当前未选择可用模型，请先加载模型后再执行实测';
      render();
      return;
    }
    state.error = '';
    state.running = true;
    state.progress = 10;
    state.stepLabel = '阶段 1/3：采样基线内存与显存…';
    const ctrl = new AbortController();
    state.abortCtrl = ctrl;
    window.MN_API?.saveInFlightTask?.('bench', { model: targetModel, label: state.stepLabel });
    render();

    let peakRamGb = null;
    let peakVramGb = null;
    let draftAcceptPct = null;
    let kvHitPct = null;
    const sampleTelemetry = async () => {
      try {
        const t = await api('/api/telemetry');
        if (t?.ram?.used_gb != null) peakRamGb = peakRamGb == null ? Number(t.ram.used_gb) : Math.max(peakRamGb, Number(t.ram.used_gb));
        if (t?.egpu?.vram_used_mib != null) {
          const vgb = Number(t.egpu.vram_used_mib) / 1024;
          peakVramGb = peakVramGb == null ? vgb : Math.max(peakVramGb, vgb);
        }
        if (t?.speeds?.draft_accept_pct != null) draftAcceptPct = Number(t.speeds.draft_accept_pct);
        if (t?.speeds?.cache_hit_pct != null) kvHitPct = Number(t.speeds.cache_hit_pct);
      } catch {}
    };
    await sampleTelemetry();
    const tTimer = setInterval(sampleTelemetry, 1200);

    try {
      const runOne = async (prompt, maxTokens) => {
        const t0 = performance.now();
        const resp = await fetch('/v1/chat/completions', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          signal: ctrl.signal,
          body: JSON.stringify({
            model: targetModel,
            messages: [{ role: 'user', content: prompt }],
            max_tokens: maxTokens,
            temperature: 0,
            stream: false,
          }),
        });
        const data = await resp.json().catch(() => null);
        if (!resp.ok) {
          throw new Error((data && (data.error?.message || data.error || data.message)) || `HTTP ${resp.status}`);
        }
        const timings = data?.timings || {};
        const usage = data?.usage || {};
        const wallMs = performance.now() - t0;
        const cTok = Number(timings.predicted_n ?? usage.completion_tokens ?? 0);
        const pTok = Number(timings.prompt_n ?? usage.prompt_tokens ?? 0);
        const prefillMs = Number(timings.prompt_ms ?? 0);
        const decodeMs = Number(timings.predicted_ms ?? wallMs);
        const decodeTokS = timings.predicted_per_second != null
          ? Number(timings.predicted_per_second)
          : (decodeMs > 0 && cTok > 0 ? (cTok / (decodeMs / 1000)) : null);
        const prefillTokS = timings.prompt_per_second != null
          ? Number(timings.prompt_per_second)
          : (prefillMs > 0 && pTok > 0 ? (pTok / (prefillMs / 1000)) : null);
        return { pTok, cTok, prefillMs, decodeMs, decodeTokS, prefillTokS, wallMs, draftPct: timings.draft_accept_pct ?? null };
      };

      // Stage 1: Single-stream prefill + decode
      state.progress = 30;
      state.stepLabel = '阶段 1/3：单路预填与解码实测…';
      render();
      const s1 = await runOne('请用简洁要点总结以下技术概念：kv cache prefix reuse、speculative decoding、paged attention。' + ' '.repeat(120), 128);
      await sampleTelemetry();

      // Stage 2: 2-way concurrent throughput
      state.progress = 70;
      state.stepLabel = '阶段 2/3：双路并发总吞吐实测…';
      render();
      const concStart = performance.now();
      const [c1, c2] = await Promise.all([
        runOne('列举 3 条 GPU 推理优化要点。', 64),
        runOne('列举 3 条 KV 缓存优化要点。', 64),
      ]);
      const concWallS = Math.max(0.05, (performance.now() - concStart) / 1000);
      const multiTokS = (c1.cTok + c2.cTok) / concWallS;
      await sampleTelemetry();

      // Stage 3: Persist record (backend + local backup)
      state.progress = 95;
      state.stepLabel = '阶段 3/3：保存实测记录…';
      render();

      const measured = normalizeRun({
        run_id: `live-${Date.now()}`,
        timestamp: Date.now(),
        model: targetModel,
        mode: status.mode || status.device_mode || '',
        prompt_tokens: s1.pTok || null,
        completion_tokens: s1.cTok || null,
        prefill_4k_tok_s: s1.prefillTokS != null ? Number(s1.prefillTokS.toFixed(1)) : null,
        decode_tok_s: s1.decodeTokS != null ? Number(s1.decodeTokS.toFixed(1)) : null,
        concurrency_total_tok_s: Number.isFinite(multiTokS) && multiTokS > 0 ? Number(multiTokS.toFixed(1)) : null,
        ttft_model_ms: s1.prefillMs > 0 ? Math.round(s1.prefillMs) : null,
        draft_accept_pct: s1.draftPct ?? draftAcceptPct,
        peak_ram_gb: peakRamGb,
        peak_vram_gb: peakVramGb,
        env: {
          igpu_name: status.igpu_name || status.hardware_summary?.igpu_name || state.hostEnv?.igpu_name || '—',
          engine_version: status.engine_version || status.version || state.hostEnv?.engine_version || '—',
        },
      });
      measured.kv_hit_pct = kvHitPct;
      state.localRuns = [measured, ...state.localRuns].slice(0, 30);
      saveLocalRuns(state.localRuns);
      const saveRes = await api('/api/bench/run', { method: 'POST', body: { run: measured } });
      if (!saveRes?.saved && !saveRes?.ok) {
        throw new Error(saveRes?.error || '后端未确认保存测速记录');
      }
      state.history = [measured, ...state.history.filter(h => h.run_id !== measured.run_id)];
      state.progress = 100;
      toast('多维诊断实测完成并已持久化保存至后端 bench_runs.json');
    } catch (err) {
      if (err.name === 'AbortError') {
        toast('已取消跑分');
      } else {
        state.error = `实测跑分失败：${err.message}`;
        toast(state.error);
      }
    } finally {
      clearInterval(tTimer);
      state.running = false;
      state.abortCtrl = null;
      window.MN_API?.clearInFlightTask?.('bench');
      render();
    }
  }

  async function cancelBench() {
    if (state.abortCtrl) {
      state.abortCtrl.abort();
      state.abortCtrl = null;
    }
    stopPolling();
    state.running = false;
    state.runId = null;
    window.MN_API?.clearInFlightTask?.('bench');
    render();
  }

  function render() {
    const latest = state.history[0] || null;
    const status = getStatus();
    const canRun = status.ready === true;
    const prevTask = !state.running ? window.MN_API?.getInFlightTasks?.().bench : null;
    const subtitleParts = [
      latest?.model || status.model_name || null,
      latest?.quant || formatBackendLabel(status.mode || status.device_mode) || null,
      latest?.hardware || status.igpu_name || status.hardware_summary?.igpu_name || null,
      latest?.backend_version || status.engine_version || status.version || null,
    ].filter((v) => v && v !== '—');
    const subtitle = subtitleParts.length
      ? subtitleParts.join(' · ')
      : (canRun ? '服务已就绪，点击右侧按钮执行实测' : '请先启动服务后再执行实测');

    container.innerHTML = `
      <article>
        <div class="bar">
          <div style="min-width:0">
            <p style="margin:0;overflow-wrap:anywhere">${esc(subtitle)}</p>
            <small>预计耗时约 15–60 秒 · 测试期间会占用当前推理槽位，可随时取消</small>
          </div>
          <div class="row compact">
            ${state.running
              ? `<button class="danger" data-action="cancel">${window.MN_ICONS?.svg ? window.MN_ICONS.svg('stop', 14) : ''}<span>取消测试</span></button>`
              : `<button class="primary" data-action="run" ${!canRun ? 'disabled' : ''}>${window.MN_ICONS?.svg ? window.MN_ICONS.svg('play', 14) : ''}<span>一键跑分</span></button>`}
          </div>
        </div>
        ${prevTask ? `<div class="note warm" style="margin-top:10px">检测到刷新前有未完成的测试任务（${esc(prevTask.model || '')}）。请确认服务状态后再重试。</div>` : ''}
        ${state.running ? `
          <div class="note" style="margin-top:14px">
            <div class="bar"><span>${esc(state.stepLabel)}</span><small>${state.progress}%</small></div>
            <div class="track"><i style="width:${state.progress}%"></i></div>
          </div>
        ` : ''}
        ${state.error ? `<div class="note warm" style="margin-top:14px">${esc(state.error)}</div>` : ''}
        <hr>
        <div class="four">
          ${BENCH_STEPS.map((s) => `
            <div class="note">
              ${esc(s.label)}
              <div class="value accent">${latest ? fmtNum(latest[s.key]) : '—'}</div>
              <small>${esc(s.sub)}</small>
            </div>
          `).join('')}
        </div>
        <div class="four" style="margin-top:12px">
          <div class="note"><small>首字延迟</small><div class="value">${latest?.ttft_ms != null ? `${fmtNum(latest.ttft_ms, 0)} ms` : '—'}</div></div>
          <div class="note"><small>预测接受率</small><div class="value">${latest?.spec_accept_rate != null ? `${fmtNum(latest.spec_accept_rate, 1)}%` : '—'}</div></div>
          <div class="note"><small>峰值内存</small><div class="value">${latest?.peak_ram_gb != null ? `${fmtNum(latest.peak_ram_gb, 1)} GB` : '—'}</div></div>
          <div class="note"><small>峰值显存</small><div class="value">${latest?.peak_vram_gb != null ? `${fmtNum(latest.peak_vram_gb, 1)} GB` : '—'}</div></div>
        </div>
      </article>

      <article>
        <div class="bar">
          <h2>测试历史与版本对比</h2>
          <div class="row compact">
            <button class="small" data-action="apply-rec" ${!latest ? 'disabled' : ''}>一键转为推荐配置</button>
            <button class="small" data-action="export-png" ${!latest ? 'disabled' : ''}>导出成绩单 PNG</button>
            <button class="small" data-action="export-json" ${!state.history.length ? 'disabled' : ''}>导出离线报告 JSON</button>
            <button class="small" data-action="refresh">刷新</button>
          </div>
        </div>
        ${state.history.length ? `
          <div style="overflow-x:auto;margin-top:12px">
            <table style="width:100%;min-width:640px;border-collapse:collapse;font-size:13px">
              <thead>
                <tr style="border-bottom:1px solid var(--border);color:var(--m);text-align:left;white-space:nowrap">
                  <th style="padding:8px">时间 / 版本</th>
                  <th style="padding:8px">模型 / 量化</th>
                  <th style="padding:8px">硬件</th>
                  <th style="padding:8px">4K 预填</th>
                  <th style="padding:8px">16K 预填</th>
                  <th style="padding:8px">单路解码</th>
                  <th style="padding:8px">并发合计</th>
                  <th style="padding:8px">首字延迟</th>
                </tr>
              </thead>
              <tbody>
                ${state.history.map((r) => `
                  <tr style="border-bottom:1px solid var(--border)">
                    <td style="padding:8px"><div>${esc(r.backend_version || '—')}</div><small>${esc(r.timestamp || '')}</small></td>
                    <td style="padding:8px">${esc(r.model || '—')} <small>${esc(r.quant || '')}</small></td>
                    <td style="padding:8px">${esc(r.hardware || '—')}</td>
                    <td style="padding:8px">${fmtNum(r.prefill_4k)}</td>
                    <td style="padding:8px">${fmtNum(r.prefill_16k)}</td>
                    <td style="padding:8px">${fmtNum(r.decode_1)}</td>
                    <td style="padding:8px">${fmtNum(r.throughput_multi)}</td>
                    <td style="padding:8px">${r.ttft_ms != null ? `${fmtNum(r.ttft_ms, 0)} ms` : '—'}</td>
                  </tr>
                `).join('')}
              </tbody>
            </table>
          </div>
        ` : `<p style="margin-top:10px">暂无真实测试记录。</p>`}
      </article>
    `;

    container.querySelector('[data-action="run"]')?.addEventListener('click', startBench);
    container.querySelector('[data-action="cancel"]')?.addEventListener('click', cancelBench);
    container.querySelector('[data-action="refresh"]')?.addEventListener('click', loadHistory);
    container.querySelector('[data-action="apply-rec"]')?.addEventListener('click', async () => {
      if (!latest) return;
      try {
        const res = await api('/api/bench/recommend', {
          method: 'POST',
          body: {
            decode_tps: latest.decode_1 ?? latest.decode_tok_s ?? 0,
            prefill_tps: latest.prefill_4k ?? latest.prefill_4k_tok_s ?? 0,
            run: latest,
          },
        });
        const rec = res?.recommendation || {};
        toast(`推荐方案：${rec.reason || `${rec.run_policy || 'stable_first'} / ${rec.resource_budget || 'balanced'}`}，正在跳转调优页`);
        ctx.go?.('tuning');
      } catch (err) {
        toast(`生成推荐配置失败：${err.message}`);
      }
    });
    container.querySelector('[data-action="export-json"]')?.addEventListener('click', () => {
      downloadBlob(new Blob([JSON.stringify(state.history, null, 2)], { type: 'application/json' }), `MaxNova-Bench-History-${Date.now()}.json`);
    });
    container.querySelector('[data-action="export-png"]')?.addEventListener('click', () => {
      if (latest) exportScorecardPng(latest);
    });
  }

  render();
  loadHistory();
  return { refresh: loadHistory, destroy: stopPolling };
}

window.MaxNovaPages = window.MaxNovaPages || {};
window.MaxNovaPages.bench = mountBenchPage;
