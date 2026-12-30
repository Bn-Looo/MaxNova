/* MaxNova v4.2 — Unified Console Controller (MaxTool × Basalt × Qwenox) */
(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

  const THEMES = [
    { id: "emerald-tactical", name: "翡翠战术", desc: "MaxTool 原生同款", bar: "linear-gradient(90deg,#06241f,#10b981,#0ea5e9)", dark: true },
    { id: "aurora", name: "星海极光", desc: "深海靛蓝流光", bar: "linear-gradient(90deg,#081736,#22d3ee,#3b82f6)", dark: true },
    { id: "obsidian-amber", name: "暗夜黑金", desc: "Basalt 炭黑琥珀", bar: "linear-gradient(90deg,#14171e,#f59e0b,#fb923c)", dark: true },
    { id: "nebula-violet", name: "星云紫曜", desc: "暗紫星云霓光", bar: "linear-gradient(90deg,#17102c,#a855f7,#38bdf8)", dark: true },
    { id: "cyber-crimson", name: "赛博赤刃", desc: "暗夜绯红战术", bar: "linear-gradient(90deg,#1c0f16,#f43f5e,#fb923c)", dark: true },
    { id: "frost-light", name: "浅色冰霜", desc: "明亮磨砂珍珠", bar: "linear-gradient(90deg,#e2edf0,#059669,#0284c7)", dark: false },
  ];

  const CTX_CHOICES_EGPU = [
    { val: 65536, label: "64K", note: "轻量高速" },
    { val: 131072, label: "128K", note: "长文代码" },
    { val: 262144, label: "256K", note: "旗舰均衡·推荐" },
    { val: 393216, label: "384K", note: "超长项目" },
    { val: 524288, label: "512K", note: "巨量文档" },
    { val: 786432, label: "768K", note: "超长文" },
    { val: 1048576, label: "1M", note: "35B 模型上限" },
  ];
  const CTX_CHOICES_IGPU = [
    { val: 8192, label: "8K", note: "极速省内存" },
    { val: 22048, label: "22K", note: "便携默认" },
    { val: 32768, label: "32K", note: "日常" },
    ...CTX_CHOICES_EGPU,
  ];
  let chatPendingImages = []; // [{ name, dataUrl }]

  const SAMPLING_PRESETS = {
    greedy: { max_tokens: 16384, temperature: 0.0, top_p: 1.0, top_k: 0, min_p: 0.0, repetition_penalty: 1.0, frequency_penalty: 0.0, presence_penalty: 0.0, penalty_last_n: 64 },
    balanced: { max_tokens: 16384, temperature: 0.7, top_p: 0.95, top_k: 20, min_p: 0.0, repetition_penalty: 1.0, frequency_penalty: 0.0, presence_penalty: 0.0, penalty_last_n: 64 },
    code: { max_tokens: 16384, temperature: 0.6, top_p: 0.95, top_k: 20, min_p: 0.0, repetition_penalty: 1.0, frequency_penalty: 0.0, presence_penalty: 0.0, penalty_last_n: 64 },
    creative: { max_tokens: 16384, temperature: 1.0, top_p: 0.95, top_k: 20, min_p: 0.0, repetition_penalty: 1.0, frequency_penalty: 0.0, presence_penalty: 0.0, penalty_last_n: 64 },
  };

  const state = {
    status: null,
    telemetry: null,
    profiles: [],
    activeProfileId: "",
    editingProfileId: "",
    draft: null,
    draftDirty: false,
    models: [],
    selectedModalModel: "",
    app: {
      auto_stop_minutes: 0,
      open_webui_on_start: false,
      close_behavior: "ask",
      start_engine_on_launch: false,
      appearance: { theme: "emerald-tactical", card_style: "capsule", card_opacity: 72, bg_mood: "tactical-glow", zoom: 100 },
    },
    logSource: "all",
    agentTab: "dsh",
    dualGpuDraftMode: "egpu",
    convs: [],
    activeConvId: "",
    chatAbort: null,
    chatRequestId: "",
    chatBusy: false,
    benchBusy: false,
  };
  const S = window.MaxNovaStream;
  let chatScroller = null;

  // ==================== HELPERS ====================
  let toastTimer = null;
  let toastClearTimer = null;
  function showToast(msg) {
    const el = $("toast");
    if (!el) return;
    el.textContent = msg;
    el.classList.add("show");
    clearTimeout(toastTimer);
    clearTimeout(toastClearTimer);
    toastTimer = setTimeout(() => {
      el.classList.remove("show");
      toastClearTimer = setTimeout(() => {
        if (!el.classList.contains("show")) el.textContent = "";
      }, 250);
    }, 2600);
  }

  async function apiGet(url) {
    const r = await fetch(url, { cache: "no-store", signal: AbortSignal.timeout(6000) });
    const data = await r.json();
    if (!r.ok) throw new Error(data.error || `HTTP ${r.status}`);
    return data;
  }

  async function apiPost(url, body = {}) {
    const r = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const data = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(data.error || `HTTP ${r.status}`);
    return data;
  }

  function fmtCtx(n) {
    const v = Number(n || 0);
    if (v >= 1048576) return (v / 1048576).toFixed(0) + "M";
    if (v >= 1024) return Math.round(v / 1024) + "K";
    return String(v);
  }

  function fmtNum(v, digits = 1) {
    const n = Number(v);
    return Number.isFinite(n) ? n.toFixed(digits) : "—";
  }

  function escHtml(s) {
    return String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  async function copyText(txt, okMsg = "已复制到剪贴板") {
    try {
      await navigator.clipboard.writeText(txt);
      showToast(okMsg);
    } catch {
      const ta = document.createElement("textarea");
      ta.value = txt;
      document.body.appendChild(ta);
      ta.select();
      document.execCommand("copy");
      ta.remove();
      showToast(okMsg);
    }
  }

  // ==================== DIALOG HELPERS (Modern Web Guidance) ====================
  function setupDialogs() {
    // Fallback light dismiss when <dialog closedby="any"> is unsupported
    if (!("closedBy" in HTMLDialogElement.prototype)) {
      const outside = (e, dlg) => {
        const r = dlg.getBoundingClientRect();
        return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
      };
      for (const dlg of $$('dialog[closedby="any"]')) {
        let downOut = false;
        dlg.addEventListener("pointerdown", (e) => { downOut = outside(e, dlg); });
        dlg.addEventListener("pointerup", (e) => { if (downOut && outside(e, dlg)) dlg.close(); });
      }
    }
    for (const dlg of $$("dialog")) {
      dlg.addEventListener("close", () => { dlg.returnValue = ""; });
    }
    for (const btn of $$("[data-close-dlg]")) {
      btn.addEventListener("click", () => {
        const dlg = btn.closest("dialog");
        if (dlg && dlg.open) dlg.close();
      });
    }
  }

  // ==================== APPEARANCE (MaxTool Style) ====================
  function applyAppearance(ap, saveToServer = false) {
    const cur = { ...state.app.appearance, ...(ap || {}) };
    state.app.appearance = cur;
    const root = document.documentElement;
    root.setAttribute("data-theme", cur.theme || "emerald-tactical");
    root.setAttribute("data-card-style", cur.card_style || "capsule");
    const alpha = Math.max(0.48, Math.min(0.95, Number(cur.card_opacity || 72) / 100));
    root.style.setProperty("--card-alpha", alpha.toFixed(2));
    root.style.setProperty("--sub-alpha", Math.max(0.32, alpha - 0.16).toFixed(2));
    document.body.setAttribute("data-bg-mood", cur.bg_mood || "tactical-glow");
    const z = Math.max(80, Math.min(130, Number(cur.zoom || 100)));
    document.body.style.zoom = (z / 100).toString();
    if ($("footZoom")) $("footZoom").textContent = `${z}%`;
    if ($("valOpacity")) $("valOpacity").textContent = `${cur.card_opacity || 72}%`;
    if ($("rngOpacity")) $("rngOpacity").value = String(cur.card_opacity || 72);

    const tObj = THEMES.find((x) => x.id === cur.theme) || THEMES[0];
    try {
      window.chrome?.webview?.postMessage({ type: "theme", dark: tObj.dark, theme: tObj.id });
    } catch {}

    syncAppearanceModalUI();
    redrawAllCharts();

    if (saveToServer) {
      apiPost("/api/preferences", { appearance: cur }).catch(() => {});
    }
  }

  function buildAppearanceModal() {
    const grid = $("themeGrid");
    if (!grid) return;
    grid.innerHTML = THEMES.map((t) => `
      <button type="button" class="theme-swatch" data-pick-theme="${t.id}">
        <div class="swatch-bar" style="background:${t.bar}"></div>
        <div class="swatch-name">${escHtml(t.name)}</div>
        <div class="swatch-desc">${escHtml(t.desc)}</div>
      </button>
    `).join("");

    grid.addEventListener("click", (e) => {
      const btn = e.target.closest("[data-pick-theme]");
      if (!btn) return;
      applyAppearance({ theme: btn.dataset.pickTheme }, true);
    });

    $("cardStylePills")?.addEventListener("click", (e) => {
      const btn = e.target.closest("[data-cstyle]");
      if (!btn) return;
      applyAppearance({ card_style: btn.dataset.cstyle }, true);
    });

    $("bgMoodPills")?.addEventListener("click", (e) => {
      const btn = e.target.closest("[data-mood]");
      if (!btn) return;
      applyAppearance({ bg_mood: btn.dataset.mood }, true);
    });

    $("rngOpacity")?.addEventListener("input", (e) => {
      applyAppearance({ card_opacity: Number(e.target.value) }, false);
    });
    $("rngOpacity")?.addEventListener("change", (e) => {
      applyAppearance({ card_opacity: Number(e.target.value) }, true);
    });

    $("btnResetAppearance")?.addEventListener("click", () => {
      applyAppearance({ theme: "emerald-tactical", card_style: "capsule", card_opacity: 72, bg_mood: "tactical-glow", zoom: 100 }, true);
      showToast("已恢复 MaxTool 默认翡翠战术风格");
    });

    $("btnZoomOut")?.addEventListener("click", () => applyAppearance({ zoom: Math.max(85, (state.app.appearance.zoom || 100) - 5) }, true));
    $("btnZoomIn")?.addEventListener("click", () => applyAppearance({ zoom: Math.min(120, (state.app.appearance.zoom || 100) + 5) }, true));
    $("btnZoomReset")?.addEventListener("click", () => applyAppearance({ zoom: 100 }, true));
  }

  function syncAppearanceModalUI() {
    const ap = state.app.appearance;
    for (const el of $$("[data-pick-theme]")) el.classList.toggle("active", el.dataset.pickTheme === ap.theme);
    for (const el of $$("[data-cstyle]")) el.classList.toggle("active", el.dataset.cstyle === ap.card_style);
    for (const el of $$("[data-mood]")) el.classList.toggle("active", el.dataset.mood === ap.bg_mood);
  }

  // ==================== HiDPI GLOW SPARKLINE RENDERER ====================
  function drawSparkline(canvas, values, opts = {}) {
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    if (rect.width < 10 || rect.height < 8) return;
    const dpr = window.devicePixelRatio || 1;
    const w = Math.round(rect.width * dpr);
    const h = Math.round(rect.height * dpr);
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, w, h);

    const cs = getComputedStyle(document.documentElement);
    const stroke = opts.stroke || cs.getPropertyValue("--chart-dec").trim() || "#10b981";
    const fill = opts.fill || cs.getPropertyValue("--chart-dec-fill").trim() || "rgba(16,185,129,0.2)";
    const gridCol = cs.getPropertyValue("--border-subtle").trim() || "rgba(148,163,184,0.12)";
    const txtCol = cs.getPropertyValue("--text-3").trim() || "#638282";

    const padTop = opts.mini ? 3 * dpr : 10 * dpr;
    const padBot = opts.mini ? 2 * dpr : 8 * dpr;
    const padX = opts.mini ? 2 * dpr : 4 * dpr;
    const plotW = w - padX * 2;
    const plotH = Math.max(4, h - padTop - padBot);

    if (!opts.mini) {
      ctx.strokeStyle = gridCol;
      ctx.lineWidth = 1 * dpr;
      ctx.setLineDash([3 * dpr, 4 * dpr]);
      for (const frac of [0.25, 0.5, 0.75, 1.0]) {
        const y = padTop + plotH * frac;
        ctx.beginPath();
        ctx.moveTo(padX, y);
        ctx.lineTo(w - padX, y);
        ctx.stroke();
      }
      ctx.setLineDash([]);
    }

    const pts = (values && values.length >= 2) ? values : [0, 0];
    const dataMax = Math.max(...pts, 0);
    const maxRaw = Math.max(dataMax, opts.minCeiling || 1);
    const ceilVal = opts.fixedMax ? opts.fixedMax : Math.ceil(maxRaw * 1.15);

    const coords = pts.map((v, i) => {
      const x = padX + (pts.length > 1 ? (i / (pts.length - 1)) * plotW : plotW);
      const ratio = Math.max(0, Math.min(1, v / Math.max(ceilVal, 1e-6)));
      const y = padTop + plotH * (1 - ratio);
      return [x, y];
    });

    // Translucent area fill
    const grad = ctx.createLinearGradient(0, padTop, 0, padTop + plotH);
    grad.addColorStop(0, fill);
    grad.addColorStop(1, "rgba(0,0,0,0)");
    ctx.beginPath();
    ctx.moveTo(coords[0][0], padTop + plotH);
    for (const [x, y] of coords) ctx.lineTo(x, y);
    ctx.lineTo(coords[coords.length - 1][0], padTop + plotH);
    ctx.closePath();
    ctx.fillStyle = grad;
    ctx.fill();

    // Glowing line
    ctx.beginPath();
    coords.forEach(([x, y], i) => (i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y)));
    ctx.strokeStyle = stroke;
    ctx.lineWidth = (opts.mini ? 1.5 : 2.2) * dpr;
    ctx.lineJoin = "round";
    ctx.lineCap = "round";
    if (!opts.mini) {
      ctx.shadowColor = stroke;
      ctx.shadowBlur = 7 * dpr;
    }
    ctx.stroke();
    ctx.shadowBlur = 0;

    // Last point glowing dot
    const last = coords[coords.length - 1];
    if (!opts.mini && pts[pts.length - 1] > 0) {
      ctx.beginPath();
      ctx.arc(last[0], last[1], 3.2 * dpr, 0, Math.PI * 2);
      ctx.fillStyle = stroke;
      ctx.fill();
    }

    if (!opts.mini) {
      ctx.fillStyle = txtCol;
      ctx.font = `${10.5 * dpr}px Consolas, monospace`;
      ctx.textAlign = "right";
      const lblVal = dataMax > 0
        ? (dataMax >= 1000 ? String(Math.round(dataMax)) : fmtNum(dataMax, 1))
        : "0";
      ctx.fillText(`峰 ${lblVal}`, w - padX - 2 * dpr, padTop + 10 * dpr);
    }
  }

  function redrawAllCharts() {
    const ser = state.telemetry?.series || [];
    const ar = state.telemetry?.active_request || state.status?.active_request || {};
    const cs = getComputedStyle(document.documentElement);
    const decCol = cs.getPropertyValue("--chart-dec").trim();
    const decFill = cs.getPropertyValue("--chart-dec-fill").trim();
    const ppCol = cs.getPropertyValue("--chart-pp").trim();
    const ppFill = cs.getPropertyValue("--chart-pp-fill").trim();
    const warnCol = cs.getPropertyValue("--warn").trim() || "#fbbf24";

    const decVals = ser.map((p) => p.dec_tps || 0);
    const ppVals = ser.map((p) => p.pp_tps || 0);
    if (ar.active && ar.phase === "decode" && ar.live_tg_tok_s > 0 && decVals.length) {
      decVals[decVals.length - 1] = ar.live_tg_tok_s;
    }
    if (ar.active && ar.phase === "prefill" && ar.prefill_tok_s > 0 && ppVals.length) {
      ppVals[ppVals.length - 1] = ar.prefill_tok_s;
    }

    drawSparkline($("cvDecode"), decVals, { stroke: decCol, fill: decFill, minCeiling: 60 });
    drawSparkline($("cvPrefill"), ppVals, { stroke: ppCol, fill: ppFill, minCeiling: 800 });
    drawSparkline($("spCpu"), ser.map((p) => p.cpu || 0), { mini: true, stroke: decCol, fill: decFill, fixedMax: 100 });
    drawSparkline($("spTemp"), ser.map((p) => p.temp || 0), { mini: true, stroke: warnCol, fill: "rgba(251,191,36,0.16)", fixedMax: 95 });
    drawSparkline($("spGpu"), ser.map((p) => p.gpu || 0), { mini: true, stroke: ppCol, fill: ppFill, fixedMax: 100 });
    drawSparkline($("spPwr"), ser.map((p) => p.power || 0), { mini: true, stroke: warnCol, fill: "rgba(251,191,36,0.16)", fixedMax: 145 });
  }

  // ==================== VIEW SWITCHING ====================
  function switchView(name) {
    for (const b of $$(".nav-btn")) b.classList.toggle("active", b.dataset.view === name);
    for (const v of $$(".view")) v.classList.toggle("active", v.id === `view-${name}`);
    if (name === "dashboard") requestAnimationFrame(redrawAllCharts);
    if (name === "history") refreshHistory();
    if (name === "profiles") {
      renderProfileList();
      if (state.draft && !state.draftDirty) fillProfileEditor(state.draft);
    }
  }

  function switchSubtab(name) {
    for (const b of $$(".subtab-btn")) b.classList.toggle("active", b.dataset.subtab === name);
    for (const p of $$(".subtab-pane")) p.classList.toggle("active", p.id === `subtab-${name}`);
    if (name === "logs") refreshLogs();
  }

  // ==================== STATUS & TELEMETRY SYNC ====================
  function renderStatusAndTelemetry() {
    const st = state.status;
    const hw = state.telemetry;
    if (!st) return;

    const svc = st.service_state || "stopped";
    const pill = $("topStatePill");
    if (pill) {
      pill.className = `state-pill ${svc}`;
      $("topStateText").textContent =
        svc === "running" ? "运行中" :
        svc === "loading" ? "加载中…" : "已停止";
    }
    $("topEngineVer").textContent = String(st.version || "MaxNova v4.2").replace(/^MaxNova\s+/i, "") || "v4.2";
    const egShort = (function () {
      const raw = String(st.egpu_name || state.telemetry?.egpu?.name || "").trim();
      if (!raw) return "独显";
      const m = raw.match(/RTX\s*\d{4}(?:\s*Ti|\s*SUPER)?/i);
      return m ? m[0].replace(/\s+/g, " ") : raw.replace(/^NVIDIA\s+(GeForce\s+)?/i, "").replace(/\s+Laptop\s+GPU$/i, "").trim();
    })();
    const igShort = (function () {
      const raw = String(st.igpu_name || state.telemetry?.igpu?.name || "").trim();
      if (!raw) return "AMD 核显";
      const m = raw.match(/Radeon(?:\(TM\))?\s*(\d{3,4}M?S?)/i);
      return m ? `Radeon ${m[1]}` : raw.replace(/\s*\(gfx\d+\).*$/i, "").replace(/^AMD\s+/i, "").trim();
    })();
    if ($("lblEgpuTemp")) $("lblEgpuTemp").textContent = `${egShort} 温度`;
    if ($("lblEgpuUtil")) $("lblEgpuUtil").textContent = `${egShort} 占用`;
    if ($("lblEgpuVram")) $("lblEgpuVram").textContent = `${egShort} 显存`;
    if ($("lblEgpuPwr")) $("lblEgpuPwr").textContent = `${egShort} 功耗`;
    if ($("archDescEgpu")) $("archDescEgpu").textContent = `${egShort} 主算 + ${igShort} 协算 · 35B 最高 1M · 支持全量采样与投机草稿`;
    if ($("archDescIgpu")) $("archDescIgpu").textContent = `${igShort} 统一内存运行（插 RTX 50 系显卡坞可双卡合体）· 免缓存极速预填`;
    const modeLabelText = st.backend_label || (st.mode === "dual_gguf" ? `${egShort} + ${igShort} 双卡合体 (.gguf)` : (st.mode === "egpu" ? `${egShort} + ${igShort}` : igShort));
    $("footEngine").textContent = modeLabelText;
    const vb = $("topVisionBadge");
    if (vb && st.vision) {
      const vReady = Boolean(st.vision.available || st.vision.basalt_native_enc || st.vision.hip_vision_daemon_available || st.vision.basalt_vision_available);
      const vPx = st.vision.vision_max_px || 768;
      const vKind = st.vision.basalt_native_enc ? "Basalt 原生"
        : (st.vision.hip_vision_daemon_available ? "HIP 视觉" : "mmproj");
      vb.className = `v4-badge ${vReady ? "ready" : ""}`;
      vb.textContent = vReady ? `${vKind} ${vPx}px` : "视觉未就绪";
    }
    const qb = $("topQueueBadge");
    if (qb && st.scheduler) {
      qb.textContent = `并发 ${st.scheduler.active_count || 0} / 排队 ${st.scheduler.queued_count || 0}`;
    }
    const kvLbl = $("kvCacheSizeLabel");
    if (kvLbl && st.kv_cache) {
      kvLbl.textContent = `${st.kv_cache.size_mb ?? 0} MB`;
    }
    const warnBar = $("diskCacheWarnBar");
    if (warnBar) {
      const dw = st.disk_cache_warning;
      if (dw && dw.active) {
        warnBar.style.display = "flex";
        const sug = Number(dw.suggested_mib || 4096);
        if ($("diskCacheWarnText")) {
          $("diskCacheWarnText").textContent = `⚠ 磁盘会话缓存不足（当前 ${dw.current_mib || 1024} MiB），建议扩容至 ${sug} MiB`;
        }
        const btnExp = $("btnExpandDiskCache");
        if (btnExp) {
          btnExp.dataset.mib = String(sug);
          btnExp.textContent = `一键扩容至 ${sug} MiB`;
        }
      } else {
        warnBar.style.display = "none";
      }
    }

    // Dashboard Hero
    const modelBase = (st.model_name || "未加载模型").replace(/\.(basalt|gguf)$/i, "");
    $("dashModelName").textContent = modelBase;
    $("dashModeBadge").textContent = modeLabelText;
    const pending = st.running_ctx && (st.running_ctx !== st.configured_ctx ||
      st.running_profile_id !== st.active_profile_id);
    $("dashProfileLabel").textContent = "方案：" + profileTitle(st.running_profile_name || st.active_profile_name || "默认", st.max_ctx)
      + (pending ? " · 已保存 " + fmtCtx(st.configured_ctx) + "，待重启" : "");
    const ramAdvisory = st.memory_advisory ? ` · ${st.memory_advisory}` : "";
    $("dashEngineSub").textContent = (st.mode === "egpu"
      ? `原生分词 · KV ${st.config?.egpu_kv_format || "nvfp4"} · 显存保护 ≥${st.config?.egpu_vram_reserve_mib ?? 512} MiB`
      : (st.mode === "dual_gguf"
        ? `${egShort} + ${igShort} 双卡协同 · 显存保护 ≥1536 MiB · 分块 ${st.prefill_chunk || 4096}`
        : `${igShort} 独立运行 · 分块 ${st.prefill_chunk || 4096}`)) + ramAdvisory;
    $("dashCtxVal").textContent = fmtCtx(st.max_ctx);
    $("chatModelTitle").textContent = modelBase;
    $("chatCtxTag").textContent = `CTX ${fmtCtx(st.max_ctx)}`;
    syncModeOnlySamplingControls();

    // Auto-stop pill
    const autoMins = Number(st.app?.auto_stop_minutes || 0);
    $("btnAutoStop").textContent = autoMins > 0 ? `空闲自动停止：${autoMins} 分` : "空闲自动停止：关";

    // Main Start/Stop button
    const btnSvc = $("btnToggleService");
    if (btnSvc) {
      if (svc === "running") {
        btnSvc.textContent = "■ 停止服务";
        btnSvc.className = "btn btn-danger golden-btn";
        btnSvc.disabled = false;
      } else if (svc === "loading") {
        btnSvc.textContent = "■ 取消加载";
        btnSvc.className = "btn btn-danger golden-btn";
        btnSvc.disabled = false;
      } else {
        btnSvc.textContent = "▶ 启动服务";
        btnSvc.className = "btn btn-primary golden-btn";
        btnSvc.disabled = false;
      }
    }

    // Live Decode / Prefill Hero Values (synchronized real-time peaks & current-turn breakdown)
    const ar = (hw && hw.active_request) || st.active_request || {};
    const lt = (hw && hw.last_timings) || st.last_timings || {};
    const tot = (hw && hw.session_totals) || st.session_totals || {};

    const decDisp = svc === "stopped" ? null
      : (ar.active && ar.phase === "decode" && ar.live_tg_tok_s > 0
        ? ar.live_tg_tok_s
        : (lt.decode_tok_s > 0 ? lt.decode_tok_s : null));
    const ppDisp = svc === "stopped" ? null
      : (ar.active && ar.prefill_tok_s > 0
        ? ar.prefill_tok_s
        : (lt.prefill_tok_s > 0 ? lt.prefill_tok_s : null));

    const livePeakTG = Math.max(
      Number(tot.peak_tg_tok_s || 0),
      Number(ar.live_peak_tg || 0),
      Number(decDisp || 0),
      Number(lt.decode_tok_s || 0)
    );
    const livePeakPP = Math.max(
      Number(tot.peak_pp_tok_s || 0),
      Number(ar.live_peak_pp || 0),
      Number(ppDisp || 0),
      Number(lt.prefill_tok_s || 0)
    );

    $("bigDecVal").innerHTML = `${decDisp !== null ? fmtNum(decDisp, 1) : "—"}<span class="chart-unit">t/s</span>`;
    const draftStats = svc === "stopped" ? { label: "" } : S.draftStatsFromTimings(lt);
    const execModeLbl = svc === "stopped" ? "" : S.resolveExecModeLabel(lt, st.mode, modeLabelText, st.spec_mode);
    if (svc === "stopped") {
      $("bigDecMeta").textContent = "MTP — · 峰值 —";
    } else if (ar.active && ar.phase === "prefill") {
      $("bigDecMeta").textContent = `${execModeLbl} · 等待首字… · 峰值 ${livePeakTG > 0 ? fmtNum(livePeakTG, 1) : "—"}`;
    } else if (ar.active && ar.phase === "decode") {
      $("bigDecMeta").textContent = `${execModeLbl} · 本轮已吐 ${ar.emitted_tokens || 0} tok · 峰值 ${livePeakTG > 0 ? fmtNum(livePeakTG, 1) : "—"}`;
    } else {
      $("bigDecMeta").textContent = `${execModeLbl}${draftStats.label ? " · " + draftStats.label : ""} · 峰值 ${livePeakTG > 0 ? fmtNum(livePeakTG, 1) : "—"}`;
    }

    $("bigPpVal").innerHTML = `${ppDisp !== null ? fmtNum(ppDisp, 1) : "—"}<span class="chart-unit">t/s</span>`;
    if (svc === "stopped") {
      $("bigPpMeta").textContent = "KV 复用 — · 首字 —";
    } else if (ar.active) {
      const arPrompt = Number(ar.prompt_tokens || 0);
      const arReused = Number(ar.reused_tokens || 0);
      const arNew = Math.max(0, arPrompt - arReused);
      const kvLiveStr = arReused > 0
        ? `命中 ${arReused} + 预填 ${arNew} (${ar.kv_hit_pct ?? 0}%)`
        : `冷读预填 ${arNew} tok`;
      const ttftLiveStr = (ar.ttft_ms != null && ar.ttft_ms > 0)
        ? `${Math.round(ar.ttft_ms)} ms`
        : "测算中…";
      $("bigPpMeta").textContent = `${kvLiveStr} · 首字 ${ttftLiveStr} · 峰值 ${livePeakPP > 0 ? fmtNum(livePeakPP, 0) : "—"}`;
    } else {
      const kvStr = lt.kv_hit_pct != null ? S.kvBreakdownFromTimings(lt).label : "—";
      const ttftStr = lt.ttft_model_ms != null ? Math.round(lt.ttft_model_ms) + " ms" : "—";
      $("bigPpMeta").textContent = `${kvStr} · 首字 ${ttftStr} · 峰值 ${livePeakPP > 0 ? fmtNum(livePeakPP, 0) : "—"}`;
    }

    // Ticker line
    const tickerEl = $("liveTickerLeft");
    if (st.loading_error) {
      const fullErr = String(st.loading_error).replace(/\s+/g, " ").trim();
      const shortErr = fullErr.length > 120 ? fullErr.slice(0, 120) + "…（详见右上角「日志」）" : fullErr;
      tickerEl.textContent = `⚠ 启动异常：${shortErr}`;
      tickerEl.title = fullErr;
    } else if (ar.active) {
      tickerEl.title = "";
      tickerEl.textContent = ar.phase === "prefill"
        ? `⚡ 正在预填：${ar.prefill_read || 0} / ${ar.prefill_total || ar.prompt_tokens || 0} tok（KV 复用 ${ar.reused_tokens || 0}）`
        : `⚡ 正在解码：已输出 ${ar.emitted_tokens || 0} tok · 实时 ${fmtNum(ar.live_tg_tok_s, 1)} t/s`;
    } else if (svc === "running") {
      tickerEl.title = "";
      tickerEl.textContent = `● 运行中 · 127.0.0.1:${st.port || location.port} 已监听 · 空闲 ${st.idle_seconds || 0}s`;
    } else if (svc === "loading") {
      tickerEl.title = "";
      tickerEl.textContent = "⏳ 正在加载模型与推理后端（约 15–30 秒，加载权重并捕获计算图）…";
    } else {
      tickerEl.title = "";
      tickerEl.textContent = "○ 已停止 · 显存与内存已释放 · 点击「启动服务」随时加载";
    }

    // 4x2 Hardware Telemetry Cards
    if (hw) {
      const cpu = hw.cpu || {};
      const ram = hw.ram || {};
      const eg = hw.egpu || {};
      const ig = hw.igpu || {};

      $("mCpuCores").textContent = cpu.cores ? `${cpu.cores} 线程` : "—";
      $("mCpuVal").textContent = cpu.util_pct != null ? `${cpu.util_pct}%` : "—";

      if (ram.ram_ok) {
        $("mRamVal").textContent = `${ram.used_gb} / ${ram.total_gb} G`;
        $("mRamPct").textContent = `余 ${ram.free_gb}G`;
        $("barRam").style.width = `${Math.min(100, ram.load_pct || 0)}%`;
      }

      $("mTempVal").textContent = eg.temp_c != null ? `${Math.round(eg.temp_c)}°C` : "—";

      const ctxUsed = svc === "stopped" ? 0 : (hw.context_used || 0);
      const ctxMax = hw.context_max || st.max_ctx || 262144;
      const ctxPct = ctxMax > 0 ? Math.min(100, (ctxUsed * 100) / ctxMax) : 0;
      $("mCtxVal").textContent = ctxUsed > 0 ? `${ctxUsed.toLocaleString()} / ${fmtCtx(ctxMax)}` : `0 / ${fmtCtx(ctxMax)}`;
      $("mCtxPct").textContent = `${ctxPct.toFixed(1)}%`;
      $("barCtx").style.width = `${ctxPct}%`;

      $("mGpuRole").textContent = st.mode === "egpu" ? "主算卡" : (st.mode === "dual_gguf" ? "尾段协算" : "待机");
      $("mGpuVal").textContent = eg.util_pct != null ? `${eg.util_pct}%` : "—";

      if (eg.vram_total_mib) {
        const usedG = (eg.vram_used_mib / 1024).toFixed(1);
        const totG = (eg.vram_total_mib / 1024).toFixed(1);
        const freeM = eg.vram_free_mib || 0;
        $("mVramVal").textContent = `${usedG} / ${totG} G`;
        $("mVramFree").textContent = `余 ${freeM} MiB`;
        const pct = Math.min(100, (eg.vram_used_mib * 100) / eg.vram_total_mib);
        const bar = $("barVram");
        bar.style.width = `${pct}%`;
        bar.className = "mini-bar-fill" + (freeM < 1024 ? " danger" : (freeM < 1536 ? " warn" : ""));
      }

      $("mPwrVal").textContent = eg.power_w != null ? `${Math.round(eg.power_w)} W` : "—";

      if (svc === "stopped") {
        $("mExpSub").textContent = "已停止";
        $("mExpVal").textContent = "—";
        $("barExp").style.width = "0%";
      } else {
        const hit = lt.expert_hit_pct;
        const valid = Number.isFinite(hit) && hit >= 0 && hit <= 100;
        const pkv = st.paged_kv || {};
        const hasPkv = Number.isFinite(Number(pkv.mounted_pages)) && Number(pkv.mounted_pages) > 0;
        if (!valid && hasPkv) {
          const mp = Number(pkv.mounted_pages);
          const mx = Number(pkv.max_pages || 32);
          const i8 = Number(pkv.int8_pages || 0);
          const km = Number(pkv.kv_mib || 0);
          $("mExpSub").textContent = `分页 KV ${mp}/${mx}页${i8 > 0 ? " (INT8:" + i8 + ")" : ""}`;
          $("mExpVal").textContent = km > 0 ? `${Math.round(km)} MiB` : `${mp} 页`;
          $("barExp").style.width = `${Math.min(100, Math.round((mp * 100) / Math.max(1, mx)))}%`;
        } else {
          $("mExpSub").textContent = st.mode === "dual_gguf" ? "双卡协同" :
            st.mode === "egpu" ? (ig.active ? "核显协算" : "协算待机") : "纯核显 HIP";
          $("mExpVal").textContent = valid ? "热命中 " + hit + "%" : "—";
          $("barExp").style.width = valid ? hit + "%" : "0%";
        }
      }

      redrawAllCharts();
    }
  }

  let polling = false, lastContact = "";
  // Background WebView timers are throttled. Refresh as soon as it is visible.
  window.addEventListener("focus", pollLoop);
  window.addEventListener("pageshow", pollLoop);
  document.addEventListener("visibilitychange", () => {
    if (!document.hidden) pollLoop();
  });
  async function pollLoop() {
    if (polling) return;
    polling = true;
    try {
      const [status, telemetry] = await Promise.allSettled([apiGet("/api/status"), apiGet("/api/telemetry")]);
      if (!status.value?.service_state) {
        state.status = null; state.telemetry = null;
        $("topStatePill").className = "state-pill stopped";
        $("topStateText").textContent = "连接中断";
        $("liveTickerLeft").textContent = "连接中断 · 自动重试中" + (lastContact ? " · 上次更新 " + lastContact : "");
        $("btnToggleService").disabled = true;
        $("btnToggleService").textContent = "等待连接";
        $("topVisionBadge").textContent = "视觉: —";
        $("topQueueBadge").textContent = "队列 —";
        document.body.classList.add("status-offline", "no-telemetry");
        return;
      }
      state.status = status.value;
      state.telemetry = telemetry.value || {};
      lastContact = new Date().toLocaleTimeString();
      document.body.classList.remove("status-offline");
      document.body.classList.toggle("no-telemetry", !telemetry.value);
      renderStatusAndTelemetry();
      if (!telemetry.value) $("liveTickerLeft").textContent += " · 监控数据暂不可用";
      updateMemoryBudget();
    } finally { polling = false; }
  }

  // ==================== PROFILES & TUNING (Qwenox × Basalt) ====================
  async function loadProfilesAndPrefs() {
    const data = await apiGet("/api/profiles");
    state.profiles = data.profiles || [];
    state.contextCeiling = data.context_ceiling;
    state.modelContexts = data.model_contexts || {};
    state.activeProfileId = data.active_profile_id || (state.profiles[0]?.id || "");
    if (data.app) {
      state.app = { ...state.app, ...data.app, appearance: { ...state.app.appearance, ...(data.app.appearance || {}) } };
      applyAppearance(state.app.appearance, false);
      syncLocalPrefsUI();
    }
    if (state.draftDirty) { renderProfileList(); return; }
    if (!state.editingProfileId || !state.profiles.some((p) => p.id === state.editingProfileId)) {
      state.editingProfileId = state.activeProfileId;
    }
    const target = state.profiles.find((p) => p.id === state.editingProfileId) || state.profiles[0];
    if (target) {
      state.draft = structuredClone(target);
      state.draftDirty = false;
      renderProfileList();
      fillProfileEditor(state.draft);
    } else checkDraftModelExists();
  }

  async function loadModels() {
    try {
      const data = await apiGet("/api/models");
      state.models = data.models || [];
      populateModelSelect();
    } catch {}
  }

  function shortEgpuLabel() {
    const raw = String(state.status?.egpu_name || state.telemetry?.egpu?.name || "").trim();
    if (!raw) return "独显";
    const m = raw.match(/RTX\s*\d{4}(?:\s*Ti|\s*SUPER)?/i);
    return m ? m[0].replace(/\s+/g, " ") : raw.replace(/^NVIDIA\s+(GeForce\s+)?/i, "").replace(/\s+Laptop\s+GPU$/i, "").trim();
  }

  function shortIgpuLabel() {
    const raw = String(state.status?.igpu_name || state.telemetry?.igpu?.name || "").trim();
    if (!raw) return "AMD 核显";
    const m = raw.match(/Radeon(?:\(TM\))?\s*(\d{3,4}M?S?)/i);
    return m ? `Radeon ${m[1]}` : raw.replace(/\s*\(gfx\d+\).*$/i, "").replace(/^AMD\s+/i, "").trim();
  }

  function populateModelSelect() {
    const sel = $("pfModelSelect");
    if (!sel) return;
    const mode = state.draft?.mode || "egpu";
    const basaltOnly = state.models.filter((m) => m.path.toLowerCase().endsWith(".basalt"));
    const list = (mode === "egpu" && basaltOnly.length > 0) ? basaltOnly : state.models;
    sel.innerHTML = `<option value="">-- 从已扫描本地模型中快速选择 --</option>` + list.map((m) => {
      const sz = m.size_gb ? `${m.size_gb} GB` : "";
      const lp = m.path.toLowerCase();
      const tag = lp.endsWith(".basalt") ? "[.basalt]" : (lp.endsWith(".hgn") ? "[.hgn]" : "[.gguf]");
      return `<option value="${escHtml(m.path)}">${escHtml(tag + " " + m.name + (sz ? " · " + sz : ""))}</option>`;
    }).join("");
    if (state.draft?.model_path) sel.value = state.draft.model_path;
  }

  function renderProfileList() {
    const box = $("profileList");
    if (!box) return;
    const egLbl = shortEgpuLabel();
    const igLbl = shortIgpuLabel();
    box.innerHTML = state.profiles.map((p) => {
      const isSel = p.id === state.editingProfileId;
      const isAct = p.id === state.activeProfileId;
      const fmtTag = (p.model_path || "").toLowerCase().endsWith(".hgn") ? "HGN" : "GGUF";
      const modeLabel = p.mode === "egpu"
        ? `${egLbl} + ${igLbl} · ${fmtCtx(p.egpu_max_ctx)} · ${p.egpu_kv_format}`
        : (p.dual_gguf && p.dual_gguf !== "igpu"
          ? `双卡/自动 ${fmtTag} · ${fmtCtx(p.igpu_max_ctx)}`
          : `${igLbl} · ${fmtTag} · ${fmtCtx(p.igpu_max_ctx)}`);
      const fname = (p.model_path || "").split(/[\\/]/).pop() || "未指定模型";
      return `
        <button type="button" class="prof-item ${isSel ? "selected" : ""}" data-pid="${escHtml(p.id)}">
          <div class="prof-name-row">
            <span class="prof-name">${escHtml(profileTitle(p.name, p.mode === "egpu" ? p.egpu_max_ctx : p.igpu_max_ctx))}</span>
            ${isAct ? '<span class="prof-active-badge">当前</span>' : ""}
          </div>
          <div class="prof-meta">${escHtml(modeLabel)}</div>
          <div class="prof-file mono">${escHtml(fname)}</div>
        </button>
      `;
    }).join("");
  }

  function windowLimit(mode, path) {
    const legacy = mode === "egpu" ? 786432 : 262144;
    return Math.min(state.modelContexts?.[path] || legacy, state.contextCeiling || legacy);
  }

  function profileTitle(name, ctx) {
    const match = /^(均衡|超长文) (?:[0-9]+[KM])$/.exec(name || "");
    return match && ctx ? match[1] + " " + fmtCtx(ctx) : name;
  }

  function renderCtxPills(mode, curVal) {
    const box = $("pfCtxPills");
    if (!box) return;
    const limit = windowLimit(mode, state.draft?.model_path);
    const list = (mode === "egpu" ? CTX_CHOICES_EGPU : CTX_CHOICES_IGPU).filter(c => c.val <= limit);
    const igpu = mode !== "egpu";
    if (igpu) {
      const select = $("pfIgpuCtxPreset");
      $("pfIgpuCtx").max = String(limit);
      for (const option of select.options) option.disabled = Number(option.value) > limit;
      select.value = Array.from(select.options).some(o => Number(o.value) === curVal) ? String(curVal) : "";
      if (select.selectedIndex < 0) select.value = "";
    }
    const native = state.modelContexts?.[state.draft?.model_path];
    const running = state.status?.running_ctx;
    $("pfCtxHint").textContent = (native ? "模型上限 " + fmtCtx(native) : "模型上限待核对") +
      " · 可配置 " + fmtCtx(limit) + (running ? " · 当前运行 " + fmtCtx(running) : "") +
      (curVal >= 524288 ? " · 1M 上下文需 64G+ 统一内存（本机 128G 已实测 1M 三针 3/3）" : "");
    box.innerHTML = list.map((c) => `
      <button type="button" class="pill-opt ${Number(curVal) === c.val ? "active" : ""}" data-pctx="${c.val}">${c.label}</button>
    `).join("");
    $("pfCtxReadout").textContent = `${Number(curVal || 0).toLocaleString()} tokens (${fmtCtx(curVal)})`;
  }

  function fillProfileEditor(p) {
    if (!p) return;
    $("editingProfileLabel").textContent = `正在编辑：${p.name}`;
    $("pfName").value = profileTitle(p.name, p.mode === "egpu" ? p.egpu_max_ctx : p.igpu_max_ctx) || "";
    $("editingProfileLabel").textContent = "正在编辑：" + $("pfName").value;
    for (const c of $$("[data-arch]")) c.classList.toggle("active", c.dataset.arch === p.mode);
    $("pfModelPath").value = p.model_path || "";
    populateModelSelect();
    checkDraftModelExists();

    const isEgpu = p.mode === "egpu";
    $("egpuTuningSection").style.display = isEgpu ? "grid" : "none";
    $("igpuTuningSection").style.display = isEgpu ? "none" : "grid";
    renderCtxPills(p.mode, isEgpu ? p.egpu_max_ctx : p.igpu_max_ctx);

    $("pfKvFmt").value = p.egpu_kv_format || "nvfp4";
    $("pfKvRes").value = String(p.egpu_kv_resident ?? 32768);
    $("pfVramRes").value = String(p.egpu_vram_reserve_mib ?? 512);
    $("pfRamRes").value = String(p.egpu_ram_reserve_mib ?? 5632);
    $("pfConvRam").value = String(p.egpu_conv_cache_mib ?? 512);
    $("pfConvDisk").value = String(p.egpu_conv_cache_disk_mib ?? 4096);
    if ($("pfEgpuKernel")) $("pfEgpuKernel").value = p.egpu_engine_kernel || "auto";
    if ($("pfMaxConc")) $("pfMaxConc").value = String(p.max_concurrency ?? 1);
    if ($("pfThinkMaxCb")) $("pfThinkMaxCb").value = String(p.thinking_max_codeblocks ?? 6);
    $("pfModeOverride").value = p.egpu_mode_override || "auto";
    $("pfPrefillLim").value = String(p.egpu_prefill_limit ?? 32768);
    $("pfCpuShare").value = String(p.egpu_prefill_cpu_share ?? 0.90);
    $("pfMaxRows").value = String(p.egpu_prefill_max_rows ?? 320);
    $("pfSpecWin").value = String(p.egpu_spec_win ?? 8);
    $("pfSuffixDraft").value = String(p.egpu_suffix_draft ?? 3);
    $("pfPoolWorkers").value = String(p.egpu_pool_workers ?? 24);
    $("pfAdaptSwaps").value = String(p.egpu_adapt_swaps ?? 4);
    $("pfIgpuCtx").value = String(p.igpu_max_ctx ?? 22048);

    $("pfIgpuChunk").value = String(p.igpu_prefill_chunk ?? 4096);
    if ($("pfDualGguf")) $("pfDualGguf").value = p.dual_gguf || "auto";
    if ($("pfDiskKvCache")) $("pfDiskKvCache").checked = Boolean(p.disk_kv_cache ?? true);
    if ($("pfSpecDecode")) $("pfSpecDecode").checked = Boolean(p.spec_decode ?? true);
    if ($("pfIgpuMtpMode")) $("pfIgpuMtpMode").value = p.igpu_mtp_mode || "auto";
    if ($("pfVisionResTier")) $("pfVisionResTier").value = p.vision_res_tier || "std";
    if ($("pfIgpuPromptLookup")) $("pfIgpuPromptLookup").checked = Boolean(p.igpu_prompt_lookup ?? true);
    if ($("pfIgpuDraftGraph")) $("pfIgpuDraftGraph").checked = Boolean(p.igpu_draft_graph ?? true);
    if ($("pfIgpuFastCache")) $("pfIgpuFastCache").checked = Boolean(p.igpu_fast_cache ?? true);
    if ($("pfCvecPath")) $("pfCvecPath").value = p.cvec_path || "";
    if ($("pfCvecMode")) $("pfCvecMode").value = p.cvec_mode === "add" ? "add" : "project";
    if ($("pfCvecScale")) $("pfCvecScale").value = String(p.cvec_scale ?? 1.0);
    if ($("pfCvecLayers")) $("pfCvecLayers").value = p.cvec_layers || "";
    if (p.sampling_defaults && typeof p.sampling_defaults === "object") {
      applySamplingObject(p.sampling_defaults);
    }

    updateDraftStatus();
    updateMemoryBudget();
  }

  function checkDraftModelExists() {
    const path = ($("pfModelPath")?.value || "").trim().toLowerCase();
    const matched = state.models.find((m) => m.path.toLowerCase() === path);
    const el = $("pfModelStatus");
    if (!el) return;
    if (matched) {
      el.className = "file-check-ok";
      el.textContent = `✓ 已找到 (${matched.size_gb || "?"} GB)`;
    } else if (path) {
      el.className = "file-check-ok";
      el.textContent = "已填自定义路径（启动时校验）";
    } else {
      el.className = "file-check-bad";
      el.textContent = "✗ 未选择模型文件";
    }
  }

  function readDraftFromForm() {
    if (!state.draft) return;
    const d = state.draft;
    d.name = $("pfName").value.trim() || "未命名方案";
    d.model_path = $("pfModelPath").value.trim();
    d.egpu_kv_format = $("pfKvFmt").value;
    d.egpu_kv_resident = Number($("pfKvRes").value || 32768);
    d.egpu_vram_reserve_mib = Math.max(512, Number($("pfVramRes").value || 512));
    d.egpu_ram_reserve_mib = Number($("pfRamRes").value || 5632);
    d.egpu_conv_cache_mib = Number($("pfConvRam").value || 512);
    d.egpu_conv_cache_disk_mib = Number($("pfConvDisk").value || 4096);
    if ($("pfEgpuKernel")) d.egpu_engine_kernel = $("pfEgpuKernel").value || "auto";
    if ($("pfMaxConc")) d.max_concurrency = Math.max(1, Math.min(4, Number($("pfMaxConc").value || 1)));
    if ($("pfThinkMaxCb")) d.thinking_max_codeblocks = Math.max(0, Math.min(64, Number($("pfThinkMaxCb").value ?? 6)));
    d.egpu_mode_override = $("pfModeOverride").value;
    d.egpu_prefill_limit = Number($("pfPrefillLim").value || 32768);
    d.egpu_prefill_cpu_share = Number($("pfCpuShare").value || 0.9);
    d.egpu_prefill_max_rows = Number($("pfMaxRows").value || 320);
    d.egpu_spec_win = Number($("pfSpecWin").value || 8);
    d.egpu_suffix_draft = Number($("pfSuffixDraft").value || 3);
    d.egpu_pool_workers = Number($("pfPoolWorkers").value || 24);
    d.egpu_adapt_swaps = Number($("pfAdaptSwaps").value || 4);
    d.igpu_max_ctx = Number($("pfIgpuCtx").value || 22048);
    d.igpu_prefill_chunk = Number($("pfIgpuChunk").value || 4096);
    if ($("pfDualGguf")) d.dual_gguf = $("pfDualGguf").value || "auto";
    d.bigmem_turbo = false;
    if ($("pfDiskKvCache")) d.disk_kv_cache = Boolean($("pfDiskKvCache").checked);
    if ($("pfSpecDecode")) d.spec_decode = Boolean($("pfSpecDecode").checked);
    if ($("pfIgpuMtpMode")) d.igpu_mtp_mode = $("pfIgpuMtpMode").value || "auto";
    if ($("pfVisionResTier")) d.vision_res_tier = $("pfVisionResTier").value || "std";
    if ($("pfIgpuPromptLookup")) d.igpu_prompt_lookup = Boolean($("pfIgpuPromptLookup").checked);
    if ($("pfIgpuDraftGraph")) d.igpu_draft_graph = Boolean($("pfIgpuDraftGraph").checked);
    if ($("pfIgpuFastCache")) d.igpu_fast_cache = Boolean($("pfIgpuFastCache").checked);
    if ($("pfCvecPath")) d.cvec_path = $("pfCvecPath").value.trim();
    if ($("pfCvecMode")) d.cvec_mode = $("pfCvecMode").value === "add" ? "add" : "project";
    if ($("pfCvecScale")) {
      const sc = Number($("pfCvecScale").value || 1.0);
      d.cvec_scale = Number.isFinite(sc) && sc > 0 ? Math.min(10, Math.max(0.05, sc)) : 1.0;
    }
    if ($("pfCvecLayers")) d.cvec_layers = $("pfCvecLayers").value.trim();
    state.draftDirty = true;
    renderCtxPills(d.mode, d.mode === "egpu" ? d.egpu_max_ctx : d.igpu_max_ctx);
    updateDraftStatus();
    updateMemoryBudget();
  }

  function updateDraftStatus() {
    const el = $("draftStateText");
    if (!el) return;
    el.textContent = state.draftDirty ? "● 草稿有未保存修改（Ctrl+S 保存）" : "✓ 所有修改已保存";
    el.style.color = state.draftDirty ? "var(--warn)" : "var(--ok)";
  }

  function updateMemoryBudget() {
    const el = $("budgetEstimate");
    if (!el || !state.draft) return;
    const d = state.draft;
    const totalRam = state.telemetry?.ram?.total_gb || 125.6;
    const totalVramG = (state.telemetry?.egpu?.vram_total_mib || 12227) / 1024;
    if (d.mode === "egpu") {
      const resG = (d.egpu_vram_reserve_mib ?? 512) / 1024;
      const vramUse = Math.max(0, totalVramG - resG);
      const kvBytesPerTok = d.egpu_kv_format === "fp16" ? 20480 : (d.egpu_kv_format === "int8" ? 10240 : (d.egpu_kv_format === "k8v5" ? 8448 : (d.egpu_kv_format === "k8v4" ? 7680 : 5376)));
      const kvRamG = ((d.egpu_max_ctx || 262144) * kvBytesPerTok) / (1024 ** 3);
      const modelRamG = 32.0 + kvRamG + ((d.egpu_conv_cache_mib || 512) / 1024);
      const freeRamG = Math.max(0, totalRam - modelRamG);
      el.textContent = `${shortEgpuLabel()} 预计 ${vramUse.toFixed(1)}/${totalVramG.toFixed(1)}G（预留 ${d.egpu_vram_reserve_mib}M）· 内存约 ${modelRamG.toFixed(1)}/${totalRam.toFixed(0)}G · 余量 ${freeRamG.toFixed(1)}G`;
    } else {
      const ctx = d.igpu_max_ctx || 22048;
      const mtp = d.spec_decode !== false && d.igpu_mtp_mode !== "off";
      const pagedToks = Math.min(ctx, 32768);
      const farToks = Math.max(0, ctx - 32768);
      const kvG = (pagedToks * (21760 + (mtp ? 2048 : 0)) + farToks * 12288) / (1024 ** 3);
      const ramUse = (totalRam < 44 ? 22.6 : 25.1) + kvG;
      const freeRamG = Math.max(0, totalRam - ramUse);
      const isDualPref = (d.dual_gguf || "auto") !== "igpu";
      const tierNote = totalRam < 44 ? " · 32G 保护档（建议 4K–8K 窗口）" : "";
      el.textContent = (isDualPref
        ? `双卡/自动 GGUF 统一内存预计 ${ramUse.toFixed(1)}/${totalRam.toFixed(0)}G · 独显预留 ≥1536M · 余量 ${freeRamG.toFixed(1)}G`
        : `纯 ${shortIgpuLabel()} 统一内存预计 ${ramUse.toFixed(1)}/${totalRam.toFixed(0)}G · 独显占用 0G · 余量 ${freeRamG.toFixed(1)}G`) + tierNote;
    }
  }

  function syncLocalPrefsUI() {
    const a = state.app;
    if ($("prefAutoStop")) $("prefAutoStop").value = String(a.auto_stop_minutes || 0);
    if ($("prefCloseBehavior")) $("prefCloseBehavior").value = a.close_behavior || "ask";
    if ($("prefStartOnLaunch")) $("prefStartOnLaunch").checked = Boolean(a.start_engine_on_launch);
  }

  function allowReplaceDraft() {
    return !state.draftDirty || confirm("当前方案有未保存的修改。放弃修改并继续吗？");
  }
  let savingProfile = false;
  async function saveDraftProfile(applyReload = false, saveAsNew = false) {
    if (savingProfile || !state.draft) return;
    readDraftFromForm();
    const d = state.draft;
    const ctx = d.mode === "egpu" ? d.egpu_max_ctx : d.igpu_max_ctx;
    if (!Number.isInteger(ctx) || ctx < (d.mode === "egpu" ? 8192 : 2048) ||
        ctx > windowLimit(d.mode, d.model_path)) {
      showToast("上下文超出可用范围，请检查模型和输入值"); return;
    }
    d.name = profileTitle(d.name, ctx);
    const minVram = (state.draft?.mode === "egpu") ? 512 : 1536;
    const rawVram = Number($("pfVramRes").value || minVram);
    if (state.draft?.mode === "egpu" && rawVram < 512) {
      showToast("独显显存预留不能低于 512 MiB（.basalt 控制台底线）");
      $("pfVramRes").value = "512";
      return;
    }
    const snapshot = JSON.stringify(state.draft);
    const payload = structuredClone(state.draft);
    if (saveAsNew) {
      const nm = prompt("请输入新方案名称：", payload.name + " 副本");
      if (!nm) return;
      payload.id = "prof-" + Math.random().toString(16).slice(2, 10);
      payload.name = nm.trim();
    }
    try {
      savingProfile = true;
      const res = await apiPost("/api/profiles/save", { profile: payload, activate: true, apply_reload: applyReload });
      state.profiles = res.profiles || state.profiles;
      state.activeProfileId = res.active_profile_id;
      if (JSON.stringify(state.draft) !== snapshot) {
        renderProfileList();
        showToast("先前版本已保存，当前编辑内容已保留");
        return;
      }
      state.editingProfileId = res.profile.id;
      state.draft = structuredClone(res.profile);
      state.draftDirty = false;
      renderProfileList();
      fillProfileEditor(state.draft);
      showToast(res.reloaded ? "方案已保存，正在加载/重启引擎生效…" : `方案「${res.profile.name}」已保存`);
      await pollLoop();
    } catch (ex) {
      showToast("保存失败：" + ex.message);
    } finally { savingProfile = false; }
  }

  // ==================== LOGS & HISTORY & BENCH ====================
  async function refreshLogs() {
    try {
      const d = await apiGet("/api/logs");
      const lines = state.logSource === "server" ? d.server
        : state.logSource === "engine" ? d.engine
        : [...(d.server || []), "--- Engine stderr ---", ...(d.engine || [])];
      const box = $("logOutput");
      if (box) {
        box.textContent = lines.join("\n") || "暂无日志";
        box.scrollTop = box.scrollHeight;
      }
    } catch {}
  }

  async function refreshHistory() {
    try {
      const d = await apiGet("/api/history");
      const hist = d.history || [];
      const t = d.totals || {};
      $("hsCount").textContent = String(t.requests || 0);
      $("hsPeakPP").textContent = t.peak_pp_tok_s > 0 ? `${fmtNum(t.peak_pp_tok_s, 1)} t/s` : "—";
      $("hsPeakTG").textContent = t.peak_tg_tok_s > 0 ? `${fmtNum(t.peak_tg_tok_s, 1)} t/s` : "—";
      const avgKv = t.prompt_tokens > 0 ? ((t.reused_tokens * 100) / t.prompt_tokens).toFixed(1) + "%" : "—";
      $("hsAvgKv").textContent = avgKv;

      const tb = $("histTbody");
      if (!tb) return;
      if (!hist.length) {
        tb.innerHTML = `<tr><td colspan="9" style="text-align:center;color:var(--text-3);padding:26px">暂无运行记录</td></tr>`;
        return;
      }
      tb.innerHTML = [...hist].reverse().map((r) => {
        const modeText = r.mode === "egpu" ? `${shortEgpuLabel()} + ${shortIgpuLabel()}` : (r.mode === "dual_gguf" ? "双卡 GGUF" : shortIgpuLabel());
        const kv = S.kvBreakdownFromTimings(r);
        return `
        <tr class="num">
          <td class="mono">${escHtml(r.ts || "")}</td>
          <td>${escHtml(modeText)}</td>
          <td>${kv.prefillTokens} 预填 / <span style="color:var(--ok)">${kv.reusedTokens} 命中 (${kv.hitPct}%)</span></td>
          <td>${r.completion_tokens || 0}</td>
          <td style="color:var(--chart-pp);font-weight:700">${fmtNum(r.prefill_tok_s, 1)} t/s</td>
          <td style="color:var(--chart-dec);font-weight:700">${fmtNum(r.decode_tok_s, 1)} t/s</td>
          <td>${r.ttft_model_ms != null ? Math.round(r.ttft_model_ms) + " ms" : "—"}</td>
          <td>${r.draft_accept_pct != null ? r.draft_accept_pct + "%" : "—"}</td>
          <td>${r.expert_hit_pct != null ? r.expert_hit_pct + "%" : "—"}</td>
        </tr>
      `;
      }).join("");
    } catch {}
  }

  async function runQuickBench() {
    if (state.benchBusy) return;
    if (state.status?.service_state !== "running") {
      showToast("请先在总控台点击「启动服务」加载模型后再实测");
      return;
    }
    state.benchBusy = true;
    const btn = $("btnRunQuickBench");
    btn.disabled = true;
    btn.textContent = "实测中 (1/2 · 4K 预填)…";
    try {
      const pad = "本地大模型双擎推理引擎在高带宽显存与统一内存之间调度稀疏专家权重与投机草稿验证。".repeat(95);
      const r1 = await apiPost("/v1/chat/completions", {
        model: "MaxNova",
        messages: [{ role: "user", content: pad + "\n请用一句话总结上面的核心主题。" }],
        max_tokens: 96,
        temperature: 0.0,
        stream: false,
      });
      const reply1 = r1.choices?.[0]?.message?.content || "双擎专家调度与投机验证。";
      btn.textContent = "实测中 (2/2 · 多轮 KV 复用)…";
      const r2 = await apiPost("/v1/chat/completions", {
        model: "MaxNova",
        messages: [
          { role: "user", content: pad + "\n请用一句话总结上面的核心主题。" },
          { role: "assistant", content: reply1 },
          { role: "user", content: "继续给三个具体工程优化点。" },
        ],
        max_tokens: 128,
        temperature: 0.0,
        stream: false,
      });
      await refreshHistory();
      const t1 = r1.timings || {};
      const t2 = r2.timings || {};
      showToast(`实测完成：4K PP ${fmtNum(t1.prefill_tok_s, 0)} t/s · 次轮 KV 复用 ${t2.kv_hit_pct ?? 0}% (TTFT ${Math.round(t2.ttft_model_ms || 0)}ms) · TG ${fmtNum(t2.decode_tok_s, 1)} t/s`);
    } catch (ex) {
      showToast("实测失败：" + ex.message);
    } finally {
      state.benchBusy = false;
      btn.disabled = false;
      btn.textContent = "一键实测（多轮 KV + 4K 预填）";
    }
  }

  // ==================== BUILT-IN CHAT (Zero Stale KPI + Native GENT) ====================
  const historyUI = S.createHistory({
    input: "chatInput", toast: showToast, reset: resetChatKpis, draw: renderChatMessages, drawList: renderConvList,
    list: () => state.convs, replace: data => { state.convs = data; },
    active: () => state.activeConvId, select: cid => { state.activeConvId = cid; chatScroller?.pin(); },
    images: () => chatPendingImages, setImages: data => { chatPendingImages = data; },
    busy: () => state.chatBusy, preview: renderChatPendingImages
  });
  function currentConv() {
    return state.convs.find((c) => c.id === state.activeConvId) || state.convs[0];
  }

  function renderConvList() {
    const box = $("convList");
    if (!box) return;
    box.innerHTML = state.convs.map((c) => `
      <div class="conv-item ${c.id === state.activeConvId ? "active" : ""}" data-cid="${escHtml(c.id)}">
        <span class="conv-title">${escHtml(c.title || "新对话")}</span>
        <button type="button" class="btn btn-xs btn-ghost" data-del-cid="${escHtml(c.id)}" style="padding:1px 5px">✕</button>
      </div>
    `).join("");
  }

  function renderInlineMd(s) {
    const codes = [];
    const masked = escHtml(s).replace(/`([^`\n]+)`/g, (_, code) => {
      const idx = codes.length;
      codes.push(`<code>${code}</code>`);
      return `\x00CODE${idx}\x00`;
    });
    return masked
      .replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>")
      .replace(/(^|[^\*])\*([^*\n]+)\*(?!\*)/g, "$1<em>$2</em>")
      .replace(/\x00CODE(\d+)\x00/g, (_, i) => codes[Number(i)] || "");
  }

  function parseTableRow(line) {
    const t = String(line || "").trim().replace(/^\|/, "").replace(/(?<!\\)\|$/, "");
    const cells = [];
    let cur = "", inCode = false;
    for (let i = 0; i < t.length; i++) {
      const ch = t[i];
      if (ch === "\\" && i + 1 < t.length && t[i + 1] === "|") {
        cur += "|";
        i++;
      } else if (ch === "`") {
        inCode = !inCode;
        cur += ch;
      } else if (ch === "|" && !inCode) {
        cells.push(cur.trim());
        cur = "";
      } else {
        cur += ch;
      }
    }
    cells.push(cur.trim());
    return cells;
  }

  function renderMarkdownBlock(text) {
    const lines = String(text || "").replace(/\r\n/g, "\n").split("\n");
    const out = [];
    let i = 0;
    while (i < lines.length) {
      const ln = lines[i];
      const next = i + 1 < lines.length ? lines[i + 1] : "";
      // GFM Table: header row containing '|' followed by separator row
      if (ln.includes("|") && /^\s*\|?(\s*:?-+:?\s*\|)+\s*:?-+:?\s*\|?\s*$/.test(next)) {
        const heads = parseTableRow(ln);
        const aligns = parseTableRow(next).map((s) => {
          const left = s.startsWith(":");
          const right = s.endsWith(":");
          if (left && right) return "center";
          if (right) return "right";
          return "left";
        });
        let html = `<div class="md-table-wrap"><table class="md-table"><thead><tr>`;
        html += heads.map((h, idx) => `<th style="text-align:${aligns[idx] || "left"}">${renderInlineMd(h)}</th>`).join("");
        html += `</tr></thead><tbody>`;
        i += 2;
        while (i < lines.length && lines[i].trim() !== "" && lines[i].includes("|")) {
          const cells = parseTableRow(lines[i]);
          html += `<tr>`;
          const cols = Math.max(heads.length, cells.length);
          for (let c = 0; c < cols; c++) {
            html += `<td style="text-align:${aligns[c] || "left"}">${renderInlineMd(cells[c] ?? "")}</td>`;
          }
          html += `</tr>`;
          i++;
        }
        html += `</tbody></table></div>`;
        out.push(html);
        continue;
      }
      if (/^\s*(?:---+|===+|\*\*\*+)\s*$/.test(ln)) {
        out.push(`<hr class="md-hr">`);
        i++;
        continue;
      }
      const hm = ln.match(/^\s*(#{1,4})\s+(.*)$/);
      if (hm) {
        const lvl = hm[1].length;
        out.push(`<h${lvl} class="md-h md-h${lvl}">${renderInlineMd(hm[2])}</h${lvl}>`);
        i++;
        continue;
      }
      const qm = ln.match(/^\s*>\s?(.*)$/);
      if (qm) {
        const qlines = [];
        while (i < lines.length) {
          const m2 = lines[i].match(/^\s*>\s?(.*)$/);
          if (!m2) break;
          qlines.push(renderInlineMd(m2[1]));
          i++;
        }
        out.push(`<blockquote class="md-quote">${qlines.join("<br>")}</blockquote>`);
        continue;
      }
      out.push(renderInlineMd(ln));
      i++;
    }
    return out.join("<br>").replace(/<br>(<(?:div|table|h[1-4]|blockquote|hr)\b)/g, "$1").replace(/(<\/(?:div|table|h[1-4]|blockquote)>|<hr class="md-hr">)<br>/g, "$1");
  }

  function splitCodeFences(text) {
    const segs = [];
    const re = /```/g;
    let last = 0, inFence = false, m;
    while ((m = re.exec(text)) !== null) {
      if (!inFence) {
        if (m.index > last) segs.push({ type: "md", text: text.slice(last, m.index) });
        last = m.index + 3;
        inFence = true;
      } else {
        segs.push({ type: "code", text: text.slice(last, m.index) });
        last = m.index + 3;
        inFence = false;
      }
    }
    if (last < text.length || inFence) {
      segs.push({ type: inFence ? "code" : "md", text: text.slice(last) });
    }
    return segs;
  }

  function renderRichContent(text, expandThink = false, reasoning = "") {
    const raw = String(text || "");
    let think = String(reasoning || "").trim();
    let body = raw;
    if (raw.trimStart().startsWith("<think>")) {
      const openIdx = raw.indexOf("<think>");
      const closeIdx = raw.indexOf("</think>", openIdx + 7);
      if (closeIdx !== -1) {
        const inlineThink = raw.slice(openIdx + 7, closeIdx).trim();
        think = think ? `${think}\n${inlineThink}` : inlineThink;
        body = (raw.slice(0, openIdx) + raw.slice(closeIdx + 8)).trim();
      } else {
        const inlineThink = raw.slice(openIdx + 7).trim();
        think = think ? `${think}\n${inlineThink}` : inlineThink;
        body = raw.slice(0, openIdx).trim();
      }
    }
    let html = "";
    if (think) {
      html += `<details class="think-box" ${expandThink ? "open" : ""}><summary>深度思考（${think.length} 字）</summary><div class="think-body">${escHtml(think)}</div></details>`;
    }
    if (body) {
      // Lightweight safe code-fence (closed & streaming unclosed) + inline code + newline formatting + Copy / HTML Preview actions
      const segs = splitCodeFences(body);
      html += segs.map((seg) => {
        if (seg.type === "code") {
          const innerRaw = seg.text;
          const nlIdx = innerRaw.indexOf("\n");
          const lang = nlIdx !== -1 ? innerRaw.slice(0, nlIdx).trim().toLowerCase() : "";
          const code = nlIdx !== -1 ? innerRaw.slice(nlIdx + 1) : innerRaw;
          const isPreviewable = lang === "html" || lang === "svg" || lang === "htm" || (!lang && /^\s*(<!doctype|<html|<svg)/i.test(code));
          const previewBtn = isPreviewable ? `<button type="button" class="btn btn-xs code-preview-btn" data-preview-code>预览 HTML</button>` : "";
          const head = `<div class="code-block-head"><span class="code-lang mono">${escHtml(lang || "code")}</span><div class="code-actions">${previewBtn}<button type="button" class="btn btn-xs code-copy-btn" data-copy-code>复制</button></div></div>`;
          return `<div class="code-block-wrap">${head}<pre><code>${escHtml(code)}</code></pre></div>`;
        }
        return renderMarkdownBlock(seg.text);
      }).join("");
    }
    return html || `<span style="color:var(--text-3)">…</span>`;
  }

  function renderToolCalls(calls) {
    if (!Array.isArray(calls) || !calls.length) return "";
    return `<div class="tool-calls-wrap">` + calls.map((tc) => {
      const fn = tc?.function || tc || {};
      const name = fn.name || tc?.name || "tool";
      let argsStr = fn.arguments ?? tc?.arguments ?? "";
      if (typeof argsStr === "string") {
        try { argsStr = JSON.stringify(JSON.parse(argsStr), null, 2); } catch {}
      } else {
        try { argsStr = JSON.stringify(argsStr, null, 2); } catch { argsStr = String(argsStr); }
      }
      return `<div class="tool-call-card"><div class="tool-call-head"><span>⚙ 工具调用</span><span class="mono">${escHtml(name)}</span></div><pre class="tool-call-args">${escHtml(argsStr)}</pre></div>`;
    }).join("") + `</div>`;
  }

  function draftLabelFromTimings(t) {
    return S.draftStatsFromTimings(t).label;
  }

  function renderChatMessages() {
    const box = $("chatMessages");
    const conv = currentConv();
    if (!box || !conv) return;
    if (!conv.messages.length) {
      box.innerHTML = `<div style="margin:auto;text-align:center;color:var(--text-3);max-width:420px">
        <div style="font-size:15px;font-weight:700;color:var(--text-2);margin-bottom:6px">MaxNova 本地对话</div>
        <div style="font-size:12.5px;line-height:1.6">已启用原生分词与多轮 KV 缓存复用，所有速度与缓存命中数据均为本轮实时实测。</div>
      </div>`;
      return;
    }
    const exp = Boolean($("chkExpandThink")?.checked);
    const fbMode = state.status?.mode || "";
    const fbLbl = state.status?.backend_label || "";
    S.renderTurns(box, conv.messages, (m) => {
      const t = m.timings;
      const meta = m.role === "assistant" && t
        ? S.formatAssistantMeta(t, fbMode, fbLbl)
        : "";
      const tcHtml = m.role === "assistant" ? renderToolCalls(m.tool_calls) : "";
      let userHtml = "";
      if (m.role === "user") {
        const imgs = Array.isArray(m.images) ? m.images : [];
        const imgsHtml = imgs.map((u) => `<img class="msg-img-thumb" src="${escHtml(u)}" alt="image" />`).join("");
        const txt = m.display_text != null ? m.display_text : (typeof m.content === "string" ? m.content : "");
        userHtml = imgsHtml + escHtml(txt).replace(/\n/g, "<br>");
      }
      return `
        <div class="msg ${m.role}">
          <div class="msg-bubble">${m.role === "assistant" ? S.renderRichContent(m.content, exp, m.reasoning_content || "", { codeActions: true }) + tcHtml : userHtml}</div>
          ${m.uiError ? `<div class="turn-error">${escHtml(m.uiError)}</div>` : ""}${meta ? `<div class="msg-meta mono">${escHtml(meta)}</div>` : ""}
        </div>
      `;
    });
    if (!chatScroller || chatScroller.isSticking()) {
      box.scrollTop = box.scrollHeight;
    }
  }

  function resetChatKpis(pending = true) {
    $("ckPP").textContent = pending ? "预填中…" : "—";
    $("ckTG").textContent = pending ? "等待首字…" : "—";
    $("ckTTFT").textContent = pending ? "计时中…" : "—";
    $("ckKV").textContent = pending ? "检测中…" : "—";
    $("ckDraft").textContent = "—";
    $("ckExp").textContent = "—";
  }

  function parseStopWords(raw) {
    return String(raw || "").split(/[\n,]+/).map((s) => s.trim()).filter(Boolean);
  }

  function numVal(id, fallback) {
    const el = $(id);
    if (!el || el.value === "" || el.value == null) return fallback;
    const n = Number(el.value);
    return Number.isFinite(n) ? n : fallback;
  }

  function effectiveCtxMode() {
    const st = state.status || {};
    if (st.service_state === "running" || st.service_state === "loading") {
      return st.mode === "egpu" ? "egpu" : "igpu";
    }
    const ap = state.profiles.find((p) => p.id === (st.active_profile_id || state.activeProfileId));
    if (ap) return ap.mode === "egpu" ? "egpu" : "igpu";
    if ((st.model_path || "").toLowerCase().endsWith(".basalt")) return "egpu";
    return st.mode === "egpu" ? "egpu" : "igpu";
  }

  function syncModeOnlySamplingControls() {
    const basaltCap = effectiveCtxMode() === "egpu";
    const tip = basaltCap ? "" : "仅 .basalt 独显协同后端支持；GGUF 后端固定严格无损解码";
    const sf = $("selScriptFilter");
    if (sf) {
      sf.disabled = !basaltCap;
      sf.title = tip;
    }
    const rd = $("chkRelaxedDraft");
    if (rd) {
      rd.disabled = !basaltCap;
      if (rd.parentElement) rd.parentElement.title = tip;
    }
  }

  function getSamplingPayload() {
    const basaltCap = effectiveCtxMode() === "egpu";
    const payload = {
      max_tokens: numVal("rngMaxTok", 16384),
      temperature: numVal("rngTemp", 0.7),
      top_p: numVal("rngTopP", 0.95),
      top_k: numVal("rngTopK", 20),
      min_p: numVal("rngMinP", 0.0),
      repetition_penalty: numVal("rngRep", 1.0),
      frequency_penalty: numVal("rngFreqPen", 0.0),
      presence_penalty: numVal("rngPresPen", 0.0),
      penalty_last_n: numVal("inpPenLastN", 64),
      seed: numVal("inpSeed", -1),
      script_filter: basaltCap ? ($("selScriptFilter").value || "off") : "off",
      relaxed_drafting: basaltCap ? Boolean($("chkRelaxedDraft")?.checked) : false,
    };
    const stops = parseStopWords($("inpStopWords")?.value);
    if (stops.length) payload.stop = stops;
    return payload;
  }

  function applySamplingObject(p) {
    if (!p || typeof p !== "object") return;
    if (p.max_tokens != null) { $("rngMaxTok").value = String(p.max_tokens); $("valMaxTok").textContent = String(p.max_tokens); }
    if (p.temperature != null) { $("rngTemp").value = String(p.temperature); $("valTemp").textContent = String(p.temperature); }
    if (p.top_p != null) { $("rngTopP").value = String(p.top_p); $("valTopP").textContent = String(p.top_p); }
    if (p.top_k != null) { $("rngTopK").value = String(p.top_k); $("valTopK").textContent = String(p.top_k); }
    if (p.min_p != null) { $("rngMinP").value = String(p.min_p); $("valMinP").textContent = String(p.min_p); }
    if (p.repetition_penalty != null) { $("rngRep").value = String(p.repetition_penalty); $("valRep").textContent = String(p.repetition_penalty); }
    if (p.frequency_penalty != null && $("rngFreqPen")) { $("rngFreqPen").value = String(p.frequency_penalty); $("valFreqPen").textContent = String(p.frequency_penalty); }
    if (p.presence_penalty != null && $("rngPresPen")) { $("rngPresPen").value = String(p.presence_penalty); $("valPresPen").textContent = String(p.presence_penalty); }
    if (p.penalty_last_n != null && $("inpPenLastN")) $("inpPenLastN").value = String(p.penalty_last_n);
    if ("seed" in p && $("inpSeed")) $("inpSeed").value = String(p.seed ?? -1);
    if (p.script_filter != null && $("selScriptFilter")) $("selScriptFilter").value = p.script_filter;
    if (p.relaxed_drafting != null && $("chkRelaxedDraft")) $("chkRelaxedDraft").checked = Boolean(p.relaxed_drafting);
    if (Array.isArray(p.stop) && $("inpStopWords")) $("inpStopWords").value = p.stop.join(", ");
  }

  function applySamplingPreset(key) {
    const p = SAMPLING_PRESETS[key];
    if (!p) return;
    applySamplingObject(p);
    for (const b of $$("[data-preset]")) b.classList.toggle("active", b.dataset.preset === key);
  }

  function renderChatPendingImages() {
    const strip = $("chatImgPreviews");
    if (!strip) return;
    strip.innerHTML = chatPendingImages.map((img, i) => `
      <div class="img-thumb-wrap" title="${escHtml(img.name || "图片")}">
        <img src="${escHtml(img.dataUrl)}" alt="preview" />
        <button type="button" class="img-thumb-del" data-chat-rm-img="${i}">×</button>
      </div>
    `).join("");
  }

  function addChatImageFiles(fileList) {
    S.attachImages(fileList, chatPendingImages, renderChatPendingImages, showToast);
  }

  async function sendChatMessage() {
    const inp = $("chatInput");
    const text = (inp.value || "").trim();
    if ((!text && !chatPendingImages.length) || state.chatBusy) return;
    if (state.status?.service_state !== "running") {
      showToast("推理服务未运行，请先在总控台点击「启动服务」");
      return;
    }

    const conv = currentConv();
    if (chatPendingImages.some(img => !img.dataUrl)) { showToast("正在读取图片，请稍候"); return; }
    const attached = chatPendingImages.slice();
    chatPendingImages = [];
    renderChatPendingImages();
    if (!conv.messages.length) conv.title = (text || "[图片对话]").slice(0, 18);
    const userContent = attached.length
      ? [{ type: "text", text: text || "请描述这张图片的内容。" }, ...attached.map((im) => ({ type: "image_url", image_url: { url: im.dataUrl } }))]
      : text;
    conv.messages.push({ role: "user", content: userContent, display_text: text, images: attached.map((x) => x.dataUrl) });
    const asstMsg = { role: "assistant", content: "", reasoning_content: "", timings: null };
    conv.messages.push(asstMsg);
    inp.value = "";
    renderConvList();
    renderChatMessages();

    // CRITICAL FIX #2: Immediately clear ALL Turn N-1 KPI cards before streaming Turn N!
    resetChatKpis(true);
    state.chatBusy = true;
    state.chatAbort = new AbortController();
    const myRequestId = S.makeRequestId();
    state.chatRequestId = myRequestId;
    $("btnChatSend").style.display = "none";
    $("btnChatStop").style.display = "inline-flex";

    const box = $("chatMessages");
    if (!chatScroller) chatScroller = S.createSmartScroller(box, 48);
    chatScroller.pin();
    const bubbles = $$(".msg.assistant .msg-bubble", box);
    const liveBubble = bubbles[bubbles.length - 1];
    const exp = Boolean($("chkExpandThink")?.checked);
    const renderer = S.createIncrementalRenderer(liveBubble, { expandThink: exp, codeActions: true, scroller: chatScroller });

    try {
      const apiMsgs = S.apiHistory(conv.messages);
      const samp = getSamplingPayload();
      const contExtra = S.continuationOverrides ? S.continuationOverrides(conv.messages, samp.max_tokens) : {};
      const resp = await fetch("/v1/chat/completions", {
        method: "POST",
        headers: { "Content-Type": "application/json", "X-Request-Id": myRequestId },
        signal: state.chatAbort.signal,
        body: JSON.stringify({ model: "MaxNova", messages: apiMsgs, stream: true, ...samp, ...contExtra }),
      });
      if (!resp.ok) {
        const err = await resp.json().catch(() => ({}));
        throw new Error(err.error || `HTTP ${resp.status}`);
      }
      const reader = resp.body.getReader();
      const dec = new TextDecoder("utf-8", { fatal: false });
      let finishReason = null;
      const sse = S.createSseLineParser((payload) => {
        if (state.chatRequestId !== myRequestId || state.chatAbort.signal.aborted) return;
        let obj;
        try { obj = JSON.parse(payload); } catch { throw Error("流数据格式异常"); }
        if (obj.error) throw Error(obj.error.message || String(obj.error));
        finishReason = obj.choices?.[0]?.finish_reason ?? finishReason;
        if (obj.progress && state.activeConvId === conv.id) {
          const pr = obj.progress;
          if (pr.phase === "resume") {
            const pTot = Number(pr.prompt_tokens || 0);
            const reused = Number(pr.reused || 0);
            const pfN = Math.max(0, pTot - reused);
            $("ckKV").textContent = pTot > 0 ? `命中 ${reused} + 预填 ${pfN} (${pr.kv_hit_pct ?? 0}%)` : `${reused} (${pr.kv_hit_pct ?? 0}%)`;
          } else if (pr.phase === "prefill") {
            $("ckPP").textContent = pr.tok_s > 0 ? `${fmtNum(pr.tok_s, 1)} t/s` : `${pr.read}/${pr.total}`;
            if (pr.reused != null && pr.prompt_tokens > 0) {
              const reused = Number(pr.reused || 0);
              const pfN = Math.max(0, Number(pr.prompt_tokens) - reused);
              $("ckKV").textContent = `命中 ${reused} + 预填 ${pfN} (${((reused * 100) / pr.prompt_tokens).toFixed(1)}%)`;
            }
          }
        }
        if (obj.live && state.activeConvId === conv.id) {
          const lv = obj.live;
          $("ckTG").textContent = lv.avg_tg > 0 ? `${fmtNum(lv.avg_tg, 1)} t/s` : "…";
          if (lv.ttft_ms != null) $("ckTTFT").textContent = `${Math.round(lv.ttft_ms)} ms`;
          if (lv.prompt_tokens > 0) {
            const reused = Number(lv.reused || 0);
            const pfN = Math.max(0, Number(lv.prompt_tokens) - reused);
            $("ckKV").textContent = `命中 ${reused} + 预填 ${pfN} (${((reused * 100) / lv.prompt_tokens).toFixed(1)}%)`;
          }
        }
        const rDelta = obj.choices?.[0]?.delta?.reasoning_content;
        if (rDelta) {
          asstMsg.reasoning_content = (asstMsg.reasoning_content || "") + rDelta;
          renderer.push(asstMsg.content, asstMsg.reasoning_content);
        }
        const delta = obj.choices?.[0]?.delta?.content;
        if (delta) {
          asstMsg.content += delta;
          renderer.push(asstMsg.content, asstMsg.reasoning_content || "");
        }
        const tcDelta = obj.choices?.[0]?.delta?.tool_calls;
        if (Array.isArray(tcDelta) && tcDelta.length) {
          asstMsg.tool_calls = asstMsg.tool_calls || [];
          for (const item of tcDelta) {
            if (item && typeof item.index === "number") {
              const slot = asstMsg.tool_calls[item.index] || (asstMsg.tool_calls[item.index] = { id: item.id || "", type: item.type || "function", function: { name: "", arguments: "" } });
              if (item.id) slot.id = item.id;
              if (item.function?.name) slot.function.name += item.function.name;
              if (item.function?.arguments) slot.function.arguments += item.function.arguments;
            } else {
              asstMsg.tool_calls.push(item);
            }
          }
        }
        if (obj.timings) {
          asstMsg.timings = obj.timings;
          if (!(state.activeConvId === conv.id)) return;
          const t = obj.timings;
          const kv = S.kvBreakdownFromTimings(t);
          $("ckPP").textContent = (kv.prefillTokens === 0 && kv.reusedTokens > 0) ? "缓存直出" : `${fmtNum(t.prefill_tok_s, 1)} t/s`;
          $("ckTG").textContent = `${fmtNum(t.decode_tok_s, 1)} t/s`;
          $("ckTTFT").textContent = t.ttft_model_ms != null ? `${Math.round(t.ttft_model_ms)} ms` : "—";
          $("ckKV").textContent = kv.label;
          $("ckDraft").textContent = S.draftStatsFromTimings(t).label || "—";
          $("ckExp").textContent = t.expert_hit_pct != null ? `${t.expert_hit_pct}%` : "—";
        }
      });

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        sse.feed(dec.decode(value, { stream: true }));
      }
      sse.feed(dec.decode());
      sse.flush();
      state.chatAbort.signal.throwIfAborted();
      if (!sse.done) throw Error("连接提前结束，回答不完整");
      if (["error", "cancelled", "canceled", "abort", "aborted"].includes(finishReason))
        throw Error("生成未完成：" + finishReason);
      asstMsg.finishReason = finishReason;
      if (finishReason === "length") asstMsg.uiError = "达到生成长度上限，回答不完整";
      if (!asstMsg.timings && state.activeConvId === conv.id) resetChatKpis(false);
      asstMsg.stream_metrics = renderer.flush();
      window.__MAXNOVA_STREAM_METRICS__ = asstMsg.stream_metrics;
    } catch (ex) {
      renderer.cancel();
      const stopped = state.chatAbort.signal.aborted;
      asstMsg.uiError = stopped ? "已停止生成" : "生成失败：" + ex.message;
      if (!stopped) showToast(asstMsg.uiError);
      asstMsg.stream_metrics = renderer.snapshot();
      if (state.activeConvId === conv.id) resetChatKpis(false);
    } finally {
      historyUI.save(conv);
      if (state.activeConvId === conv.id) renderChatMessages();
      renderer.cancel();
      if (state.chatRequestId === myRequestId) {
        state.chatRequestId = "";
        state.chatBusy = false;
        historyUI.resume();
        state.chatAbort = null;
        $("btnChatSend").style.display = "inline-flex";
        $("btnChatStop").style.display = "none";
      }
    }
  }

  // ==================== MODALS: CTX / MODELS / DUAL-GPU / AGENT / AUTO-STOP / CLOSE ====================
  function openCtxQuickModal() {
    const isEgpu = effectiveCtxMode() === "egpu";
    const cur = state.status?.running_ctx || state.status?.configured_ctx || state.status?.max_ctx || 262144;
    const list = (isEgpu ? CTX_CHOICES_EGPU : CTX_CHOICES_IGPU)
      .filter(c => c.val <= windowLimit(isEgpu ? "egpu" : "igpu", state.status?.model_path));
    $("ctxQuickGrid").innerHTML = list.map((c) => `
      <button type="button" class="ctx-opt ${cur === c.val ? "active" : ""}" data-qctx="${c.val}">
        <strong>${c.label}</strong>
        <span>${c.note}</span>
      </button>
    `).join("");
    $("dlgCtxQuick").showModal();
  }

  async function openSwitchModelModal() {
    await loadModels();
    const curPath = (state.status?.model_path || "").toLowerCase();
    state.selectedModalModel = state.status?.model_path || "";
    const render = () => {
      $("modalModelList").innerHTML = state.models.map((m) => {
        const lp = m.path.toLowerCase();
        const fmtBadge = lp.endsWith(".basalt") ? ".basalt" : (lp.endsWith(".hgn") ? ".hgn" : ".gguf");
        const sel = lp === state.selectedModalModel.toLowerCase();
        return `
          <button type="button" class="prof-item ${sel ? "selected" : ""}" data-mpath="${escHtml(m.path)}">
            <div class="prof-name-row">
              <span class="prof-name">${escHtml(m.name)}</span>
              <span class="mode-tag">${fmtBadge}</span>
            </div>
            <div class="prof-meta">${m.size_gb || "?"} GB ${m.path.toLowerCase() === curPath ? "· 当前已选" : ""}</div>
            <div class="prof-file mono">${escHtml(m.path)}</div>
          </button>
        `;
      }).join("") || `<div class="field-hint">未扫描到本地模型</div>`;
    };
    render();
    $("modalModelList").onclick = (e) => {
      const btn = e.target.closest("[data-mpath]");
      if (!btn) return;
      state.selectedModalModel = btn.dataset.mpath;
      render();
    };
    $("dlgSwitchModel").showModal();
  }

  function openDualGpuModal() {
    const st = state.status || {};
    const hw = state.telemetry || {};
    const eg = hw.egpu || {};
    state.dualGpuDraftMode = st.mode || "egpu";
    $("dlgGpu0Name").textContent = eg.name || st.egpu_name || "外接 NVIDIA 独显 (未接入)";
    if ($("dlgGpu1Name")) $("dlgGpu1Name").textContent = hw.igpu?.name || st.igpu_name || "AMD Radeon 核显 (gfx1151 · 统一内存)";
    $("dlgGpu0Meta").textContent = eg.present
      ? `显存 ${(eg.vram_total_mib / 1024).toFixed(1)}G（余 ${eg.vram_free_mib} MiB）· ${Math.round(eg.temp_c || 0)}°C · ${Math.round(eg.power_w || 0)}W`
      : "未检测到外接独显";
    $("dlgPhaseMode").value = st.config?.egpu_mode_override || "auto";
    const syncPick = () => {
      $("dlgPickEgpu").classList.toggle("active", state.dualGpuDraftMode === "egpu");
      $("dlgPickDualGguf")?.classList.toggle("active", state.dualGpuDraftMode === "dual_gguf");
      $("dlgPickIgpu").classList.toggle("active", state.dualGpuDraftMode === "igpu");
      $("dlgGpu0Role").textContent = state.dualGpuDraftMode === "egpu" ? "主算力卡" : (state.dualGpuDraftMode === "dual_gguf" ? "尾段协算" : "不占用");
      $("dlgGpu1Role").textContent = state.dualGpuDraftMode === "egpu" ? "协算副卡" : (state.dualGpuDraftMode === "dual_gguf" ? "主力前段" : "独立主算");
      $("dlgPhaseWrap").style.display = state.dualGpuDraftMode === "egpu" ? "flex" : "none";
    };
    syncPick();
    $("dlgPickEgpu").onclick = () => { state.dualGpuDraftMode = "egpu"; syncPick(); };
    if ($("dlgPickDualGguf")) $("dlgPickDualGguf").onclick = () => { state.dualGpuDraftMode = "dual_gguf"; syncPick(); };
    $("dlgPickIgpu").onclick = () => { state.dualGpuDraftMode = "igpu"; syncPick(); };
    $("dlgDualGpu").showModal();
  }

  function renderAgentStatus(info) {
    if (!info) return;
    $("agUrl").textContent = info.api_base_url || "http://127.0.0.1:18098/v1";
    $("agKey").textContent = info.api_key || "local";
    $("agModel").textContent = info.model_id || "MaxNova";

    const applyCard = (stEl, btnAdd, btnRm, data) => {
      if (!data) return;
      if (!data.installed) {
        stEl.textContent = "未检测到安装";
        stEl.className = "agent-status warn";
        btnAdd.disabled = true;
        btnRm.disabled = true;
      } else if (data.configured) {
        stEl.textContent = "已配置";
        stEl.className = "agent-status ok";
        btnAdd.disabled = false;
        btnAdd.textContent = "更新配置";
        btnRm.disabled = false;
      } else {
        stEl.textContent = "未配置";
        stEl.className = "agent-status";
        btnAdd.disabled = false;
        btnAdd.textContent = "一键配置";
        btnRm.disabled = true;
      }
    };
    applyCard($("agDshStatus"), $("btnAgDshInstall"), $("btnAgDshRemove"), info.dsh);
    applyCard($("agWbStatus"), $("btnAgWbInstall"), $("btnAgWbRemove"), info.workbuddy);
  }

  async function refreshAgentStatus() {
    try {
      const info = await apiGet("/api/agent/status");
      renderAgentStatus(info);
    } catch (ex) {
      $("agDshStatus").textContent = "检测失败";
      $("agWbStatus").textContent = "检测失败";
      showToast("读取 Agent 状态失败：" + ex.message);
    }
  }

  async function runAgentAction(target, action) {
    const name = target === "dsh" ? "DeepSeek Harness" : "WorkBuddy";
    try {
      const res = await apiPost("/api/agent/configure", { target, action });
      renderAgentStatus(res.agent);
      const bakMsg = (res.backups && res.backups.length) ? "（已自动备份原文件）" : "";
      showToast(action === "install" ? `${name} 一键配置成功${bakMsg}` : `已移除 ${name} 的 MaxNova 配置${bakMsg}`);
    } catch (ex) {
      showToast(`${name} 操作失败：` + ex.message);
    }
  }

  // ==================== HOST CLOSE PROMPT BRIDGE (A2) ====================
  window.onHostCloseRequest = () => {
    const behavior = state.app.close_behavior || "ask";
    const running = state.status?.service_state === "running" || state.status?.service_state === "loading";
    if (!running) {
      window.chrome?.webview?.postMessage({ type: "close_decision", action: "exit" });
      return;
    }
    if (behavior === "tray" || behavior === "exit") {
      window.chrome?.webview?.postMessage({ type: "close_decision", action: behavior });
      return;
    }
    $("chkRememberClose").checked = false;
    const dlg = $("dlgClosePrompt");
    if (!dlg.open) dlg.showModal();
  };

  async function submitCloseDecision(action) {
    const remember = Boolean($("chkRememberClose").checked);
    const dlg = $("dlgClosePrompt");
    if (dlg.open) dlg.close();
    if (remember) {
      state.app.close_behavior = action;
      syncLocalPrefsUI();
      // Do not block exit/tray on preference persistence
      Promise.race([
        apiPost("/api/preferences", { close_behavior: action }),
        new Promise((_, reject) => setTimeout(() => reject(new Error("timeout")), 800)),
      ]).catch(() => {});
    }
    if (action === "exit") {
      showToast("正在停止服务并彻底退出…");
    }
    if (window.chrome?.webview?.postMessage) {
      window.chrome.webview.postMessage({ type: "close_decision", action });
      return;
    }
    // Standalone browser fallback when not hosted in WebView2
    if (action === "exit") {
      try {
        await apiPost("/api/service/stop");
        showToast("推理服务已停止（浏览器标签页可手动关闭）");
        await pollLoop();
      } catch (ex) {
        showToast("停止服务失败：" + ex.message);
      }
    }
  }

  // ==================== WIRE EVENTS ====================
  function wireEvents() {
    // Top navigation
    for (const b of $$(".nav-btn")) {
      b.addEventListener("click", () => switchView(b.dataset.view));
    }
    for (const b of $$(".subtab-btn")) {
      b.addEventListener("click", () => switchSubtab(b.dataset.subtab));
    }
    $("btnOpenAppearance").addEventListener("click", () => {
      syncAppearanceModalUI();
      $("dlgAppearance").showModal();
    });
    $("btnQuickLogs").addEventListener("click", () => {
      switchView("profiles");
      switchSubtab("logs");
    });

    // Dashboard controls
    $("btnCopyEndpoint").addEventListener("click", () => copyText("http://127.0.0.1:18098/v1", "已复制本地 API 地址"));
    $("btnCtxQuick").addEventListener("click", openCtxQuickModal);
    $("ctxQuickGrid").addEventListener("click", async (e) => {
      const btn = e.target.closest("[data-qctx]");
      if (!btn) return;
      const val = Number(btn.dataset.qctx);
      const isEgpu = effectiveCtxMode() === "egpu";
      $("dlgCtxQuick").close();
      try {
        const body = isEgpu ? { egpu_max_ctx: val, apply_reload: true } : { igpu_max_ctx: val, apply_reload: true };
        showToast(`正在切换上下文至 ${fmtCtx(val)}…`);
        if (state.status?.running_ctx && state.status.running_profile_id !== state.status.active_profile_id)
          throw Error("运行与已保存方案不同，请先在方案页重启生效");
        const applied = await apiPost("/api/config", body);
        await loadProfilesAndPrefs();
        await pollLoop();
        const verified = await apiGet("/api/status");
        if (verified.configured_ctx !== val || (verified.running_ctx && verified.running_ctx !== val))
          throw Error("回读与请求不一致，请检查运行日志");
        showToast("上下文已" + (applied.reloaded ? "应用 " : "保存，启动后生效 ") + fmtCtx(val));
      } catch (ex) {
        showToast("切换上下文失败：" + ex.message);
      }
    });

    $("btnSwitchModel").addEventListener("click", openSwitchModelModal);
    $("btnModalRescan").addEventListener("click", openSwitchModelModal);
    $("btnModalLoadModel").addEventListener("click", async () => {
      if (!state.selectedModalModel) return;
      const isGguf = state.selectedModalModel.toLowerCase().endsWith(".gguf");
      const mode = isGguf ? "igpu" : "egpu";
      $("dlgSwitchModel").close();
      try {
        const prof = state.profiles.find((p) => p.id === state.activeProfileId) || state.profiles[0];
        if (prof) {
          const upd = { ...prof, mode, model_path: state.selectedModalModel };
          await apiPost("/api/profiles/save", { profile: upd, activate: true, apply_reload: false });
        }
        await apiPost("/api/service/start", { mode, model: state.selectedModalModel });
        showToast("正在加载所选模型…");
        await loadProfilesAndPrefs();
        pollLoop();
      } catch (ex) {
        showToast("加载失败：" + ex.message);
      }
    });

    $("btnToggleService").addEventListener("click", async () => {
      const btn = $("btnToggleService");
      if (!state.status) return;
      const svc = state.status.service_state;
      if (btn) btn.disabled = true;
      try {
        if (svc === "running" || svc === "loading") {
          if (btn) btn.textContent = "⏳ 正在停止…";
          await apiPost("/api/service/stop");
          showToast(svc === "loading" ? "已取消加载并释放进程" : "引擎已停止，显存与内存已释放");
        } else {
          if (btn) btn.textContent = "⏳ 正在启动…";
          await apiPost("/api/service/start", { profile_id: state.activeProfileId });
          showToast("正在后台加载模型…（约 15–30 秒）");
        }
      } catch (ex) {
        showToast("操作失败：" + ex.message);
      } finally {
        if (btn) btn.disabled = false;
        await pollLoop();
      }
    });

    $("btnDualGpu").addEventListener("click", openDualGpuModal);
    $("btnApplyDualGpu").addEventListener("click", async () => {
      const targetMode = state.dualGpuDraftMode;
      const phase = $("dlgPhaseMode").value;
      $("dlgDualGpu").close();
      try {
        if (targetMode === "egpu") {
          const prof = state.profiles.find((p) => p.mode === "egpu") || state.profiles[0];
          if (prof) await apiPost("/api/profiles/activate", { id: prof.id, apply_reload: false });
          await apiPost("/api/config", { egpu_mode_override: phase, apply_reload: false });
          await apiPost("/api/service/start", { profile_id: prof?.id, mode: "egpu" });
          showToast(`正在切换至 ${shortEgpuLabel()} + ${shortIgpuLabel()} 协同 (.basalt)…`);
        } else {
          const dualPref = targetMode === "dual_gguf" ? "dual" : "igpu";
          const prof = state.profiles.find((p) => p.mode !== "egpu") || state.profiles[0];
          if (prof) await apiPost("/api/profiles/activate", { id: prof.id, apply_reload: false });
          await apiPost("/api/config", { dual_gguf: dualPref, apply_reload: false });
          await apiPost("/api/service/start", { profile_id: prof?.id, mode: targetMode, dual_gguf: dualPref });
          showToast(targetMode === "dual_gguf" ? "正在切换至双卡合体 (.gguf)…" : `正在切换至纯 ${shortIgpuLabel()} (.gguf)…`);
        }
        await loadProfilesAndPrefs();
        pollLoop();
      } catch (ex) {
        showToast("切换失败：" + ex.message);
      }
    });

    $("btnAgentCfg").addEventListener("click", async () => {
      $("dlgAgent").showModal();
      await refreshAgentStatus();
    });
    for (const b of $$("[data-copy-text]")) {
      b.addEventListener("click", () => {
        const el = $(b.dataset.copyText);
        if (el) copyText(el.textContent.trim(), "已复制到剪贴板");
      });
    }
    $("btnAgDshInstall").addEventListener("click", () => runAgentAction("dsh", "install"));
    $("btnAgDshRemove").addEventListener("click", () => runAgentAction("dsh", "remove"));
    $("btnAgWbInstall").addEventListener("click", () => runAgentAction("workbuddy", "install"));
    $("btnAgWbRemove").addEventListener("click", () => runAgentAction("workbuddy", "remove"));

    // Auto-stop dialog
    $("btnAutoStop").addEventListener("click", () => {
      const mins = Number(state.app.auto_stop_minutes || 0);
      $("inpAutoStopMins").value = String(mins);
      for (const b of $$("[data-mins]")) b.classList.toggle("active", Number(b.dataset.mins) === mins);
      $("dlgAutoStop").showModal();
    });
    $("autoStopPills").addEventListener("click", (e) => {
      const b = e.target.closest("[data-mins]");
      if (!b) return;
      $("inpAutoStopMins").value = b.dataset.mins;
      for (const x of $$("[data-mins]")) x.classList.toggle("active", x === b);
    });
    $("btnSaveAutoStop").addEventListener("click", async () => {
      const mins = Math.max(0, Number($("inpAutoStopMins").value || 0));
      state.app.auto_stop_minutes = mins;
      syncLocalPrefsUI();
      await apiPost("/api/preferences", { auto_stop_minutes: mins }).catch(() => {});
      $("dlgAutoStop").close();
      pollLoop();
      showToast(mins > 0 ? `已设定空闲 ${mins} 分钟自动停止服务` : "已关闭自动停止服务");
    });

    // Profile sidebar & editor
    $("profileList").addEventListener("click", (e) => {
      const btn = e.target.closest("[data-pid]");
      if (!btn) return;
      const p = state.profiles.find((x) => x.id === btn.dataset.pid);
      if (!p) return;
      if (p.id === state.editingProfileId || !allowReplaceDraft()) return;
      state.editingProfileId = p.id;
      state.draft = structuredClone(p);
      state.draftDirty = false;
      renderProfileList();
      fillProfileEditor(state.draft);
    });
    $("btnNewProfile").addEventListener("click", () => {
      if (!state.profiles.length || !allowReplaceDraft()) return;
      const base = structuredClone(state.profiles.find(p => p.id === state.editingProfileId) || state.profiles[0]);
      base.id = "prof-" + Math.random().toString(16).slice(2, 10);
      base.name = "新自定义方案";
      state.draft = base;
      state.editingProfileId = base.id;
      state.draftDirty = true;
      fillProfileEditor(base);
      showToast("已新建草稿，改完后点「保存」写入");
    });
    $("btnDeleteProfile").addEventListener("click", async () => {
      if (state.profiles.length <= 1) { showToast("至少保留 1 套方案"); return; }
      if (!confirm(`确定删除方案「${state.draft?.name}」？`)) return;
      try {
        const res = await apiPost("/api/profiles/delete", { id: state.editingProfileId });
        state.profiles = res.profiles;
        state.activeProfileId = res.active_profile_id;
        state.editingProfileId = state.activeProfileId;
        state.draft = structuredClone(state.profiles.find((p) => p.id === state.activeProfileId));
        state.draftDirty = false;
        renderProfileList();
        fillProfileEditor(state.draft);
        showToast("已删除方案");
      } catch (ex) { showToast(ex.message); }
    });
    $("btnExportProfile").addEventListener("click", () => {
      readDraftFromForm();
      const blob = new Blob([JSON.stringify(state.draft, null, 2)], { type: "application/json" });
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = `${(state.draft?.name || "maxnova-profile").replace(/[\\/:*?"<>|]/g, "_")}.json`;
      a.click();
    });
    $("btnImportProfile").addEventListener("click", () => $("fileImportProfile").click());
    $("fileImportProfile").addEventListener("change", async (e) => {
      const f = e.target.files?.[0];
      if (!f) return;
      try {
        const obj = JSON.parse(await f.text());
        if (!allowReplaceDraft()) return;
        obj.id = "prof-" + Math.random().toString(16).slice(2, 10);
        state.draft = { ...(state.profiles[0] || {}), ...obj };
        state.editingProfileId = state.draft.id;
        state.draftDirty = true;
        fillProfileEditor(state.draft);
        showToast("已导入方案草稿，请确认后点击「保存」");
      } catch { showToast("JSON 格式无效"); }
      e.target.value = "";
    });

    for (const card of $$("[data-arch]")) {
      card.addEventListener("click", () => {
        if (!state.draft) return;
        state.draft.mode = card.dataset.arch;
        if (state.draft.mode === "egpu" && state.draft.model_path.toLowerCase().endsWith(".gguf")) {
          const b = state.models.find((m) => m.path.toLowerCase().endsWith(".basalt"));
          if (b) state.draft.model_path = b.path;
        } else if (state.draft.mode === "igpu" && state.draft.model_path.toLowerCase().endsWith(".basalt")) {
          const g = state.models.find((m) => m.path.toLowerCase().endsWith(".gguf"));
          if (g) state.draft.model_path = g.path;
        }
        state.draftDirty = true;
        fillProfileEditor(state.draft);
      });
    }
    $("pfModelSelect").addEventListener("change", (e) => {
      if (e.target.value) {
        $("pfModelPath").value = e.target.value;
        if (state.draft && e.target.value.toLowerCase().endsWith(".gguf") && state.draft.mode === "egpu") {
          state.draft.mode = "igpu";
          state.draft.model_path = e.target.value;
          state.draftDirty = true;
          fillProfileEditor(state.draft);
          return;
        }
        checkDraftModelExists();
        readDraftFromForm();
      }
    });
    $("pfModelPath").addEventListener("input", () => { checkDraftModelExists(); readDraftFromForm(); });
    $("btnRescanModels").addEventListener("click", async () => { await loadModels(); showToast(`已扫描到 ${state.models.length} 个本地模型`); });

    $("pfCtxPills").addEventListener("click", (e) => {
      const b = e.target.closest("[data-pctx]");
      if (!b || !state.draft) return;
      const val = Number(b.dataset.pctx);
      if (state.draft.mode === "egpu") state.draft.egpu_max_ctx = val;
      else { state.draft.igpu_max_ctx = val; $("pfIgpuCtx").value = String(val); }
      state.draftDirty = true;
      renderCtxPills(state.draft.mode, val);
      updateDraftStatus();
      updateMemoryBudget();
    });

    for (const id of ["pfName", "pfDualGguf", "pfKvFmt", "pfKvRes", "pfVramRes", "pfRamRes", "pfConvRam", "pfConvDisk", "pfEgpuKernel", "pfMaxConc", "pfThinkMaxCb", "pfModeOverride", "pfPrefillLim", "pfCpuShare", "pfMaxRows", "pfSpecWin", "pfSuffixDraft", "pfPoolWorkers", "pfAdaptSwaps", "pfIgpuCtx", "pfIgpuChunk", "pfIgpuMtpMode", "pfVisionResTier", "pfIgpuPromptLookup", "pfIgpuDraftGraph", "pfIgpuFastCache", "pfCvecPath", "pfCvecMode", "pfCvecScale", "pfCvecLayers"]) {
      $(id)?.addEventListener("input", readDraftFromForm);
      $(id)?.addEventListener("change", readDraftFromForm);
    }
    $("btnExpandDiskCache")?.addEventListener("click", async () => {
      const mib = Number($("btnExpandDiskCache").dataset.mib || 4096);
      try {
        await api("POST", "/api/kv-cache/expand", { mib });
        showToast(`磁盘会话缓存已扩容至 ${mib} MiB，重启引擎生效`);
        await refreshStatus();
      } catch (e) {
        showToast("扩容失败：" + e.message, true);
      }
    });
    $("btnSaveSamplingToProfile")?.addEventListener("click", () => {
      if (!state.draft) return;
      state.draft.sampling_defaults = getSamplingPayload();
      state.draftDirty = true;
      updateDraftStatus();
      showToast("已将当前对话 13 项采样写入方案草稿，请点击「保存」");
    });

    $("btnRevertDraft").addEventListener("click", () => {
      if (!allowReplaceDraft()) return;
      const orig = state.profiles.find((p) => p.id === state.editingProfileId) || state.profiles[0];
      if (orig) {
        state.editingProfileId = orig.id;
        state.draft = structuredClone(orig);
        state.draftDirty = false;
        fillProfileEditor(state.draft);
        showToast("已撤销草稿修改");
      }
    });
    $("btnSaveProfile").addEventListener("click", () => saveDraftProfile(false, false));
    $("btnSaveAsProfile").addEventListener("click", () => saveDraftProfile(false, true));
    $("btnSaveAndApply").addEventListener("click", () => saveDraftProfile(true, false));

    // Local preferences instant save
    const saveLocalPrefs = async () => {
      const upd = {
        auto_stop_minutes: Math.max(0, Number($("prefAutoStop").value || 0)),
        close_behavior: $("prefCloseBehavior").value,
        start_engine_on_launch: $("prefStartOnLaunch").checked,
      };
      Object.assign(state.app, upd);
      try {
        await apiPost("/api/preferences", upd);
        pollLoop();
        showToast("本机偏好已保存");
      } catch {}
    };
    $("prefAutoStop").addEventListener("change", saveLocalPrefs);
    $("prefCloseBehavior").addEventListener("change", saveLocalPrefs);
    $("prefStartOnLaunch").addEventListener("change", saveLocalPrefs);

    // Logs
    for (const b of $$("[data-logsrc]")) {
      b.addEventListener("click", () => {
        state.logSource = b.dataset.logsrc;
        for (const x of $$("[data-logsrc]")) x.classList.toggle("active", x === b);
        refreshLogs();
      });
    }
    $("btnRefreshLogs").addEventListener("click", refreshLogs);
    $("btnCopyLogs").addEventListener("click", () => copyText($("logOutput").textContent, "日志已复制"));

    // Chat events
    $("btnNewChat").addEventListener("click", historyUI.create);
    $("btnClearConvs").addEventListener("click", () => historyUI.remove());
    $("convList").addEventListener("click", (e) => {
      const del = e.target.closest("[data-del-cid]");
      if (del) return historyUI.remove(del.dataset.delCid);
      const item = e.target.closest("[data-cid]");
      if (item) historyUI.choose(item.dataset.cid);
    });
    $("btnToggleChatParams").addEventListener("click", () => $("chatLayout").classList.toggle("params-open"));
    $("btnCloseChatParams").addEventListener("click", () => $("chatLayout").classList.remove("params-open"));
    $("btnExportChatMd").addEventListener("click", () => {
      const conv = currentConv();
      if (!conv) return;
      S.exportMarkdown(conv);
    });
    for (const [rid, vid] of [["rngMaxTok", "valMaxTok"], ["rngTemp", "valTemp"], ["rngTopP", "valTopP"], ["rngTopK", "valTopK"], ["rngMinP", "valMinP"], ["rngRep", "valRep"], ["rngFreqPen", "valFreqPen"], ["rngPresPen", "valPresPen"]]) {
      $(rid)?.addEventListener("input", (e) => { if ($(vid)) $(vid).textContent = e.target.value; });
    }
    $("chatMessages")?.addEventListener("click", (e) => {
      const copyBtn = e.target.closest("[data-copy-code]");
      if (copyBtn) {
        const codeEl = copyBtn.closest(".code-block-wrap")?.querySelector("pre code");
        if (codeEl) copyText(codeEl.textContent || "", "代码已复制");
        return;
      }
      const prevBtn = e.target.closest("[data-preview-code]");
      if (prevBtn) {
        const codeEl = prevBtn.closest(".code-block-wrap")?.querySelector("pre code");
        const frame = $("htmlPreviewFrame");
        const dlg = $("dlgHtmlPreview");
        if (codeEl && frame && dlg) {
          const raw = codeEl.textContent || "";
          frame.srcdoc = /<html|<!doctype/i.test(raw) ? raw : `<!doctype html><html><body style="margin:0;display:flex;align-items:center;justify-content:center;min-height:100vh;background:#0f172a">${raw}</body></html>`;
          dlg.showModal();
        }
        return;
      }
    });

    for (const b of $$("[data-preset]")) {
      b.addEventListener("click", () => applySamplingPreset(b.dataset.preset));
    }
    $("btnChatSend").addEventListener("click", sendChatMessage);
    const stopChatGeneration = () => {
      const rid = state.chatRequestId;
      state.chatAbort?.abort();
      if (rid) S.notifyBackendCancel(rid);
    };
    $("btnChatStop").addEventListener("click", stopChatGeneration);
    $("chatInput").addEventListener("keydown", (e) => {
      if (e.isComposing || e.keyCode === 229) return;
      if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); sendChatMessage(); }
      if (e.key === "Escape" && state.chatBusy) stopChatGeneration();
    });
    $("btnChatAttachImg")?.addEventListener("click", () => $("chatImgFile")?.click());
    $("chatImgFile")?.addEventListener("change", (e) => { addChatImageFiles(e.target.files); e.target.value = ""; });
    $("chatImgPreviews")?.addEventListener("click", (e) => {
      const rm = e.target.closest("[data-chat-rm-img]");
      if (!rm) return;
      chatPendingImages.splice(Number(rm.dataset.chatRmImg), 1);
      renderChatPendingImages();
    });
    const chatComposer = document.querySelector("#view-chat .chat-composer");
    chatComposer?.addEventListener("dragover", (e) => { e.preventDefault(); chatComposer.classList.add("drag-over"); });
    chatComposer?.addEventListener("dragleave", () => chatComposer.classList.remove("drag-over"));
    chatComposer?.addEventListener("drop", (e) => {
      e.preventDefault();
      chatComposer.classList.remove("drag-over");
      if (e.dataTransfer?.files?.length) addChatImageFiles(e.dataTransfer.files);
    });
    $("chatInput")?.addEventListener("paste", (e) => {
      const items = e.clipboardData?.items || [];
      const imgFiles = [];
      for (const it of items) {
        if (it.kind === "file" && it.type.startsWith("image/")) {
          const f = it.getAsFile();
          if (f) imgFiles.push(f);
        }
      }
      if (imgFiles.length) addChatImageFiles(imgFiles);
    });
    $("pfIgpuCtxPreset")?.addEventListener("change", (e) => {
      if (!e.target.value) { $("pfIgpuCtx").focus(); return; }
      $("pfIgpuCtx").value = e.target.value;
      readDraftFromForm();
    });
    $("btnClearDiskKvCache")?.addEventListener("click", async () => {
      try {
        const res = await apiPost("/api/kv-cache/clear");
        showToast(`已清空硬盘 KV 缓存（释放 ${res.freed_mb ?? 0} MB）`);
        pollLoop();
      } catch (ex) { showToast("清空失败：" + ex.message); }
    });
    for (const id of ["pfDualGguf", "pfDiskKvCache", "pfSpecDecode"]) {
      $(id)?.addEventListener("change", readDraftFromForm);
    }

    // History & bench
    $("btnRunQuickBench").addEventListener("click", runQuickBench);
    $("btnClearHist").addEventListener("click", async () => {
      await apiPost("/api/history/clear");
      refreshHistory();
      showToast("已清空运行记录");
    });
    $("btnExportCsv").addEventListener("click", async () => {
      const d = await apiGet("/api/history");
      const rows = [["时间", "模式", "输入", "复用", "KV命中%", "输出", "PP(t/s)", "TG(t/s)", "TTFT(ms)", "草稿%", "专家%"]];
      for (const r of (d.history || [])) {
        rows.push([r.ts, r.mode, r.prompt_tokens, r.reused_tokens, r.kv_hit_pct, r.completion_tokens, r.prefill_tok_s, r.decode_tok_s, r.ttft_model_ms, r.draft_accept_pct ?? "", r.expert_hit_pct ?? ""]);
      }
      const csv = "\uFEFF" + rows.map((x) => x.join(",")).join("\n");
      const blob = new Blob([csv], { type: "text/csv;charset=utf-8" });
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = `maxnova-history-${Date.now()}.csv`;
      a.click();
    });

    // Close confirmation modal buttons & selectable cards
    $("btnCloseCancel").addEventListener("click", () => $("dlgClosePrompt").close());
    $("btnCloseCancelX").addEventListener("click", () => $("dlgClosePrompt").close());
    $("btnCloseTray").addEventListener("click", () => submitCloseDecision("tray"));
    $("btnCloseExit").addEventListener("click", () => submitCloseDecision("exit"));
    $("cardCloseTray")?.addEventListener("click", () => submitCloseDecision("tray"));
    $("cardCloseExit")?.addEventListener("click", () => submitCloseDecision("exit"));

    // Keyboard shortcut Ctrl+S to save profile draft when in Profiles view
    window.addEventListener("keydown", (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "s" && $("view-profiles").classList.contains("active")) {
        e.preventDefault();
        saveDraftProfile(false, false);
      }
    });
    window.addEventListener("resize", () => requestAnimationFrame(redrawAllCharts));
  }

  // ==================== BOOT ====================
  async function boot() {
    setupDialogs();
    buildAppearanceModal();
    wireEvents();
    historyUI.init();
    $("btnToggleService").disabled = true;
    setInterval(pollLoop, 1500);
    pollLoop();
    loadModels().then(checkDraftModelExists);
    async function initProfiles() {
      try { await loadProfilesAndPrefs(); }
      catch {
        $("draftStateText").textContent = "方案加载失败，正在自动重试";
        setTimeout(initProfiles, 4000);
      }
    }
    initProfiles();
  }

  boot();
})();

// === MaxNova v5.0 Fusion UI Helper (additive, zero-regression) ===
(function () {
  function fmtVal(v, suffix) {
    if (v === null || v === undefined || v === "" || Number.isNaN(v)) return "不可用";
    return String(v) + (suffix || "");
  }
  window.updateV5StatusUI = function (st) {
    if (!st || typeof st !== "object") return;
    var hwEl = document.getElementById("v5HwHint");
    if (hwEl) {
      var hwHint = st.hardware_tier && st.hardware_tier.ui_hint;
      hwEl.textContent = hwHint || "不可用";
    }
    var engEl = document.getElementById("v5EngineBackend");
    if (engEl) engEl.textContent = "引擎: " + fmtVal(st.engine_backend);
    var kvEl = document.getElementById("v5KvPagedMib");
    if (kvEl) kvEl.textContent = "分页KV: " + fmtVal(st.kv_paged_mib, " MiB");
    var slotEl = document.getElementById("v5ParallelSlots");
    if (slotEl) slotEl.textContent = "并发槽: " + fmtVal(st.parallel_slots);
    var daEl = document.getElementById("v5DraftAccept");
    if (daEl) daEl.textContent = "草稿接受率: " + fmtVal(st.draft_accept_pct, "%");
    var chEl = document.getElementById("v5CacheHit");
    if (chEl) chEl.textContent = "缓存命中: " + fmtVal(st.cache_hit_pct, "%");
    var ppEl = document.getElementById("v5PrefillProg");
    if (ppEl) ppEl.textContent = "预填进度: " + fmtVal(st.prefill_progress, "%");
    var sel = document.getElementById("v5ModeSelect");
    if (sel && st.v5_mode && sel.value !== st.v5_mode) {
      sel.value = st.v5_mode;
    }
  };
  document.addEventListener("DOMContentLoaded", function () {
    var sel = document.getElementById("v5ModeSelect");
    if (sel && !sel._v5Bound) {
      sel._v5Bound = true;
      sel.addEventListener("change", function () {
        try {
          fetch("/api/config", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ v5_mode: sel.value }),
          }).catch(function () {});
        } catch (_) {}
      });
    }
  });
})();
