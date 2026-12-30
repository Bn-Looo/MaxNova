/* MaxNova Standalone Web UI (/chat) — shares user's MaxTool theme & GENT backend */
(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

  const PRESETS = {
    greedy: { max_tokens: 16384, temperature: 0.0, top_p: 1.0, top_k: 0, min_p: 0.0, repetition_penalty: 1.0, frequency_penalty: 0.0, presence_penalty: 0.0, penalty_last_n: 64 },
    balanced: { max_tokens: 16384, temperature: 0.7, top_p: 0.95, top_k: 20, min_p: 0.0, repetition_penalty: 1.0, frequency_penalty: 0.0, presence_penalty: 0.0, penalty_last_n: 64 },
    code: { max_tokens: 16384, temperature: 0.6, top_p: 0.95, top_k: 20, min_p: 0.0, repetition_penalty: 1.0, frequency_penalty: 0.0, presence_penalty: 0.0, penalty_last_n: 64 },
    creative: { max_tokens: 16384, temperature: 1.0, top_p: 0.95, top_k: 20, min_p: 0.0, repetition_penalty: 1.0, frequency_penalty: 0.0, presence_penalty: 0.0, penalty_last_n: 64 },
  };

  let pendingImages = []; // [{ name, dataUrl }]

  let convs = [];
  let activeId = "";
  let busy = false;
  let abortCtrl = null;
  let activeRequestId = "";
  let serviceState = "stopped";
  let currentMode = "";
  let currentBackendLabel = "";
  const S = window.MaxNovaStream;
  let chatScroller = null;

  function esc(s) {
    return String(s ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  }
  function fmt(v, d = 1) { const n = Number(v); return Number.isFinite(n) ? n.toFixed(d) : "—"; }
  let tt = null;
  function toast(m) {
    const el = $("toast"); el.textContent = m; el.classList.add("show");
    clearTimeout(tt); tt = setTimeout(() => el.classList.remove("show"), 2600);
  }

  function renderInlineMd(s) {
    const codes = [];
    const masked = esc(s).replace(/`([^`\n]+)`/g, (_, code) => {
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

  function renderRich(text, exp, reasoning = "") {
    const raw = String(text || "");
    let think = String(reasoning || "").trim(), body = raw;
    const trimmed = raw.trimStart();
    if (trimmed.startsWith("<think>")) {
      const o = raw.indexOf("<think>");
      const c = raw.indexOf("</think>", o + 7);
      if (c !== -1) { const it = raw.slice(o + 7, c).trim(); think = think ? `${think}\n${it}` : it; body = (raw.slice(0, o) + raw.slice(c + 8)).trim(); }
      else { const it = raw.slice(o + 7).trim(); think = think ? `${think}\n${it}` : it; body = raw.slice(0, o).trim(); }
    }
    let html = "";
    if (think) html += `<details class="think-box" ${exp ? "open" : ""}><summary>深度思考（${think.length} 字）</summary><div class="think-body">${esc(think)}</div></details>`;
    if (body) {
      html += splitCodeFences(body).map((seg) => {
        if (seg.type === "code") {
          const nlIdx = seg.text.indexOf("\n");
          const lang = nlIdx !== -1 ? seg.text.slice(0, nlIdx).trim().toLowerCase() : "";
          const code = nlIdx !== -1 ? seg.text.slice(nlIdx + 1) : seg.text;
          const head = `<div class="code-block-head"><span class="code-lang mono">${esc(lang || "code")}</span></div>`;
          return `<div class="code-block-wrap">${head}<pre><code>${esc(code)}</code></pre></div>`;
        }
        return renderMarkdownBlock(seg.text);
      }).join("");
    }
    return html || `<span style="color:var(--text-3)">…</span>`;
  }

  const historyUI = S.createHistory({
    input: "wInput", toast: toast, reset: resetKpi, draw: drawMsgs, drawList: drawList,
    list: () => convs, replace: data => { convs = data; },
    active: () => activeId, select: cid => { activeId = cid; chatScroller?.pin(); },
    images: () => pendingImages, setImages: data => { pendingImages = data; },
    busy: () => busy, preview: renderPendingImages
  });
  function cur() { return convs.find((c) => c.id === activeId) || convs[0]; }
  function drawList() {
    $("wConvList").innerHTML = convs.map((c) => `
      <div class="conv-item ${c.id === activeId ? "active" : ""}" data-cid="${esc(c.id)}">
        <span class="conv-title">${esc(c.title || "新对话")}</span>
        <button type="button" class="btn btn-xs btn-ghost" data-del="${esc(c.id)}" style="padding:1px 5px">✕</button>
      </div>
    `).join("");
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
      return `<div class="tool-call-card"><div class="tool-call-head"><span>⚙ 工具调用</span><span class="mono">${esc(name)}</span></div><pre class="tool-call-args">${esc(argsStr)}</pre></div>`;
    }).join("") + `</div>`;
  }

  function draftLabelFromTimings(t) {
    return S.draftStatsFromTimings(t).label;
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

  function getSamplingPayload() {
    const ggufOnly = Boolean(currentMode && currentMode !== "egpu");
    const payload = {
      max_tokens: numVal("wrMax", 16384),
      temperature: numVal("wrTemp", 0.7),
      top_p: numVal("wrTopP", 0.95),
      top_k: numVal("wrTopK", 20),
      min_p: numVal("wrMinP", 0.0),
      repetition_penalty: numVal("wrRep", 1.0),
      frequency_penalty: numVal("wrFreqPen", 0.0),
      presence_penalty: numVal("wrPresPen", 0.0),
      penalty_last_n: numVal("wInpPenLastN", 64),
      seed: numVal("wInpSeed", -1),
      script_filter: ggufOnly ? "off" : ($("wSelScriptFilter")?.value || "off"),
      relaxed_drafting: ggufOnly ? false : Boolean($("wChkRelaxedDraft")?.checked),
    };
    const stops = parseStopWords($("wInpStopWords")?.value);
    if (stops.length) payload.stop = stops;
    return payload;
  }

  function drawMsgs() {
    const box = $("wMessages"), c = cur();
    if (!c || !c.messages.length) {
      box.innerHTML = `<div style="margin:auto;text-align:center;color:var(--text-3)">MaxNova 独立 Web UI 已就绪 · 原生 GENT 分词与多轮 KV 缓存复用</div>`;
      return;
    }
    const exp = $("wExpandThink").checked;
    S.renderTurns(box, c.messages, (m) => {
      const t = m.timings;
      const meta = m.role === "assistant" && t
        ? S.formatAssistantMeta(t, currentMode, currentBackendLabel) : "";
      const tcHtml = m.role === "assistant" ? renderToolCalls(m.tool_calls) : "";
      let userHtml = "";
      if (m.role === "user") {
        const imgs = Array.isArray(m.images) ? m.images : [];
        const imgsHtml = imgs.map((u) => `<img class="msg-img-thumb" src="${esc(u)}" alt="image" />`).join("");
        const txt = m.display_text != null ? m.display_text : (typeof m.content === "string" ? m.content : "");
        userHtml = imgsHtml + esc(txt).replace(/\n/g, "<br>");
      }
      return `<div class="msg ${m.role}"><div class="msg-bubble">${m.role === "assistant" ? S.renderRichContent(m.content, exp, m.reasoning_content || "") + tcHtml : userHtml}</div>${m.uiError ? `<div class="turn-error">${esc(m.uiError)}</div>` : ""}${meta ? `<div class="msg-meta mono">${esc(meta)}</div>` : ""}</div>`;
    });
    if (!chatScroller || chatScroller.isSticking()) {
      box.scrollTop = box.scrollHeight;
    }
  }
  function resetKpi(pending) {
    $("wkPP").textContent = pending ? "预填中…" : "—";
    $("wkTG").textContent = pending ? "等待首字…" : "—";
    $("wkTTFT").textContent = pending ? "计时中…" : "—";
    $("wkKV").textContent = pending ? "检测中…" : "—";
    $("wkDraft").textContent = "—";
    $("wkExp").textContent = "—";
  }

  let checking = false, lastContact = "";
  // Background WebView timers are throttled. Refresh as soon as it is visible.
  window.addEventListener("focus", syncStatus);
  window.addEventListener("pageshow", syncStatus);
  document.addEventListener("visibilitychange", () => {
    if (!document.hidden) syncStatus();
  });
  async function syncStatus() {
    if (checking) return;
    checking = true;
    try {
      const response = await fetch("/api/status", { cache: "no-store", signal: AbortSignal.timeout(6000) });
      if (!response.ok) throw Error("HTTP " + response.status);
      const st = await response.json();
      if (!st.service_state) throw Error("状态缺失");
      lastContact = new Date().toLocaleTimeString();
      $("wStatePill").title = "最后更新 " + lastContact;
      serviceState = st.service_state || "stopped";
      const ap = st.app?.appearance;
      if (ap) {
        document.documentElement.setAttribute("data-theme", ap.theme || "emerald-tactical");
        document.documentElement.setAttribute("data-card-style", ap.card_style || "capsule");
        document.body.setAttribute("data-bg-mood", ap.bg_mood || "tactical-glow");
        const alpha = Math.max(0.48, Math.min(0.95, Number(ap.card_opacity || 72) / 100));
        document.documentElement.style.setProperty("--card-alpha", alpha.toFixed(2));
        document.documentElement.style.setProperty("--sub-alpha", Math.max(0.32, alpha - 0.16).toFixed(2));
      }
      const modeLbl = st.backend_label || (st.mode === "dual_gguf" ? "双卡合体 (.gguf)" : (st.mode === "egpu" ? "独显协同 (.basalt)" : "纯核显 HIP"));
      currentMode = st.mode || "";
      currentBackendLabel = modeLbl;
      const basaltCap = currentMode === "egpu";
      const tip = basaltCap ? "" : "仅 .basalt 独显协同后端支持；GGUF 后端固定严格无损解码";
      if ($("wSelScriptFilter")) {
        $("wSelScriptFilter").disabled = !basaltCap;
        $("wSelScriptFilter").title = tip;
      }
      if ($("wChkRelaxedDraft")) {
        $("wChkRelaxedDraft").disabled = !basaltCap;
        if ($("wChkRelaxedDraft").parentElement) $("wChkRelaxedDraft").parentElement.title = tip;
      }
      $("wModelSub").textContent = `${(st.model_name || "").replace(/\.(basalt|gguf)$/i, "")} · ${modeLbl}`;
      $("wStatePill").className = `state-pill ${serviceState}`;
      $("wStateText").textContent = serviceState === "running" ? "服务就绪" : (serviceState === "loading" ? "加载中…" : "已停止");
      const vb = $("wVisionBadge");
      if (vb && st.vision) {
        vb.className = `v4-badge ${st.vision.available ? "ready" : ""}`;
        vb.textContent = st.vision.available ? `mmproj 已就绪` : "视觉未就绪";
      }
      const qb = $("wQueueBadge");
      if (qb && st.scheduler) {
        qb.textContent = `并发 ${st.scheduler.active_count || 0} / 排队 ${st.scheduler.queued_count || 0}`;
      }
    } catch {
      serviceState = "offline";
      $("wStatePill").className = "state-pill stopped";
      $("wStateText").textContent = "连接中断";
      $("wModelSub").textContent = "自动重试中" + (lastContact ? " · 上次更新 " + lastContact : "");
      $("wVisionBadge").textContent = "视觉: —";
      $("wQueueBadge").textContent = "队列 —";
    } finally { checking = false; }
  }

  function renderPendingImages() {
    const strip = $("wImgPreviews");
    if (!strip) return;
    strip.innerHTML = pendingImages.map((img, i) => `
      <div class="img-thumb-wrap" title="${esc(img.name || "图片")}">
        <img src="${esc(img.dataUrl)}" alt="preview" />
        <button type="button" class="img-thumb-del" data-rm-img="${i}">×</button>
      </div>
    `).join("");
  }

  function addImageFiles(fileList) {
    S.attachImages(fileList, pendingImages, renderPendingImages, toast);
  }

  async function send() {
    const text = ($("wInput").value || "").trim();
    if ((!text && !pendingImages.length) || busy) return;
    if (serviceState !== "running") { toast("请先在总控台启动推理服务"); return; }
    const c = cur();
    if (pendingImages.some(img => !img.dataUrl)) { toast("正在读取图片，请稍候"); return; }
    const attached = pendingImages.slice();
    pendingImages = [];
    renderPendingImages();
    if (!c.messages.length) c.title = (text || "[图片对话]").slice(0, 18);
    const userContent = attached.length
      ? [{ type: "text", text: text || "请描述这张图片的内容。" }, ...attached.map((im) => ({ type: "image_url", image_url: { url: im.dataUrl } }))]
      : text;
    c.messages.push({ role: "user", content: userContent, display_text: text, images: attached.map((x) => x.dataUrl) });
    const asst = { role: "assistant", content: "", reasoning_content: "", timings: null };
    c.messages.push(asst);
    $("wInput").value = "";
    drawList(); drawMsgs(); resetKpi(true);

    busy = true;
    abortCtrl = new AbortController();
    activeRequestId = S.makeRequestId();
    const myRequestId = activeRequestId;
    $("wSend").style.display = "none"; $("wStop").style.display = "inline-flex";
    const box = $("wMessages");
    if (!chatScroller) chatScroller = S.createSmartScroller(box, 48);
    chatScroller.pin();
    const bubbles = $$(".msg.assistant .msg-bubble", box);
    const live = bubbles[bubbles.length - 1];
    const exp = $("wExpandThink").checked;
    const renderer = S.createIncrementalRenderer(live, { expandThink: exp, codeActions: false, scroller: chatScroller });

    try {
      const samp = getSamplingPayload();
      const contExtra = S.continuationOverrides ? S.continuationOverrides(c.messages, samp.max_tokens) : {};
      const resp = await fetch("/v1/chat/completions", {
        method: "POST",
        headers: { "Content-Type": "application/json", "X-Request-Id": myRequestId },
        signal: abortCtrl.signal,
        body: JSON.stringify({
          model: "MaxNova",
          messages: S.apiHistory(c.messages),
          stream: true,
          ...samp,
          ...contExtra,
        }),
      });
      if (!resp.ok) throw new Error((await resp.json().catch(() => ({}))).error || `HTTP ${resp.status}`);
      const reader = resp.body.getReader(), dec = new TextDecoder("utf-8", { fatal: false });
      let finishReason = null;
      const sse = S.createSseLineParser((p) => {
        if (activeRequestId !== myRequestId || abortCtrl.signal.aborted) return;
        let obj; try { obj = JSON.parse(p); } catch { throw Error("流数据格式异常"); }
        if (obj.error) throw Error(obj.error.message || String(obj.error));
        finishReason = obj.choices?.[0]?.finish_reason ?? finishReason;
        if (obj.progress && activeId === c.id) {
          const pr = obj.progress;
          if (pr.phase === "resume") {
            const pTot = Number(pr.prompt_tokens || 0);
            const reused = Number(pr.reused || 0);
            const pfN = Math.max(0, pTot - reused);
            $("wkKV").textContent = pTot > 0 ? `命中 ${reused} + 预填 ${pfN} (${pr.kv_hit_pct ?? 0}%)` : `${reused} (${pr.kv_hit_pct ?? 0}%)`;
          }
          if (pr.phase === "prefill") $("wkPP").textContent = pr.tok_s > 0 ? `${fmt(pr.tok_s)} t/s` : `${pr.read}/${pr.total}`;
        }
        if (obj.live && activeId === c.id) {
          $("wkTG").textContent = obj.live.avg_tg > 0 ? `${fmt(obj.live.avg_tg)} t/s` : "…";
          if (obj.live.ttft_ms != null) $("wkTTFT").textContent = `${Math.round(obj.live.ttft_ms)} ms`;
          if (obj.live.prompt_tokens > 0) {
            const reused = Number(obj.live.reused || 0);
            const pfN = Math.max(0, Number(obj.live.prompt_tokens) - reused);
            $("wkKV").textContent = `命中 ${reused} + 预填 ${pfN} (${((reused * 100) / obj.live.prompt_tokens).toFixed(1)}%)`;
          }
        }
        const rDelta = obj.choices?.[0]?.delta?.reasoning_content;
        if (rDelta) {
          asst.reasoning_content = (asst.reasoning_content || "") + rDelta;
          renderer.push(asst.content, asst.reasoning_content);
        }
        const delta = obj.choices?.[0]?.delta?.content;
        if (delta) {
          asst.content += delta;
          renderer.push(asst.content, asst.reasoning_content || "");
        }
        const tcDelta = obj.choices?.[0]?.delta?.tool_calls;
        if (Array.isArray(tcDelta) && tcDelta.length) {
          asst.tool_calls = asst.tool_calls || [];
          for (const item of tcDelta) {
            if (item && typeof item.index === "number") {
              const slot = asst.tool_calls[item.index] || (asst.tool_calls[item.index] = { id: item.id || "", type: item.type || "function", function: { name: "", arguments: "" } });
              if (item.id) slot.id = item.id;
              if (item.function?.name) slot.function.name += item.function.name;
              if (item.function?.arguments) slot.function.arguments += item.function.arguments;
            } else {
              asst.tool_calls.push(item);
            }
          }
        }
        if (obj.timings) {
          asst.timings = obj.timings;
          if (!(activeId === c.id)) return;
          const t = obj.timings;
          const kv = S.kvBreakdownFromTimings(t);
          const draft = S.draftStatsFromTimings(t);
          $("wkPP").textContent = (kv.prefillTokens === 0 && kv.reusedTokens > 0) ? "缓存直出" : `${fmt(t.prefill_tok_s)} t/s`;
          $("wkTG").textContent = `${fmt(t.decode_tok_s)} t/s`;
          $("wkTTFT").textContent = t.ttft_model_ms != null ? `${Math.round(t.ttft_model_ms)} ms` : "—";
          $("wkKV").textContent = kv.label;
          $("wkDraft").textContent = draft.label || "—";
          $("wkExp").textContent = t.expert_hit_pct != null ? `${t.expert_hit_pct}%` : "—";
        }
      });
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        sse.feed(dec.decode(value, { stream: true }));
      }
      sse.feed(dec.decode());
      sse.flush();
      abortCtrl.signal.throwIfAborted();
      if (!sse.done) throw Error("连接提前结束，回答不完整");
      if (["error", "cancelled", "canceled", "abort", "aborted"].includes(finishReason))
        throw Error("生成未完成：" + finishReason);
      asst.finishReason = finishReason;
      if (finishReason === "length") asst.uiError = "达到生成长度上限，回答不完整";
      if (!asst.timings && activeId === c.id) resetKpi(false);
      asst.stream_metrics = renderer.flush();
      window.__MAXNOVA_STREAM_METRICS__ = asst.stream_metrics;
    } catch (ex) {
      renderer.cancel();
      const stopped = abortCtrl.signal.aborted;
      asst.uiError = stopped ? "已停止生成" : "生成失败：" + ex.message;
      if (!stopped) toast(asst.uiError);
      asst.stream_metrics = renderer.snapshot();
      if (activeId === c.id) resetKpi(false);
    } finally {
      historyUI.save(c);
      if (activeId === c.id) drawMsgs();
      renderer.cancel();
      if (activeRequestId === myRequestId) {
        activeRequestId = "";
        busy = false;
        historyUI.resume();
        abortCtrl = null;
        $("wSend").style.display = "inline-flex"; $("wStop").style.display = "none";
      }
    }
  }

  historyUI.init();
  $("wNewChat").addEventListener("click", historyUI.create);
  $("wClearAll").addEventListener("click", () => historyUI.remove());
  $("wConvList").addEventListener("click", (e) => {
    const del = e.target.closest("[data-del]");
    if (del) return historyUI.remove(del.dataset.del);
    const item = e.target.closest("[data-cid]");
    if (item) historyUI.choose(item.dataset.cid);
  });
  $("wToggleParams").addEventListener("click", () => $("wChatLayout").classList.toggle("params-open"));
  $("wCloseParams").addEventListener("click", () => $("wChatLayout").classList.remove("params-open"));
  for (const [r, v] of [["wrMax", "wvMax"], ["wrTemp", "wvTemp"], ["wrTopP", "wvTopP"], ["wrTopK", "wvTopK"], ["wrMinP", "wvMinP"], ["wrRep", "wvRep"], ["wrFreqPen", "wvFreqPen"], ["wrPresPen", "wvPresPen"]]) {
    $(r)?.addEventListener("input", (e) => { if ($(v)) $(v).textContent = e.target.value; });
  }
  for (const b of $$("[data-wp]")) {
    b.addEventListener("click", () => {
      const p = PRESETS[b.dataset.wp]; if (!p) return;
      $("wrMax").value = p.max_tokens; $("wvMax").textContent = p.max_tokens;
      $("wrTemp").value = p.temperature; $("wvTemp").textContent = p.temperature;
      $("wrTopP").value = p.top_p; $("wvTopP").textContent = p.top_p;
      $("wrTopK").value = p.top_k; $("wvTopK").textContent = p.top_k;
      if ($("wrMinP")) { $("wrMinP").value = p.min_p; $("wvMinP").textContent = p.min_p; }
      $("wrRep").value = p.repetition_penalty; $("wvRep").textContent = p.repetition_penalty;
      if ($("wrFreqPen")) { $("wrFreqPen").value = p.frequency_penalty; $("wvFreqPen").textContent = p.frequency_penalty; }
      if ($("wrPresPen")) { $("wrPresPen").value = p.presence_penalty; $("wvPresPen").textContent = p.presence_penalty; }
      if ($("wInpPenLastN")) $("wInpPenLastN").value = p.penalty_last_n;
      for (const x of $$("[data-wp]")) x.classList.toggle("active", x === b);
    });
  }
  $("wSend").addEventListener("click", send);
  $("wStop").addEventListener("click", () => {
    const rid = activeRequestId;
    abortCtrl?.abort();
    if (rid) S.notifyBackendCancel(rid);
  });
  $("wInput").addEventListener("keydown", (e) => {
    if (e.isComposing || e.keyCode === 229) return;
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(); }
  });
  $("wBtnAttachImg")?.addEventListener("click", () => $("wImgFile")?.click());
  $("wImgFile")?.addEventListener("change", (e) => { addImageFiles(e.target.files); e.target.value = ""; });
  $("wImgPreviews")?.addEventListener("click", (e) => {
    const rm = e.target.closest("[data-rm-img]");
    if (!rm) return;
    pendingImages.splice(Number(rm.dataset.rmImg), 1);
    renderPendingImages();
  });
  const wComposer = document.querySelector(".chat-composer");
  wComposer?.addEventListener("dragover", (e) => { e.preventDefault(); wComposer.classList.add("drag-over"); });
  wComposer?.addEventListener("dragleave", () => wComposer.classList.remove("drag-over"));
  wComposer?.addEventListener("drop", (e) => {
    e.preventDefault();
    wComposer.classList.remove("drag-over");
    if (e.dataTransfer?.files?.length) addImageFiles(e.dataTransfer.files);
  });
  $("wInput")?.addEventListener("paste", (e) => {
    const items = e.clipboardData?.items || [];
    const imgFiles = [];
    for (const it of items) {
      if (it.kind === "file" && it.type.startsWith("image/")) {
        const f = it.getAsFile();
        if (f) imgFiles.push(f);
      }
    }
    if (imgFiles.length) addImageFiles(imgFiles);
  });

  syncStatus();
  setInterval(syncStatus, 2500);
})();
