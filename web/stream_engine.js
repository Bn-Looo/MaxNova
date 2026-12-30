/* MaxNova G01+G02 Shared Streaming & Telemetry Engine (zero-dependency, browser + Node testable) */
(function (root, factory) {
  const api = factory();
  if (typeof module === "object" && module.exports) {
    module.exports = api;
  }
  if (root) {
    root.MaxNovaStream = api;
  }
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  "use strict";

  function escHtml(s) {
    return String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function fmtNum(v, digits = 1) {
    const n = Number(v);
    return Number.isFinite(n) ? n.toFixed(digits) : "—";
  }

  // ==================== G01: REAL TIMING & MODE ALIGNMENT ====================

  function draftStatsFromTimings(t) {
    if (!t || typeof t !== "object") {
      return { offered: 0, accepted: 0, pct: null, label: "" };
    }
    const offRaw = t.drafts_offered ?? t.draft_prop ?? 0;
    const accRaw = t.drafts_accepted ?? t.draft_acc ?? 0;
    const offered = Number.isFinite(Number(offRaw)) ? Number(offRaw) : 0;
    const accepted = Number.isFinite(Number(accRaw)) ? Number(accRaw) : 0;
    let pct = null;
    if (t.draft_accept_pct != null && Number.isFinite(Number(t.draft_accept_pct))) {
      pct = Number(t.draft_accept_pct);
    } else if (offered > 0) {
      pct = Number(((accepted * 100) / offered).toFixed(1));
    }
    let label = "";
    const specLow = String(t.spec_mode || "").trim().toLowerCase();
    const draftTag = specLow.includes("dflash") ? "DFlash2" : "MTP";
    if (offered > 0) {
      label = `${draftTag} ${accepted}/${offered} (${pct != null ? pct.toFixed(1) : "0.0"}%)`;
    } else if (pct != null) {
      label = `${draftTag} ${pct.toFixed(1)}%`;
    }
    return { offered, accepted, pct, label };
  }

  function resolveExecModeLabel(t, fallbackMode = "", fallbackBackendLabel = "", fallbackSpecMode = "") {
    const mode = String((t && t.mode) || fallbackMode || "").trim().toLowerCase();
    const rawSpec = String((t && t.spec_mode) || "").trim();
    const spec = (rawSpec && rawSpec.toLowerCase() !== "unknown")
      ? rawSpec
      : String(fallbackSpecMode || "").trim();
    const specLow = spec.toLowerCase();
    const draft = draftStatsFromTimings(t);
    const hasDraft = draft.offered > 0 || (t && Number(t.windows || 0) > 0);

    if (mode === "egpu") {
      const tag = spec && specLow !== "unknown" ? `Basalt ${spec}` : "Basalt";
      return hasDraft ? `${tag} · 投机` : tag;
    }
    if (mode === "dual_gguf") {
      if (specLow === "t1" || specLow === "t1_greedy" || specLow === "off" || specLow === "no-spec") return "双卡 GGUF 回退 T1";
      if (specLow.includes("dflash")) return "双卡 GGUF DFlash2";
      if (/^mtp\d+/i.test(spec)) return `双卡 GGUF ${spec.toUpperCase()}`;
      if (specLow.includes("mtp") || hasDraft) {
        const gMatch = spec.match(/gamma[=_]?(\d+)/i);
        return gMatch ? `双卡 GGUF MTP γ=${gMatch[1]}` : "双卡 GGUF MTP";
      }
      return "双卡 GGUF";
    }
    if (mode === "igpu") {
      if (specLow === "t1" || specLow === "t1_greedy" || specLow === "off" || specLow === "no-spec") return "核显 回退 T1";
      if (specLow.includes("dflash")) return "核显 DFlash2";
      if (/^mtp(\d+)$/i.test(spec)) {
        const m = spec.match(/^mtp(\d+)$/i);
        return `核显 MTP γ=${m[1]}`;
      }
      if (specLow.includes("mtp") || hasDraft) {
        const gMatch = spec.match(/gamma[=_]?(\d+)/i);
        return gMatch ? `核显 MTP γ=${gMatch[1]}` : "核显 MTP";
      }
      return "核显 回退 T1";
    }
    return String(fallbackBackendLabel || mode || "MaxNova");
  }

  function kvBreakdownFromTimings(t) {
    if (!t || typeof t !== "object") {
      return { promptTokens: 0, reusedTokens: 0, prefillTokens: 0, hitPct: 0, label: "—" };
    }
    const promptTokens = Math.max(0, Number(t.prompt_tokens || 0));
    const reusedTokens = Math.max(0, Number(t.reused_tokens || 0));
    const prefillTokens = t.prompt_read != null
      ? Math.max(0, Number(t.prompt_read))
      : Math.max(0, promptTokens - reusedTokens);
    const hitPct = t.kv_hit_pct != null && Number.isFinite(Number(t.kv_hit_pct))
      ? Number(t.kv_hit_pct)
      : (promptTokens > 0 ? Number(((reusedTokens * 100) / promptTokens).toFixed(1)) : 0);
    const label = `KV 命中 ${reusedTokens} tok + 预填 ${prefillTokens} tok (${hitPct}%)`;
    return { promptTokens, reusedTokens, prefillTokens, hitPct, label };
  }

  function formatAssistantMeta(t, fallbackMode = "", fallbackBackendLabel = "") {
    if (!t || typeof t !== "object") return "";
    const modeLabel = resolveExecModeLabel(t, fallbackMode, fallbackBackendLabel);
    const kv = kvBreakdownFromTimings(t);
    const draft = draftStatsFromTimings(t);
    // Strict G01: Decode tok/s uses committed output tokens / real decode ms (never rejected drafts)
    const decTps = Number(t.decode_tok_s || 0);
    const ppText = (kv.prefillTokens === 0 && kv.reusedTokens > 0)
      ? "缓存直出"
      : `${fmtNum(t.prefill_tok_s, 1)} t/s`;
    const parts = [
      modeLabel,
      `PP ${ppText}`,
      `TG ${fmtNum(decTps, 1)} t/s`,
      `TTFT ${Math.round(Number(t.ttft_model_ms || 0))}ms`,
      kv.label,
    ];
    if (draft.label) parts.push(draft.label);
    parts.push(`${Number(t.completion_tokens || 0)} tok`);
    return parts.join(" · ");
  }

  function makeRequestId() {
    if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
      return "chatcmpl-" + crypto.randomUUID().replace(/-/g, "").slice(0, 12);
    }
    return "chatcmpl-" + Date.now().toString(36) + Math.random().toString(16).slice(2, 8);
  }

  function notifyBackendCancel(requestId) {
    if (!requestId || typeof fetch !== "function") return;
    try {
      fetch("/api/chat/cancel", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ request_id: requestId }),
        keepalive: true,
      }).catch(() => {});
    } catch {}
  }

  // ==================== G02: INLINE MARKDOWN & BLOCK PARSING ====================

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
    return out
      .join("<br>")
      .replace(/<br>(<(?:div|table|h[1-4]|blockquote|hr)\b)/g, "$1")
      .replace(/(<\/(?:div|table|h[1-4]|blockquote)>|<hr class="md-hr">)<br>/g, "$1");
  }

  function extractThinkAndBody(text, reasoning = "") {
    const raw = String(text || "");
    let think = String(reasoning || "").trim();
    let body = raw;
    const trimmed = raw.trimStart();
    if (trimmed.startsWith("<think>")) {
      const o = raw.indexOf("<think>");
      const c = raw.indexOf("</think>", o + 7);
      if (c !== -1) {
        const it = raw.slice(o + 7, c).trim();
        think = think ? `${think}\n${it}` : it;
        body = (raw.slice(0, o) + raw.slice(c + 8)).trim();
      } else {
        const it = raw.slice(o + 7).trim();
        think = think ? `${think}\n${it}` : it;
        body = raw.slice(0, o).trim();
      }
    }
    return { think, body };
  }

  /**
   * Partition body text into frozen closed blocks + 1 active tail block.
   * Guarantees zero loss / zero duplication: concatenating raw slices reproduces body exactly.
   */
  function splitIncrementalBlocks(body) {
    const src = String(body || "");
    const blocks = [];
    const n = src.length;
    let i = 0;
    let mdStart = 0;

    function pushClosedMd(endIdx) {
      if (endIdx <= mdStart) return;
      const chunk = src.slice(mdStart, endIdx);
      // Split completed markdown paragraphs on double newline (\n\n) so very long prose also freezes
      let pStart = 0;
      while (pStart < chunk.length) {
        const sep = chunk.indexOf("\n\n", pStart);
        if (sep === -1) {
          blocks.push({ type: "md", text: chunk.slice(pStart), closed: true });
          break;
        }
        blocks.push({ type: "md", text: chunk.slice(pStart, sep + 2), closed: true });
        pStart = sep + 2;
      }
      mdStart = endIdx;
    }

    while (i < n) {
      const fenceIdx = src.indexOf("```", i);
      if (fenceIdx === -1) break;
      pushClosedMd(fenceIdx);
      const closeIdx = src.indexOf("```", fenceIdx + 3);
      if (closeIdx === -1) {
        // Unclosed streaming code fence at tail
        blocks.push({ type: "code", text: src.slice(fenceIdx + 3), closed: false });
        mdStart = n;
        i = n;
        break;
      }
      blocks.push({ type: "code", text: src.slice(fenceIdx + 3, closeIdx), closed: true });
      mdStart = closeIdx + 3;
      i = mdStart;
    }

    if (mdStart < n) {
      const tail = src.slice(mdStart);
      let pStart = 0;
      while (pStart < tail.length) {
        const sep = tail.indexOf("\n\n", pStart);
        if (sep === -1) {
          blocks.push({ type: "md", text: tail.slice(pStart), closed: false });
          break;
        }
        blocks.push({ type: "md", text: tail.slice(pStart, sep + 2), closed: true });
        pStart = sep + 2;
      }
    }
    return blocks;
  }

  function renderCodeBlockHtml(innerRaw, withActions = false) {
    const nlIdx = innerRaw.indexOf("\n");
    const lang = nlIdx !== -1 ? innerRaw.slice(0, nlIdx).trim().toLowerCase() : "";
    const code = nlIdx !== -1 ? innerRaw.slice(nlIdx + 1) : innerRaw;
    let actions = "";
    if (withActions) {
      const isPreviewable = lang === "html" || lang === "svg" || lang === "htm" || (!lang && /^\s*(<!doctype|<html|<svg)/i.test(code));
      const previewBtn = isPreviewable ? `<button type="button" class="btn btn-xs code-preview-btn" data-preview-code>预览 HTML</button>` : "";
      actions = `<div class="code-actions">${previewBtn}<button type="button" class="btn btn-xs code-copy-btn" data-copy-code>复制</button></div>`;
    }
    const head = `<div class="code-block-head"><span class="code-lang mono">${escHtml(lang || "code")}</span>${actions}</div>`;
    return `<div class="code-block-wrap">${head}<pre><code>${escHtml(code)}</code></pre></div>`;
  }

  function renderRichContent(text, expandThink = false, reasoning = "", opts = {}) {
    const withActions = Boolean(opts && opts.codeActions);
    const { think, body } = extractThinkAndBody(text, reasoning);
    let html = "";
    if (think) {
      html += `<details class="think-box" ${expandThink ? "open" : ""}><summary>深度思考（${think.length} 字）</summary><div class="think-body">${escHtml(think)}</div></details>`;
    }
    if (body) {
      const blocks = splitIncrementalBlocks(body);
      html += blocks.map((b) => (b.type === "code" ? renderCodeBlockHtml(b.text, withActions) : renderMarkdownBlock(b.text))).join("");
    }
    return html || `<span style="color:var(--text-3)">…</span>`;
  }

  // ==================== G02: SMART AUTO-SCROLL ====================

  function createSmartScroller(scrollEl, thresholdPx = 48) {
    let stickToBottom = true;
    const onScroll = () => {
      if (!scrollEl) return;
      const dist = scrollEl.scrollHeight - scrollEl.scrollTop - scrollEl.clientHeight;
      stickToBottom = dist <= thresholdPx;
    };
    if (scrollEl && typeof scrollEl.addEventListener === "function") {
      scrollEl.addEventListener("scroll", onScroll, { passive: true });
    }
    return {
      isSticking() { return stickToBottom; },
      pin() { stickToBottom = true; },
      scrollIfPinned() {
        if (scrollEl && stickToBottom) {
          scrollEl.scrollTop = scrollEl.scrollHeight;
        }
      },
      destroy() {
        if (scrollEl && typeof scrollEl.removeEventListener === "function") {
          scrollEl.removeEventListener("scroll", onScroll);
        }
      },
    };
  }

  // ==================== G02: INCREMENTAL STREAM RENDERER + rAF COALESCER ====================

  function createIncrementalRenderer(containerEl, opts = {}) {
    const expandThink = Boolean(opts.expandThink);
    const codeActions = Boolean(opts.codeActions);
    const scroller = opts.scroller || null;
    const nowFn = opts.now || (() => (typeof performance !== "undefined" ? performance.now() : Date.now()));
    const rafFn = opts.raf || ((cb) => (typeof requestAnimationFrame === "function" ? requestAnimationFrame(cb) : setTimeout(cb, 16)));
    const cafFn = opts.caf || ((id) => (typeof cancelAnimationFrame === "function" ? cancelAnimationFrame(id) : clearTimeout(id)));

    const reqStartMs = nowFn();
    const metrics = {
      reqStartMs,
      firstChunkMs: null,
      firstPaintMs: null,
      firstPaintLagMs: null,
      chunkCount: 0,
      totalChars: 0,
      renderCount: 0,
      frozenBlockCount: 0,
      totalRenderMs: 0,
      maxRenderMs: 0,
      avgRenderMs: 0,
    };

    // DOM nodes cached across frames so closed blocks & <details> are never rebuilt
    let thinkDetails = null;
    let thinkSummary = null;
    let thinkBody = null;
    let bodyWrap = null;
    let frozenNodes = []; // DOM nodes for closed blocks already committed
    let tailNode = null;
    let tailType = "";
    let tailLang = "";
    let tailCodeEl = null;

    let latestContent = "";
    let latestReasoning = "";
    let dirty = false;
    let rafId = null;
    let firstPainted = false;

    function ensureRoot() {
      if (!containerEl) return;
      if (bodyWrap && bodyWrap.parentNode === containerEl) return;
      containerEl.innerHTML = "";
      bodyWrap = document.createElement("div");
      bodyWrap.className = "mn-stream-body";
      containerEl.appendChild(bodyWrap);
    }

    function updateThinkDom(thinkText) {
      if (!containerEl || !thinkText) return;
      if (!thinkDetails) {
        thinkDetails = document.createElement("details");
        thinkDetails.className = "think-box";
        if (expandThink) thinkDetails.open = true;
        thinkSummary = document.createElement("summary");
        thinkBody = document.createElement("div");
        thinkBody.className = "think-body";
        thinkDetails.appendChild(thinkSummary);
        thinkDetails.appendChild(thinkBody);
        containerEl.insertBefore(thinkDetails, bodyWrap || null);
      }
      thinkSummary.textContent = `深度思考（${thinkText.length} 字）`;
      if (thinkBody.textContent !== thinkText) {
        thinkBody.textContent = thinkText;
      }
    }

    function makeBlockEl(block) {
      const wrapper = document.createElement("div");
      wrapper.className = "mn-stream-block";
      wrapper.innerHTML = block.type === "code"
        ? renderCodeBlockHtml(block.text, codeActions)
        : renderMarkdownBlock(block.text);
      return wrapper;
    }

    function updateTailEl(block) {
      if (!bodyWrap) return;
      if (block.type === "code") {
        const nlIdx = block.text.indexOf("\n");
        const lang = nlIdx !== -1 ? block.text.slice(0, nlIdx).trim().toLowerCase() : "";
        const code = nlIdx !== -1 ? block.text.slice(nlIdx + 1) : block.text;
        // Fast path: reuse <pre><code> node and update textContent directly!
        if (tailNode && tailType === "code" && tailLang === lang && tailCodeEl) {
          tailCodeEl.textContent = code;
          return;
        }
        if (tailNode && tailNode.parentNode === bodyWrap) bodyWrap.removeChild(tailNode);
        tailNode = makeBlockEl(block);
        tailType = "code";
        tailLang = lang;
        tailCodeEl = tailNode.querySelector("pre code");
        bodyWrap.appendChild(tailNode);
        return;
      }
      // Markdown tail block
      if (!tailNode || tailType !== "md") {
        if (tailNode && tailNode.parentNode === bodyWrap) bodyWrap.removeChild(tailNode);
        tailNode = document.createElement("div");
        tailNode.className = "mn-stream-tail-md";
        tailType = "md";
        tailLang = "";
        tailCodeEl = null;
        bodyWrap.appendChild(tailNode);
      }
      tailNode.innerHTML = renderMarkdownBlock(block.text);
    }

    function paintNow() {
      const t0 = nowFn();
      if (containerEl) {
        ensureRoot();
        const { think, body } = extractThinkAndBody(latestContent, latestReasoning);
        if (think) updateThinkDom(think);

        const blocks = body ? splitIncrementalBlocks(body) : [];
        let closedCount = 0;
        while (closedCount < blocks.length && blocks[closedCount].closed) {
          closedCount++;
        }

        // Append newly closed blocks once and freeze them forever
        while (frozenNodes.length < closedCount) {
          const b = blocks[frozenNodes.length];
          const el = makeBlockEl(b);
          bodyWrap.insertBefore(el, tailNode || null);
          frozenNodes.push(el);
        }
        metrics.frozenBlockCount = frozenNodes.length;

        // Render only the single trailing active block (if any)
        if (closedCount < blocks.length) {
          updateTailEl(blocks[closedCount]);
        } else if (tailNode && tailNode.parentNode === bodyWrap) {
          bodyWrap.removeChild(tailNode);
          tailNode = null;
          tailType = "";
          tailLang = "";
          tailCodeEl = null;
        }
      }

      if (scroller) scroller.scrollIfPinned();

      const dt = Math.max(0, nowFn() - t0);
      metrics.renderCount++;
      metrics.totalRenderMs += dt;
      if (dt > metrics.maxRenderMs) metrics.maxRenderMs = dt;
      metrics.avgRenderMs = metrics.totalRenderMs / metrics.renderCount;
      if (!firstPainted) {
        firstPainted = true;
        metrics.firstPaintMs = nowFn();
        metrics.firstPaintLagMs = metrics.firstChunkMs != null
          ? Number((metrics.firstPaintMs - metrics.firstChunkMs).toFixed(2))
          : 0;
      }
      dirty = false;
    }

    function onFrame() {
      rafId = null;
      if (dirty) paintNow();
    }

    return {
      metrics,
      push(content, reasoning = "") {
        const now = nowFn();
        latestContent = String(content || "");
        latestReasoning = String(reasoning || "");
        metrics.chunkCount++;
        metrics.totalChars = latestContent.length + latestReasoning.length;
        if (metrics.firstChunkMs == null && metrics.totalChars > 0) {
          metrics.firstChunkMs = now;
        }
        // G02: Zero-buffer first token! Paint synchronously on first visible or reasoning text
        if (!firstPainted && metrics.totalChars > 0) {
          paintNow();
          return;
        }
        dirty = true;
        if (rafId == null) {
          rafId = rafFn(onFrame);
        }
      },
      flush() {
        if (rafId != null) {
          cafFn(rafId);
          rafId = null;
        }
        if (dirty || (!firstPainted && (latestContent || latestReasoning))) {
          paintNow();
        }
        return this.snapshot();
      },
      cancel() {
        if (rafId != null) {
          cafFn(rafId);
          rafId = null;
        }
        dirty = false;
      },
      snapshot() {
        return {
          frontend_ttft_ms: metrics.firstPaintMs != null ? Number((metrics.firstPaintMs - metrics.reqStartMs).toFixed(1)) : null,
          first_paint_lag_ms: metrics.firstPaintLagMs,
          chunks: metrics.chunkCount,
          render_frames: metrics.renderCount,
          frozen_blocks: metrics.frozenBlockCount,
          avg_render_ms: Number(metrics.avgRenderMs.toFixed(3)),
          max_render_ms: Number(metrics.maxRenderMs.toFixed(3)),
        };
      },
    };
  }

  /**
   * Robust SSE line parser supporting chunk boundaries & trailing line flush on EOF.
   */
  function createSseLineParser(onData) {
    let done = false;
    let buf = "";
    return {
      get done() { return done; },
      feed(chunkText) {
        buf += chunkText;
        const lines = buf.split("\n");
        buf = lines.pop() || "";
        for (const ln of lines) {
          const clean = ln.endsWith("\r") ? ln.slice(0, -1) : ln;
          if (!clean.startsWith("data:")) continue;
          const payload = clean.slice(5).trim();
          if (payload === "[DONE]") done = true;
          if (!payload || done) continue;
          onData(payload);
        }
      },
      flush() {
        if (!buf) return;
        const clean = buf.endsWith("\r") ? buf.slice(0, -1) : buf;
        buf = "";
        if (!clean.startsWith("data:")) return;
        const payload = clean.slice(5).trim();
        if (payload === "[DONE]") done = true;
        if (!payload || done) return;
        onData(payload);
      },
    };
  }

  // Both entry points use the original v3 format. Serialize read/merge/write across tabs.
  function createHistory(ui) {
    const key = "maxnova_v3_convs";
    const input = document.getElementById(ui.input);
    const drafts = new Map(), pending = new Map();
    let baseline = new Map(), writing = false, remote = false;
    const id = () => "c-" + makeRequestId();
    const blank = () => ({ id: id(), title: "新对话", messages: [] });
    const version = c => c ? c.uiRevision || JSON.stringify(c) : null;
    function read() {
      const data = JSON.parse(localStorage.getItem(key) ?? "[]");
      if (!Array.isArray(data) || data.some(c => !c?.id || !Array.isArray(c.messages)) ||
          new Set(data.map(c => c.id)).size !== data.length) throw Error("会话格式异常");
      return data;
    }
    const warning = document.createElement("div");
    warning.className = "history-alert";
    warning.setAttribute("role", "alert");
    warning.hidden = true;
    const label = document.createElement("span");
    warning.append(label);
    function action(text, fn) {
      const el = document.createElement("button");
      el.className = "btn btn-xs"; el.textContent = text; el.onclick = fn;
      warning.append(el);
    }
    action("重试", () => pending.size ? flush() : sync());
    action("导出备份", () => download("MaxNova-会话备份.json", JSON.stringify(ui.list()), "application/json"));
    document.body.append(warning);
    function failed(e) {
      label.textContent = e.name === "QuotaExceededError" ? "存储空间不足，未保存。请先导出，再清理旧会话。" :
        "会话读写失败，暂存于本页。请先导出备份。";
      warning.hidden = false;
    }
    function switchTo(next, keep = true) {
      const old = ui.active();
      if (old && keep && (input.value || ui.images().length))
        drafts.set(old, { text: input.value, images: ui.images() });
      const draft = drafts.get(next);
      drafts.delete(next);
      input.value = draft?.text || "";
      ui.setImages(draft?.images || []);
      ui.select(next);
      ui.preview(); ui.reset(false);
      ui.drawList(); ui.draw();
    }
    function sync() {
      if (ui.busy() || pending.size || writing) { remote = true; return; }
      let data;
      try { data = read(); warning.hidden = true; }
      catch (e) { failed(e); return; }
      remote = false;
      const old = ui.active(), found = data.find(c => c.id === old);
      const changed = found && version(found) !== baseline.get(old);
      for (const cid of drafts.keys()) {
        if (!data.some(c => c.id === cid)) drafts.delete(cid);
      }
      baseline = new Map(data.map(c => [c.id, version(c)]));
      if (!found && old && (input.value || ui.images().length)) {
        // A different window removed this conversation. Keep the unsent draft isolated.
        const fresh = blank();
        data.unshift(fresh); ui.select(fresh.id);
        ui.toast("原会话已在其他窗口删除，草稿已移入新对话");
      }
      if (!data.length) data.push(blank());
      ui.replace(data);
      if (!found && ui.active() === old) switchTo(data[0].id, false);
      else { ui.drawList(); if (changed || !found) { ui.reset(false); ui.draw(); } }
    }
    function commit() {
      const data = read(), forks = new Map();
      for (const [cid, local] of pending) {
        const pos = data.findIndex(c => c.id === cid);
        const conflict = version(data[pos]) !== (baseline.get(cid) ?? null);
        if (conflict) {
          if (local) {
            const fork = { ...local, id: id(), title: local.title + " · 本页副本" };
            data.unshift(fork);
            forks.set(cid, fork);
          } else forks.set(cid, null);
        } else if (!local) {
          if (pos >= 0) data.splice(pos, 1);
        } else if (pos < 0) data.unshift(local);
        else data[pos] = local;
      }
      localStorage.setItem(key, JSON.stringify(data));
      for (const [cid, local] of pending) {
        if (local) baseline.set(cid, version(local));
        else baseline.delete(cid);
      }
      // Only change the visible selection after the write succeeds.
      for (const [cid, fork] of forks) {
        remote = true;
        if (fork && ui.active() === cid) ui.select(fork.id);
        ui.toast(fork ? "会话已在另一窗口变更，已另存本页副本" : "其他窗口已更新该会话，未删除");
      }
      pending.clear();
      warning.hidden = true;
    }
    async function flush() {
      if (writing || !pending.size) return;
      writing = true;
      try {
        if (!navigator.locks) throw Error("浏览器缺少跨窗口写锁");
        await navigator.locks.request(key, commit);
      } catch (e) { failed(e); return; }
      finally { writing = false; }
      if (pending.size) flush();
      else if (remote) sync();
    }
    function save(c) {
      c.uiRevision = makeRequestId();
      pending.set(c.id, { ...c, messages: c.messages.slice() });
      flush();
    }
    function create() {
      const c = blank();
      ui.list().unshift(c); switchTo(c.id); save(c);
    }
    function remove(cid) {
      if (ui.busy()) { ui.toast("请先停止生成再删除"); return; }
      const targets = ui.list().filter(c => !cid || cid === c.id);
      if (!targets.length || !confirm(cid ? "确定删除会话「" + targets[0].title + "」？" : "确定清空全部会话？")) return;
      for (const c of targets) { drafts.delete(c.id); pending.set(c.id, null); }
      const left = ui.list().filter(c => cid && cid !== c.id);
      ui.replace(left);
      if (!left.length) {
        const c = blank(); left.push(c); switchTo(c.id, false); save(c);
      } else {
        if (cid === ui.active()) switchTo(left[0].id, false);
        else ui.drawList();
        flush();
      }
    }
    window.addEventListener("storage", e => { if (!e.key || e.key === key) sync(); });
    window.addEventListener("beforeunload", e => {
      if (pending.size) { e.preventDefault(); e.returnValue = ""; }
    });
    function init() {
      let data;
      try { data = read(); } catch (e) { failed(e); data = []; }
      baseline = new Map(data.map(c => [c.id, version(c)]));
      ui.replace(data);
      if (data.length) switchTo(data[0].id);
      else if (warning.hidden) create();
      else { const c = blank(); data.push(c); switchTo(c.id); }
      const layout = input.closest(".chat-layout");
      const composer = input.closest(".chat-composer");
      const resize = () => layout.style.setProperty("--composer-space", (composer.offsetHeight + 5) + "px");
      new ResizeObserver(resize).observe(composer);
      resize();
      const sidebar = layout.querySelector(".chat-sidebar");
      const toggle = document.createElement("button");
      toggle.className = "btn btn-xs history-toggle"; toggle.textContent = "会话";
      toggle.onclick = () => {
        layout.classList.remove("params-open");
        layout.classList.toggle("history-open");
      };
      layout.querySelector(".composer-row").prepend(toggle);
      layout.addEventListener("click", e => {
        if (e.target !== toggle && (!sidebar.contains(e.target) || e.target.closest("[data-cid],button")))
          layout.classList.remove("history-open");
      });
    }
    return { init, save, create, remove, resume() { if (remote) sync(); },
      choose(cid) { if (cid !== ui.active()) switchTo(cid); } };
  }

  function attachImages(files, images, preview, toast) {
    for (const f of Array.from(files || [])) {
      if (!f.type?.startsWith("image/")) continue;
      if (images.length >= 4) { toast("单条消息最多附加 4 张图片"); break; }
      const image = { name: f.name || "paste.png", dataUrl: "" };
      images.push(image);
      const reader = new FileReader();
      reader.onload = () => { image.dataUrl = String(reader.result); preview(); };
      reader.onerror = reader.onabort = () => {
        const i = images.indexOf(image);
        if (i >= 0) images.splice(i, 1);
        preview(); toast("图片读取失败");
      };
      reader.readAsDataURL(f);
    }
  }

  function isLengthStop(m) {
    return Boolean(m && m.role === "assistant" && (
      m.finishReason === "length" ||
      m.timings?.finish_reason === "length" ||
      m.uiError === "达到生成长度上限，回答不完整"
    ));
  }

  function continuationOverrides(messages, maxTokens) {
    const prevAsst = Array.isArray(messages) && messages.length >= 3 ? messages[messages.length - 3] : null;
    if (isLengthStop(prevAsst) && (!prevAsst.content || Number(maxTokens || 0) <= 512)) {
      return { reasoning_effort: "off" };
    }
    return {};
  }

  function apiHistory(messages) {
    const out = [];
    for (const m of messages.slice(0, -1)) {
      // A length stop is valid history, not a transport error. Keep the question even
      // when the model only produced private reasoning before reaching the limit.
      if (isLengthStop(m)) {
        if (m.content) out.push({ role: "assistant", content: m.content });
        continue;
      }
      if (m.role === "assistant" && (m.uiError || (!m.content && !m.tool_calls?.length) ||
          /\n\n\[错误\] [^\n]+$/.test(m.content))) {
        if (out.at(-1)?.role === "user") out.pop();
        continue;
      }
      out.push({ role: m.role, content: m.content });
    }
    return out;
  }

  function download(name, text, type) {
    const a = document.createElement("a");
    const url = URL.createObjectURL(new Blob([text], { type }));
    a.href = url; a.download = name; a.click();
    setTimeout(() => URL.revokeObjectURL(url), 30000);
  }
  function exportMarkdown(c) {
    const md = c.messages.map(m => {
      const content = Array.isArray(m.content) ? m.content.map(p =>
        p.type === "text" ? p.text : p.type === "image_url" ? "[图片附件]" : "").join("\n\n") : m.content;
      return "### " + (m.role === "user" ? "用户" : "MaxNova") + "\n\n" + (content || "") +
        (m.uiError ? "\n\n> " + m.uiError : "");
    }).join("\n\n---\n\n");
    download((c.title || "chat").replace(/[\\/:*?"<>|]/g, "_") + ".md", md, "text/markdown;charset=utf-8");
  }

  // Render the latest turns first. Earlier turns remain accessible without a full reflow.
  function renderTurns(box, messages, render) {
    const batch = 32;
    let start = Math.max(0, messages.length - batch);
    box.innerHTML = messages.slice(start).map(render).join("");
    if (!start) return;
    const more = document.createElement("button");
    more.className = "btn btn-sm older-turns";
    box.prepend(more);
    more.textContent = "加载更早消息（剩余 " + start + " 条）";
    more.onclick = () => {
      const end = start, anchor = more.nextElementSibling;
      const top = anchor.getBoundingClientRect().top;
      start = Math.max(0, end - batch);
      more.insertAdjacentHTML("afterend", messages.slice(start, end).map(render).join(""));
      if (!start) more.remove();
      else more.textContent = "加载更早消息（剩余 " + start + " 条）";
      box.scrollTop += anchor.getBoundingClientRect().top - top;
    };
  }


  return {
    createHistory, attachImages, apiHistory, continuationOverrides, exportMarkdown, renderTurns,
    escHtml,
    fmtNum,
    draftStatsFromTimings,
    resolveExecModeLabel,
    kvBreakdownFromTimings,
    formatAssistantMeta,
    makeRequestId,
    notifyBackendCancel,
    renderInlineMd,
    parseTableRow,
    renderMarkdownBlock,
    extractThinkAndBody,
    splitIncrementalBlocks,
    renderCodeBlockHtml,
    renderRichContent,
    createSmartScroller,
    createIncrementalRenderer,
    createSseLineParser,
  };
});
