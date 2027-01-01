// MaxNova v6.1 - Page 7: System Settings & Read-Only Environment Health Check (#35)

const ESC_MAP = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' };
const esc = (s) => String(s ?? '').replace(/[&<>"]/g, (c) => ESC_MAP[c]);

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

const RAM_TIER_MAP = {
  auto: '自动',
  low: '低内存',
  mid: '中内存',
  medium: '中内存',
  high: '高内存',
  ultra: '超大内存',
};

function formatRamTier(tier) {
  const key = String(tier ?? '').trim().toLowerCase();
  if (!key) return '自动';
  return RAM_TIER_MAP[key] || String(tier);
}

function getCurrentTheme(ctx) {
  const t = ctx.getTheme?.();
  if (t === 'light' || t === 'dark') return t;
  const docTheme = document.documentElement?.dataset?.theme;
  if (docTheme === 'light' || docTheme === 'dark') return docTheme;
  return document.body?.classList?.contains('light') ? 'light' : 'dark';
}

export function mountSettingsPage(container, ctx = {}) {
  const api = ctx.api || defaultApi;
  const toast = ctx.toast || ((m) => console.log('[settings]', m));

  const state = {
    config: {
      theme: getCurrentTheme(ctx),
      monitor_interval_ms: Number(localStorage.getItem('mn.interval') || 2000) || 2000,
      port: null,
      model_dirs: [],
      idle_unload_min: 0,
    },
    versions: {
      app: '—',
      engine: '—',
      update_status: '未检查',
    },
    health: null,
    error: '',
  };

  async function loadAll() {
    state.error = '';
    try {
      const [cfg, health, ver] = await Promise.all([
        api('/api/settings').catch((e) => { state.error = `读取配置失败：${e.message}`; return null; }),
        api('/api/env-check').catch((e) => { state.error = state.error || `环境检查失败：${e.message}`; return null; }),
        api('/api/system/version').catch((e) => { state.error = state.error || `读取版本失败：${e.message}`; return null; }),
      ]);
      if (cfg) {
        const storedInterval = Number(localStorage.getItem('mn.interval') || 2000);
        const safeInterval = [1000, 2000, 5000].includes(storedInterval) ? storedInterval : 2000;
        const parsedPort = cfg.port != null && Number.isFinite(Number(cfg.port)) ? Number(cfg.port) : null;
        state.config = {
          theme: getCurrentTheme(ctx),
          monitor_interval_ms: safeInterval,
          port: parsedPort,
          model_dirs: Array.isArray(cfg.model_dirs) ? cfg.model_dirs : [],
          idle_unload_min: Number(cfg.app?.auto_stop_minutes ?? 0),
        };
        document.body.classList.toggle('light', state.config.theme === 'light');
      }
      if (ver) {
        const engVer = ver.engine_version || ver.engine || '—';
        state.versions = {
          app: ver.semver || ver.version || '—',
          engine: engVer,
          update_status: ver.build_commit
            ? `提交 ${ver.build_commit}`
            : (engVer !== '—' ? `本地发行版 (${engVer})` : '本地发行版'),
        };
      }
      state.health = health;
    } catch (err) {
      state.error = err.message;
    }
    render();
  }

  async function savePatch(patch, okMsg = '设置已保存') {
    try {
      if (patch.theme) {
        ctx.setTheme?.(patch.theme);
        document.body.classList.toggle('light', patch.theme === 'light');
      } else if (patch.monitor_interval_ms) {
        localStorage.setItem('mn.interval', String(patch.monitor_interval_ms));
        api.startPolling?.(patch.monitor_interval_ms);
      } else if (patch.idle_unload_min !== undefined) {
        await api('/api/settings', { method: 'POST', body: { auto_stop_minutes: patch.idle_unload_min } });
      } else {
        throw new Error('当前版本不支持此修改');
      }
      state.config = { ...state.config, ...patch };
      toast(okMsg);
      render();
    } catch (err) {
      state.error = `保存失败：${err.message}`;
      toast(state.error);
      render();
    }
  }

  async function backupConfig() {
    try {
      const res = await api('/api/system/backup', { method: 'POST', body: {} });
      const id = res?.name || res?.backup_id;
      if (!id) throw new Error('后端未返回有效的备份标识');
      toast(`配置已备份 (${id})`);
    } catch (err) {
      toast(`备份失败：${err.message}`);
    }
  }

  async function restoreConfig() {
    try {
      const list = await api('/api/system/backups');
      const backups = Array.isArray(list?.backups) ? list.backups : [];
      if (!backups.length) throw new Error('暂无可用备份');
      const names = backups.map((b, i) => `${i + 1}: ${b.name || b.backup_id}`).join('\n');
      const pick = prompt(`请选择要恢复的备份序号或名称：\n${names}`, '1');
      if (!pick) return;
      const idx = /^\d+$/.test(pick.trim()) ? Number(pick.trim()) - 1 : -1;
      const chosen = idx >= 0 && backups[idx]
        ? backups[idx]
        : backups.find((b) => (b.name || b.backup_id) === pick.trim());
      if (!chosen) throw new Error(`未找到匹配备份：${pick}`);
      const id = chosen.name || chosen.backup_id;
      if (!confirm(`确认从备份「${id}」恢复配置？当前配置将被覆盖。`)) return;
      await api('/api/system/restore', { method: 'POST', body: { name: id, backup_id: id } });
      toast(`已从备份 ${id} 恢复配置`);
      await loadAll();
    } catch (err) {
      toast(`恢复失败：${err.message}`);
    }
  }

  async function resetConfig() {
    if (!confirm('重置主题为深色、刷新间隔为两秒并关闭空闲卸载？')) return;
    try {
      await api('/api/settings', {
        method: 'POST',
        body: { auto_stop_minutes: 0 },
      });
      ctx.setTheme?.('dark');
      document.body.classList.remove('light');
      localStorage.setItem('mn.interval', '2000');
      api.startPolling?.(2000);
      toast('已重置主题、刷新频率和空闲卸载');
      await loadAll();
    } catch (err) {
      toast(`重置失败：${err.message}`);
    }
  }

  function renderHealthCard() {
    const h = state.health;
    if (!h) {
      return `
        <article>
          <div class="bar"><h2>环境健康检查（只读）</h2><button class="small" data-action="refresh">重新检查</button></div>
          <p>暂未获取到环境健康状态。本卡片为只读检测，不会修改驱动、注册表或系统设置。</p>
        </article>
      `;
    }
    const items = Array.isArray(h.checks) ? h.checks : [
      { name: '核显 (iGPU)', ok: !!h.igpu_name, detail: h.igpu_name || '未检测到' },
      { name: '系统内存与档位', ok: h.ram_total_gib != null, detail: h.ram_total_gib != null ? `${Number(h.ram_total_gib).toFixed(1)} GiB (${formatRamTier(h.ram_tier)})` : '未上报' },
      { name: '独显扩展坞 (dGPU)', ok: true, detail: h.dgpu_detected ? '已连接' : '未连接（纯核显模式）' },
      { name: 'GGUF 引擎 (Fusion)', ok: !!h.fusion_exe_found, detail: h.fusion_exe_found ? '已就绪' : '未找到可执行文件' },
      { name: 'EXL3 引擎 (Crucible)', ok: !!h.exl3_exe_found, detail: h.exl3_exe_found ? '已就绪' : '未找到可执行文件' },
      { name: 'HIP 运行时目录', ok: Number(h.hip_runtime_dir_count ?? 0) > 0, detail: `已发现 ${h.hip_runtime_dir_count ?? 0} 个目录` },
      { name: '配置存储', ok: !!h.storage_ready, detail: h.storage_ready ? '可读写' : '不可写' },
    ];
    return `
      <article style="padding:12px 16px">
        <div class="bar" style="margin-bottom:8px">
          <h2 style="font-size:15px">环境健康检查（只读）</h2>
          <div class="row compact">
            <button class="small" data-action="open-diag">打开自检中心</button>
            <button class="small" data-action="refresh">重新检查</button>
          </div>
        </div>
        ${items.length ? `<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:6px 10px">${items.map((c) => `
          <div class="pair" style="padding:5px 9px;border:1px solid var(--border);border-radius:8px;background:var(--field);gap:8px;min-width:0">
            <div style="min-width:0"><h3 style="font-size:12px;line-height:1.3">${esc(c.name || '—')}</h3><p title="${esc(c.detail || '')}" style="margin:1px 0 0;font-size:11px;line-height:1.25;white-space:nowrap;overflow:hidden;text-overflow:ellipsis">${esc(c.detail || '')}</p></div>
            <span class="tag ${c.ok ? '' : 'gray'}" style="font-size:11px;padding:2px 7px;flex-shrink:0;white-space:nowrap">${c.ok ? '正常' : '需关注'}</span>
          </div>
        `).join('')}</div>` : `<p>${esc(h.summary || '已完成检查')}</p>`}
      </article>
    `;
  }

  function render() {
    state.config.theme = getCurrentTheme(ctx);
    const portLabel = state.config.port != null ? `127.0.0.1:${esc(state.config.port)}` : '读取中…';

    container.innerHTML = `
      ${state.error ? `<div class="note warm">${esc(state.error)}</div>` : ''}
      <article>
        <h2>界面与监控</h2>
        <div class="pair setting">
          <div><h3>外观主题</h3><p>切换深色和浅色主题</p></div>
          <select id="mn-set-theme" aria-label="外观主题">
            <option value="dark" ${state.config.theme !== 'light' ? 'selected' : ''}>深色</option>
            <option value="light" ${state.config.theme === 'light' ? 'selected' : ''}>浅色</option>
          </select>
        </div>
        <div class="pair setting">
          <div><h3>实时监控刷新频率</h3><p>控制首页曲线与资源指标轮询间隔</p></div>
          <select id="mn-set-interval" aria-label="刷新频率">
            <option value="1000" ${state.config.monitor_interval_ms === 1000 ? 'selected' : ''}>每秒 (1s)</option>
            <option value="2000" ${state.config.monitor_interval_ms === 2000 ? 'selected' : ''}>每 2 秒</option>
            <option value="5000" ${state.config.monitor_interval_ms === 5000 ? 'selected' : ''}>每 5 秒</option>

          </select>
        </div>
      </article>

      <article>
        <h2>设备与服务</h2>
        <div class="pair setting">
          <div><h3>本机服务端口</h3><p>由启动参数决定，本页只读</p></div>
          <code style="word-break:break-all;overflow-wrap:anywhere">${portLabel}</code>
        </div>
        <div class="pair setting">
          <div><h3>空闲自动卸载</h3><p>长时间无请求时自动释放模型显存与内存</p></div>
          <select id="mn-set-idle" aria-label="空闲自动卸载">
            <option value="0" ${state.config.idle_unload_min === 0 ? 'selected' : ''}>关闭</option>
            <option value="5" ${state.config.idle_unload_min === 5 ? 'selected' : ''}>5 分钟</option>
            <option value="15" ${state.config.idle_unload_min === 15 ? 'selected' : ''}>15 分钟</option>
            <option value="30" ${state.config.idle_unload_min === 30 ? 'selected' : ''}>30 分钟</option>
          </select>
        </div>
        <div class="setting">
          <div class="bar" style="flex-wrap:wrap;gap:8px">
            <h3>模型目录</h3>
            <button class="small" data-action="dirs">打开模型库管理目录</button>
          </div>
          <div style="margin-top:8px;display:grid;gap:6px;min-width:0">
            ${state.config.model_dirs.length
              ? state.config.model_dirs.map((d) => `<div style="min-width:0"><code style="display:block;word-break:break-all;overflow-wrap:anywhere">${esc(d)}</code></div>`).join('')
              : '<small>暂无自定义模型目录</small>'}
          </div>
        </div>
      </article>

      ${renderHealthCard()}

      <article>
        <div class="bar">
          <h2>局域网与远程服务安全</h2>
          <span class="tag gray" id="mn-lan-badge">${esc(state.lan?.enabled ? '已开启共享' : '仅本机 127.0.0.1')}</span>
        </div>
        <div class="note" style="margin-top:10px">
          默认严格绑定本机回环 <code>127.0.0.1</code>，关闭局域网与互联网暴露。开启后远端仅允许访问推理接口 <code>/v1/*</code>，管理接口 <code>/api/*</code> 保持本机硬隔离（403）。严禁在无 TLS/强密钥情况下暴露公网。
        </div>
        <div class="bar" style="margin-top:12px;flex-wrap:wrap;gap:8px">
          <div class="row compact" style="flex-wrap:wrap;gap:8px">
            <button class="small" data-action="lan-refresh">刷新状态与密钥</button>
            <button class="small" data-action="lan-enable">开启局域网共享</button>
            <button class="small" data-action="lan-rotate">轮换访问密钥</button>
            <button class="small" data-action="remote-key-create">创建设备密钥</button>
          </div>
          <button class="small danger" data-action="lan-disable">一键紧急关闭（回退 127.0.0.1）</button>
        </div>
        <div style="margin-top:12px;display:grid;gap:6px" id="mn-remote-keys-box">
          ${Array.isArray(state.remoteKeys) && state.remoteKeys.length
            ? state.remoteKeys.map((k) => `
              <div class="pair" style="padding:8px 10px;border:1px solid var(--border);border-radius:8px;background:var(--field);gap:8px">
                <div style="min-width:0">
                  <b style="font-size:12.5px">${esc(k.label || k.name || k.key_id || '设备密钥')}</b>
                  <small style="margin-left:8px">掩码 ${esc(k.prefix || k.masked || k.key_id || '—')} · RPM ${esc(k.rpm_limit ?? '默认')}</small>
                </div>
                <button class="small danger" data-revoke-key="${esc(k.key_id || k.id || '')}">吊销</button>
              </div>`).join('')
            : '<small>暂无独立多设备密钥（点击「刷新状态与密钥」读取或「创建设备密钥」新建）。</small>'}
        </div>
      </article>

      <article>
        <div class="bar">
          <h2>软件更新与原子回滚</h2>
          <span class="tag gray" id="mn-upd-badge">${esc(state.updater?.update_available ? `可更新至 ${state.updater.target_version}` : '当前版本')}</span>
        </div>
        <div class="note" style="margin-top:10px">
          默认 fail-closed：未配置商用签名密钥前禁止自动实装未签名更新包。可手动输入受控更新清单 URL（HTTPS 或本地隔离测试源）验证检查、下载、校验与原子回滚全链路。
        </div>
        <div class="bar" style="margin-top:12px;flex-wrap:wrap;gap:8px">
          <button class="small" data-action="upd-status">刷新更新状态</button>
          <button class="small" data-action="upd-check">检查更新</button>
          <button class="small" data-action="upd-download">下载更新包</button>
          <button class="small" data-action="upd-apply">校验并升级</button>
          <button class="small danger" data-action="upd-rollback">回滚上一快照</button>
        </div>
        <div style="margin-top:8px"><small id="mn-upd-msg">${esc(state.updater?.message || '尚未检查更新')}</small></div>
      </article>

      <article>
        <h2>版本与配置管理</h2>
        <div class="pair setting"><div><h3>软件版本</h3><p>MaxNova 控制台与桌面端</p></div><span class="tag gray">${esc(state.versions.app)}</span></div>
        <div class="pair setting"><div><h3>引擎版本</h3><p>后端推理引擎标识</p></div><span class="tag gray">${esc(state.versions.engine)}</span></div>
        <div class="pair setting"><div><h3>更新状态</h3><p>手动检查，不会自动下载安装</p></div><span class="tag gray" style="max-width:100%;overflow-wrap:anywhere;word-break:break-all">${esc(state.versions.update_status)}</span></div>
        <div class="bar" style="margin-top:14px;flex-wrap:wrap;gap:8px">
          <div class="row compact" style="flex-wrap:wrap;gap:8px">
            <button class="small" data-action="backup">备份配置</button>
            <button class="small" data-action="restore">恢复备份</button>
          </div>
          <button class="small danger" data-action="reset">恢复默认设置</button>
        </div>
      </article>
    `;

    container.querySelector('#mn-set-theme')?.addEventListener('change', (e) => {
      savePatch({ theme: e.target.value }, '主题已更新');
    });
    container.querySelector('#mn-set-interval')?.addEventListener('change', (e) => {
      savePatch({ monitor_interval_ms: Number(e.target.value) }, '刷新频率已更新');
    });
    container.querySelector('#mn-set-idle')?.addEventListener('change', (e) => {
      savePatch({ idle_unload_min: Number(e.target.value) }, '空闲自动卸载已更新');
    });
    container.querySelector('[data-action="dirs"]')?.addEventListener('click', () => ctx.go?.('models'));
    container.querySelector('[data-action="open-diag"]')?.addEventListener('click', () => (ctx.openDiagnostics || window.MN?.openDiagnostics)?.());
    container.querySelector('[data-action="refresh"]')?.addEventListener('click', loadAll);
    container.querySelector('[data-action="lan-refresh"]')?.addEventListener('click', async () => {
      try {
        const [lanRes, keysRes] = await Promise.allSettled([
          api('/api/lan/status'),
          api('/api/remote/keys'),
        ]);
        if (lanRes.status === 'fulfilled') state.lan = lanRes.value;
        if (keysRes.status === 'fulfilled') {
          state.remoteKeys = Array.isArray(keysRes.value?.keys) ? keysRes.value.keys : (Array.isArray(keysRes.value) ? keysRes.value : []);
        }
        toast(state.lan?.enabled ? '局域网共享当前为开启状态' : '当前仅监听本机 127.0.0.1');
        render();
      } catch (err) { toast(`读取局域网状态失败：${err.message}`); }
    });
    container.querySelector('[data-action="remote-key-create"]')?.addEventListener('click', async () => {
      const label = prompt('输入新设备备注名（如 Laptop / WorkStation）：', 'device-' + (Date.now() % 10000));
      if (!label) return;
      try {
        const res = await api('/api/remote/keys/create', { method: 'POST', body: { label, rpm_limit: 60 } });
        const rawKey = res?.api_key || res?.key || res?.secret;
        if (rawKey && window.MN?.popup) {
          window.MN.popup('新设备密钥（仅显示一次）',
            `<p>请立即妥善保存此密钥，后端仅保存哈希值，关闭后不可再次查看：</p><pre>${esc(rawKey)}</pre>`,
            `<button type="button" class="primary" onclick="MN.copy(${JSON.stringify(rawKey)});MN.closeM()">复制并关闭</button>`
          );
        } else {
          toast('已创建设备密钥');
        }
        const keysRes = await api('/api/remote/keys').catch(() => null);
        if (keysRes) state.remoteKeys = Array.isArray(keysRes?.keys) ? keysRes.keys : [];
        render();
      } catch (err) { toast(`创建密钥失败：${err.message}`); }
    });
    container.querySelectorAll('[data-revoke-key]').forEach((btn) => {
      btn.addEventListener('click', async () => {
        const keyId = btn.dataset.revokeKey;
        if (!keyId || !confirm(`确认吊销密钥 ${keyId}？吊销后立即失效。`)) return;
        try {
          await api('/api/remote/keys/revoke', { method: 'POST', body: { key_id: keyId } });
          state.remoteKeys = (state.remoteKeys || []).filter((k) => (k.key_id || k.id) !== keyId);
          toast('已吊销设备密钥');
          render();
        } catch (err) { toast(`吊销失败：${err.message}`); }
      });
    });
    container.querySelector('[data-action="lan-enable"]')?.addEventListener('click', async () => {
      if (!confirm('确认开启局域网共享？仅在可信私网内使用，并妥善保管访问密钥。')) return;
      try {
        const res = await api('/api/lan/enable', { method: 'POST', body: {} });
        state.lan = res;
        const rawKey = res?.api_key || res?.key;
        if (rawKey && window.MN?.popup) {
          window.MN.popup('局域网访问密钥（仅显示一次）',
            `<p>请立即妥善保存此密钥：</p><pre>${esc(rawKey)}</pre>`,
            `<button type="button" class="primary" onclick="MN.copy(${JSON.stringify(rawKey)});MN.closeM()">复制并关闭</button>`
          );
        }
        toast(res?.message || '已开启局域网共享');
        render();
      } catch (err) { toast(`开启失败：${err.message}`); }
    });
    container.querySelector('[data-action="lan-rotate"]')?.addEventListener('click', async () => {
      if (!confirm('更换后旧密钥立即失效，其他设备需要更新。继续？')) return;
      try {
        const res = await api('/api/lan/rotate', { method: 'POST', body: {} });
        const rawKey = res?.api_key || res?.key;
        if (rawKey && window.MN?.popup) {
          window.MN.popup('轮换后的新密钥（仅显示一次）',
            `<p>旧密钥已立即失效，请保存新密钥：</p><pre>${esc(rawKey)}</pre>`,
            `<button type="button" class="primary" onclick="MN.copy(${JSON.stringify(rawKey)});MN.closeM()">复制并关闭</button>`
          );
        }
        toast('已轮换访问密钥');
      } catch (err) { toast(`轮换失败：${err.message}`); }
    });
    container.querySelector('[data-action="upd-status"]')?.addEventListener('click', async () => {
      try {
        const res = await api('/api/updater/status');
        state.updater = { ...(state.updater || {}), ...res, message: res?.policy?.note || '状态已刷新' };
        toast('已刷新更新器状态');
        render();
      } catch (err) { toast(`读取更新状态失败：${err.message}`); }
    });
    container.querySelector('[data-action="upd-check"]')?.addEventListener('click', async () => {
      const url = (prompt('请输入更新清单 URL（留空检查默认源）：', '') || '').trim();
      const isLocal = /^(http:\/\/(127\.0\.0\.1|localhost)(:\d+)?\/|file:\/\/)/i.test(url);
      const allowLocal = isLocal ? confirm('检测到本地回环/文件测试更新源，是否显式授权本地测试源？') : false;
      state.updaterAllowLocal = allowLocal;
      try {
        const res = await api('/api/updater/check', {
          method: 'POST',
          body: url ? { manifest_url: url, allow_local_test_source: allowLocal } : {},
        });
        state.updater = res;
        toast(res?.update_available ? `发现新版本 ${res.target_version}` : (res?.message || '已是最新版本'));
        render();
      } catch (err) { toast(`检查更新失败：${err.message}`); }
    });
    container.querySelector('[data-action="upd-download"]')?.addEventListener('click', async () => {
      if (!confirm('确认下载已检查的更新包？')) return;
      try {
        const res = await api('/api/updater/download', {
          method: 'POST',
          body: { confirmed: true, allow_local_test_source: Boolean(state.updaterAllowLocal) },
        });
        state.updater = { ...(state.updater || {}), downloaded_path: res?.package_path, message: `已下载至 ${res?.package_path || ''}` };
        toast('更新包下载并校验 SHA-256 完成');
        render();
      } catch (err) { toast(`下载更新失败：${err.message}`); }
    });
    container.querySelector('[data-action="upd-apply"]')?.addEventListener('click', async () => {
      if (!confirm('确认执行校验与原子升级？未签名包将被默认拦截。')) return;
      const instDir = (prompt('请输入目标安装目录路径（升级前自动生成备份快照）：', state.updater?.install_dir || '') || '').trim();
      if (!instDir) return;
      const bkRoot = `${instDir.replace(/[\\/]+$/, '')}\\install_upgrade_backup`;
      const body = {
        confirmed: true,
        package_path: state.updater?.downloaded_path || '',
        install_dir: instDir,
        backup_root: bkRoot,
        allow_local_test_source: Boolean(state.updaterAllowLocal),
      };
      if (state.updaterAllowLocal) {
        const testKey = (prompt('本地测试源可选输入测试验签 key_id:sig_hex（留空使用默认严格验签）：', '') || '').trim();
        if (testKey.includes(':')) {
          const idx = testKey.indexOf(':');
          body.expected_key_id = testKey.slice(0, idx);
          body.test_expected_sig_hex = testKey.slice(idx + 1);
        }
      }
      try {
        const res = await api('/api/updater/apply', { method: 'POST', body });
        state.updater = { ...(state.updater || {}), install_dir: instDir, snapshot_dir: res?.snapshot_dir, message: '升级完成，快照已生成' };
        toast('升级完成');
        render();
      } catch (err) { toast(`升级被安全门禁拦截：${err.message}`); }
    });
    container.querySelector('[data-action="upd-rollback"]')?.addEventListener('click', async () => {
      const snap = prompt('输入备份快照目录路径：', state.updater?.snapshot_dir || '');
      if (!snap || !confirm(`确认从快照 ${snap} 原子回滚？`)) return;
      try {
        await api('/api/updater/rollback', { method: 'POST', body: { snapshot_dir: snap.trim() } });
        toast('已从备份快照完成回滚');
      } catch (err) { toast(`回滚失败：${err.message}`); }
    });
    container.querySelector('[data-action="lan-disable"]')?.addEventListener('click', async () => {
      try {
        const res = await api('/api/lan/disable', { method: 'POST', body: {} });
        state.lan = { enabled: false, ...res };
        toast('已紧急关闭远程共享，回退本机 127.0.0.1');
        render();
      } catch (err) { toast(`关闭失败：${err.message}`); }
    });
    container.querySelector('[data-action="backup"]')?.addEventListener('click', backupConfig);
    container.querySelector('[data-action="restore"]')?.addEventListener('click', restoreConfig);
    container.querySelector('[data-action="reset"]')?.addEventListener('click', resetConfig);
  }

  render();
  loadAll();
  return { refresh: loadAll, destroy() {} };
}

window.MaxNovaPages = window.MaxNovaPages || {};
window.MaxNovaPages.settings = mountSettingsPage;
