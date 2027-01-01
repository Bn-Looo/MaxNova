/* MaxNova v6.2 — Unified Pixel-Grid Aligned Vector Icon Library
 * Single source of truth for all UI icons and brand mark.
 * Contract: 24x24 viewBox, uniform stroke-width 1.8, round caps/joins, aria-hidden.
 */
(function (global) {
  'use strict';

  const PATHS = {
    overview:     'M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z',
    models:       'M2 7l10-5 10 5-10 5zM2 12l10 5 10-5M2 17l10 5 10-5',
    tuning:       'M2 7h5m4 0h11M2 17h11m4 0h5M7 4h4v6H7zM13 14h4v6h-4z',
    agents:       'M8 5H5v6h14V5h-3M12 2v5m-5 4v3a5 5 0 0010 0v-3M12 19v3',
    bench:        'M3 18a10 10 0 1118 0M12 14l5-6M5 18h14',
    logs:         'M4 4h16v16H4zM8 9h8M8 14h6',
    settings:     'M10 3h4l1 3 3-1 2 3-2 3 3 2-1 4-4 0-1 4H9l-1-4H4l-1-4 3-2-2-3 2-3 3 1zM15 12a3 3 0 11-6 0 3 3 0 016 0',
    hardware:     'M4 4h16v16H4zM8 8h8v8H8zM8 1v3m8-3v3M8 20v3m8-3v3M1 8h3m-3 8h3m16-8h3m-3 8h3',
    copy:         'M8 8h12v13H8zM5 16H3V3h12v2',
    close:        'M5 5l14 14M19 5L5 19',
    menu:         'M3 6h18M3 12h12M3 18h16',
    moon:         'M12 3a6 6 0 009 9 9 9 0 11-9-9z',
    sun:          'M12 2v2m0 16v2M4.9 4.9l1.4 1.4m11.4 11.4l1.4 1.4M2 12h2m16 0h2M4.9 19.1l1.4-1.4m11.4-11.4l1.4-1.4M12 8a4 4 0 100 8 4 4 0 000-8z',
    play:         'M7 5l12 7-12 7z',
    stop:         'M6 6h12v12H6z',
    search:       'M11 4a7 7 0 100 14 7 7 0 000-14zM20 20l-4.2-4.2',
    shield:       'M12 2l8 4v6c0 5-3.4 8.7-8 10-4.6-1.3-8-5-8-10V6l8-4zM9 12l2 2 4-4',
    check:        'M5 12.5l4.5 4.5L19 7.5',
    warn:         'M12 3l10 17H2L12 3zM12 9v5M12 17h.01',
    error:        'M12 2a10 10 0 100 20 10 10 0 000-20zM9 9l6 6M15 9l-6 6',
    info:         'M12 2a10 10 0 100 20 10 10 0 000-20zM12 11v5M12 8h.01',
    refresh:      'M20 12a8 8 0 11-2.3-5.7L20 8.5M20 4v4.5h-4.5',
    download:     'M12 3v12m0 0l-5-5m5 5l5-5M4 19h16',
    chevronRight: 'M9 6l6 6-6 6',
    chevronDown:  'M6 9l6 6 6-6',
    key:          'M7 14a4 4 0 118 0 4 4 0 01-8 0zm8 0h6m-3 0v3',
    globe:        'M12 2a10 10 0 100 20 10 10 0 000-20zM2 12h20M12 2c3 3 4.5 6.5 4.5 10S15 19 12 22c-3-3-4.5-6.5-4.5-10S9 5 12 2z',
    lock:         'M6 11h12v10H6zM8 11V8a4 4 0 018 0v3',
    rotate:       'M4 12a8 8 0 0114-5.3L20 9M20 4v5h-5',
    cpu:          'M6 6h12v12H6zM9 2v4m6-4v4M9 18v4m6-4v4M2 9h4m-4 6h4m12-6h4m-4 6h4',
    dual:         'M3 5h8v14H3zM13 5h8v14h-8zM11 10h2M11 14h2',
    sparkles:     'M12 3l2 5 5 2-5 2-2 5-2-5-5-2 5-2 2-5zM19 15l1 2 2 1-2 1-1 2-1-2-2-1 2-1 1-2z',
  };

  // Indexed list matching legacy app.js ICONS[] numeric slots
  const INDEXED = [
    PATHS.overview, // 0
    PATHS.models,   // 1
    PATHS.tuning,   // 2
    PATHS.agents,   // 3
    PATHS.bench,    // 4
    PATHS.logs,     // 5
    PATHS.settings, // 6
    PATHS.hardware, // 7
    PATHS.copy,     // 8
    PATHS.close,    // 9
    PATHS.menu,     // 10
    PATHS.moon,     // 11
    PATHS.sun,      // 12
    PATHS.shield,   // 13
  ];

  // Explicit solid colors (no url(#gradient)) so WebView2 never falls back to black (BB-BLK-04)
  function brand(size = 28) {
    return `<svg class="logo" width="${size}" height="${size}" viewBox="0 0 40 40" aria-hidden="true">` +
      `<rect x="1" y="1" width="38" height="38" rx="8.5" fill="#132230" stroke="#54dfbb" stroke-opacity="0.55" stroke-width="1.2"/>` +
      `<g transform="translate(5.200 5.570) scale(0.740)"><path d="M1 32 13 7h6l4 11-5 10-3-9-6 13zm19 0L32 7h7L27 32Z" fill="#54dfbb"/></g>` +
      `</svg>`;
  }

  function svg(nameOrIndex, size = 18, extraClass = '') {
    const d = typeof nameOrIndex === 'number'
      ? (INDEXED[nameOrIndex] || PATHS.overview)
      : (PATHS[nameOrIndex] || PATHS.overview);
    const cls = extraClass ? `mn-icon ${extraClass}` : 'mn-icon';
    return `<svg class="${cls}" viewBox="0 0 24 24" width="${size}" height="${size}" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="${d}"/></svg>`;
  }

  function box(nameOrIndex, size = 18, boxSize = 20) {
    return `<span class="mn-ico-box" style="width:${boxSize}px;height:${boxSize}px">${svg(nameOrIndex, size)}</span>`;
  }

  global.MN_ICONS = { PATHS, INDEXED, brand, svg, box };
})(window);
