/* =========================================================
 * 交互逻辑
 *  - 悬停：节点 + 直接相邻节点 + 连线高亮（临时）
 *  - 点击：选中呼吸态（圆盘呼吸 + 涟漪扩散）+ 到根节点的路径高亮 + 侧栏切换（持久）
 *  - 画布：滚轮缩放 / 拖拽平移 / 按钮缩放 / 全屏 / 双击复位
 * ========================================================= */
(function () {
  'use strict';

  const $ = (s, r) => (r || document).querySelector(s);
  const el = (tag, cls, html) => { const e = document.createElement(tag); if (cls) e.className = cls; if (html != null) e.innerHTML = html; return e; };
  const SVGNS = 'http://www.w3.org/2000/svg';
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

  /* ---------------- 小图标 ---------------- */
  const SVG_I = {
    doc: '<svg viewBox="0 0 16 16" fill="none" stroke="#191919" stroke-width="1"><path d="M4 1.5h8a1.5 1.5 0 0 1 1.5 1.5v7.8L9.8 14.5H4A1.5 1.5 0 0 1 2.5 13V3A1.5 1.5 0 0 1 4 1.5z"/><path d="M13.5 10.5H11a1.2 1.2 0 0 0-1.2 1.2v2.8M5.3 5.2h5.4M5.3 8h3.4"/></svg>',
    video: '<svg viewBox="0 0 16 16" fill="none" stroke="#000" stroke-width="1"><circle cx="8" cy="8" r="6.5"/><path d="M6.6 5.6l3.6 2.4-3.6 2.4z" stroke-linejoin="round"/></svg>',
    cert: '<svg viewBox="0 0 16 16" fill="none" stroke="#000" stroke-width="1"><path d="M6 1.5h4M6.6 1.5v4.3L2.4 13.2a.9.9 0 0 0 .8 1.3h9.6a.9.9 0 0 0 .8-1.3L9.4 5.8V1.5M4.2 10h7.6" stroke-linejoin="round"/></svg>',
    book: (c) => '<svg viewBox="8 8 24 24"><path fill="' + c + '" d="M29 12.5L23 12.5C22.4178 12.5 21.8437 12.6355 21.3229 12.8959C20.8022 13.1563 20.3493 13.5343 20 14C19.6507 13.5343 19.1978 13.1563 18.6771 12.8959C18.1563 12.6355 17.5822 12.5 17 12.5L11 12.5C10.1716 12.5 9.5 13.1716 9.5 14L9.5 26C9.5 26.8284 10.1716 27.5 11 27.5L17 27.5C18.2426 27.5 19.25 28.5074 19.25 29.75C19.25 30.1642 19.5858 30.5 20 30.5C20.4142 30.5 20.75 30.1642 20.75 29.75C20.75 28.5074 21.7574 27.5 23 27.5L29 27.5C29.8284 27.5 30.5 26.8284 30.5 26L30.5 14C30.5 13.1716 29.8284 12.5 29 12.5ZM17 26L11 26L11 14L17 14C18.2426 14 19.25 15.0074 19.25 16.25L19.25 26.75C18.6005 26.2622 17.8123 25.9988 17 26ZM29 26L23 26C22.1877 25.9988 21.3995 26.2622 20.75 26.75L20.75 16.25C20.75 15.0074 21.7574 14 23 14L29 14L29 26ZM23 16.25L26.75 16.25C27.1642 16.25 27.5 16.5858 27.5 17C27.5 17.4142 27.1642 17.75 26.75 17.75L23 17.75C22.5858 17.75 22.25 17.4142 22.25 17C22.25 16.5858 22.5858 16.25 23 16.25ZM27.5 20C27.5 20.4142 27.1642 20.75 26.75 20.75L23 20.75C22.5858 20.75 22.25 20.4142 22.25 20C22.25 19.5858 22.5858 19.25 23 19.25L26.75 19.25C27.1642 19.25 27.5 19.5858 27.5 20ZM27.5 23C27.5 23.4142 27.1642 23.75 26.75 23.75L23 23.75C22.5858 23.75 22.25 23.4142 22.25 23C22.25 22.5858 22.5858 22.25 23 22.25L26.75 22.25C27.1642 22.25 27.5 22.5858 27.5 23Z"/></svg>',
    certBadge: '<svg viewBox="0 0 20 20" fill="none" stroke="#0A59F8" stroke-width="1.3" stroke-linejoin="round"><path d="M10 1.8l2.1 1.5 2.6-.1.8 2.4 2.1 1.6-.8 2.5.8 2.5-2.1 1.6-.8 2.4-2.6-.1L10 18.2l-2.1-1.5-2.6.1-.8-2.4-2.1-1.6.8-2.5-.8-2.5 2.1-1.6.8-2.4 2.6.1z"/><path d="M10 6.2l1.1 2.3 2.5.3-1.8 1.7.5 2.5L10 11.8 7.7 13l.5-2.5-1.8-1.7 2.5-.3z"/></svg>',
    certSmall: '<svg viewBox="0 0 16 16" fill="none" stroke="#777" stroke-width="1" stroke-linejoin="round"><path d="M8 1.2l1.7 1.2 2.1-.1.6 2 1.7 1.3-.6 2 .6 2-1.7 1.3-.6 2-2.1-.1L8 14.8l-1.7-1.2-2.1.1-.6-2-1.7-1.3.6-2-.6-2 1.7-1.3.6-2 2.1.1z"/><path d="M5.6 8.1l1.7 1.6 3.1-3.2"/></svg>',
    stDone: '<svg viewBox="0 0 16 16"><circle cx="8" cy="8" r="6.67" fill="none" stroke="#09AA71" stroke-width="2"/></svg>',
    stDoing: '<svg viewBox="0 0 16 16"><circle cx="8" cy="8" r="6.67" fill="none" stroke="rgba(0,0,0,.05)" stroke-width="2"/><circle cx="8" cy="8" r="6.67" fill="none" stroke="#0A59F7" stroke-width="2" stroke-dasharray="30 42" transform="rotate(-90 8 8)" stroke-linecap="round"/></svg>',
    stTodo: '<svg viewBox="0 0 16 16"><circle cx="8" cy="8" r="6.67" fill="none" stroke="rgba(0,0,0,.12)" stroke-width="2"/></svg>'
  };

  /* ---------------- 构建节点索引 ---------------- */
  const N = {};
  const add = (n) => { N[n.id] = n; n.children = n.children || []; return n; };

  add({
    id: ROOT.id, level: 'center', name: ROOT.name, status: ROOT.status, keywords: ROOT.keywords,
    icon: { x: ROOT.icon.x, y: ROOT.icon.y, size: 64, shape: 'pb' },
    c: { x: ROOT.disc.x + 56, y: ROOT.disc.y + 56 }, r: 56, discBox: ROOT.disc
  });
  MIDS.forEach((m) => {
    add({
      id: m.id, level: 'mid', name: m.name, status: m.status, keywords: m.keywords, parent: ROOT.id, order: m.order,
      icon: { x: m.icon.x, y: m.icon.y, size: 48, shape: 'cube' },
      c: { x: m.disc.x + 36, y: m.disc.y + 36 }, r: 36, discBox: { x: m.disc.x, y: m.disc.y, size: 72 }
    });
    N[ROOT.id].children.push(m.id);
  });
  LEAVES.forEach((l) => {
    const n = add({
      id: l.id, level: 'leaf', name: l.label.join(' '), label: l.label, status: l.status, parent: l.parent, curve: l.curve, full: l.full,
      icon: { x: l.box[0] + 19.5, y: l.box[1], size: 32, shape: 'ps' },
      c: { x: l.box[0] + 35.5, y: l.box[1] + 16 }, r: 24
    });
    n.keywords = (COURSE[l.id] && COURSE[l.id].title) || '';
    N[l.parent].children.push(l.id);
  });
  const ALL = Object.values(N);

  /* ---------------- DOM 引用 ---------------- */
  const stage = $('#stage');
  const canvas = $('#canvas');
  const canvasWrap = $('#canvasWrap');
  const linesLayer = $('#linesLayer');
  const pathLayer = $('#pathLayer');
  const arrowLayer = $('#arrowLayer');
  const discLayer = $('#discLayer');
  const nodeLayer = $('#nodeLayer');
  const ringOuter = $('#ringOuter');
  const ringMid = $('#ringMid');
  const centerHalo = $('#centerHalo');
  const focus = $('#focus');
  const panel = $('#panel');
  const panelBody = $('#panelBody');
  const panelTitle = $('#panelTitle');
  const primaryBtn = $('#primaryBtn');

  $('#iconDefs').innerHTML = ICON_DEFS;
  ringOuter.setAttribute('cx', CENTER.x); ringOuter.setAttribute('cy', CENTER.y); ringOuter.setAttribute('r', RING_OUTER);
  ringMid.setAttribute('cx', CENTER.x); ringMid.setAttribute('cy', CENTER.y); ringMid.setAttribute('r', RING_MID);

  /* ---------------- 绘制：连线 ---------------- */
  function mkPath(d, id, layer, cls) {
    const p = document.createElementNS(SVGNS, 'path');
    p.setAttribute('d', d); p.setAttribute('class', cls || 'ln'); p.dataset.id = id;
    (layer || linesLayer).appendChild(p); return p;
  }
  ALL.forEach((n) => {
    if (!n.parent) return;
    const p = N[n.parent];
    let d;
    if (n.level === 'mid') {
      const dx = n.c.x - p.c.x, dy = n.c.y - p.c.y, L = Math.hypot(dx, dy), ux = dx / L, uy = dy / L;
      d = 'M' + (p.c.x + ux * p.r).toFixed(1) + ' ' + (p.c.y + uy * p.r).toFixed(1) + 'L' + (n.c.x - ux * n.r).toFixed(1) + ' ' + (n.c.y - uy * n.r).toFixed(1);
    } else {
      d = n.curve;
    }
    n.edge = mkPath(d, n.id);
    // 完整连线（圆心 → 圆心 / 图标），仅在“外围节点选中”时压在白色圆盘上显示
    const full = n.level === 'mid' ? 'M' + p.c.x + ' ' + p.c.y + 'L' + n.c.x + ' ' + n.c.y : n.full;
    n.pathEdge = mkPath(full, n.id, pathLayer, 'pl');
  });

  /* ---------------- 绘制：圆盘 ---------------- */
  ALL.forEach((n) => {
    if (!n.discBox) return;
    const size = n.discBox.size || 112;
    const d = el('div', 'disc');
    d.style.cssText = 'left:' + n.discBox.x + 'px;top:' + n.discBox.y + 'px;width:' + size + 'px;height:' + size + 'px';
    discLayer.appendChild(d); n.discEl = d;
  });

  /* ---------------- 绘制：节点 ---------------- */
  ALL.forEach((n) => {
    const theme = STATUS_THEME[n.status];
    const ic = n.icon;
    const cx = ic.x + ic.size / 2;
    const node = el('div', 'node ' + n.level);
    node.style.left = cx + 'px'; node.style.top = ic.y + 'px';
    node.dataset.id = n.id;
    node.tabIndex = 0;
    node.setAttribute('role', 'button');
    node.setAttribute('aria-label', n.name + '，' + STATUS_TEXT[n.status]);
    const hitR = n.level === 'leaf' ? 24 : n.r;
    const hit = el('span', 'hit');
    hit.style.cssText = 'left:' + (-hitR) + 'px;top:' + (n.c.y - ic.y - hitR) + 'px;width:' + hitR * 2 + 'px;height:' + hitR * 2 + 'px';
    const ico = el('div', 'ico', iconSVG(ic.shape, theme));
    ico.style.cssText = 'left:' + (-ic.size / 2) + 'px;width:' + ic.size + 'px;height:' + ic.size + 'px';
    const lbl = el('div', 'lbl', n.label ? n.label.map(esc).join('<br>') : esc(n.name));
    node.append(hit, ico, lbl);
    nodeLayer.appendChild(node);
    n.el = node;
  });

  /* ---------------- 模块入口 + 页签 ---------------- */
  const moduleBox = $('#moduleEntries');
  MODULE_ENTRIES.forEach((m) => {
    const e = el('div', 'module-entry');
    e.style.left = m.x + 'px'; e.dataset.tab = m.id; e.tabIndex = 0; e.setAttribute('role', 'button');
    e.innerHTML = '<div class="ico">' + iconSVG('pb', m.theme) + '</div><div class="lbl">' + esc(m.name) + '</div>';
    moduleBox.appendChild(e);
  });
  const tabsBox = $('#tabs');
  TABS.forEach((t) => {
    const b = el('button', 'tab', esc(t.name));
    b.type = 'button'; b.dataset.tab = t.id; b.setAttribute('role', 'tab');
    tabsBox.appendChild(b);
  });

  /* =========================================================
   * 状态
   * ========================================================= */
  const S = { sel: null, hov: null, legend: null, tab: 'all', k: 1, tx: 0, ty: 0 };

  function neighbors(n) {
    const s = new Set(n.children);
    if (n.parent) s.add(n.parent);
    return s;
  }
  function pathToRoot(n) { const out = []; let c = n; while (c) { out.push(c.id); c = c.parent ? N[c.parent] : null; } return out; }

  /* ---------------- 流向箭头 ---------------- */
  const deg = (r) => r * 180 / Math.PI;
  const angOf = (p) => Math.atan2(p.y - CENTER.y, p.x - CENTER.x);
  function normDiff(a) { while (a > Math.PI) a -= 2 * Math.PI; while (a < -Math.PI) a += 2 * Math.PI; return a; }
  function arrowsFor(ids, R, mode) {
    const list = [];
    const pts = ids.map((id) => N[id]);
    const pairs = [];
    for (let i = 0; i < pts.length - 1; i++) pairs.push([pts[i], pts[i + 1]]);
    if (mode === 'loop') pairs.push([pts[pts.length - 1], pts[0]]);
    pairs.forEach(([A, B]) => {
      const a = angOf(A.c), b = angOf(B.c), diff = normDiff(b - a), dir = diff >= 0 ? 1 : -1;
      let th = a + diff / 2;
      if (mode === 'chain') {
        // 竖向相邻且标签间留有空隙时，箭头放在“上一节点标签底部”与“下一节点图标顶部”之间
        const Ab = A.icon.y + 72, At = A.icon.y, Bb = B.icon.y + 72, Bt = B.icon.y;
        let y = null;
        if (B.c.y > A.c.y && Bt - Ab >= 4) y = (Ab + Bt) / 2 + 4;
        else if (B.c.y < A.c.y && At - Bb >= 4) y = (Bb + At) / 2 - 4;
        if (y !== null && Math.abs(y - CENTER.y) < R) {
          const side = Math.cos(th) >= 0 ? 1 : -1;
          const x = CENTER.x + side * Math.sqrt(R * R - (y - CENTER.y) * (y - CENTER.y));
          th = Math.atan2(y - CENTER.y, x - CENTER.x);
        }
      }
      list.push({ x: CENTER.x + R * Math.cos(th), y: CENTER.y + R * Math.sin(th), rot: deg(th) + 90 * dir });
    });
    return list;
  }
  function drawArrows(list) {
    arrowLayer.innerHTML = list.map((a, i) =>
      '<g class="arrow" style="opacity:0" transform="translate(' + a.x.toFixed(1) + ' ' + a.y.toFixed(1) + ') rotate(' + a.rot.toFixed(1) + ')">' +
      '<path d="M3.3 0L-3.3 3.81L-3.3 -3.81Z" style="animation-delay:' + (i * 0.18).toFixed(2) + 's"/></g>').join('');
    requestAnimationFrame(() => arrowLayer.querySelectorAll('.arrow').forEach((g) => { g.style.opacity = 1; }));
  }

  /* =========================================================
   * 渲染图谱状态
   * ========================================================= */
  let lastArrowKey = '';
  function render() {
    const sel = S.sel ? N[S.sel] : null;
    const hov = S.hov && S.hov !== S.sel ? N[S.hov] : null;
    const mode = sel ? sel.level : 'none';

    const lit = new Set();      // 保持全亮的节点
    const dark = new Set();     // 标签加深（路径/相邻）
    const onLines = new Set();  // 高亮连线（以子节点 id 标识）
    let dimAll = false;

    if (mode === 'center') {
      dimAll = true; lit.add(sel.id);
      sel.children.forEach((c) => { lit.add(c); dark.add(c); onLines.add(c); });
    } else if (mode === 'mid') {
      dimAll = true; lit.add(sel.id); lit.add(ROOT.id); onLines.add(sel.id);
      sel.children.forEach((c) => { lit.add(c); dark.add(c); onLines.add(c); });
    } else if (mode === 'leaf') {
      dimAll = true;
      pathToRoot(sel).forEach((id) => { lit.add(id); if (id !== sel.id) dark.add(id); if (N[id].parent) onLines.add(id); });
    }

    // 图例筛选：只亮起对应状态
    if (S.legend) {
      dimAll = true;
      ALL.forEach((n) => { if (n.status === S.legend) lit.add(n.id); });
    }

    // 悬停：自身 + 相邻 + 连线
    const hovLit = new Set(), hovLines = new Set();
    if (hov) {
      hovLit.add(hov.id);
      neighbors(hov).forEach((id) => hovLit.add(id));
      if (hov.parent) hovLines.add(hov.id);
      hov.children.forEach((c) => hovLines.add(c));
    }

    ALL.forEach((n) => {
      const isSel = sel && n.id === sel.id;
      const isHov = hov && n.id === hov.id;
      const isLit = lit.has(n.id) || hovLit.has(n.id);
      const cl = n.el.classList;
      cl.toggle('dim', dimAll && !isLit);
      cl.toggle('lit', !isSel && !isHov && (dark.has(n.id) || hovLit.has(n.id)));
      cl.toggle('hov', !!isHov);
      cl.toggle('sel', !!isSel && n.level !== 'center');
      // 中心节点：选中 / 子节点选中时显示徽标
      const badge = n.level === 'center' && (mode === 'center' || mode === 'mid');
      cl.toggle('badge', badge);
      cl.toggle('outline', !!isSel);
      cl.toggle('shadow', (isSel && n.level !== 'mid') || (n.level === 'center' && mode === 'mid'));

      if (n.discEl) {
        const d = n.discEl.classList;
        d.toggle('dim', dimAll && !isLit);
        const white = (mode === 'leaf' && lit.has(n.id)) || (n.level === 'center' && (mode === 'center' || mode === 'mid'));
        d.toggle('ring8', n.level === 'center' && (mode === 'center' || mode === 'mid'));
        d.toggle('picked', !!isSel && n.level === 'mid');
        d.toggle('white', (white && !isSel) || (isSel && n.level === 'center'));
        d.toggle('breathe', !!isSel);
        d.toggle('hov', !!isHov);
      }

      if (n.edge) {
        const onPath = mode === 'leaf' && onLines.has(n.id);
        const on = onLines.has(n.id) || hovLines.has(n.id);
        n.edge.classList.toggle('on', on && !onPath);
        n.edge.classList.toggle('dim', !on && dimAll);
        n.edge.classList.toggle('hide', onPath);
        n.pathEdge.classList.toggle('on', onPath);
      }
    });

    // 环 / 光晕
    ringOuter.classList.toggle('focus', mode === 'leaf');
    ringMid.classList.toggle('show', mode === 'center' || mode === 'mid');
    ringMid.classList.toggle('line', mode === 'leaf');
    centerHalo.classList.toggle('show', mode === 'center' || mode === 'mid');
    centerHalo.classList.toggle('breathe', mode === 'center');

    // 选中焦点：涟漪
    placeFocus(sel, mode);

    // 流向箭头
    let arrows = [], key = 'none';
    if (mode === 'center') { arrows = arrowsFor(['asc', 'catlass', 'c950', 'triton', 'debug'], RING_MID, 'loop'); key = 'c'; }
    else if (mode === 'mid') { arrows = arrowsFor(sel.order, RING_OUTER, 'chain'); key = 'm-' + sel.id; }
    if (key !== lastArrowKey) { lastArrowKey = key; drawArrows(arrows); }
  }

  // 选中焦点切换：先淡出，再移动到新节点后淡入（避免涟漪瞬移）
  let focusId = null, focusTimer = 0;
  function placeFocus(sel, mode) {
    const id = sel ? sel.id : null;
    if (id === focusId) return;
    const wasShown = focusId !== null;
    focusId = id;
    clearTimeout(focusTimer);
    const apply = () => {
      if (!sel) return;
      focus.style.left = sel.c.x + 'px'; focus.style.top = sel.c.y + 'px';
      focus.style.setProperty('--rs', { center: 128, mid: 72, leaf: 60 }[mode] + 'px');
      focus.classList.toggle('leaf', mode === 'leaf');
      void focus.offsetWidth;
      focus.classList.add('show');
    };
    focus.classList.remove('show');
    if (!sel) return;
    if (wasShown) focusTimer = setTimeout(apply, 160); else apply();
  }

  /* =========================================================
   * 侧栏
   * ========================================================= */
  const tagHTML = (k) => { const t = TAGS[k]; return t ? '<span class="tag ' + t.cls + '">' + t.text + '</span>' : ''; };
  const countsOf = (ids) => { const c = { done: 0, doing: 0, todo: 0 }; ids.forEach((id) => c[N[id].status]++); return [c.done, c.doing, c.todo]; };

  function statsHTML(percent, counts) {
    const L = Math.PI * 60;
    const off = L * (1 - percent / 100);
    return '<div class="ov-stats">' +
      '<div class="gauge"><svg width="120" height="64" viewBox="0 0 120 64">' +
      '<path class="g-track" d="M0 60A60 60 0 0 1 120 60"/>' +
      (percent > 0 ? '<path class="g-val" d="M0 60A60 60 0 0 1 120 60" stroke-dasharray="' + L.toFixed(2) + ' ' + (L + 10).toFixed(2) + '" stroke-dashoffset="' + off.toFixed(2) + '"/>' : '') + '</svg>' +
      '<div class="g-num">' + percent + '<small>%</small></div><div class="g-cap">总体进度</div></div>' +
      '<div class="counts">' +
      ['已掌握', '进行中', '未学习'].map((t, i) => '<div class="count" style="left:' + (12 + i * 70) + 'px"><i style="background:' + ['#09AA71', '#0A59F7', '#777777'][i] + '"></i>' +
        '<div class="c-l">' + t + '</div><div class="c-v">' + counts[i] + '<small>门</small></div></div>').join('') +
      '</div></div>';
  }
  function recHTML(rec) {
    return '<div class="rec" data-go="' + rec.target + '" role="button" tabindex="0">' +
      '<div class="rec-head">' + UI_ICONS.magic + '<span>智能推荐学习</span></div>' + tagHTML(rec.tag) +
      '<div class="rec-card"><div class="rec-title">' + esc(rec.title) + '</div><div class="rec-desc">' + esc(rec.desc) + '</div></div></div>';
  }
  function focusHTML(title, tag, desc, checks, related, labels) {
    const L = labels || {};
    const checksLabel = L.checks || '常见考查能力/考核点';
    const linksLabel = L.links || '推荐关联课程/实战项目';
    return '<div class="focus-sec">' +
      '<div class="sec-head"><span class="t">' + esc(title) + '</span>' + tagHTML(tag) + '</div>' +
      '<div class="sec-desc">' + esc(desc) + '</div>' +
      '<div class="sub-title">' + esc(checksLabel) + '</div>' +
      '<div class="checks">' + checks.map((c) => '<div class="check">' + UI_ICONS.checkbox + esc(c) + '</div>').join('') + '</div>' +
      '<div class="sub-title">' + esc(linksLabel) + '</div>' +
      '<div class="links">' + related.map((r) => '<button type="button" class="link-row" data-go="' + r.target + '">' + UI_ICONS.course + '<span class="l-t">' + esc(r.name) + '</span>' + UI_ICONS.arrowRight + '</button>').join('') + '</div>' +
      '</div>';
  }

  function itemStates(course) {
    const flat = []; course.chapters.forEach((ch) => ch[2].forEach((it) => flat.push(it)));
    const n = flat.length;
    const doneN = course.progress >= 100 ? n : Math.round(course.progress / 100 * n);
    return flat.map((_, i) => (i < doneN ? 'done' : (i === doneN && course.progress > 0 ? 'doing' : 'todo')));
  }

  function courseHTML(n) {
    const c = COURSE[n.id];
    const cols = c.meta || [];
    const lefts = [0, 112, 214];
    const stats = '<div class="cs-stats">' + cols.map((col, i) =>
        '<div class="cs-col" style="left:' + (lefts[i] || 0) + 'px;top:0"><div class="k">' + col[0] + '</div><div class="v">' + col[1] + (col[2] ? '<small>' + col[2] + '</small>' : '') + '</div></div>').join('') +
      [100, 202].map((x) => '<i class="cs-div" style="left:' + x + 'px"></i>').join('') + '</div>';
    const chaps = c.chapters.map((ch) => {
      const isCert = ch[2][0][0] === 'cert';
      const icon = isCert ? SVG_I.certBadge : SVG_I.book('#0A59F7');
      const bg = 'rgba(10,89,247,.08)';
      return '<div class="chap">' +
        '<div class="chap-ico" style="background:' + bg + ';box-shadow:inset 0 0 0 1px ' + bg + '">' + icon + '</div>' +
        '<div class="chap-tag">' + esc(ch[0]) + '</div>' +
        '<div class="chap-title">' + esc(ch[1]) + '</div>' +
        '<div class="chap-items">' + ch[2].map((it, i) =>
          '<button type="button" class="item" data-item="' + esc(it[1]) + '"><span class="i-ico">' + SVG_I[it[0]] + '</span>' +
          '<span class="i-t">' + (i + 1) + '. ' + esc(it[1]) + '</span></button>').join('') + '</div></div>';
    }).join('');
    const rel = (c.related || []).length
      ? '<div class="sub-title">同主线其他阶段</div><div class="links">' + c.related.map((r) =>
          '<button type="button" class="link-row" data-go="' + r.target + '">' + UI_ICONS.course +
          '<span class="l-t">' + esc(r.name) + '</span>' + UI_ICONS.arrowRight + '</button>').join('') + '</div>'
      : '';
    return stats + '<div class="chapters">' + chaps + '</div>' + rel;
  }

  function placeChapterLines() {
    const box = panelBody.querySelector('.chapters');
    if (!box) return;
    const cards = box.querySelectorAll('.chap');
    const colors = { green: 'rgba(9,170,113,.08)', blue: 'rgba(10,89,248,.08)', gray: 'rgba(0,0,0,.06)' };
    for (let i = 0; i < cards.length - 1; i++) {
      const a = cards[i], b = cards[i + 1];
      const top = a.offsetTop + 15 + 32, bottom = b.offsetTop + 15;
      const ln = el('i', 'chap-line');
      const nextIco = b.querySelector('.chap-ico');
      ln.style.cssText = 'top:' + top + 'px;height:' + (bottom - top) + 'px;background:' + (nextIco ? nextIco.style.background : colors.blue);
      box.appendChild(ln);
    }
  }

  let panelKey = '';
  function renderPanel(force) {
    const sel = S.sel ? N[S.sel] : null;
    const key = sel && sel.level !== 'center' ? sel.id : 'overview';
    if (key === panelKey && !force) return;
    panelKey = key;
    panelBody.classList.add('swap');
    setTimeout(() => {
      let html = '', title = '课程体系总览', btn = '开始课程学习';
      panelBody.classList.remove('scrollable');
      if (!sel || sel.level === 'center') {
        const o = OVERVIEW;
        html = statsHTML(o.percent, o.counts) + recHTML(o.rec) + focusHTML(o.focus.title, o.focus.tag, o.focus.desc, o.focus.checks, o.focus.related, { checks: '本阶段课程', links: '五条技术主线' });
        btn = o.button;
      } else if (sel.level === 'mid') {
        const m = MID_DETAIL[sel.id];
        title = sel.name;
        html = statsHTML(m.percent, countsOf(sel.children)) + recHTML(m.rec) + focusHTML(sel.name, m.tag, m.desc, m.checks, m.related, { checks: '包含阶段', links: '推荐先学' });
        btn = m.percent >= 100 ? '复习课程' : '开始课程学习';
      } else {
        const c = COURSE[sel.id];
        title = c.title;
        html = courseHTML(sel);
        btn = c.progress >= 100 ? '复习课程' : c.progress >= 90 ? '开始认证' : c.progress > 0 ? '继续学习' : '开始学习';
        panelBody.classList.add('scrollable');
      }
      panelTitle.textContent = title;
      panelTitle.title = title;
      primaryBtn.textContent = btn;
      panelBody.innerHTML = html;
      panelBody.scrollTop = 0;
      placeChapterLines();
      requestAnimationFrame(() => {
        panelBody.classList.remove('swap');
        panelBody.querySelectorAll('[data-w]').forEach((b) => { b.style.width = b.dataset.w + 'px'; });
      });
    }, panelKey === '' ? 0 : 140);
  }

  /* =========================================================
   * 选择 / 悬停
   * ========================================================= */
  function select(id, opts) {
    S.sel = id;
    if (id) S.legend = null;
    syncLegend();
    render();
    renderPanel();
    if (id && opts && opts.reveal) reveal(N[id]);
  }
  function setHover(id) { if (S.hov === id) return; S.hov = id; render(); }

  nodeLayer.addEventListener('pointerover', (e) => { const n = e.target.closest('.node'); if (n) setHover(n.dataset.id); });
  nodeLayer.addEventListener('pointerout', (e) => {
    const n = e.target.closest('.node');
    if (n && !(e.relatedTarget && n.contains(e.relatedTarget))) setHover(null);
  });
  nodeLayer.addEventListener('focusin', (e) => { const n = e.target.closest('.node'); if (n) setHover(n.dataset.id); });
  nodeLayer.addEventListener('focusout', () => setHover(null));
  nodeLayer.addEventListener('keydown', (e) => {
    const n = e.target.closest('.node');
    if (n && (e.key === 'Enter' || e.key === ' ')) { e.preventDefault(); select(n.dataset.id === S.sel ? null : n.dataset.id); }
  });

  /* =========================================================
   * 画布：缩放 / 平移
   * ========================================================= */
  let stageScale = 1, stageLeft = 0, stageTop = 0;
  function fitStage() {
    const W = window.innerWidth, H = window.innerHeight;
    stageScale = Math.min(W / 1920, H / 1080);
    stageLeft = (W - 1920 * stageScale) / 2; stageTop = (H - 1080 * stageScale) / 2;
    stage.style.transform = 'translate(' + stageLeft + 'px,' + stageTop + 'px) scale(' + stageScale + ')';
    // 舞台外的留白延续同样的点阵背景，保证任意窗口比例下视觉连续
    const vp = document.getElementById('viewport');
    vp.style.setProperty('--s', stageScale);
    vp.style.backgroundPosition = stageLeft + 'px ' + stageTop + 'px';
  }
  window.addEventListener('resize', fitStage);
  fitStage();

  const toStage = (cx, cy) => ({ x: (cx - stageLeft) / stageScale, y: (cy - stageTop) / stageScale });
  const zoomLevel = $('#zoomLevel');
  let zoomTimer = 0;
  function applyView(anim) {
    canvas.classList.toggle('anim', !!anim);
    canvas.style.transform = 'translate(' + S.tx + 'px,' + S.ty + 'px) scale(' + S.k + ')';
    zoomLevel.textContent = Math.round(S.k * 100) + '%';
    zoomLevel.classList.add('show');
    clearTimeout(zoomTimer); zoomTimer = setTimeout(() => zoomLevel.classList.remove('show'), 900);
  }
  function zoomAt(k, px, py, anim) {
    k = Math.max(0.5, Math.min(2, k));
    const qx = CENTER.x + (px - CENTER.x - S.tx) / S.k, qy = CENTER.y + (py - CENTER.y - S.ty) / S.k;
    S.k = k; S.tx = px - CENTER.x - k * (qx - CENTER.x); S.ty = py - CENTER.y - k * (qy - CENTER.y);
    applyView(anim);
  }
  function resetView() { S.k = 1; S.tx = 0; S.ty = 0; applyView(true); }
  function reveal(n) {
    // 节点被拖出可视区时，平移回视野中央
    const sx = CENTER.x + S.tx + S.k * (n.c.x - CENTER.x), sy = CENTER.y + S.ty + S.k * (n.c.y - CENTER.y);
    if (sx < 460 || sx > 1880 || sy < 180 || sy > 1000) { S.tx += CENTER.x - sx; S.ty += CENTER.y - sy; applyView(true); }
  }
  $('#zoomIn').addEventListener('click', () => zoomAt(S.k + 0.1, CENTER.x, CENTER.y, true));
  $('#zoomOut').addEventListener('click', () => zoomAt(S.k - 0.1, CENTER.x, CENTER.y, true));
  $('#fullscreen').addEventListener('click', () => {
    if (!document.fullscreenElement) { (document.documentElement.requestFullscreen || function () {}).call(document.documentElement); }
    else document.exitFullscreen();
  });
  document.addEventListener('fullscreenchange', () => {
    $('#fullscreen').setAttribute('aria-label', document.fullscreenElement ? '退出全屏' : '全屏');
    $('#fullscreen').title = document.fullscreenElement ? '退出全屏' : '全屏';
    fitStage();
  });

  canvasWrap.addEventListener('wheel', (e) => {
    if (S.tab !== 'all' && S.tab !== 'cann') return;
    e.preventDefault();
    const p = toStage(e.clientX, e.clientY);
    zoomAt(S.k * Math.exp(-e.deltaY * 0.0015), p.x, p.y, false);
  }, { passive: false });

  let drag = null;
  canvasWrap.addEventListener('pointerdown', (e) => {
    if (e.button !== 0) return;
    const p = toStage(e.clientX, e.clientY);
    drag = { x: p.x, y: p.y, tx: S.tx, ty: S.ty, moved: false, id: e.pointerId };
  });
  window.addEventListener('pointermove', (e) => {
    if (!drag || e.pointerId !== drag.id) return;
    const p = toStage(e.clientX, e.clientY);
    const dx = p.x - drag.x, dy = p.y - drag.y;
    if (!drag.moved && Math.hypot(dx, dy) > 4) { drag.moved = true; canvasWrap.classList.add('grabbing'); setHover(null); }
    if (drag.moved) { S.tx = drag.tx + dx; S.ty = drag.ty + dy; applyView(false); }
  });
  window.addEventListener('pointerup', (e) => {
    if (!drag || e.pointerId !== drag.id) return;
    const wasDrag = drag.moved; drag = null; canvasWrap.classList.remove('grabbing');
    if (wasDrag) return;
    if (S.tab !== 'all' && S.tab !== 'cann') return;
    if (!canvasWrap.contains(e.target)) return;
    const n = e.target.closest('.node');
    if (n) select(n.dataset.id === S.sel ? null : n.dataset.id);
    else if (!e.target.closest('.empty-state')) select(null);
  });
  canvasWrap.addEventListener('dblclick', (e) => { if (!e.target.closest('.node')) resetView(); });

  /* =========================================================
   * 侧栏交互
   * ========================================================= */
  panel.addEventListener('click', (e) => {
    const go = e.target.closest('[data-go]');
    if (go) { select(go.dataset.go, { reveal: true }); return; }
    const item = e.target.closest('.item');
    if (item) { toast('打开学习内容：' + item.dataset.item); return; }
    if (e.target.closest('#certLink')) { toast('课程认证：完成全部课时后即可参加认证'); }
  });
  panel.addEventListener('keydown', (e) => {
    const go = e.target.closest('.rec[data-go]');
    if (go && (e.key === 'Enter' || e.key === ' ')) { e.preventDefault(); select(go.dataset.go, { reveal: true }); }
  });
  primaryBtn.addEventListener('click', () => {
    const sel = S.sel ? N[S.sel] : null;
    if (!sel || sel.level === 'center') { select(OVERVIEW.rec.target, { reveal: true }); return; }
    if (sel.level === 'mid') {
      const next = sel.order.find((id) => N[id].status !== 'done') || sel.order[0];
      select(next, { reveal: true }); return;
    }
    toast(primaryBtn.textContent + '：《' + COURSE[sel.id].title + '》');
  });
  $('#panelCollapse').addEventListener('click', () => { panel.classList.add('collapsed'); $('#panelOpen').hidden = false; });
  $('#panelOpen').addEventListener('click', () => { panel.classList.remove('collapsed'); $('#panelOpen').hidden = true; });

  /* =========================================================
   * 页签 / 模块入口
   * ========================================================= */
  function setTab(id) {
    S.tab = id;
    tabsBox.querySelectorAll('.tab').forEach((t) => { const on = t.dataset.tab === id; t.classList.toggle('on', on); t.setAttribute('aria-selected', on); });
    moduleBox.querySelectorAll('.module-entry').forEach((m) => m.classList.toggle('on', m.dataset.tab === id));
    const graphTab = id === 'all' || id === 'cann';
    canvas.classList.toggle('hidden', !graphTab);
    const empty = $('#emptyState');
    empty.hidden = graphTab;
    if (!graphTab) {
      const m = MODULE_ENTRIES.find((x) => x.id === id);
      $('#emptyTitle').textContent = '「' + m.name + '」知识图谱建设中';
      $('#emptyIco').innerHTML = iconSVG('pb', m.theme);
      setHover(null);
    }
  }
  tabsBox.addEventListener('click', (e) => { const t = e.target.closest('.tab'); if (t) setTab(t.dataset.tab); });
  moduleBox.addEventListener('click', (e) => { const m = e.target.closest('.module-entry'); if (m) setTab(S.tab === m.dataset.tab ? 'all' : m.dataset.tab); });
  moduleBox.addEventListener('keydown', (e) => { const m = e.target.closest('.module-entry'); if (m && (e.key === 'Enter' || e.key === ' ')) { e.preventDefault(); m.click(); } });
  $('#emptyBtn').addEventListener('click', () => setTab('cann'));

  /* =========================================================
   * 图例筛选
   * ========================================================= */
  function syncLegend() { document.querySelectorAll('.legend-item').forEach((b) => b.classList.toggle('on', b.dataset.status === S.legend)); }
  $('#legend').addEventListener('click', (e) => {
    const b = e.target.closest('.legend-item'); if (!b) return;
    S.legend = S.legend === b.dataset.status ? null : b.dataset.status;
    if (S.legend) { S.sel = null; renderPanel(); }
    syncLegend(); render();
  });

  /* =========================================================
   * 搜索
   * ========================================================= */
  const input = $('#searchInput'), list = $('#searchList'), clearBtn = $('#searchClear');
  let results = [], active = -1;
  const norm = (s) => String(s || '').toLowerCase().replace(/\s+/g, '');
  function hl(text, q) {
    const t = String(text); const i = norm(t).indexOf(q);
    if (!q || i < 0) return esc(t);
    // 将去空格后的位置映射回原文
    let map = []; for (let k = 0; k < t.length; k++) if (!/\s/.test(t[k])) map.push(k);
    const s = map[i], e2 = map[i + q.length - 1] + 1;
    return esc(t.slice(0, s)) + '<mark>' + esc(t.slice(s, e2)) + '</mark>' + esc(t.slice(e2));
  }
  function doSearch() {
    const q = norm(input.value);
    clearBtn.hidden = !input.value;
    if (!q) { list.hidden = true; results = []; setHover(null); return; }
    results = ALL.filter((n) => norm(n.name + ' ' + (n.keywords || '')).includes(q)).slice(0, 8);
    active = results.length ? 0 : -1;
    if (!results.length) { list.innerHTML = '<li class="s-empty">未找到相关节点</li>'; list.hidden = false; return; }
    list.innerHTML = results.map((n, i) => '<li role="option" data-id="' + n.id + '"' + (i === active ? ' class="on"' : '') + '>' +
      '<span class="s-ico">' + iconSVG(n.icon.shape, STATUS_THEME[n.status]) + '</span>' +
      '<span class="s-main">' + hl(n.name, q) + '</span>' +
      '<span class="s-sub">' + (n.parent ? N[n.parent].name : '核心') + '</span></li>').join('');
    list.hidden = false;
    setHover(results[0].id);
  }
  function pick(id) { list.hidden = true; input.blur(); setHover(null); select(id, { reveal: true }); }
  input.addEventListener('input', doSearch);
  input.addEventListener('focus', () => { if (input.value) doSearch(); });
  input.addEventListener('keydown', (e) => {
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
      if (!results.length) return; e.preventDefault();
      active = (active + (e.key === 'ArrowDown' ? 1 : -1) + results.length) % results.length;
      list.querySelectorAll('li').forEach((li, i) => li.classList.toggle('on', i === active));
      setHover(results[active].id);
    } else if (e.key === 'Enter') { if (results[active]) pick(results[active].id); }
    else if (e.key === 'Escape') { input.value = ''; doSearch(); input.blur(); }
  });
  list.addEventListener('mousedown', (e) => { const li = e.target.closest('li[data-id]'); if (li) { e.preventDefault(); pick(li.dataset.id); } });
  list.addEventListener('mouseover', (e) => { const li = e.target.closest('li[data-id]'); if (li) setHover(li.dataset.id); });
  input.addEventListener('blur', () => setTimeout(() => { list.hidden = true; if (!drag) setHover(null); }, 120));
  clearBtn.addEventListener('click', () => { input.value = ''; doSearch(); input.focus(); });

  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && document.activeElement !== input) { select(null); S.legend = null; syncLegend(); render(); }
    if ((e.key === '/' || (e.key.toLowerCase() === 'k' && (e.metaKey || e.ctrlKey))) && document.activeElement !== input) { e.preventDefault(); input.focus(); }
  });

  /* =========================================================
   * 提示
   * ========================================================= */
  const toastEl = $('#toast'); let toastTimer = 0;
  function toast(msg) {
    toastEl.textContent = msg + '（原型演示）';
    toastEl.classList.add('show');
    clearTimeout(toastTimer); toastTimer = setTimeout(() => toastEl.classList.remove('show'), 2200);
  }

  /* ---------------- 初始化 ---------------- */
  setTab('all');
  render();
  renderPanel(true);
  // 便于截图 / 演示：支持 ?select=节点id
  const q = new URLSearchParams(location.search).get('select');
  if (q && N[q]) select(q);
  window.__graph = { select, setHover, N, S, render };
})();
