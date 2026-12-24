/* Shared by Learning Hub, Ascend C and Docs. Each site supplies its own results. */
(() => {
  'use strict';
  const svg = path => '<svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' + path + '</svg>';
  const lens = svg('<circle cx="10.5" cy="10.5" r="7.5"/><path d="m16 16 5 5"/>');
  const keycap = path => '<kbd>' + svg('<path d="' + path + '"/>') + '</kbd>';
  const keyHints = keycap('M12 20V4m-7 7 7-7 7 7') + keycap('M12 4v16m-7-7 7 7 7-7') +
    '选择' + keycap('M20 5v9H4m6-6-6 6 6 6') + '打开';
  const icons = {
    code: svg('<path d="m7 7-5 5 5 5m10-10 5 5-5 5M14 4l-4 16"/>'),
    book: svg('<path d="M12 6Q7 3 2 5v14q5-2 10 1 5-3 10-1V5q-5-2-10 1v14"/>'),
    network: svg('<path d="M9 5a3 3 0 1 0 6 0 3 3 0 1 0-6 0M2 18a3 3 0 1 0 6 0 3 3 0 1 0-6 0M16 18a3 3 0 1 0 6 0 3 3 0 1 0-6 0M10 7.5l-4 8m8-8 4 8M8 18h8"/>'),
    gauge: svg('<path d="M4 19a10 10 0 1 1 16 0H4ZM12 14l5-5M5.5 12h1M12 6v1M7.5 8.5l.7.7M17.5 12h1"/>'),
    grid: svg('<path d="M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z"/>')
  };
  function node(tag, name, text) {
    const el = document.createElement(tag);
    el.className = name;
    if (text) el.textContent = text;
    return el;
  }
  function button(name, text, action) {
    const el = node('button', name, text);
    el.type = 'button';
    el.onclick = action;
    return el;
  }
  function highlight(name, value, query) {
    const el = node('span', name);
    if (!query) {
      el.textContent = value;
      return el;
    }
    const words = normalize(query).split(/\s+/).sort((a, b) => b.length - a.length);
    const pattern = new RegExp('(' + words.map(w => w === 'ascendc' ? 'ascend\\s*c' : w.replace(/[.*+?^$()|[\]\\{}]/g, '\\$&')).join('|') + ')', 'ig');
    value.split(pattern).forEach((part, i) => el.append(i % 2 ? node('mark', '', part) : part));
    return el;
  }

  const normalize = value => value.normalize('NFKC').toLowerCase().replace(/ascend\s*c\b/g, 'ascendc').trim();
  function suggestion(query, candidates) {
    const word = normalize(query);
    if (!/^[a-z0-9_]{4,40}$/.test(word)) return '';
    // Only suggest one edit, and never silently substitute the user's query.
    for (const candidate of candidates) {
      const term = normalize(candidate);
      if (term === word || Math.abs(term.length - word.length) > 1) continue;
      let i = 0;
      while (word[i] === term[i]) i++;
      const [a, b] = word.length <= term.length ? [word, term] : [term, word];
      if (a.slice(i + Number(a.length === b.length)) === b.slice(i + 1) ||
          (a[i] === b[i + 1] && b[i] === a[i + 1] && a.slice(i + 2) === b.slice(i + 2))) return candidate;
    }
    return '';
  }

  window.createCannSearch = function (options) {
    const key = 'cann.search.' + options.site;
    const pageSize = 24;
    const dialog = node('dialog', 'cann-search');
    dialog.setAttribute('aria-label', options.placeholder);
    dialog.innerHTML =
      '<div class="cs-field">' + lens +
      '<input type="search" autofocus autocomplete="off" maxlength="120" spellcheck="false" role="combobox" aria-controls="cs-options" aria-expanded="false" aria-autocomplete="list">' +
      '<button type="button" class="cs-clear" aria-label="清空搜索" hidden>' + svg('<path d="m6 6 12 12M6 18 18 6"/>') + '</button>' +
      '<button type="button" class="cs-close" aria-label="关闭搜索"><kbd>Esc</kbd><span>取消</span></button></div>' +
      '<div class="cs-filters" role="group" aria-label="筛选搜索结果" hidden></div>' +
      '<div class="cs-body"><div class="cs-scroll"><div class="cs-suggestions"></div>' +
      '<div class="cs-heading"><span id="cs-status" role="status"></span>' +
      '<span class="cs-keys" aria-hidden="true">' + keyHints + '</span></div>' +
      '<div id="cs-options" role="listbox" aria-labelledby="cs-status"></div>' +
      '<button type="button" class="cs-more" hidden>显示更多结果</button></div>' +
      '<aside class="cs-preview" aria-label="内容预览" hidden></aside></div>' +
      '<div class="cs-footer" hidden></div>';
    document.body.append(dialog);
    const $ = selector => dialog.querySelector(selector);
    const input = $('input'), scroll = $('.cs-scroll'), suggestions = $('.cs-suggestions');
    const list = $('#cs-options'), status = $('#cs-status'), more = $('.cs-more'), clear = $('.cs-clear');
    const heading = $('.cs-heading'), hints = $('.cs-keys'), filters = $('.cs-filters');
    const footer = $('.cs-footer'), panel = $('.cs-preview');
    const split = matchMedia('(min-width: 960px) and (min-height: 560px)');
    input.placeholder = options.placeholder;
    input.setAttribute('aria-label', options.placeholder);
    let selected = -1, request = 0, timer, pending = false, composing = false;
    let filter = '', saved, shownQuery = '';
    const rows = [], results = [];

    for (const [id, caption] of Object.entries({'': '全部', ...options.filters})) {
      const tab = button('cs-filter', caption, () => {
        input.focus({preventScroll:true});
        if (filter !== id) { filter = id; refresh(); }
      });
      tab.dataset.filter = id;
      filters.append(tab);
    }
    function recent() {
      try {
        return JSON.parse(localStorage.getItem(key) || '[]').filter(s => typeof s === 'string' && s.length <= 120).slice(0, 5);
      } catch { return []; }
    }
    function save(query) {
      try {
        if (!query) return localStorage.removeItem(key);
        const history = recent().filter(word => normalize(word) !== normalize(query));
        localStorage.setItem(key, JSON.stringify([query, ...history].slice(0, 5)));
      } catch { /* Search also works without browser storage. */ }
    }
    function fill(value) {
      filter = '';
      input.value = value;
      input.focus({preventScroll: true});
      refresh();
    }
    function chips(label, words, history = false) {
      if (!words.length) return;
      const title = node('div', 'cs-heading', label);
      if (history) title.append(button('cs-forget', '清空记录', () => { save(''); fill(''); }));
      const group = node('div', 'cs-chips');
      for (const word of words) group.append(button('cs-chip', word, () => fill(word)));
      suggestions.append(title, group);
    }

    // Keep a single, tab-scoped return point. A deliberate clear discards it.
    function remember(navigating) {
      const query = input.value.trim();
      saved = query ? {query, filter, selected, top:scroll.scrollTop, count:rows.length} : null;
      try {
        if (saved && navigating) sessionStorage.setItem(key, JSON.stringify(saved));
        else sessionStorage.removeItem(key);
      } catch { /* In-memory state still works. */ }
    }
    function restore() {
      try {
        const state = JSON.parse(sessionStorage.getItem(key) || 'null');
        sessionStorage.removeItem(key);
        if (state && typeof state.query === 'string' && state.query.length <= 120 &&
            (!state.filter || Object.hasOwn(options.filters, state.filter))) saved = state;
      } catch { /* Ignore unavailable or invalid session state. */ }
      if (!saved) return fill('');
      filter = saved.filter || '';
      input.value = saved.query;
      input.focus({preventScroll:true});
      input.select();
      refresh(saved);
    }
    function activate(item) {
      if (shownQuery) save(shownQuery);
      close(!!item.href);
      if (!item.href) options.activate(item);
    }
    function previewLink(item, title, href) {
      const link = node('a', 'cs-jump', title);
      link.href = href;
      link.onclick = () => activate(item);
      return link;
    }
    function loadPreviews() {
      options.loadPreviews?.().then(data => {
        if (!data || !dialog.open || !shownQuery || !split.matches) return;
        for (const [idx, item] of results.entries()) {
          const summary = options.previewItem(item).summary;
          if (summary) rows[idx].querySelector('.cs-desc')?.replaceWith(highlight('cs-desc', summary, shownQuery));
        }
        preview();
      });
    }
    function preview() {
      const result = results[selected];
      panel.hidden = !(options.preview && split.matches && shownQuery && result);
      panel.replaceChildren();
      if (panel.hidden) return;
      const item = options.previewItem ? options.previewItem(result) : result;
      const top = node('div', 'cs-preview-top');
      top.append(node('span', 'cs-path', item.breadcrumb || item.type));
      if (item.href) top.append(previewLink(item, item.external ? '打开文档 ↗' : '打开文档', item.href));
      else top.append(button('cs-jump', '查看详情', () => activate(item)));
      panel.append(top, node('h3', 'cs-name', item.title));
      const desc = item.summary || item.desc;
      if (desc && desc !== item.breadcrumb && desc !== item.title && !item.children?.some(([title]) => title === desc)) panel.append(node('p', 'cs-summary', desc));
      if (item.signature || item.prompt) {
        panel.append(node('h4', 'cs-subhead', item.signature ? '函数原型节选' : '示例提问'),
          node('pre', 'cs-snippet', item.signature || item.prompt));
      }
      if (item.chapters?.length && item.href) {
        const links = node('div', 'cs-jumps');
        for (const chapter of item.chapters) {
          links.append(previewLink(item, chapter.replaceAll('-', ' '), item.href.split('#')[0] + '#' + encodeURIComponent(chapter)));
        }
        panel.append(node('h4', 'cs-subhead', '跳转到章节'), links);
      }
      if (item.children?.length && item.href) {
        const links = node('div', 'cs-jumps');
        const base = new URL(item.href, location.href);
        for (const [title, path] of item.children) {
          links.append(previewLink(item, title, new URL(path, base).href));
        }
        panel.append(node('h4', 'cs-subhead', '下级目录'), links);
      }
      panel.scrollTop = 0;
    }
    function select(index, reveal = false) {
      const previous = rows[selected], row = rows[index];
      if (previous) previous.setAttribute('aria-selected', 'false');
      selected = row ? index : -1;
      preview();
      if (!row) return input.removeAttribute('aria-activedescendant');
      row.setAttribute('aria-selected', 'true');
      input.setAttribute('aria-activedescendant', row.id);
      if (reveal) row.scrollIntoView({block: 'nearest', behavior: 'instant'});
    }
    split.addEventListener('change', () => {
      if (!dialog.open) return;
      if (split.matches) loadPreviews();
      select(selected, true);
    });
    function append(item, query) {
      const index = rows.length;
      const row = node(item.href ? 'a' : 'button', 'cs-row');
      row.id = 'cs-result-' + index;
      row.tabIndex = -1;
      row.setAttribute('role', 'option');
      row.setAttribute('aria-selected', 'false');
      if (item.href) row.href = item.href;
      const glyph = node('span', 'cs-icon');
      glyph.innerHTML = icons[item.icon] || options.icon?.(item) || icons.book;
      const text = node('span', 'cs-text');
      const title = highlight('cs-title', item.title, query);
      if (query && item.context && !item.title.includes(item.context)) {
        title.append(node('span', 'cs-context', ' · ' + item.context));
      }
      text.append(title);
      const desc = (query && options.previewItem?.(item).summary) || item.desc;
      if (desc) text.append(highlight('cs-desc', desc, query));
      const arrow = node('span', 'cs-arrow');
      arrow.innerHTML = svg(item.external ? '<path d="M6 18 18 6H7m11 0v11"/>' : '<path d="m9 6 6 6-6 6"/>');
      row.append(glyph, text);
      if (item.type && !(query && options.preview)) row.append(node('span', 'cs-type', item.type));
      row.append(arrow);
      if (item.external && !item.href) row.setAttribute('aria-label', item.title + '，在新标签页打开');
      row.onclick = () => { if (selected !== index) select(index); activate(item); };
      row.onpointermove = e => {
        if (!pending && e.pointerType === 'mouse' && (e.movementX || e.movementY) && selected !== index) select(index);
      };
      if (query && (index === 0 || results[index - 1].group !== item.group)) {
        const label = node('div', 'cs-group', ['完全匹配', '标题匹配', '相关内容'][item.group]);
        label.setAttribute('role','presentation');
        list.append(label);
      }
      results.push(item);
      rows.push(row);
      list.append(row);
    }
    function label(text, hasResults) {
      status.textContent = text;
      hints.hidden = !hasResults;
      input.setAttribute('aria-expanded', String(hasResults));
    }
    function resetResults() {
      select(-1);
      rows.length = results.length = 0;
      list.replaceChildren();
      suggestions.replaceChildren();
      scroll.scrollTop = 0;
    }
    function localPage(items, query, offset, limit) {
      const key = normalize(query);
      const ranked = items.filter(item => !filter || item.filter === filter).map(item => {
        const title = normalize(item.title);
        return {...item, group: title === key ? 0 : title.includes(key) ? 1 : 2};
      });
      if (query) ranked.sort((a,b) => a.group - b.group);
      return {items:ranked.slice(offset, offset + limit), total:ranked.length, hasOther:items.length > 0};
    }
    async function render(query, offset, id, restoreState) {
      const limit = restoreState ? Math.max(pageSize, Math.min(5000, Number(restoreState.count) || 0)) : pageSize;
      pending = true;
      dialog.setAttribute('aria-busy', 'true');
      more.disabled = true;
      try {
        const found = query ? await options.search(query, offset, limit, filter) : options.shortcuts();
        if (id !== request) return;
        const page = Array.isArray(found) ? localPage(found, query, offset, limit) : found;
        const {total, items} = page;
        if (!offset) {
          resetResults();
          shownQuery = query;
        }
        if (!query) {
          const history = recent();
          chips('最近搜索', history, true);
          chips('常用关键词', options.keywords.filter(word => !history.some(q => normalize(q) === normalize(word))));
        }
        more.hidden = true;
        if (!total) {
          const empty = node('div', 'cs-empty', page.hasOther ? '这个分类下没有结果' : '没有找到相关内容');
          empty.setAttribute('role', 'status');
          const alt = suggestion(query, options.keywords) || suggestion(query, page.spellings || options.spellings?.() || []);
          if (page.hasOther) empty.append(button('cs-retry', '查看全部分类', () => fill(query)));
          else if (alt) empty.append(button('cs-retry', '试试「' + alt + '」', () => fill(alt)));
          suggestions.append(empty);
          if (!page.hasOther) chips('常用关键词', options.keywords);
          label('0 条结果', false);
          return;
        }
        label(query ? total + ' 条结果' : options.heading, true);
        for (const item of items) append(item, query);
        more.hidden = rows.length >= total;
        if (restoreState && rows[restoreState.selected]) {
          select(restoreState.selected);
          scroll.scrollTop = restoreState.top || 0;
        } else select(query ? offset : -1, offset > 0);
      } catch (err) {
        if (id !== request) return;
        console.error('搜索加载失败', err);
        resetResults();
        label('搜索暂时不可用', false);
        suggestions.append(button('cs-retry', '重新加载', () => fill(query)));
      } finally {
        if (id === request) {
          pending = false;
          dialog.removeAttribute('aria-busy');
          more.disabled = false;
        }
      }
    }
    function refresh(restoreState) {
      const id = ++request, query = input.value.trim();
      clearTimeout(timer);
      clear.hidden = !input.value;
      more.hidden = true;
      filters.hidden = !query;
      footer.hidden = !query;
      heading.hidden = !!query;
      dialog.classList.toggle('cs-query', !!query);
      dialog.classList.toggle('cs-wide', !!query && !!options.preview);
      if (query) { filters.append(status); footer.append(hints); }
      else { heading.append(status, hints); filter = ''; }
      for (const tab of filters.querySelectorAll('button')) tab.setAttribute('aria-pressed', String(tab.dataset.filter === filter));
      if (query && options.delay) {
        pending = true;
        dialog.setAttribute('aria-busy', 'true');
        timer = setTimeout(() => {
          label('正在搜索…', false);
          render(query, 0, id, restoreState);
        }, options.delay);
      } else render(query, 0, id, restoreState);
    }
    more.onclick = () => {
      input.focus({preventScroll: true});
      if (!pending) render(input.value.trim(), rows.length, request);
    };
    input.addEventListener('compositionstart', () => { composing = true; });
    input.addEventListener('compositionend', () => { composing = false; refresh(); });
    input.oninput = e => { if (!composing && !e.isComposing) refresh(); };
    input.onkeydown = e => {
      if (composing || e.isComposing || e.keyCode === 229) return;
      if (e.key === 'Escape') {
        // A native search input would otherwise consume Escape just to clear its value.
        e.preventDefault();
        close();
        return;
      }
      if (pending) return;
      const count = rows.length;
      if (!count) return;
      if (e.key === 'Enter' && selected >= 0) {
        e.preventDefault();
        rows[selected].click();
      } else if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
        e.preventDefault();
        const down = e.key === 'ArrowDown';
        if (down && selected === count - 1 && !more.hidden) return more.click();
        select(down ? (selected + 1) % count : selected <= 0 ? count - 1 : selected - 1, true);
      }
    };
    function fit() {
      const viewport = window.visualViewport;
      if (!dialog.open || !viewport || viewport.scale !== 1) return;
      dialog.style.setProperty('--cs-height', viewport.height + 'px');
      dialog.style.setProperty('--cs-top', viewport.offsetTop + 'px');
    }
    function open() {
      if (dialog.open) { input.focus(); input.select(); return; }
      if (options.beforeOpen?.() === false) return;
      dialog.showModal();
      fit();
      restore();
      if (split.matches) loadPreviews();
    }
    function close(navigating = false) {
      if (!dialog.open) return;
      remember(navigating === true);
      ++request;
      clearTimeout(timer);
      composing = false;
      dialog.close();
    }
    window.visualViewport?.addEventListener('resize', fit);
    window.visualViewport?.addEventListener('scroll', fit);
    window.addEventListener('popstate', close);
    window.addEventListener('pagehide', close);
    $('.cs-close').onclick = close;
    clear.onclick = () => fill('');
    dialog.oncancel = e => { e.preventDefault(); close(); };
    dialog.onclick = e => {
      if (e.target !== dialog) return;
      const box = dialog.getBoundingClientRect();
      if (e.clientX < box.left || e.clientX > box.right || e.clientY < box.top || e.clientY > box.bottom) close();
    };
    // Capture ahead of the native VitePress shortcut, including inside the dialog.
    window.addEventListener('keydown', e => {
      const combo = (e.metaKey || e.ctrlKey) && e.key?.toLowerCase() === 'k';
      const slash = e.key === '/' && !e.metaKey && !e.ctrlKey;
      if (e.altKey || (!combo && !slash)) return;
      e.stopImmediatePropagation();
      if (composing || e.isComposing || e.keyCode === 229 || (slash &&
          (e.target.isContentEditable || e.target.matches?.('input,textarea,select')))) return;
      e.preventDefault();
      open();
    }, true);
    return {open, close};
  };
  window.createCannSearch.lens = lens;
})();
