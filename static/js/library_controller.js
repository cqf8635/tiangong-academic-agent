/**
 * 竹知静思 · 藏书阁 (零切片多学科图书馆控制器)
 * 支持：多学科/子书架导航、实时检索、上传到指定书架（含拖拽）、原文件下载、
 *       零切片跳转「经卷精读」打开、按需入库并跳转「研讨画卷」主研页面打开。
 */
(function initLibraryController() {
  const tabLibrary = document.getElementById('tab-nav-library');
  const layoutLibrary = document.getElementById('library-layout');
  if (!tabLibrary || !layoutLibrary) return;

  const tabDialogue = document.getElementById('tab-nav-dialogue');
  const tabRadar = document.getElementById('tab-nav-radar');
  const tabReader = document.getElementById('tab-nav-reader');
  const layoutDialogue = document.getElementById('main-layout');
  const layoutRadar = document.getElementById('radar-layout');
  const layoutReader = document.getElementById('reader-layout');

  const treeContainer = document.getElementById('library-tree-container');
  const btnRefresh = document.getElementById('btn-library-refresh');
  const breadcrumbEl = document.getElementById('library-breadcrumb');
  const totalBadgeEl = document.getElementById('library-total-badge');
  const searchWrap = document.getElementById('library-search-wrap');
  const searchInput = document.getElementById('library-search-input');
  const searchClearBtn = document.getElementById('library-search-clear');
  const searchHistoryEl = document.getElementById('library-search-history');
  const extFilter = document.getElementById('library-ext-filter');
  const sortSelect = document.getElementById('library-sort-select');
  const btnViewGrid = document.getElementById('btn-library-view-grid');
  const btnViewList = document.getElementById('btn-library-view-list');
  const autoClassifyCheckbox = document.getElementById('library-auto-classify');
  const btnUpload = document.getElementById('btn-library-upload');
  const uploadInput = document.getElementById('library-upload-input');
  const btnImportToggle = document.getElementById('btn-library-import-toggle');
  const importPanel = document.getElementById('library-import-panel');
  const importPathInput = document.getElementById('library-import-path');
  const importModeSelect = document.getElementById('library-import-mode');
  const btnImportRun = document.getElementById('btn-library-import-run');
  const btnImportCancel = document.getElementById('btn-library-import-cancel');
  const dropzone = document.getElementById('library-dropzone');
  const statusBar = document.getElementById('library-status-bar');
  const statusText = document.getElementById('library-status-text');
  const btnStatusClose = document.getElementById('btn-library-status-close');
  const bookListEl = document.getElementById('library-book-list');
  const pageSummaryEl = document.getElementById('library-page-summary');
  const btnPrev = document.getElementById('btn-library-prev');
  const btnNext = document.getElementById('btn-library-next');

  const state = {
    tree: null,
    selectedDir: 'ALL',
    selectedLabel: '全部藏书',
    expandedDirs: new Set(), // 每一级目录独立展开，默认收起以保持目录树清爽
    q: '',
    ext: 'all',
    sort: 'name',
    viewMode: 'grid', // 'grid' (书籍封面墙) | 'list'
    lastBooks: [],
    page: 1,
    pageSize: 60, // 2/3/4/5/6 列的最小公倍数，保证非末页封面墙始终铺满整行
    totalPages: 1,
    totalBooks: 0,
    loadedOnce: false,
    searchTimer: null,
  };

  const LIB_STATE_KEY = 'zhuzhi_library_state';
  function saveLibrarySessionState() {
    try {
      sessionStorage.setItem(LIB_STATE_KEY, JSON.stringify({
        selectedDir: state.selectedDir,
        selectedLabel: state.selectedLabel,
        expandedDirs: Array.from(state.expandedDirs),
        q: state.q,
        ext: state.ext,
        sort: state.sort,
        viewMode: state.viewMode,
        page: state.page,
      }));
    } catch (_) {}
  }

  // 同标签页刷新时恢复所在书架、展开路径、筛选与页码；新开标签页自动保持默认状态
  try {
    const rawLib = sessionStorage.getItem(LIB_STATE_KEY);
    if (rawLib) {
      const saved = JSON.parse(rawLib);
      if (saved && typeof saved === 'object') {
        if (typeof saved.selectedDir === 'string') state.selectedDir = saved.selectedDir;
        if (typeof saved.selectedLabel === 'string') state.selectedLabel = saved.selectedLabel;
        if (Array.isArray(saved.expandedDirs)) state.expandedDirs = new Set(saved.expandedDirs);
        if (typeof saved.q === 'string') state.q = saved.q;
        if (typeof saved.ext === 'string') state.ext = saved.ext;
        if (typeof saved.sort === 'string') state.sort = saved.sort;
        if (saved.viewMode === 'list' || saved.viewMode === 'grid') state.viewMode = saved.viewMode;
        if (Number.isInteger(saved.page) && saved.page >= 1) state.page = saved.page;
        if (searchInput) searchInput.value = state.q;
        if (extFilter) extFilter.value = state.ext;
        if (sortSelect) sortSelect.value = state.sort;
        if (btnViewGrid) btnViewGrid.classList.toggle('active', state.viewMode === 'grid');
        if (btnViewList) btnViewList.classList.toggle('active', state.viewMode === 'list');
      }
    }
  } catch (_) {}

  function syncAutoClassifyDefaultForDir(dir) {
    if (!autoClassifyCheckbox) return;
    // 在「全部藏书」或「待分拣收件箱」时默认勾选自动归类；点进具体书架时默认关闭（存入当前书架），用户仍可随时手动切换
    const isRootOrInbox = !dir || dir === 'ALL' || dir === '_00_待分拣收件箱';
    autoClassifyCheckbox.checked = isRootOrInbox;
  }
  syncAutoClassifyDefaultForDir(state.selectedDir);

  const escapeHtml = window.YunshanShared.escapeHtml;
  const renderMathText = (value) => window.YunshanShared.math.renderText(value || '');

  function formatSize(bytes) {
    const b = Number(bytes || 0);
    if (b >= 1024 * 1024 * 1024) return `${(b / (1024 ** 3)).toFixed(2)} GB`;
    if (b >= 1024 * 1024) return `${(b / (1024 ** 2)).toFixed(1)} MB`;
    if (b >= 1024) return `${(b / 1024).toFixed(0)} KB`;
    return `${b} B`;
  }

  function showStatus(msg, isError = false) {
    if (!statusBar || !statusText) return;
    statusText.textContent = msg;
    statusBar.style.color = isError ? '#991b1b' : '#15433b';
    statusBar.style.background = isError ? 'rgba(185, 28, 28, 0.08)' : 'rgba(24, 76, 67, 0.08)';
    statusBar.classList.add('show');
  }

  function hideStatus() {
    if (statusBar) statusBar.classList.remove('show');
  }

  if (btnStatusClose) {
    btnStatusClose.addEventListener('click', hideStatus);
  }

  function openLibraryWorkspace() {
    if (tabDialogue) tabDialogue.classList.remove('active');
    if (tabRadar) tabRadar.classList.remove('active');
    if (tabReader) tabReader.classList.remove('active');
    tabLibrary.classList.add('active');

    if (layoutDialogue) layoutDialogue.style.display = 'none';
    if (layoutRadar) layoutRadar.style.display = 'none';
    if (layoutReader) layoutReader.style.display = 'none';
    layoutLibrary.style.display = 'grid';

    if (!state.loadedOnce) {
      state.loadedOnce = true;
      refreshAll();
    }
  }

  window.openLibraryWorkspace = openLibraryWorkspace;

  tabLibrary.addEventListener('click', () => openLibraryWorkspace());

  [tabDialogue, tabRadar, tabReader].forEach((tab) => {
    if (!tab) return;
    tab.addEventListener('click', () => {
      tabLibrary.classList.remove('active');
      layoutLibrary.style.display = 'none';
    });
  });

  async function refreshAll() {
    await loadTree();
    await loadBooks();
  }

  async function loadTree() {
    if (!treeContainer) return;
    try {
      const resp = await fetch('/api/library/tree');
      const data = await resp.json();
      state.tree = data;
      renderTree();
    } catch (err) {
      treeContainer.innerHTML = `<div style="color:#991b1b;font-size:0.78rem;padding:10px;">加载书架目录失败：${escapeHtml(err.message)}</div>`;
    }
  }

  function renderTree() {
    if (!treeContainer || !state.tree) return;
    const t = state.tree;
    const parts = [];

    parts.push(`
      <button type="button" class="library-tree-item ${state.selectedDir === 'ALL' ? 'active' : ''}" data-dir="ALL" data-label="全部藏书">
        <span class="library-tree-label"><span>🏛️</span><span>全部藏书</span></span>
        <span class="library-count-pill">${t.total_books || 0}</span>
      </button>
    `);

    if (t.inbox) {
      const inboxActive = state.selectedDir === t.inbox.rel_dir ? 'active' : '';
      parts.push(`
        <button type="button" class="library-tree-item ${inboxActive}" data-dir="${escapeHtml(t.inbox.rel_dir)}" data-label="待分拣收件箱">
          <span class="library-tree-label"><span>📥</span><span>${escapeHtml(t.inbox.name_zh)}</span></span>
          <span class="library-count-pill">${t.inbox.count || 0}</span>
        </button>
      `);
    }

    function renderDirectoryNode(node, depth = 0, parentLabel = '', icon = '📂') {
      const relDir = node.rel_dir || node.folder || '';
      const children = Array.isArray(node.children) ? node.children : (node.shelves || []);
      const hasChildren = children.length > 0;
      const isExpanded = state.expandedDirs.has(relDir);
      const isActive = state.selectedDir === relDir;
      const labelPath = parentLabel ? `${parentLabel} / ${node.name_zh}` : node.name_zh;
      const nestedHtml = hasChildren
        ? `<div class="library-tree-children ${isExpanded ? '' : 'collapsed'}" role="group">${children.map((child) => renderDirectoryNode(child, depth + 1, labelPath)).join('')}</div>`
        : '';
      const toggleHtml = hasChildren
        ? `<button type="button" class="library-dir-toggle" data-toggle-dir="${escapeHtml(relDir)}" aria-label="${isExpanded ? '收起' : '展开'} ${escapeHtml(node.name_zh)}" aria-expanded="${isExpanded}">${isExpanded ? '▾' : '▸'}</button>`
        : '<span class="library-dir-toggle-spacer" aria-hidden="true"></span>';
      const displayIcon = depth === 0 && node.icon ? node.icon : icon;
      return `
        <div class="library-dir-node" data-depth="${depth}">
          <div class="library-dir-row">
            ${toggleHtml}
            <button type="button" class="library-tree-item library-dir-select ${isActive ? 'active' : ''} ${node.count ? '' : 'is-empty'}" data-dir="${escapeHtml(relDir)}" data-label="${escapeHtml(labelPath)}" data-has-children="${hasChildren}" title="${escapeHtml(labelPath)}">
              <span class="library-tree-label"><span>${escapeHtml(displayIcon)}</span><span>${escapeHtml(node.name_zh)}</span></span>
              <span class="library-count-pill">${node.count || 0}</span>
            </button>
          </div>
          ${nestedHtml}
        </div>
      `;
    }

    (t.disciplines || []).forEach((disc) => parts.push(renderDirectoryNode(disc, 0, '', disc.icon || '📚')));

    treeContainer.innerHTML = parts.join('');

    treeContainer.querySelectorAll('[data-toggle-dir]').forEach((btn) => {
      btn.addEventListener('click', (e) => {
        e.stopPropagation();
        const key = btn.getAttribute('data-toggle-dir');
        if (state.expandedDirs.has(key)) {
          state.expandedDirs.delete(key);
        } else {
          state.expandedDirs.add(key);
        }
        renderTree();
        saveLibrarySessionState();
      });
    });

    treeContainer.querySelectorAll('.library-tree-item[data-dir]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const selectedDir = btn.getAttribute('data-dir') || 'ALL';
        if (btn.getAttribute('data-has-children') === 'true') {
          state.expandedDirs.add(selectedDir);
        }
        state.selectedDir = selectedDir;
        state.selectedLabel = btn.getAttribute('data-label') || '全部藏书';
        state.page = 1;
        syncAutoClassifyDefaultForDir(selectedDir);
        saveLibrarySessionState();
        renderTree();
        loadBooks();
      });
    });
  }

  async function loadBooks() {
    if (!bookListEl) return;
    saveLibrarySessionState();
    if (breadcrumbEl) breadcrumbEl.textContent = state.selectedLabel;
    bookListEl.innerHTML = '<div class="library-empty-state"><div class="empty-icon">⏳</div><div>正在翻阅藏书目录...</div></div>';

    try {
      const params = new URLSearchParams({
        rel_dir: state.selectedDir === 'ALL' ? '' : state.selectedDir,
        q: state.q,
        ext: state.ext,
        sort: state.sort,
        page: String(state.page),
        page_size: String(state.pageSize),
      });
      const resp = await fetch(`/api/library/books?${params.toString()}`);
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || '加载失败');

      state.totalBooks = data.total || 0;
      state.totalPages = data.total_pages || 1;
      if (totalBadgeEl) totalBadgeEl.textContent = `${state.totalBooks} 册`;
      if (pageSummaryEl) pageSummaryEl.textContent = `第 ${data.page || 1} / ${state.totalPages} 页 · 共 ${state.totalBooks} 册`;
      if (btnPrev) btnPrev.disabled = state.page <= 1;
      if (btnNext) btnNext.disabled = state.page >= state.totalPages;

      renderBooks(data.books || []);
    } catch (err) {
      bookListEl.innerHTML = `<div class="library-empty-state" style="color:#991b1b;">加载藏书列表失败：${escapeHtml(err.message)}</div>`;
    }
  }

  function renderBooks(books) {
    if (!bookListEl) return;
    state.lastBooks = books || [];
    bookListEl.classList.toggle('view-grid', state.viewMode === 'grid');
    if (!books.length) {
      bookListEl.classList.remove('view-grid');
      const targetHint = state.selectedDir === 'ALL' ? '待分拣收件箱' : state.selectedLabel;
      bookListEl.innerHTML = `
        <div class="library-empty-state">
          <div class="empty-icon">📚</div>
          <div style="font-weight:700;color:#24352f;">当前书架暂无藏书</div>
          <div style="font-size:0.8rem;">可点击右上角「上传到当前书架」或直接拖拽 PDF / EPUB / Word / PPT 到此处存入「${escapeHtml(targetHint)}」</div>
        </div>
      `;
      return;
    }

    if (state.viewMode === 'grid') {
      bookListEl.innerHTML = books
        .map((b) => {
          const extCls = `ext-${escapeHtml(b.ext || 'pdf')}`;
          const isPdf = String(b.ext || '').toLowerCase() === 'pdf';
          const coverUrl = `/api/library/cover?rel_path=${encodeURIComponent(b.rel_path)}`;
          const fallbackHtml = `
            <div class="library-cover-fallback">
              <div class="library-cover-fallback-title">${renderMathText(b.title || b.filename)}</div>
              <div class="library-cover-fallback-author">${escapeHtml(b.author || (b.shelf || '').replace(/^\d+_/, ''))}</div>
            </div>
          `;
          const coverInner = isPdf
            ? `<img class="library-cover-img" src="${coverUrl}" loading="lazy" alt="${escapeHtml(b.title || b.filename)}" onerror="this.style.display='none';this.nextElementSibling.style.display='flex';" /><div class="library-cover-fallback" style="display:none;"><div class="library-cover-fallback-title">${renderMathText(b.title || b.filename)}</div><div class="library-cover-fallback-author">${escapeHtml(b.author || '')}</div></div>`
            : fallbackHtml;
          const ingestedBadge = b.ingested
            ? `<span class="library-ingested-badge" title="已切片入库，秒开精读与主研">✓ 已入库</span>`
            : '';
          return `
            <div class="library-book-card" data-rel-path="${escapeHtml(b.rel_path)}">
              <div class="library-cover-box" data-act="reader" data-rel-path="${escapeHtml(b.rel_path)}" title="入库切片并跳转经卷精读打开（已入库则秒开）">
                ${coverInner}
                ${ingestedBadge}
                <div class="library-cover-badges">
                  <span class="library-ext-badge ${extCls}">${escapeHtml(b.ext || 'FILE')}</span>
                  <span class="library-cover-size">${formatSize(b.size_bytes)}</span>
                </div>
              </div>
              <div class="library-card-body">
                <div class="library-card-title" data-act="reader" data-rel-path="${escapeHtml(b.rel_path)}" title="${escapeHtml(b.filename)}">${renderMathText(b.title || b.filename)}</div>
                <div class="library-card-author" title="${escapeHtml(b.author || b.shelf || '')}">${escapeHtml(b.author || (b.shelf || '藏书阁'))}</div>
                <div class="library-card-actions">
                  <button type="button" class="library-act-btn primary" data-act="reader" data-rel-path="${escapeHtml(b.rel_path)}" title="自动入库切片（已入库秒开）并跳转经卷精读">📖 精读</button>
                  <button type="button" class="library-act-btn workspace" data-act="workspace" data-rel-path="${escapeHtml(b.rel_path)}" title="自动入库切片（已入库秒开）并跳转研讨画卷">🎋 主研</button>
                  <button type="button" class="library-act-btn icon-only" data-act="download" data-rel-path="${escapeHtml(b.rel_path)}" title="下载原文件">⬇️</button>
                </div>
              </div>
            </div>
          `;
        })
        .join('');
    } else {
      bookListEl.innerHTML = books
        .map((b) => {
          const extCls = `ext-${escapeHtml(b.ext || 'pdf')}`;
          const authorHtml = b.author ? `<span>✍️ ${escapeHtml(b.author)}</span>` : '';
          const shelfPath = [b.shelf, b.subpath].filter(Boolean).join(' / ');
          const shelfHtml = shelfPath ? `<span>📂 ${escapeHtml(shelfPath)}</span>` : '';
          const ingestedTag = b.ingested
            ? `<span class="library-ingested-pill">✓ 已入库</span>`
            : '';
          return `
            <div class="library-book-row" data-rel-path="${escapeHtml(b.rel_path)}">
              <div class="library-book-info">
                <div class="library-book-title-line">
                  <span class="library-ext-badge ${extCls}">${escapeHtml(b.ext || 'FILE')}</span>
                  ${ingestedTag}
                  <span class="library-book-title" title="${escapeHtml(b.filename)}">${renderMathText(b.title || b.filename)}</span>
                </div>
                <div class="library-book-meta">
                  ${authorHtml}
                  <span>📦 ${formatSize(b.size_bytes)}</span>
                  ${shelfHtml}
                </div>
              </div>
              <div class="library-book-actions">
                <button type="button" class="library-act-btn primary" data-act="reader" data-rel-path="${escapeHtml(b.rel_path)}" title="自动入库切片（已入库秒开）并跳转经卷精读">
                  📖 精读打开
                </button>
                <button type="button" class="library-act-btn workspace" data-act="workspace" data-rel-path="${escapeHtml(b.rel_path)}" title="自动入库切片（已入库秒开）并跳转主研页面">
                  🎋 主研打开
                </button>
                <button type="button" class="library-act-btn" data-act="download" data-rel-path="${escapeHtml(b.rel_path)}" title="下载原文件到本地">
                  ⬇️ 下载
                </button>
              </div>
            </div>
          `;
        })
        .join('');
    }

    async function ensureIngestedThenOpen(relPath, targetTab, triggerBtn) {
      if (!relPath) return;
      const isBtn = triggerBtn && triggerBtn.tagName === 'BUTTON';
      const oldText = isBtn ? triggerBtn.textContent : '';
      if (isBtn) {
        triggerBtn.disabled = true;
        triggerBtn.textContent = '⏳ 入库切片中...';
      }
      showStatus(`⏳ 正在将书籍入库并建立 AI 检索切片（已入库将自动秒开，大书首次约需数秒）...`);
      try {
        const resp = await fetch('/api/library/open_in_workspace', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ rel_path: relPath }),
        });
        const raw = await resp.text();
        let data = {};
        try {
          data = raw ? JSON.parse(raw) : {};
        } catch (_) {
          throw new Error(raw.slice(0, 140) || `HTTP ${resp.status}`);
        }
        if (!resp.ok) throw new Error(data.detail || '入库失败');

        window.YunshanShared.workspace.selectDocument({
          assetId: data.asset_id || null,
          filename: data.filename,
          relPath,
          source: 'library',
          target: targetTab,
          ingestStatus: data.ingest_status || data.status,
          chunksCount: data.chunks_count || 0,
        });
        showStatus(`✅ ${data.message || `已入库：${data.filename}`}`);
        // 标记内存中的书籍为已入库，并刷新主研书目列表
        const hit = state.lastBooks.find((x) => x.rel_path === relPath);
        if (hit) hit.ingested = true;

        if (typeof window.refreshWorkspaceDocuments === 'function') {
          window.refreshWorkspaceDocuments(data.filename);
        }

        if (targetTab === 'reader') {
          if (typeof window.openReaderWorkspace === 'function') {
            window.openReaderWorkspace(data.filename);
          } else {
            showStatus('经卷精读模块未就绪，请刷新页面重试。', true);
          }
        } else {
          if (tabDialogue) tabDialogue.click();
        }
      } catch (err) {
        showStatus(`入库打开失败：${err.message}`, true);
      } finally {
        if (isBtn) {
          triggerBtn.disabled = false;
          triggerBtn.textContent = oldText;
        }
      }
    }

    bookListEl.querySelectorAll('[data-act]').forEach((btn) => {
      btn.addEventListener('click', async () => {
        const act = btn.getAttribute('data-act');
        const relPath = btn.getAttribute('data-rel-path');
        if (act === 'reader') {
          await ensureIngestedThenOpen(relPath, 'reader', btn);
          return;
        }
        if (act === 'download') {
          if (relPath) {
            const url = `/api/library/download?rel_path=${encodeURIComponent(relPath)}`;
            const a = document.createElement('a');
            a.href = url;
            a.download = '';
            document.body.appendChild(a);
            a.click();
            a.remove();
          }
          return;
        }
        if (act === 'workspace') {
          await ensureIngestedThenOpen(relPath, 'workspace', btn);
        }
      });
    });
  }

  async function uploadFilesToLibrary(fileList) {
    const files = Array.from(fileList || []);
    if (!files.length) return;
    const targetDir = state.selectedDir === 'ALL' ? '_00_待分拣收件箱' : state.selectedDir;
    const autoClassify = Boolean(autoClassifyCheckbox && autoClassifyCheckbox.checked);
    let okCount = 0;
    let autoCount = 0;
    let dupCount = 0;
    let failCount = 0;
    let lastSingleMsg = '';

    for (let i = 0; i < files.length; i += 1) {
      const f = files[i];
      const destHint = autoClassify
        ? '自动识别学科书架'
        : (state.selectedDir === 'ALL' ? '待分拣收件箱' : state.selectedLabel);
      showStatus(`⏳ 正在上传 (${i + 1}/${files.length})：${f.name} → ${destHint}`);
      const fd = new FormData();
      fd.append('file', f);
      fd.append('target_dir', targetDir);
      fd.append('auto_classify', autoClassify ? 'true' : 'false');
      try {
        const resp = await fetch('/api/library/upload', { method: 'POST', body: fd });
        const data = await resp.json();
        if (!resp.ok) throw new Error(data.detail || '上传失败');
        lastSingleMsg = data.message || '';
        if (data.duplicate) {
          dupCount += 1;
        } else {
          okCount += 1;
          if (data.auto_classified) autoCount += 1;
        }
      } catch (err) {
        failCount += 1;
        showStatus(`上传失败 (${f.name})：${err.message}`, true);
      }
    }

    if (failCount === 0) {
      if (files.length === 1 && lastSingleMsg) {
        showStatus(`✅ ${lastSingleMsg}`);
      } else {
        const parts = [];
        if (okCount > 0) {
          parts.push(autoClassify ? `成功存入 ${okCount} 册（自动归类 ${autoCount} 册）` : `成功存入 ${okCount} 册`);
        }
        if (dupCount > 0) parts.push(`跳过重复 ${dupCount} 册`);
        showStatus(`✅ 上传完成：${parts.join('，')}。`);
      }
    }
    await refreshAll();
  }

  if (btnUpload && uploadInput) {
    btnUpload.addEventListener('click', () => uploadInput.click());
    uploadInput.addEventListener('change', async () => {
      if (uploadInput.files && uploadInput.files.length > 0) {
        await uploadFilesToLibrary(uploadInput.files);
        uploadInput.value = '';
      }
    });
  }

  if (dropzone) {
    dropzone.addEventListener('dragover', (e) => {
      e.preventDefault();
      dropzone.classList.add('library-drop-active');
    });
    dropzone.addEventListener('dragleave', () => {
      dropzone.classList.remove('library-drop-active');
    });
    dropzone.addEventListener('drop', async (e) => {
      e.preventDefault();
      dropzone.classList.remove('library-drop-active');
      if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files.length > 0) {
        await uploadFilesToLibrary(e.dataTransfer.files);
      }
    });
  }

  if (btnImportToggle && importPanel) {
    btnImportToggle.addEventListener('click', () => {
      importPanel.classList.toggle('show');
      if (importPanel.classList.contains('show') && importPathInput) {
        importPathInput.focus();
      }
    });
  }

  if (btnImportCancel && importPanel) {
    btnImportCancel.addEventListener('click', () => importPanel.classList.remove('show'));
  }

  if (btnImportRun && importPathInput) {
    btnImportRun.addEventListener('click', async () => {
      const sourceDir = importPathInput.value.trim();
      if (!sourceDir) {
        showStatus('请输入要导入的本地文件夹路径。', true);
        return;
      }
      const mode = importModeSelect ? importModeSelect.value : 'copy';
      const targetDir = state.selectedDir === 'ALL' ? '_00_待分拣收件箱' : state.selectedDir;
      const autoClassify = Boolean(autoClassifyCheckbox && autoClassifyCheckbox.checked);
      const oldText = btnImportRun.textContent;
      btnImportRun.disabled = true;
      btnImportRun.textContent = '⏳ 导入中...';
      showStatus(`⏳ 正在从 ${sourceDir} ${mode === 'move' ? '剪切移入' : '复制导入'}${autoClassify ? '并自动归类' : '到当前书架'}（自动 SHA-256 防重）...`);
      try {
        const resp = await fetch('/api/library/import_folder', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ source_dir: sourceDir, target_dir: targetDir, mode, auto_classify: autoClassify }),
        });
        const data = await resp.json();
        if (!resp.ok) throw new Error(data.detail || '导入失败');
        showStatus(`✅ ${data.message}`);
        if (importPanel) importPanel.classList.remove('show');
        await refreshAll();
      } catch (err) {
        showStatus(`导入失败：${err.message}`, true);
      } finally {
        btnImportRun.disabled = false;
        btnImportRun.textContent = oldText;
      }
    });
  }

  if (btnRefresh) {
    btnRefresh.addEventListener('click', () => refreshAll());
  }

  const SEARCH_HIST_KEY = 'zhuzhi_library_search_history';
  const MAX_SEARCH_HIST = 15;

  function loadSearchHistory() {
    try {
      const raw = localStorage.getItem(SEARCH_HIST_KEY);
      const arr = raw ? JSON.parse(raw) : [];
      return Array.isArray(arr) ? arr.filter((s) => typeof s === 'string' && s.trim()) : [];
    } catch (_) {
      return [];
    }
  }

  function saveSearchHistory(list) {
    try {
      localStorage.setItem(SEARCH_HIST_KEY, JSON.stringify(list.slice(0, MAX_SEARCH_HIST)));
    } catch (_) {}
  }

  function recordSearchTerm(term) {
    const t = String(term || '').trim();
    if (!t) return;
    const list = loadSearchHistory().filter((item) => item.toLowerCase() !== t.toLowerCase());
    list.unshift(t);
    saveSearchHistory(list);
  }

  function updateSearchClearBtn() {
    if (!searchClearBtn || !searchInput) return;
    searchClearBtn.classList.toggle('show', searchInput.value.trim().length > 0);
  }

  function hideSearchHistory() {
    if (searchHistoryEl) searchHistoryEl.classList.remove('show');
  }

  function renderSearchHistory(filterText = '') {
    if (!searchHistoryEl) return;
    const f = String(filterText || '').trim().toLowerCase();
    const list = loadSearchHistory().filter((item) => !f || item.toLowerCase().includes(f));
    if (!list.length) {
      hideSearchHistory();
      return;
    }
    searchHistoryEl.innerHTML = `
      <div class="library-search-history-head">
        <span>最近搜索</span>
        <button type="button" class="library-search-history-clear" data-action="clear-all">清空</button>
      </div>
      ${list.map((term) => `
        <div class="library-search-history-item" data-term="${escapeHtml(term)}">
          <span class="library-search-history-term" title="${escapeHtml(term)}">🕒 ${escapeHtml(term)}</span>
          <button type="button" class="library-search-history-del" data-del="${escapeHtml(term)}" title="删除此条">×</button>
        </div>
      `).join('')}
    `;
    searchHistoryEl.classList.add('show');
  }

  if (searchInput) {
    updateSearchClearBtn();
    searchInput.addEventListener('focus', () => {
      renderSearchHistory(searchInput.value);
    });
    searchInput.addEventListener('input', () => {
      updateSearchClearBtn();
      renderSearchHistory(searchInput.value);
      if (state.searchTimer) clearTimeout(state.searchTimer);
      state.searchTimer = setTimeout(() => {
        state.q = searchInput.value.trim();
        state.page = 1;
        loadBooks();
      }, 220);
    });
    searchInput.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') {
        if (state.searchTimer) clearTimeout(state.searchTimer);
        state.q = searchInput.value.trim();
        if (state.q) recordSearchTerm(state.q);
        state.page = 1;
        hideSearchHistory();
        loadBooks();
      } else if (e.key === 'Escape') {
        hideSearchHistory();
      }
    });
    searchInput.addEventListener('blur', () => {
      const val = searchInput.value.trim();
      if (val) recordSearchTerm(val);
    });
  }

  if (searchClearBtn && searchInput) {
    searchClearBtn.addEventListener('click', () => {
      searchInput.value = '';
      state.q = '';
      state.page = 1;
      updateSearchClearBtn();
      loadBooks();
      searchInput.focus();
      renderSearchHistory('');
    });
  }

  if (searchHistoryEl && searchInput) {
    searchHistoryEl.addEventListener('mousedown', (e) => {
      // 阻止输入框先失焦导致点击失效
      e.preventDefault();
    });
    searchHistoryEl.addEventListener('click', (e) => {
      const clearBtn = e.target.closest('[data-action="clear-all"]');
      if (clearBtn) {
        saveSearchHistory([]);
        hideSearchHistory();
        return;
      }
      const delBtn = e.target.closest('[data-del]');
      if (delBtn) {
        const targetTerm = delBtn.getAttribute('data-del');
        const next = loadSearchHistory().filter((item) => item !== targetTerm);
        saveSearchHistory(next);
        renderSearchHistory(searchInput.value);
        return;
      }
      const row = e.target.closest('.library-search-history-item');
      if (row) {
        const term = row.getAttribute('data-term') || '';
        searchInput.value = term;
        state.q = term;
        state.page = 1;
        recordSearchTerm(term);
        updateSearchClearBtn();
        hideSearchHistory();
        loadBooks();
      }
    });
  }

  document.addEventListener('click', (e) => {
    if (searchWrap && !searchWrap.contains(e.target)) {
      hideSearchHistory();
    }
  });

  if (extFilter) {
    extFilter.addEventListener('change', () => {
      state.ext = extFilter.value || 'all';
      state.page = 1;
      loadBooks();
    });
  }

  if (sortSelect) {
    sortSelect.addEventListener('change', () => {
      state.sort = sortSelect.value || 'name';
      state.page = 1;
      loadBooks();
    });
  }

  function setViewMode(mode) {
    state.viewMode = mode === 'list' ? 'list' : 'grid';
    if (btnViewGrid) btnViewGrid.classList.toggle('active', state.viewMode === 'grid');
    if (btnViewList) btnViewList.classList.toggle('active', state.viewMode === 'list');
    saveLibrarySessionState();
    renderBooks(state.lastBooks);
  }

  if (btnViewGrid) btnViewGrid.addEventListener('click', () => setViewMode('grid'));
  if (btnViewList) btnViewList.addEventListener('click', () => setViewMode('list'));

  if (btnPrev) {
    btnPrev.addEventListener('click', () => {
      if (state.page > 1) {
        state.page -= 1;
        loadBooks();
      }
    });
  }

  if (btnNext) {
    btnNext.addEventListener('click', () => {
      if (state.page < state.totalPages) {
        state.page += 1;
        loadBooks();
      }
    });
  }

  // 同标签页刷新保持在当前模块；新开标签页/刚启动时 sessionStorage 为空，默认落到「研讨画卷」
  const TAB_STORAGE_KEY = 'zhuzhi_active_tab';
  const rememberTab = (name) => {
    try { sessionStorage.setItem(TAB_STORAGE_KEY, name); } catch (_) {}
  };
  if (tabDialogue) tabDialogue.addEventListener('click', () => rememberTab('dialogue'));
  if (tabRadar) tabRadar.addEventListener('click', () => rememberTab('radar'));
  if (tabReader) tabReader.addEventListener('click', () => rememberTab('reader'));
  tabLibrary.addEventListener('click', () => rememberTab('library'));

  if (typeof window.openReaderWorkspace === 'function') {
    const origOpenReader = window.openReaderWorkspace;
    window.openReaderWorkspace = function (targetFilename = null, targetPage = null) {
      rememberTab('reader');
      return origOpenReader(targetFilename, targetPage);
    };
  }
  const origOpenLibrary = window.openLibraryWorkspace;
  window.openLibraryWorkspace = function () {
    rememberTab('library');
    return origOpenLibrary();
  };

  // 页面刷新时恢复当前标签页所在模块（等待 DOMContentLoaded 确保天工雷达等延迟初始化的控制器已绑定事件）
  function restoreSavedTab() {
    try {
      const savedTab = sessionStorage.getItem(TAB_STORAGE_KEY);
      if (savedTab === 'radar' && tabRadar) {
        tabRadar.click();
      } else if (savedTab === 'reader' && tabReader) {
        tabReader.click();
      } else if (savedTab === 'library') {
        tabLibrary.click();
      }
    } catch (_) {}
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', () => setTimeout(restoreSavedTab, 0));
  } else {
    setTimeout(restoreSavedTab, 0);
  }
})();
