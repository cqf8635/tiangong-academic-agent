/**
 * 系统配置 (.env) 可视化管理与本地模型一键下载控制器
 * 独立模块，与 app.js / radar_controller.js 解耦
 */
(function initSettingsController() {
  const btnOpen = document.getElementById('btn-open-settings');
  const modal = document.getElementById('settings-modal');
  const btnClose = document.getElementById('btn-close-settings');
  const btnCancel = document.getElementById('btn-cancel-settings');
  const btnSave = document.getElementById('btn-save-settings');
  const btnDownloadAll = document.getElementById('btn-download-all-models');
  const btnFetchModels = document.getElementById('btn-fetch-models');
  const modelsFetchStatusEl = document.getElementById('settings-models-fetch-status');
  const modelsDatalistEl = document.getElementById('settings-available-models');
  const envPathEl = document.getElementById('settings-env-path');
  const modelsListEl = document.getElementById('settings-models-list');
  const downloadLogEl = document.getElementById('settings-download-log');
  const saveStatusEl = document.getElementById('settings-save-status');

  if (!btnOpen || !modal) return;

  const FIELD_KEYS = [
    'OPENAI_BASE_URL',
    'OPENAI_API_KEY',
    'OPENAI_MODEL',
    'OPENAI_FALLBACK_MODEL',
    'TRANSLATION_LLM_MODEL',
    'LLM_TIMEOUT',
    'OPENALEX_MAILTO',
    'SEMANTICSCHOLAR_API_KEY',
    'HF_ENDPOINT',
    'PAPER_EMBEDDING_MODEL',
    'PAPER_RERANKER_MODEL',
    'WHISPER_MODEL_PATH',
  ];

  let pollTimer = null;

  function renderModelsStatus(modelsStatus) {
    if (!modelsListEl || !modelsStatus) return;
    const order = ['embedding', 'reranker', 'whisper'];
    modelsListEl.innerHTML = order
      .filter((k) => modelsStatus[k])
      .map((key) => {
        const item = modelsStatus[key];
        const badge = item.ready
          ? '<span class="model-status-badge ready">✅ 已就绪</span>'
          : '<span class="model-status-badge missing">⚠️ 未下载</span>';
        const btnText = item.ready ? '🔄 重新校验/更新' : '⬇️ 一键下载';
        return `
          <div class="settings-model-row">
            <div class="settings-model-info">
              <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
                <strong>${item.label}</strong>
                ${badge}
              </div>
              <div class="settings-model-meta">${item.repo} · ${item.path}</div>
            </div>
            <button type="button" class="action-btn-mini btn-dl-single-model" data-target="${key}">${btnText}</button>
          </div>
        `;
      })
      .join('');

    modelsListEl.querySelectorAll('.btn-dl-single-model').forEach((btn) => {
      btn.addEventListener('click', () => triggerModelDownload(btn.getAttribute('data-target')));
    });
  }

  const MODEL_FIELD_KEYS = ['OPENAI_MODEL', 'OPENAI_FALLBACK_MODEL', 'TRANSLATION_LLM_MODEL'];
  let discoveredModels = [];

  function setModelComboMode(key, useSelect) {
    const sel = document.getElementById(`sel-${key}`);
    const inp = document.getElementById(`cfg-${key}`);
    const toggleBtn = document.querySelector(`.btn-toggle-model-input[data-target="${key}"]`);
    if (!sel || !inp) return;
    const canSelect = useSelect && discoveredModels.length > 0;
    sel.style.display = canSelect ? 'block' : 'none';
    inp.style.display = canSelect ? 'none' : 'block';
    if (toggleBtn) {
      toggleBtn.style.display = discoveredModels.length > 0 ? 'inline-flex' : 'none';
      toggleBtn.textContent = canSelect ? '✏️' : '▾';
      toggleBtn.title = canSelect ? '切换为手动输入自定义模型' : '切换回下拉列表选择';
    }
  }

  function populateModelSelects(models) {
    discoveredModels = Array.isArray(models) ? models : [];
    MODEL_FIELD_KEYS.forEach((key) => {
      const sel = document.getElementById(`sel-${key}`);
      const inp = document.getElementById(`cfg-${key}`);
      if (!sel || !inp) return;
      const curVal = (inp.value || '').trim();
      const allowEmpty = sel.getAttribute('data-allow-empty') === '1';

      sel.innerHTML = '';
      if (allowEmpty) {
        const emptyOpt = document.createElement('option');
        emptyOpt.value = '';
        emptyOpt.textContent = key === 'TRANSLATION_LLM_MODEL' ? '（留空：沿用主研讨模型）' : '（留空：不单独配置）';
        sel.appendChild(emptyOpt);
      }
      if (curVal && !discoveredModels.includes(curVal)) {
        const curOpt = document.createElement('option');
        curOpt.value = curVal;
        curOpt.textContent = `${curVal}（当前已配置）`;
        sel.appendChild(curOpt);
      }
      discoveredModels.forEach((m) => {
        const opt = document.createElement('option');
        opt.value = m;
        opt.textContent = m;
        sel.appendChild(opt);
      });
      const customOpt = document.createElement('option');
      customOpt.value = '__CUSTOM__';
      customOpt.textContent = '✏️ 手动输入其他模型名...';
      sel.appendChild(customOpt);

      sel.value = curVal;
      setModelComboMode(key, discoveredModels.length > 0);
    });
  }

  MODEL_FIELD_KEYS.forEach((key) => {
    const sel = document.getElementById(`sel-${key}`);
    const inp = document.getElementById(`cfg-${key}`);
    const toggleBtn = document.querySelector(`.btn-toggle-model-input[data-target="${key}"]`);
    if (sel && inp) {
      sel.addEventListener('change', () => {
        if (sel.value === '__CUSTOM__') {
          setModelComboMode(key, false);
          inp.focus();
        } else {
          inp.value = sel.value;
        }
      });
    }
    if (toggleBtn && sel && inp) {
      toggleBtn.addEventListener('click', () => {
        const showingSelect = sel.style.display !== 'none';
        if (showingSelect) {
          setModelComboMode(key, false);
          inp.focus();
        } else {
          populateModelSelects(discoveredModels);
          setModelComboMode(key, true);
        }
      });
    }
  });

  async function fetchAvailableModels(silent = false) {
    if (!modelsDatalistEl) return;
    const baseUrlInput = document.getElementById('cfg-OPENAI_BASE_URL');
    const apiKeyInput = document.getElementById('cfg-OPENAI_API_KEY');
    const base_url = baseUrlInput ? baseUrlInput.value.trim() : '';
    const api_key = apiKeyInput ? apiKeyInput.value.trim() : '';
    if (btnFetchModels) btnFetchModels.disabled = true;
    if (modelsFetchStatusEl && !silent) {
      modelsFetchStatusEl.textContent = '⏳ 正在识别可用模型...';
    }
    try {
      const resp = await fetch('/api/settings/models', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ base_url, api_key }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || `HTTP ${resp.status}`);
      const list = Array.isArray(data.models) ? data.models : [];
      modelsDatalistEl.innerHTML = '';
      const frag = document.createDocumentFragment();
      list.forEach((m) => {
        const opt = document.createElement('option');
        opt.value = m;
        frag.appendChild(opt);
      });
      modelsDatalistEl.appendChild(frag);
      populateModelSelects(list);
      if (modelsFetchStatusEl) {
        modelsFetchStatusEl.textContent = list.length > 0
          ? `✅ 已识别 ${list.length} 个可用模型，可直接下拉选择`
          : '⚠️ 接口返回空列表，请手动输入模型名';
      }
    } catch (err) {
      populateModelSelects([]);
      if (modelsFetchStatusEl) {
        modelsFetchStatusEl.textContent = silent ? '' : `⚠️ 识别失败（仍可手动输入）: ${err.message}`;
      }
    } finally {
      if (btnFetchModels) btnFetchModels.disabled = false;
    }
  }

  async function loadSettings() {
    if (saveStatusEl) saveStatusEl.textContent = '';
    try {
      const resp = await fetch('/api/settings/env');
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || `HTTP ${resp.status}`);
      if (envPathEl && data.env_path) {
        envPathEl.textContent = `配置文件: ${data.env_path}（仅本机可修改 · API 与模型保存即生效）`;
      }
      const values = data.values || {};
      const secrets = data.secrets_configured || {};
      FIELD_KEYS.forEach((key) => {
        const input = document.getElementById(`cfg-${key}`);
        if (!input) return;
        input.value = values[key] || '';
        if (secrets[key]) {
          input.placeholder = `已配置 (${secrets[key]})，留空保持不变`;
        }
      });
      renderModelsStatus(data.models_status);
      await pollDownloadStatusOnce();
      fetchAvailableModels(true);
    } catch (err) {
      if (saveStatusEl) saveStatusEl.textContent = `加载配置失败: ${err.message}`;
    }
  }

  async function pollDownloadStatusOnce() {
    try {
      const resp = await fetch('/api/settings/models/download/status');
      if (!resp.ok) return;
      const st = await resp.json();
      renderModelsStatus(st.models_status);
      if (st.logs && st.logs.length > 0 && downloadLogEl) {
        downloadLogEl.style.display = 'block';
        downloadLogEl.textContent = st.logs.join('\n');
        downloadLogEl.scrollTop = downloadLogEl.scrollHeight;
      }
      if (st.running) {
        if (!pollTimer) {
          pollTimer = setInterval(pollDownloadStatusOnce, 1500);
        }
      } else if (pollTimer) {
        clearInterval(pollTimer);
        pollTimer = null;
      }
    } catch (_) {}
  }

  async function triggerModelDownload(target) {
    const hfInput = document.getElementById('cfg-HF_ENDPOINT');
    const hfEndpoint = hfInput ? hfInput.value.trim() : '';
    try {
      if (downloadLogEl) {
        downloadLogEl.style.display = 'block';
        downloadLogEl.textContent = `⏳ 正在启动 ${target} 模型下载...`;
      }
      const resp = await fetch('/api/settings/models/download', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ target, hf_endpoint: hfEndpoint || null }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || `HTTP ${resp.status}`);
      if (!pollTimer) {
        pollTimer = setInterval(pollDownloadStatusOnce, 1500);
      }
      await pollDownloadStatusOnce();
    } catch (err) {
      if (downloadLogEl) {
        downloadLogEl.style.display = 'block';
        downloadLogEl.textContent = `❌ 启动下载失败: ${err.message}`;
      }
    }
  }

  async function saveSettings() {
    const values = {};
    FIELD_KEYS.forEach((key) => {
      const input = document.getElementById(`cfg-${key}`);
      if (input) values[key] = input.value.trim();
    });
    if (btnSave) btnSave.disabled = true;
    if (saveStatusEl) saveStatusEl.textContent = '⏳ 正在写入 .env...';
    try {
      const resp = await fetch('/api/settings/env', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ values }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || `HTTP ${resp.status}`);
      const pill = document.getElementById('pill-model-name');
      if (pill && data.model_name) {
        pill.innerHTML = `<span class="dot gold"></span> ${data.model_name}`;
      }
      renderModelsStatus(data.models_status);
      if (saveStatusEl) {
        saveStatusEl.textContent = data.restart_required
          ? '✅ 已保存到 .env（本地模型路径已变更，重启后端后加载新权重）'
          : '✅ 已保存到 .env 并即时生效！';
      }
      if (typeof window.showAcademicToast === 'function') {
        window.showAcademicToast(
          data.restart_required ? '配置已保存，本地模型路径变更需重启生效' : '系统配置已保存并热生效',
          'success'
        );
      }
    } catch (err) {
      if (saveStatusEl) saveStatusEl.textContent = `❌ 保存失败: ${err.message}`;
    } finally {
      if (btnSave) btnSave.disabled = false;
    }
  }

  function closeModal() {
    modal.style.display = 'none';
    if (pollTimer) {
      clearInterval(pollTimer);
      pollTimer = null;
    }
  }

  const btnToolsMenu = document.getElementById('btn-header-tools-menu');
  const toolsMenu = document.getElementById('header-tools-menu');

  // 全局字号统一控件（小 / 标准 / 大 / 特大，实时缩放全站 rem 字体并持久化）
  const FONT_SCALE_KEY = 'zhuzhi_font_scale_px';
  const fontSizeCtrl = document.getElementById('global-font-size-control');
  if (fontSizeCtrl) {
    const pills = Array.from(fontSizeCtrl.querySelectorAll('.font-size-pill'));
    const applyFontScale = (pxStr) => {
      const num = parseFloat(pxStr);
      const safePx = Number.isFinite(num) && num >= 13 && num <= 22 ? String(num) : '16';
      document.documentElement.style.fontSize = `${safePx}px`;
      try {
        window.YunshanShared.preferences.set('font_scale_px', safePx);
      } catch (_) {}
      pills.forEach((b) => b.classList.toggle('active', String(parseFloat(b.getAttribute('data-px'))) === safePx));
    };
    const savedPx = window.YunshanShared.preferences.get('font_scale_px', '16', [FONT_SCALE_KEY]);
    applyFontScale(savedPx);
    pills.forEach((btn) => {
      btn.addEventListener('click', (e) => {
        e.stopPropagation(); // 保持菜单展开，方便连续点选实时预览字号
        applyFontScale(btn.getAttribute('data-px') || '16');
      });
    });
  }
  if (btnToolsMenu && toolsMenu) {
    btnToolsMenu.addEventListener('click', (e) => {
      e.stopPropagation();
      toolsMenu.classList.toggle('open');
    });
    toolsMenu.querySelectorAll('.header-dropdown-item').forEach((item) => {
      item.addEventListener('click', () => {
        toolsMenu.classList.remove('open');
      });
    });
    document.addEventListener('click', (e) => {
      if (!toolsMenu.contains(e.target) && e.target !== btnToolsMenu) {
        toolsMenu.classList.remove('open');
      }
    });
  }

  btnOpen.addEventListener('click', () => {
    if (toolsMenu) toolsMenu.classList.remove('open');
    modal.style.display = 'flex';
    loadSettings();
  });
  if (btnClose) btnClose.addEventListener('click', closeModal);
  if (btnCancel) btnCancel.addEventListener('click', closeModal);
  if (btnSave) btnSave.addEventListener('click', saveSettings);
  if (btnFetchModels) btnFetchModels.addEventListener('click', () => fetchAvailableModels(false));
  if (btnDownloadAll) btnDownloadAll.addEventListener('click', () => triggerModelDownload('all'));
  modal.addEventListener('click', (e) => {
    if (e.target === modal) closeModal();
  });
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && modal.style.display === 'flex') closeModal();
  });
})();
