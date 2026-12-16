/**
 * Frontend Controller with Multi-Domain Sessions and Agent Network Topology.
 */

document.addEventListener('DOMContentLoaded', () => {
  // DOM Elements (兼容多种模板 ID)
  const chatFeed = document.getElementById('chat-feed');
  const userInput = document.getElementById('query-input') || document.getElementById('user-input');
  const btnSend = document.getElementById('btn-send');
  const btnMic = document.getElementById('btn-mic');
  const btnQuickSummary = document.getElementById('btn-quick-summary');
  const btnToggleGraph = document.getElementById('btn-toggle-graph');
  const agentGraphCard = document.getElementById('agent-graph-card');
  const graphStatusBadge = document.getElementById('graph-status-badge') || document.getElementById('graph-status-text');
  
  const agentStatePill = document.getElementById('agent-state-pill');
  
  const sessionChannelList = document.getElementById('session-channel-list');
  const btnNewSession = document.getElementById('btn-new-chat') || document.getElementById('btn-new-session');
  
  const fileInput = document.getElementById('file-input');
  const dropzoneTrigger = document.getElementById('dropzone-trigger') || document.getElementById('dropzone');
  const dropzone = document.getElementById('dropzone');
  const uploadProgress = document.getElementById('upload-progress');
  const progressText = document.getElementById('progress-text');
  const documentList = document.getElementById('document-list');
  const docCountBadge = document.getElementById('doc-count');
  
  const actionItemsList = document.getElementById('action-items-list');
  const evidencePanelList = document.getElementById('evidence-list') || document.getElementById('evidence-panel-list');
  const streamLogs = document.getElementById('stream-logs');
  const globalAudio = document.getElementById('global-tts-audio');

  let currentSessionId = null;
  let isRecording = false;
  let chatRequestPending = false;
  let chatRequestSequence = 0;

  const selectTtsVoice = document.getElementById('select-tts-voice');
  if (selectTtsVoice) {
    const savedVoice = window.YunshanShared.preferences.get('tts_voice', null, ['preferred_tts_voice']);
    if (savedVoice) {
      if (!Array.from(selectTtsVoice.options).some(option => option.value === savedVoice)) {
        selectTtsVoice.add(new Option(savedVoice, savedVoice));
      }
      selectTtsVoice.value = savedVoice;
    }
    selectTtsVoice.addEventListener('change', () => {
      window.YunshanShared.preferences.set('tts_voice', selectTtsVoice.value);
    });
  }

  function getCurrentVoice() {
    return selectTtsVoice ? selectTtsVoice.value : window.YunshanShared.preferences.get('tts_voice', 'zh-CN-XiaoyiNeural', ['preferred_tts_voice']);
  }

  // =========================================================================
  // 1. LIVE ORCHESTRATION 宏观多智能体编排网络动效控制器
  // =========================================================================
  const orchestrationModal = document.getElementById('orchestration-modal');
  const btnCloseOrch = document.getElementById('btn-close-orch');
  const hubCoordinator = document.getElementById('hub-coordinator');
  const hubStatusText = document.getElementById('hub-status-text');

  function resetGraphNodes() {
    document.querySelectorAll('.orbit-card, .hub-center-node').forEach(node => {
      node.classList.remove('active-node', 'running-node');
    });
    document.querySelectorAll('.radial-line').forEach(line => {
      line.classList.remove('active');
    });
    for (let i = 1; i <= 7; i++) {
      const p = document.getElementById(`status-orbit-${i}`);
      if (p) p.textContent = '等待任务';
    }
    if (hubStatusText) hubStatusText.textContent = '可调度';
  }

  function setOrbitNode(nodeNum, state, pillText = null) {
    const node = document.getElementById(`orbit-node-${nodeNum}`);
    const line = document.getElementById(`line-orbit-${nodeNum}`);
    const status = document.getElementById(`status-orbit-${nodeNum}`);

    if (!node) return;
    node.classList.remove('active-node', 'running-node');
    if (line) line.classList.remove('active');

    if (state === 'running') {
      node.classList.add('running-node');
      if (line) line.classList.add('active');
    } else if (state === 'active') {
      node.classList.add('active-node');
      if (line) line.classList.add('active');
    }

    if (status && pillText) {
      status.textContent = pillText;
    }
  }

  function setHubStatus(text, isActive = true) {
    if (hubCoordinator) {
      if (isActive) hubCoordinator.classList.add('active-node');
      else hubCoordinator.classList.remove('active-node');
    }
    if (hubStatusText) hubStatusText.textContent = text;
  }

  function highlightGraphFromResult(data) {
    if (!data) return;

    const resolved = data.intent_decision && data.intent_decision.is_resolved !== false;
    setOrbitNode(1, resolved ? 'active' : 'idle', resolved ? '✅ 意图已识别' : '意图未确认');

    // 2 & 3. 检查文献与经卷证据
    const evidence = data.retrieved_evidence || [];
    let hasOnline = false;
    let hasLocal = false;
    evidence.forEach(e => {
      const src = (e.source || '').toLowerCase();
      if (src === 'arxiv' || src === 'openalex' || src === 'crossref' || src === 'doaj' || src === 'online') {
        hasOnline = true;
      } else {
        hasLocal = true;
      }
    });

    if (hasOnline) {
      setOrbitNode(2, 'active', `✅ 锁定文献 ${evidence.length} 篇`);
    } else {
      setOrbitNode(2, 'idle', '等待任务');
    }

    if (hasLocal) {
      setOrbitNode(3, 'active', '✅ 经卷证据已对齐');
    } else {
      setOrbitNode(3, 'idle', '等待任务');
    }

    // 4. 数理推演与学术导师
    const targetAgent = data.target_agent || '';
    const dialogue = data.agent_dialogue_history || [];
    const hasDerivation = targetAgent.includes('Planner') || targetAgent.includes('Tutor') || targetAgent.includes('Derivation') || dialogue.length > 0;
    if (hasDerivation) {
      setOrbitNode(4, 'active', '✅ 数理反思重构闭环');
    }

    // 5. 跨模态课件对齐
    if (targetAgent.includes('CrossModal') || targetAgent.includes('PPT')) {
      setOrbitNode(5, 'active', '✅ 课件声画对齐');
    } else {
      setOrbitNode(5, 'idle', '等待任务');
    }

    // 6. 流水纪要与导图
    if (data.mindmap_markdown || targetAgent.includes('Summarizer')) {
      setOrbitNode(6, 'active', '✅ 脉络导图已沉淀');
    } else {
      setOrbitNode(6, 'idle', '等待任务');
    }

    // 7. 音画呈现与语音播报
    if (data.audio_url) {
      setOrbitNode(7, 'running', '🔊 正在语音学术播报');
      setHubStatus('羽若协同播报中', true);
    } else {
      setOrbitNode(7, 'active', '✅ 成果交付完毕');
      setHubStatus('研讨闭环就绪', false);
    }
  }

  function highlightGraphStep(stepName, targetAgent = null) {
    if (stepName === 'ROUTING') {
      resetGraphNodes();
      setHubStatus('等待研讨结果');
    } else if (stepName === 'EXECUTING') {
      let nodeMap = {
        'OnlinePaperSearchAgent': 2,
        'ArxivSearchAgent': 2,
        'DocumentSearchAgent': 3,
        'CrossModalRAGAgent': 5,
        'CrossModalAgent': 5,
        'DerivationAgent': 4,
        'TutorDerivationAgent': 4,
        'ConceptTutorAgent': 4,
        'StudyPlannerAgent': 4,
        'MeetingSummarizer': 6,
        'SummarizerAgent': 6,
        'MeetingAgent': 6,
      };
      const nNum = nodeMap[targetAgent] || 4;
      setOrbitNode(1, 'active', '✅ 意图已解耦');
      setOrbitNode(nNum, 'running', `⚡ ${targetAgent || 'Agent'} 执行中`);
      setHubStatus(`执行: ${targetAgent || 'Agent'}`);
    } else if (stepName === 'TTS') {
      setOrbitNode(7, 'running', '🔊 音画呈现中');
      setHubStatus('羽若协同呈现中');
    }
  }

  const btnToggleLeft = document.getElementById('btn-toggle-left');
  const btnToggleRight = document.getElementById('btn-toggle-right');
  const sidebarLeft = document.getElementById('sidebar-left');
  const sidebarRight = document.getElementById('sidebar-right');
  const mainLayout = document.getElementById('main-layout');

  function updateLayoutColumns() {
    if (!mainLayout) return;
    const leftCollapsed = sidebarLeft && sidebarLeft.classList.contains('collapsed');
    const rightCollapsed = sidebarRight && sidebarRight.classList.contains('collapsed');
    const resizerLeft = document.getElementById('sidebar-resizer-left');
    const resizerRight = document.getElementById('sidebar-resizer');

    if (resizerLeft) {
      resizerLeft.style.display = leftCollapsed ? 'none' : 'block';
    }
    if (resizerRight) {
      resizerRight.style.display = rightCollapsed ? 'none' : 'block';
    }

    const leftW = 'var(--sidebar-left-width, 280px)';
    const rightW = 'var(--sidebar-right-width, 360px)';

    if (leftCollapsed && rightCollapsed) {
      mainLayout.style.gridTemplateColumns = '1fr';
    } else if (leftCollapsed) {
      mainLayout.style.gridTemplateColumns = `minmax(0, 1fr) auto ${rightW}`;
    } else if (rightCollapsed) {
      mainLayout.style.gridTemplateColumns = `${leftW} auto minmax(0, 1fr)`;
    } else {
      mainLayout.style.gridTemplateColumns = `${leftW} auto minmax(0, 1fr) auto ${rightW}`;
    }
  }

  if (btnToggleLeft && sidebarLeft) {
    btnToggleLeft.addEventListener('click', () => {
      sidebarLeft.classList.toggle('collapsed');
      btnToggleLeft.classList.toggle('active', !sidebarLeft.classList.contains('collapsed'));
      updateLayoutColumns();
    });
  }

  if (btnToggleRight && sidebarRight) {
    btnToggleRight.addEventListener('click', () => {
      sidebarRight.classList.toggle('collapsed');
      btnToggleRight.classList.toggle('active', !sidebarRight.classList.contains('collapsed'));
      updateLayoutColumns();
    });
  }

  const btnToggleAvatar = document.getElementById('btn-toggle-avatar');
  if (btnToggleAvatar) {
    btnToggleAvatar.addEventListener('click', () => {
      if (sidebarRight && sidebarRight.classList.contains('collapsed')) {
        sidebarRight.classList.remove('collapsed');
        if (btnToggleRight) btnToggleRight.classList.add('active');
        updateLayoutColumns();
      }
      activateTab('tab-avatar');
    });
  }

  if (btnToggleGraph && orchestrationModal) {
    btnToggleGraph.addEventListener('click', () => {
      orchestrationModal.classList.add('active');
    });
  }

  if (btnCloseOrch && orchestrationModal) {
    btnCloseOrch.addEventListener('click', () => {
      orchestrationModal.classList.remove('active');
    });
  }

  if (orchestrationModal) {
    orchestrationModal.addEventListener('click', (e) => {
      if (e.target === orchestrationModal) {
        orchestrationModal.classList.remove('active');
      }
    });
  }

  // =========================================================================
  // 2. 自由会话管理、重命名、删除与历史记录 (User-Defined Sessions)
  // =========================================================================
  const btnNewChat = document.getElementById('btn-new-chat');

  async function initFreshBlankChat() {
    currentSessionId = null;
    try {
      sessionStorage.removeItem('antigravity_active_session');
      localStorage.removeItem('antigravity_active_session');
    } catch (_) {}

    // 清除侧边栏所有高亮
    document.querySelectorAll('.session-item').forEach(item => {
      item.classList.remove('active');
    });

    if (activeSessionTitle) activeSessionTitle.textContent = '💬 竹知静思 · 新建学术会话';
    chatFeed.innerHTML = `
      <div class="welcome-scroll-card">
        <div class="scroll-seal">🎋</div>
        <h3 class="scroll-title">竹知静思 · 寻真致远</h3>
        <p class="scroll-subtitle">「博学之，审问之，慎思之，明辨之，笃行之」</p>
        <div class="scroll-features">
          <span class="feature-tag">📜 全格式论文深潜</span>
          <span class="feature-tag">📐 LaTeX 数理公式推演</span>
          <span class="feature-tag">🎙️ 温润自然语音导读</span>
          <span class="feature-tag">📋 讲堂流水纪要提炼</span>
        </div>
      </div>
    `;
    updateEvidencePanel([]);
    showMindmapEmptyState();
    sessionTurnsMindmaps = [];
    currentFullBookMindmap = '';
    currentFullBookMindmapDoc = '';
    currentMindmapScope = 'current';
    currentActiveDocumentName = '';
    if (userInput) {
      userInput.value = '';
      userInput.focus();
    }
  }

  // 只有页面初始化需要恢复会话。刷新侧栏时不要重载消息或清空输入框。
  async function loadSessions(restore = false) {
    const sequence = chatRequestSequence;
    try {
      const resp = await fetch('/api/sessions');
      const data = await resp.json();
      if (sequence !== chatRequestSequence) return;
      const sessions = data.sessions || [];
      renderSessionList(sessions);
      if (!restore || userInput?.value) return;

      // 使用 sessionStorage：新开标签页/刚启动时自动进入空白新对话；在某对话内刷新时保留在原对话
      let tabSessionId = null;
      try {
        tabSessionId = sessionStorage.getItem('antigravity_active_session');
      } catch (_) {}
      if (tabSessionId && sessions.some(s => s.session_id === tabSessionId)) {
        await switchSession(tabSessionId);
      } else {
        await initFreshBlankChat();
      }
    } catch (e) {
      console.error('Failed to load sessions:', e);
    }
  }

  function renderSessionList(sessions) {
    if (sessions.length === 0) {
      sessionChannelList.innerHTML = '<div class="empty-hint">暂无会话，点击上方新建</div>';
      return;
    }

    sessionChannelList.innerHTML = sessions.map(s => {
      const cleanTitle = (s.title || '学术研讨会话').replace(/^[💬\s]+/, '');
      const isActive = (s.session_id === currentSessionId);
      return `
      <div class="session-item ${isActive ? 'active' : ''}" data-id="${s.session_id}">
        <div class="session-title-box">
          <span class="session-title-text" title="${escapeHtml(cleanTitle)}">${escapeHtml(cleanTitle)}</span>
        </div>
        <span class="session-msg-badge">${s.message_count}</span>
        <div class="session-actions">
          <button class="action-btn-mini btn-rename" data-id="${s.session_id}" title="重命名会话">✏️</button>
          <button class="action-btn-mini btn-delete" data-id="${s.session_id}" title="删除会话">🗑️</button>
        </div>
      </div>
    `;
    }).join('');

    // 绑定点击切换会话
    document.querySelectorAll('.session-item').forEach(item => {
      item.addEventListener('click', (e) => {
        if (e.target.closest('.session-actions')) return;
        if (item.dataset.id === currentSessionId && chatRequestPending) return;
        switchSession(item.dataset.id);
      });
    });

    // 绑定重命名事件
    document.querySelectorAll('.btn-rename').forEach(btn => {
      btn.addEventListener('click', async (e) => {
        e.stopPropagation();
        const sid = btn.dataset.id;
        const currentItem = btn.closest('.session-item');
        const currentTitle = currentItem.querySelector('.session-title-text').textContent;
        const newTitle = prompt('修改会话名称:', currentTitle);
        if (newTitle && newTitle.trim()) {
          try {
            await fetch(`/api/sessions/${sid}`, {
              method: 'PUT',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ title: newTitle.trim() }),
            });
            loadSessions();
          } catch (err) {
            alert('重命名失败: ' + err.message);
          }
        }
      });
    });

    // 绑定删除事件
    document.querySelectorAll('.btn-delete').forEach(btn => {
      btn.addEventListener('click', async (e) => {
        e.stopPropagation();
        const sid = btn.dataset.id;
        if (confirm('确定要删除这个研讨会话及其历史记录吗？')) {
          try {
            await fetch(`/api/sessions/${sid}`, { method: 'DELETE' });
            if (sid === currentSessionId) {
              await createNewChat();
            } else {
              await loadSessions();
            }
          } catch (err) {
            alert('删除失败: ' + err.message);
          }
        }
      });
    });
  }

  const activeSessionTitle = document.getElementById('active-session-title');
  const btnClearCurrentChat = document.getElementById('btn-clear-current-chat');
  const btnDeleteCurrentChat = document.getElementById('btn-delete-current-chat');
  const btnClearAllSessions = document.getElementById('btn-clear-all-sessions');

  // =========================================================================
  // 经卷脉络思维导图控制器 (Universal Markmap D3 Controller & Exporter)
  // =========================================================================
  // =========================================================================
  // 经卷脉络思维导图控制器 (Universal Multi-Scope Markmap D3 Controller)
  // =========================================================================
  let mainMarkmapInstance = null;
  let modalMarkmapInstance = null;
  let currentFullBookMindmap = '';
  let currentFullBookMindmapDoc = '';
  let currentActiveMarkdown = '';
  let currentActiveDocumentName = '';
  
  // 多层次多轮问答导图管理体系
  let sessionTurnsMindmaps = []; // Array of { turnIndex: number, title: string, markdown: string, docName: string }
  let currentMindmapScope = 'current'; // 'current' | 'book' | 'session'
  let currentActiveTurnIndex = 0;

  function showMindmapEmptyState() {
    const placeholder = document.getElementById('mindmap-empty-placeholder');
    const svg = document.getElementById('markmap-svg');
    const titleEl = document.getElementById('mindmap-current-title');
    const badgeEl = document.getElementById('mindmap-type-badge');
    const scopeBar = document.getElementById('mindmap-scope-bar');

    if (placeholder) placeholder.style.display = 'flex';
    if (svg) svg.style.display = 'none';
    if (titleEl) titleEl.textContent = '经卷知识脉络';
    if (badgeEl) badgeEl.textContent = '🌱 静待研讨';
    if (scopeBar) scopeBar.style.display = 'none';
    currentActiveMarkdown = '';
  }

  function showMindmapCanvas() {
    const placeholder = document.getElementById('mindmap-empty-placeholder');
    const svg = document.getElementById('markmap-svg');
    const scopeBar = document.getElementById('mindmap-scope-bar');

    if (placeholder) placeholder.style.display = 'none';
    if (svg) svg.style.display = 'block';
    if (scopeBar) scopeBar.style.display = 'flex';
  }

  function preprocessMindmapMath(mdText) {
    if (!mdText) return '';
    let res = window.YunshanShared.math.clean(mdText)
      .replace(/[\u0000-\u0008\u000B\u000C\u000E-\u001F\u007F-\u009F]/g, '');
    const codeBlocks = [];
    res = res.replace(/```[\s\S]*?```/g, (block) => {
      const token = `@@MINDMAP_CODE_${codeBlocks.length}@@`;
      codeBlocks.push(block);
      return token;
    });

    // Convert paired TeX inline delimiters first. Preserve valid $$ blocks.
    res = res.replace(/\\\(([\s\S]*?)\\\)/g, (_, formula) => `$${formula.trim()}$`);
    const displayBlocks = [];
    res = res.replace(/\$\$([\s\S]*?)\$\$/g, (block) => {
      const token = `@@MINDMAP_DISPLAY_${displayBlocks.length}@@`;
      displayBlocks.push(block);
      return token;
    });

    // Preserve complete environments as one math token. Markmap's parser
    // supports these through its KaTeX plugin, while a bare environment would
    // otherwise be split into ordinary node text.
    const environmentBlocks = [];
    res = res.replace(/\\begin\{([A-Za-z*]+)\}([\s\S]*?)\\end\{\1\}/g, (block) => {
      const token = `@@MINDMAP_ENV_${environmentBlocks.length}@@`;
      environmentBlocks.push(`$$${block}$$`);
      return token;
    });

    // Repair the common PDF extraction artifact "$formula$$" without
    // collapsing valid display-math delimiters elsewhere in the Markdown.
    res = res.replace(/(^|[^$])\$([^$\n]+?)\$\$(?=$|[\s),.;:!?，。；：）])/gm,
      (_, prefix, formula) => `${prefix}$${formula}$`);
    res = res.replace(/@@MINDMAP_DISPLAY_(\d+)@@/g, (_, index) => displayBlocks[Number(index)]);

    // Run the same evidence cleaner over every node. Delimited math stays
    // intact for Markmap's KaTeX plugin while bare PDF TeX is made readable.
    res = cleanEvidenceDisplayText(res);
    // Older cached mindmaps may already contain a truncated formula ending in
    // an ellipsis. Do not expose that half-command in the node.
    res = res
      .replace(/\$[^$\n]*…/g, '公式…')
      .replace(/\\(?:text|mathrm|mathcal|mathbb|frac|sqrt)\b[^\n]{0,96}…/g, '公式…')
      .replace(/\$[^$\n]{49,}\$/g, '（公式）');
    res = res.replace(/@@MINDMAP_ENV_(\d+)@@/g, (_, index) => environmentBlocks[Number(index)]);

    // Markmap treats $$...$$ as a block only when it occupies a standalone
    // Markdown block. Most generated nodes contain surrounding prose, so the
    // pair is otherwise shown literally. Convert every remaining display pair
    // to a compact inline formula after protecting code blocks.
    res = res.replace(/\${3,}/g, '$$');
    const compactFormula = (formula) => String(formula || '')
      .replace(/\r?\n/g, ' ')
      .replace(/\s{2,}/g, ' ')
      .replace(/\\cal\b/g, '\\mathcal')
      .replace(/\\rm\b/g, '\\mathrm')
      .replace(/\\bf\b/g, '\\mathbf')
      .trim();
    res = res.replace(/\$\$([\s\S]*?)\$\$/g, (_, formula) => `$${compactFormula(formula)}$`);
    res = res.replace(/\\\[([\s\S]*?)\\\]/g, (_, formula) => `$${compactFormula(formula)}$`);

    // Complex formulas are intentionally omitted from the overview map. The
    // answer and the evidence page retain the complete mathematical source.
    // This final pass also cleans old cached nodes such as "$公式…".
    res = res
      .replace(/\$\$[\s\S]*?\$\$/g, '公式')
      .replace(/\$[^$\n]*\$/g, '公式')
      .replace(/\\begin\{[A-Za-z*]+\}[\s\S]*?\\end\{[A-Za-z*]+\}/g, '公式')
      .replace(/\\(?:text|mathrm|mathcal|mathbb|frac|sqrt|cal|rm|bf)\b[^\n]{0,96}/g, '公式')
      .replace(/\\[A-Za-z]+(?:\s*\{[^{}\n]*\})?/g, '公式')
      .replace(/\$+/g, '')
      .replace(/[{}]/g, '')
      .replace(/公式(?:\s*公式)+/g, '公式');
    res = res.replace(/@@MINDMAP_CODE_(\d+)@@/g, (_, index) => codeBlocks[Number(index)]);
    return res;
  }

  function renderMarkmapTree(svgEl, markdownText) {
    if (!svgEl || !markdownText) return;
    try {
      showMindmapCanvas();
      const cleanMd = preprocessMindmapMath(markdownText);
      const transformer = new window.markmap.Transformer();
      const { root } = transformer.transform(cleanMd);

      const triggerFit = () => {
        if (svgEl && svgEl._markmapInstance) {
          try {
            svgEl._markmapInstance.fit();
          } catch (_) {}
        }
      };

      if (svgEl._markmapInstance) {
        svgEl._markmapInstance.setData(root);
        setTimeout(triggerFit, 60);
        setTimeout(triggerFit, 250);
      } else {
        svgEl.innerHTML = '';
        const mm = window.markmap.Markmap.create(svgEl, {
          duration: 300,
          nodeMinHeight: 22,
          spacingVertical: 12,
          spacingHorizontal: 80,
          paddingX: 16,
          autoFit: true,
        }, root);
        svgEl._markmapInstance = mm;
        setTimeout(triggerFit, 80);
        setTimeout(triggerFit, 300);
      }
      return svgEl._markmapInstance;
    } catch (e) {
      console.warn('Markmap render notice:', e);
    }
  }

  function buildSynthesizedSessionMindmap() {
    if (sessionTurnsMindmaps.length === 0) return '';
    const cleanSessionTitle = (activeSessionTitle ? activeSessionTitle.textContent.replace(/^[💬\s]+/, '') : '本次学术研讨');
    const lines = [`# 🌐 《${cleanSessionTitle}》全景知识聚合图`];

    sessionTurnsMindmaps.forEach((turn) => {
      lines.push(`## [第${turn.turnIndex}讲] ${turn.title}`);
      const turnLines = turn.markdown.split('\n');
      for (const raw of turnLines) {
        const line = raw.trim();
        if (line.startsWith('# ') || !line) continue;
        if (line.startsWith('## ')) {
          lines.push(`### ${line.replace(/^##\s+/, '')}`);
        } else if (line.startsWith('### ')) {
          lines.push(`#### ${line.replace(/^###\s+/, '')}`);
        } else if (line.startsWith('- ') || line.startsWith('* ')) {
          lines.push(line);
        }
      }
    });
    return lines.join('\n');
  }

  async function updateMindmapScopeUI() {
    const titleEl = document.getElementById('mindmap-current-title');
    const badgeEl = document.getElementById('mindmap-type-badge');
    const turnSelectWrap = document.getElementById('mindmap-turn-select-wrap');
    const turnSelect = document.getElementById('mindmap-turn-select');
    const svg = document.getElementById('markmap-svg');

    // 更新作用域 tab 激活状态
    document.querySelectorAll('.scope-tab-btn').forEach(btn => {
      btn.classList.toggle('active', btn.dataset.scope === currentMindmapScope);
    });

    // 空对话只应阻止“本轮/会话”导图；用户明确切到“全书宏观”时仍需继续请求文献导图。
    if (sessionTurnsMindmaps.length === 0 && currentMindmapScope !== 'book') {
      showMindmapEmptyState();
      return;
    }
    showMindmapCanvas();

    // 填充轮次下拉列表
    if (turnSelect) {
      turnSelect.innerHTML = sessionTurnsMindmaps.map((t, idx) => `
        <option value="${idx}" ${idx === currentActiveTurnIndex ? 'selected' : ''}>[第 ${t.turnIndex} 轮] ${t.title}</option>
      `).join('');
    }

    const setTitleWithMath = (el, text) => {
      if (!el) return;
      el.innerHTML = window.YunshanShared.math.renderText(text || '');
    };

    if (currentMindmapScope === 'current') {
      if (turnSelectWrap) {
        turnSelectWrap.style.display = (sessionTurnsMindmaps.length > 1) ? 'flex' : 'none';
      }
      const activeTurn = sessionTurnsMindmaps[currentActiveTurnIndex] || sessionTurnsMindmaps[sessionTurnsMindmaps.length - 1];
      if (activeTurn) {
        setTitleWithMath(titleEl, activeTurn.title);
        if (badgeEl) badgeEl.textContent = `🧠 第 ${activeTurn.turnIndex} 轮精析`;
        currentActiveMarkdown = activeTurn.markdown;
        mainMarkmapInstance = renderMarkmapTree(svg, activeTurn.markdown);
      } else if (currentFullBookMindmap) {
        currentMindmapScope = 'book';
        await updateMindmapScopeUI();
      }
    } else if (currentMindmapScope === 'book') {
      if (turnSelectWrap) turnSelectWrap.style.display = 'none';
      const docName = currentActiveDocumentName || '大语言模型 (赵鑫 李军毅 周昆 唐天一 文继荣) (Z-Library).pdf';
      const cleanDocName = docName
        .replace(/\.[^/.]+$/, '')
        .replace(/\\(?:texttt|emph|textit|textbf|textrm|text)\{([^{}]+)\}/g, '$1')
        .replace(/<\/?tt>/gi, '');
      setTitleWithMath(titleEl, `《${cleanDocName}》全景知识树`);
      if (badgeEl) badgeEl.textContent = '📚 全书宏观结构';

      if (!currentFullBookMindmap || currentFullBookMindmapDoc !== docName) {
        try {
          const resp = await fetch(`/api/documents/${encodeURIComponent(docName)}/mindmap`);
          const data = await resp.json();
          currentFullBookMindmap = data.mindmap_markdown;
          currentFullBookMindmapDoc = docName;
        } catch (e) {
          console.error('Failed to load book mindmap:', e);
        }
      }
      currentActiveMarkdown = currentFullBookMindmap;
      mainMarkmapInstance = renderMarkmapTree(svg, currentFullBookMindmap);
    } else if (currentMindmapScope === 'session') {
      if (turnSelectWrap) turnSelectWrap.style.display = 'none';
      const cleanSessionTitle = (activeSessionTitle ? activeSessionTitle.textContent.replace(/^[💬\s]+/, '') : '本次研讨');
      setTitleWithMath(titleEl, `《${cleanSessionTitle}》全景研讨聚合图`);
      if (badgeEl) badgeEl.textContent = `🌐 聚合 ${sessionTurnsMindmaps.length} 轮问答`;

      const synthesizedMd = buildSynthesizedSessionMindmap();
      currentActiveMarkdown = synthesizedMd;
      mainMarkmapInstance = renderMarkmapTree(svg, synthesizedMd);
    }
  }

  async function loadAndRenderBookMindmap(docName) {
    if (!docName) return;
    currentActiveDocumentName = docName;
    currentMindmapScope = 'book';
    currentFullBookMindmap = '';
    currentFullBookMindmapDoc = '';
    activateTab('tab-mindmap');
    await updateMindmapScopeUI();
  }

  function selectDocumentWithoutOpeningBookMap(docName, assetId = null) {
    if (!docName) return;
    const priorContext = window.YunshanShared.workspace.getActiveDocument();
    window.YunshanShared.workspace.selectDocument({
      ...(priorContext && priorContext.filename === docName ? priorContext : {}),
      assetId: assetId || (priorContext && priorContext.filename === docName ? priorContext.assetId : null),
      filename: docName,
      source: 'research',
    });
    currentActiveDocumentName = docName;
    currentFullBookMindmap = '';
    currentFullBookMindmapDoc = '';
    currentMindmapScope = 'current';

    const activeTurn = sessionTurnsMindmaps[currentActiveTurnIndex];
    if (!activeTurn || activeTurn.docName !== docName) {
      showMindmapEmptyState();
      return;
    }
    updateMindmapScopeUI();
  }

  function renderAnswerMindmap(markdownText, topicTitle, docName = '') {
    if (!markdownText) return;
    if (docName) currentActiveDocumentName = docName;
    
    // 加入或更新 turns
    const cleanTitle = sanitizeTopicTitle(topicTitle);
    const existingIndex = sessionTurnsMindmaps.findIndex(t => t.title === cleanTitle);
    if (existingIndex >= 0) {
      sessionTurnsMindmaps[existingIndex].markdown = markdownText;
      currentActiveTurnIndex = existingIndex;
    } else {
      sessionTurnsMindmaps.push({
        turnIndex: sessionTurnsMindmaps.length + 1,
        title: cleanTitle,
        markdown: markdownText,
        docName: docName || currentActiveDocumentName
      });
      currentActiveTurnIndex = sessionTurnsMindmaps.length - 1;
    }

    currentMindmapScope = 'current';
    updateMindmapScopeUI();
  }

  function activateTab(tabId) {
    document.querySelectorAll('.tab-btn').forEach(b => {
      b.classList.toggle('active', b.dataset.tab === tabId);
    });
    document.querySelectorAll('.tab-content').forEach(c => {
      c.classList.toggle('active', c.id === tabId);
    });
    if (tabId === 'tab-mindmap' && mainMarkmapInstance) {
      setTimeout(() => mainMarkmapInstance.fit(), 80);
    }
  }

  // 导出图片与大纲 (Universal High-Res Exporter)
  function downloadBlob(blob, filename) {
    const url = (window.URL || window.webkitURL).createObjectURL(blob);
    const a = document.createElement('a');
    a.style.display = 'none';
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    setTimeout(() => {
      document.body.removeChild(a);
      (window.URL || window.webkitURL).revokeObjectURL(url);
    }, 1000);
  }

  function prepareCleanExportSvg(targetSvg) {
    if (!targetSvg) return null;

    let width = 1600;
    let height = 1000;
    let vx = -80, vy = -80, vw = 1600, vh = 1000;

    try {
      const bbox = targetSvg.getBBox();
      if (bbox && bbox.width > 0 && bbox.height > 0) {
        vw = Math.max(Math.ceil(bbox.width) + 160, 1200);
        vh = Math.max(Math.ceil(bbox.height) + 160, 800);
        vx = Math.floor(bbox.x) - 80;
        vy = Math.floor(bbox.y) - 80;
      }
    } catch (_) {}

    const svgClone = targetSvg.cloneNode(true);
    svgClone.setAttribute('xmlns', 'http://www.w3.org/2000/svg');
    svgClone.setAttribute('width', vw);
    svgClone.setAttribute('height', vh);
    svgClone.setAttribute('viewBox', `${vx} ${vy} ${vw} ${vh}`);

    // 1. 插入实体纯白底色矩形 (彻底解决暗黑系统看图器背景透黑看不清线条的问题)
    const bgRect = document.createElementNS('http://www.w3.org/2000/svg', 'rect');
    bgRect.setAttribute('x', vx);
    bgRect.setAttribute('y', vy);
    bgRect.setAttribute('width', vw);
    bgRect.setAttribute('height', vh);
    bgRect.setAttribute('fill', '#ffffff');
    svgClone.insertBefore(bgRect, svgClone.firstChild);

    // 2. 将 Markmap 的 <foreignObject> 转为标准原生 SVG <text>
    // 彻底根治: 
    // a) 浏览器 Canvas/Image 加载含 foreignObject 的 SVG 报安全错误导致 PNG 导出失败并被动回退为 SVG;
    // b) 桌面看图软件 (Linux Loupe / eog / macOS Preview) 无法解析 foreignObject 导致文字完全隐形.
    const cloneFos = Array.from(svgClone.querySelectorAll('foreignObject'));
    const sourceFos = Array.from(targetSvg.querySelectorAll('foreignObject'));

    cloneFos.forEach((fo, idx) => {
      const sourceFo = sourceFos[idx] || null;
      const sourceDiv = sourceFo ? (sourceFo.querySelector('div') || sourceFo.firstElementChild) : null;
      const cloneDiv = fo.querySelector('div') || fo.firstElementChild;

      let text = '';
      if (sourceDiv) {
        text = sourceDiv.innerText || sourceDiv.textContent || '';
      } else if (cloneDiv) {
        text = cloneDiv.innerText || cloneDiv.textContent || '';
      } else {
        text = fo.textContent || '';
      }
      text = text.trim();
      if (!text) {
        fo.remove();
        return;
      }

      const x = parseFloat(fo.getAttribute('x') || '0');
      const y = parseFloat(fo.getAttribute('y') || '0');

      let color = '#10302a';
      let fontSize = '13px';
      let fontWeight = '500';
      if (sourceDiv) {
        try {
          const compStyle = window.getComputedStyle(sourceDiv);
          if (compStyle.color) color = compStyle.color;
          if (compStyle.fontSize) fontSize = compStyle.fontSize;
          if (compStyle.fontWeight) fontWeight = compStyle.fontWeight;
        } catch (_) {}
      }

      const textEl = document.createElementNS('http://www.w3.org/2000/svg', 'text');
      textEl.setAttribute('x', x);
      textEl.setAttribute('y', y);
      textEl.setAttribute('dominant-baseline', 'hanging');
      textEl.setAttribute('fill', color);
      textEl.setAttribute('font-size', fontSize);
      textEl.setAttribute('font-family', '-apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Noto Serif SC", "PingFang SC", "Microsoft YaHei", sans-serif');
      textEl.setAttribute('font-weight', fontWeight);

      const lines = text.split('\n').map(l => l.trim()).filter(Boolean);
      if (lines.length <= 1) {
        textEl.textContent = text;
      } else {
        lines.forEach((lineText, lineIdx) => {
          const tspan = document.createElementNS('http://www.w3.org/2000/svg', 'tspan');
          tspan.setAttribute('x', x);
          tspan.setAttribute('dy', lineIdx === 0 ? '0' : '1.3em');
          tspan.textContent = lineText;
          textEl.appendChild(tspan);
        });
      }

      if (fo.parentNode) {
        fo.parentNode.replaceChild(textEl, fo);
      }
    });

    const style = document.createElement('style');
    style.textContent = `
      text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Noto Serif SC", "PingFang SC", "Microsoft YaHei", sans-serif; }
      .markmap-node-circle { fill: #ffffff; stroke-width: 2.2px; }
      line, path { fill: none; }
    `;
    svgClone.insertBefore(style, svgClone.firstChild);

    return { svgClone, width: vw, height: vh, vx, vy };
  }

  function exportSVGToFile(svgEl, filename = '学术知识思维导图.svg') {
    if (!currentActiveMarkdown) {
      alert('请先在左侧选择书籍或发起研讨提问以生成思维导图');
      return;
    }
    try {
      const targetSvg = (svgEl && svgEl.clientWidth > 0) ? svgEl : document.getElementById('markmap-svg');
      const prepared = prepareCleanExportSvg(targetSvg);
      if (!prepared) return;

      const svgString = new XMLSerializer().serializeToString(prepared.svgClone);
      const blob = new Blob([svgString], { type: 'image/svg+xml;charset=utf-8' });
      downloadBlob(blob, filename.endsWith('.svg') ? filename : `${filename}.svg`);
    } catch (err) {
      console.error('Export SVG error:', err);
      const mdBlob = new Blob([currentActiveMarkdown], { type: 'text/markdown;charset=utf-8' });
      downloadBlob(mdBlob, filename.replace(/\.(svg|png)$/, '.md'));
    }
  }

  async function exportSVGToPNG(svgEl, filename = '学术知识思维导图.png') {
    if (!currentActiveMarkdown) {
      const targetDoc = currentActiveDocumentName || '大语言模型 (赵鑫 李军毅 周昆 唐天一 文继荣) (Z-Library).pdf';
      await loadAndRenderBookMindmap(targetDoc);
    }
    if (!currentActiveMarkdown) {
      alert('请先在左侧选择书籍或发起研讨提问以生成思维导图');
      return;
    }

    try {
      const targetSvg = (svgEl && svgEl.clientWidth > 0) ? svgEl : document.getElementById('markmap-svg');
      const prepared = prepareCleanExportSvg(targetSvg);
      if (!prepared) return;

      const { svgClone, width, height } = prepared;
      const svgString = new XMLSerializer().serializeToString(svgClone);
      const svgBlob = new Blob([svgString], { type: 'image/svg+xml;charset=utf-8' });
      const blobUrl = (window.URL || window.webkitURL).createObjectURL(svgBlob);

      const img = new Image();
      img.onload = () => {
        try {
          const canvas = document.createElement('canvas');
          const scale = 2; // 2x 超高清分辨率采样
          canvas.width = width * scale;
          canvas.height = height * scale;
          const ctx = canvas.getContext('2d');
          ctx.scale(scale, scale);
          ctx.fillStyle = '#ffffff';
          ctx.fillRect(0, 0, width, height);
          ctx.drawImage(img, 0, 0);

          canvas.toBlob((pngBlob) => {
            if (pngBlob) {
              downloadBlob(pngBlob, filename.endsWith('.png') ? filename : `${filename}.png`);
            } else {
              downloadBlob(svgBlob, filename.replace(/\.png$/, '.svg'));
            }
            (window.URL || window.webkitURL).revokeObjectURL(blobUrl);
          }, 'image/png');
        } catch (e) {
          console.error('Canvas export error, fallback to SVG:', e);
          downloadBlob(svgBlob, filename.replace(/\.png$/, '.svg'));
          (window.URL || window.webkitURL).revokeObjectURL(blobUrl);
        }
      };
      img.onerror = (e) => {
        console.error('Image load error on SVG blob, fallback to SVG:', e);
        downloadBlob(svgBlob, filename.replace(/\.png$/, '.svg'));
        (window.URL || window.webkitURL).revokeObjectURL(blobUrl);
      };
      img.src = blobUrl;
    } catch (err) {
      console.error('Export PNG failed, downloading SVG:', err);
      exportSVGToFile(svgEl, filename.replace(/\.png$/, '.svg'));
    }
  }

  function copyActiveMindmapMarkdown() {
    if (!currentActiveMarkdown) {
      alert('当前尚无知识导图大纲可复制');
      return;
    }
    navigator.clipboard.writeText(currentActiveMarkdown).then(() => {
      alert('✅ 知识导图 Markdown 大纲已成功复制到剪贴板！');
    }).catch(() => {
      alert('复制失败，请手动选取');
    });
  }

  async function createNewChat(customTitle = '新建学术研讨会话') {
    try {
      stopTTS();
      const safeTitle = (typeof customTitle === 'string' && customTitle.trim())
        ? customTitle.trim()
        : '新建学术研讨会话';
      const resp = await fetch('/api/sessions/create', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ title: safeTitle, domain: 'custom' }),
      });
      const data = await resp.json();
      await switchSession(data.session.session_id);
      loadSessions();
      if (userInput) {
        userInput.focus();
      }
      return data.session;
    } catch (e) {
      console.error('创建新会话失败:', e);
    }
  }

  function stopTTS() {
    if (globalAudio) {
      globalAudio.pause();
      globalAudio.currentTime = 0;
    }
    if (window.speechSynthesis) window.speechSynthesis.cancel();
    setAssistantState('IDLE');
    resetGraphNodes();
  }

  function playBrowserSpeech(text, triggerBtn = null) {
    if (!window.speechSynthesis || typeof SpeechSynthesisUtterance === 'undefined' || !text) return false;
    window.speechSynthesis.cancel();
    const utterance = new SpeechSynthesisUtterance(text);
    const preferredVoice = getCurrentVoice();
    const voices = window.speechSynthesis.getVoices();
    const matchingVoice = voices.find((voice) => voice.name === preferredVoice)
      || voices.find((voice) => voice.lang === preferredVoice)
      || voices.find((voice) => voice.lang.toLowerCase().startsWith('zh'));
    if (matchingVoice) {
      utterance.voice = matchingVoice;
      utterance.lang = matchingVoice.lang;
    } else {
      utterance.lang = preferredVoice.split('-').slice(0, 2).join('-') || 'zh-CN';
    }
    utterance.rate = 1;
    utterance.onstart = () => {
      setAssistantState('SPEAKING');
      if (triggerBtn) {
        triggerBtn.textContent = '⏸️ 暂停播报';
        triggerBtn.disabled = false;
      }
    };
    utterance.onend = () => {
      setAssistantState('IDLE');
      if (triggerBtn) {
        triggerBtn.textContent = '🔊 重新播报';
        triggerBtn.dataset.active = 'false';
        triggerBtn.disabled = false;
      }
    };
    utterance.onerror = () => {
      setAssistantState('IDLE');
      if (triggerBtn) {
        triggerBtn.textContent = '🔊 播放搭档语音';
        triggerBtn.dataset.active = 'false';
        triggerBtn.disabled = false;
      }
    };
    window.speechSynthesis.speak(utterance);
    return true;
  }

  const CHAT_SCROLL_PREFIX = 'tiangong_chat_scroll_v1::';
  const chatProgressPill = document.getElementById('chat-read-progress-pill');
  let isRestoringChatScroll = false;
  let chatScrollSaveTimer = null;

  function updateChatProgressPill() {
    if (!chatProgressPill || !chatFeed) return;
    const maxScroll = Math.max(0, chatFeed.scrollHeight - chatFeed.clientHeight);
    if (maxScroll <= 80) {
      chatProgressPill.style.display = 'none';
      return;
    }
    const pct = Math.min(100, Math.max(0, Math.round((chatFeed.scrollTop / maxScroll) * 100)));
    chatProgressPill.style.display = 'inline-flex';
    chatProgressPill.textContent = `📖 ${pct}%`;
  }

  function saveChatScrollProgress(sessionId) {
    if (!sessionId || !chatFeed || isRestoringChatScroll) return;
    const maxScroll = Math.max(0, chatFeed.scrollHeight - chatFeed.clientHeight);
    updateChatProgressPill();
    if (maxScroll <= 40) return;
    try {
      const ratio = Math.min(1, Math.max(0, chatFeed.scrollTop / maxScroll));
      localStorage.setItem(
        CHAT_SCROLL_PREFIX + sessionId,
        JSON.stringify({ scrollTop: Math.round(chatFeed.scrollTop), ratio, updatedAt: Date.now() })
      );
    } catch (_) {}
  }

  function restoreChatScrollProgress(sessionId) {
    if (!chatFeed) return;
    isRestoringChatScroll = true;
    let saved = null;
    try {
      const raw = sessionId ? localStorage.getItem(CHAT_SCROLL_PREFIX + sessionId) : null;
      if (raw) saved = JSON.parse(raw);
    } catch (_) {}

    const sequence = chatRequestSequence;
    const applyPos = () => {
      const maxScroll = Math.max(0, chatFeed.scrollHeight - chatFeed.clientHeight);
      if (saved && typeof saved.scrollTop === 'number' && maxScroll > 0) {
        const targetTop = saved.scrollTop <= maxScroll
          ? saved.scrollTop
          : Math.round((saved.ratio || 0) * maxScroll);
        chatFeed.scrollTop = Math.max(0, Math.min(maxScroll, targetTop));
      } else {
        // 首次打开历史会话：定位到最新一条研讨回答的开头，而非直接甩到页脚
        const agentMsgs = chatFeed.querySelectorAll('.message-bubble.agent:not(.thinking-bubble)');
        const lastAgent = agentMsgs.length ? agentMsgs[agentMsgs.length - 1] : null;
        if (lastAgent) {
          chatFeed.scrollTop = Math.max(0, lastAgent.offsetTop - 12);
        } else {
          chatFeed.scrollTop = 0;
        }
      }
      updateChatProgressPill();
    };

    applyPos();
    // 等待 KaTeX / Mermaid 异步撑开高度后再精确定位一次
    setTimeout(() => {
      if (sequence !== chatRequestSequence) return;
      applyPos();
      isRestoringChatScroll = false;
    }, 260);
  }

  if (chatFeed) {
    chatFeed.addEventListener('scroll', () => {
      updateChatProgressPill();
      if (isRestoringChatScroll || !currentSessionId) return;
      if (chatScrollSaveTimer) clearTimeout(chatScrollSaveTimer);
      const sid = currentSessionId;
      chatScrollSaveTimer = setTimeout(() => saveChatScrollProgress(sid), 150);
    }, { passive: true });
  }

  if (chatProgressPill && chatFeed) {
    chatProgressPill.addEventListener('click', () => {
      const maxScroll = Math.max(0, chatFeed.scrollHeight - chatFeed.clientHeight);
      if (maxScroll <= 0) return;
      const nearBottom = chatFeed.scrollTop >= maxScroll * 0.85;
      chatFeed.scrollTo({ top: nearBottom ? 0 : maxScroll, behavior: 'smooth' });
    });
  }

  function setChatPending(pending) {
    chatRequestPending = pending;
    if (btnSend) btnSend.disabled = pending;
    if (btnMic) btnMic.disabled = pending;
  }

  async function switchSession(sessionId) {
    if (!sessionId) return;
    const sequence = ++chatRequestSequence;
    setChatPending(false);
    if (currentSessionId && currentSessionId !== sessionId) {
      saveChatScrollProgress(currentSessionId);
    }
    isRestoringChatScroll = true;
    currentSessionId = sessionId;
    try {
      sessionStorage.setItem('antigravity_active_session', sessionId);
    } catch (_) {}

    // 切换会话时，清空底部输入框残留并停止上一会话正在播放的任何语音
    if (userInput) {
      userInput.value = '';
      userInput.style.height = 'auto';
    }
    stopTTS();

    // 严密重置当前会话的思维导图轮次列表与索引，彻底杜绝跨会话轮次串味污染
    sessionTurnsMindmaps = [];
    currentActiveTurnIndex = 0;
    currentMindmapScope = 'current';
    currentFullBookMindmap = '';
    currentFullBookMindmapDoc = '';
    currentActiveDocumentName = '';

    // 严密更新侧边栏高亮
    document.querySelectorAll('.session-item').forEach(el => {
      el.classList.toggle('active', el.dataset.id === sessionId);
    });

    chatFeed.innerHTML = '<div class="empty-hint">正在加载会话历史...</div>';

    try {
      const resp = await fetch(`/api/sessions/${sessionId}`);
      const data = await resp.json();
      if (sequence !== chatRequestSequence) return;
      const session = data.session;

      const rawTitle = session.title || '学术研讨会话';
      const cleanTitle = rawTitle.replace(/^[💬\s]+/, '');
      activeSessionTitle.textContent = `💬 ${cleanTitle}`;

      chatFeed.innerHTML = '';
      let latestEvidence = [];

      if (!session.messages || session.messages.length === 0) {
        const welcomeDiv = document.createElement('div');
        welcomeDiv.className = 'welcome-scroll-card';
        welcomeDiv.innerHTML = `
          <div class="scroll-seal">🎋</div>
          <h3 class="scroll-title">竹知静思 · 寻真致远</h3>
          <p class="scroll-subtitle">「博学之，审问之，慎思之，明辨之，笃行之」</p>
          <div class="scroll-features">
            <span class="feature-tag">📜 全格式论文深潜</span>
            <span class="feature-tag">📐 LaTeX 数理公式推演</span>
            <span class="feature-tag">🎙️ 温润自然语音导读</span>
            <span class="feature-tag">📋 讲堂流水纪要提炼</span>
          </div>
        `;
        chatFeed.appendChild(welcomeDiv);
        updateEvidencePanel([]);
        // 空白对话：默认呈现虚席占位，不展示图谱
        showMindmapEmptyState();
      } else {
        let turnCounter = 0;
        let lastUserQuery = '';

        let userTurnCounter = 0;
        let agentTurnCounter = 0;
        const sessionEpoch = session.updated_at || session.created_at || null;
        let sessionDatePrefix = '';
        if (sessionEpoch) {
          const sd = new Date(sessionEpoch * 1000);
          if (!isNaN(sd.getTime())) {
            const p2 = (n) => String(n).padStart(2, '0');
            sessionDatePrefix = `${sd.getFullYear()}-${p2(sd.getMonth() + 1)}-${p2(sd.getDate())}`;
          }
        }

        session.messages.forEach(msg => {
          if (!msg) return;
          const textContent = String(msg.content || '').trim();
          if (!textContent && !msg.image_url) return;
          const msgTs = formatChatTimestamp(msg.timestamp || null, sessionDatePrefix);
          if (msg.sender === 'user') {
            userTurnCounter++;
            lastUserQuery = textContent;
            appendMessage('user', textContent, userTurnCounter, msg.image_url || null, msgTs);
          } else {
            agentTurnCounter++;
            let mindmapMd = msg.mindmap_markdown;
            if (!mindmapMd && msg.content && (msg.content.includes('##') || msg.content.includes('###') || msg.content.length > 80)) {
              mindmapMd = autoExtractMindmapFromAnswer(msg.content, lastUserQuery || '研讨知识脉络精析');
            }
            if (mindmapMd && mindmapMd.trim() && mindmapMd.includes('\n')) {
              turnCounter++;
              const turnTitle = sanitizeTopicTitle(lastUserQuery || `第 ${turnCounter} 轮研讨精要`);
              sessionTurnsMindmaps.push({
                turnIndex: turnCounter,
                title: turnTitle,
                markdown: mindmapMd,
                docName: (msg.retrieved_evidence && msg.retrieved_evidence[0]) ? msg.retrieved_evidence[0].doc_name : currentActiveDocumentName
              });
            }

            appendAgentMessage({
              final_answer: msg.content,
              intent_decision: msg.intent_decision,
              target_agent: msg.target_agent,
              retrieved_evidence: msg.retrieved_evidence || [],
              mindmap_markdown: mindmapMd,
              audio_url: msg.audio_url,
              topicTitle: lastUserQuery,
              agent_dialogue_history: msg.agent_dialogue_history || [],
              synthesized_evidence_slate: msg.synthesized_evidence_slate,
              dialectical_notes: msg.dialectical_notes,
              timestamp: msgTs
            }, agentTurnCounter);

            // 追踪当前会话中最新一轮智能体的检索证据，绝不残留早期轮次文献
            latestEvidence = (msg.retrieved_evidence && Array.isArray(msg.retrieved_evidence)) ? msg.retrieved_evidence : [];
            if (latestEvidence.length > 0 && latestEvidence[0].doc_name) {
              currentActiveDocumentName = latestEvidence[0].doc_name;
            }
          }
        });

        updateEvidencePanel(latestEvidence);
      }

      currentActiveTurnIndex = Math.max(0, sessionTurnsMindmaps.length - 1);
      currentMindmapScope = 'current';
      await updateMindmapScopeUI();

      setTimeout(() => {
        if (sequence !== chatRequestSequence) return;
        renderLatexEquations(chatFeed);
        restoreChatScrollProgress(sessionId);
      }, 50);
    } catch (e) {
      if (sequence !== chatRequestSequence) return;
      isRestoringChatScroll = false;
      chatFeed.innerHTML = `<div class="empty-hint">加载历史失败: ${e.message}</div>`;
    }
  }

  // 清空当前会话消息
  if (btnClearCurrentChat) {
    btnClearCurrentChat.addEventListener('click', async () => {
      if (!currentSessionId) return;
      try {
        await fetch(`/api/sessions/${currentSessionId}/clear`, { method: 'POST' });
        await switchSession(currentSessionId);
        await loadSessions();
      } catch (e) {
        console.error('清空失败:', e);
      }
    });
  }

  // 删除当前会话
  if (btnDeleteCurrentChat) {
    btnDeleteCurrentChat.addEventListener('click', async () => {
      if (!currentSessionId) return;
      if (confirm('确定要删除当前研讨会话吗？')) {
        try {
          await fetch(`/api/sessions/${currentSessionId}`, { method: 'DELETE' });
          await createNewChat();
        } catch (e) {
          console.error('删除失败:', e);
        }
      }
    });
  }

  // 清空所有历史会话
  if (btnClearAllSessions) {
    btnClearAllSessions.addEventListener('click', async () => {
      if (confirm('⚠️ 确定要清空全部历史会话记录吗？')) {
        try {
          const resp = await fetch('/api/sessions/clear_all', { method: 'POST' });
          const data = await resp.json();
          await switchSession(data.initial_session.session_id);
          await loadSessions();
        } catch (e) {
          console.error('清空所有会话失败:', e);
        }
      }
    });
  }

  if (btnNewChat) {
    btnNewChat.addEventListener('click', async () => {
      await createNewChat();
    });
  }

  // =========================================================================
  // 3. 学术研讨状态指示器
  // =========================================================================
  function setAssistantState(state, customDesc = null) {
    let pillHtml = '';
    switch (state) {
      case 'IDLE':
        pillHtml = '<span class="state-dot idle"></span> 🌿 研讨就绪 (Ready)';
        break;
      case 'LISTENING':
        pillHtml = '<span class="state-dot listening"></span> 👂 倾听研讨 (Listening)';
        break;
      case 'THINKING':
        pillHtml = '<span class="state-dot thinking"></span> ✨ 经卷推演 (Thinking)';
        break;
      case 'SPEAKING':
        pillHtml = '<span class="state-dot speaking"></span> 🎙️ 语音播报 (Speaking)';
        break;
    }
    if (agentStatePill) agentStatePill.innerHTML = pillHtml;
  }

  // =========================================================================
  // 4. 图片附件与截图粘贴控制器
  // =========================================================================
  let currentAttachedImageBase64 = null;
  let currentAttachedDocName = null;
  const btnAttachImg = document.getElementById('btn-attach-img');
  const chatImageInput = document.getElementById('chat-image-input');
  const chatImgPreviewContainer = document.getElementById('chat-image-preview-container');
  const chatImgPreview = document.getElementById('chat-image-preview');
  const btnRemovePreviewImg = document.getElementById('btn-remove-preview-img');
  const btnAttachDoc = document.getElementById('btn-attach-doc');
  const chatDocInput = document.getElementById('chat-doc-input');
  const chatDocPreviewContainer = document.getElementById('chat-doc-preview-container');
  const chatDocPreviewName = document.getElementById('chat-doc-preview-name');
  const chatDocPreviewHint = document.getElementById('chat-doc-preview-hint');
  const btnRemovePreviewDoc = document.getElementById('btn-remove-preview-doc');

  let isUploadingAttachedDoc = false;

  function setAttachedDoc(filename, hintText = '') {
    currentAttachedDocName = filename || null;
    if (filename) {
      if (chatDocPreviewName) chatDocPreviewName.textContent = `📄 ${filename}`;
      if (chatDocPreviewHint && hintText) chatDocPreviewHint.textContent = hintText;
      if (chatDocPreviewContainer) chatDocPreviewContainer.style.display = 'flex';
    } else {
      if (chatDocPreviewName) chatDocPreviewName.textContent = '📄 文档已就绪';
      if (chatDocPreviewHint) chatDocPreviewHint.textContent = '已附带文档（发送后直接解析探讨）';
      if (chatDocPreviewContainer) chatDocPreviewContainer.style.display = 'none';
      if (chatDocInput) chatDocInput.value = '';
    }
  }

  if (btnAttachDoc && chatDocInput) {
    btnAttachDoc.addEventListener('click', () => chatDocInput.click());
    chatDocInput.addEventListener('change', async (e) => {
      const file = e.target.files && e.target.files[0];
      if (!file) return;
      const formData = new FormData();
      formData.append('file', file);
      isUploadingAttachedDoc = true;
      currentAttachedDocName = null;
      if (chatDocPreviewName) chatDocPreviewName.textContent = `⏳ 正在解析 ${file.name}...`;
      if (chatDocPreviewHint) chatDocPreviewHint.textContent = '正在提取文档正文并建立检索索引...';
      if (chatDocPreviewContainer) chatDocPreviewContainer.style.display = 'flex';
      try {
        const resp = await fetch('/api/documents/upload', { method: 'POST', body: formData });
        const data = await resp.json();
        if (!resp.ok) throw new Error(data.detail || '上传解析失败');
        setAttachedDoc(data.filename, `已解析 ${data.chunks_count || 0} 个段落（发送后直接围绕该文档作答）`);
        if (typeof loadDocumentList === 'function') loadDocumentList();
      } catch (err) {
        setAttachedDoc(null);
        alert(`文档解析失败: ${err.message}`);
      } finally {
        isUploadingAttachedDoc = false;
      }
    });
  }
  if (btnRemovePreviewDoc) {
    btnRemovePreviewDoc.addEventListener('click', () => setAttachedDoc(null));
  }

  function setAttachedImage(base64Url) {
    currentAttachedImageBase64 = base64Url;
    if (base64Url) {
      if (chatImgPreview) chatImgPreview.src = base64Url;
      if (chatImgPreviewContainer) chatImgPreviewContainer.style.display = 'flex';
    } else {
      if (chatImgPreview) chatImgPreview.src = '';
      if (chatImgPreviewContainer) chatImgPreviewContainer.style.display = 'none';
      if (chatImageInput) chatImageInput.value = '';
    }
  }

  if (btnAttachImg && chatImageInput) {
    btnAttachImg.addEventListener('click', () => {
      chatImageInput.click();
    });

    chatImageInput.addEventListener('change', (e) => {
      const file = e.target.files && e.target.files[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = (evt) => {
        setAttachedImage(evt.target.result);
      };
      reader.readAsDataURL(file);
    });
  }

  if (btnRemovePreviewImg) {
    btnRemovePreviewImg.addEventListener('click', () => {
      setAttachedImage(null);
    });
  }

  // 监听输入框的剪贴板粘贴事件 (支持直接 Ctrl+V 粘贴截图)
  if (userInput) {
    userInput.addEventListener('paste', (e) => {
      const items = e.clipboardData && e.clipboardData.items;
      if (!items) return;
      for (let i = 0; i < items.length; i++) {
        if (items[i].type.indexOf('image') !== -1) {
          const file = items[i].getAsFile();
          if (file) {
            e.preventDefault();
            const reader = new FileReader();
            reader.onload = (evt) => {
              setAttachedImage(evt.target.result);
            };
            reader.readAsDataURL(file);
            break;
          }
        }
      }
    });
  }

  // =========================================================================
  // 5. 发送消息与拓扑网络实时联动
  // =========================================================================
  async function handleSendMessage(text = null, isVoice = false) {
    if (chatRequestPending) return;
    if (isUploadingAttachedDoc) {
      alert('文档仍在解析并建立检索索引中，请稍候 1~2 秒再发送。');
      return;
    }
    const rawQuery = (text || userInput.value).trim();
    const attachedImg = currentAttachedImageBase64;
    const attachedDoc = currentAttachedDocName;

    // 既没有文字也没有图片/文档时，不发送
    if (!rawQuery && !attachedImg && !attachedDoc) return;

    const query = rawQuery || (attachedDoc ? `请解析并总结文档《${attachedDoc}》的核心内容。` : '请分析这张图片。');
    const requestSequence = ++chatRequestSequence;
    const thinkingDiv = document.createElement('div');
    setChatPending(true);
    try {
      isRestoringChatScroll = false;
      chatFeed.querySelector('.welcome-scroll-card, .empty-hint')?.remove();
      const currentTurnNum = chatFeed.querySelectorAll('.message-bubble.user').length + 1;
      const displayMsg = attachedDoc && !query.includes(attachedDoc) ? `${query}\n[附带解析文档: ${attachedDoc}]` : query;
      appendMessage('user', displayMsg, currentTurnNum, attachedImg);

      userInput.value = '';
      userInput.style.height = 'auto';
      setAttachedImage(null);
      setAttachedDoc(null);

      setAssistantState('THINKING');
      highlightGraphStep('ROUTING');
      thinkingDiv.className = 'message-bubble agent thinking-bubble';
      thinkingDiv.innerHTML = `
        <div class="msg-identity" aria-hidden="true"><img src="img/agent_avatar.jpg?v=2026" alt="羽若" class="msg-avatar-img"></div>
        <div class="msg-card" style="display: flex; align-items: center; gap: 10px;">
          <span class="dot pulse-jade"></span>
          <span>正在等待研讨结果…</span>
        </div>
      `;
      chatFeed.appendChild(thinkingDiv);
      chatFeed.scrollTop = chatFeed.scrollHeight;

      const isVoiceTurn = Boolean(userInput && userInput.dataset.voiceInput === 'true');
      if (userInput) userInput.dataset.voiceInput = 'false';

      const resp = await fetch('/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          query,
          image_data: attachedImg || null,
          is_voice_input: isVoiceTurn,
          attached_doc: attachedDoc || null,
          session_id: currentSessionId,
          voice: getCurrentVoice()
        }),
      });

      if (!resp.ok) throw new Error(`Server returned ${resp.status}`);

      const data = await resp.json();

      if (requestSequence !== chatRequestSequence) return;

      // 空白页首次发送由 /api/chat 建立会话，后续追问沿用返回的 ID。
      if (data.session_id) {
        currentSessionId = data.session_id;
        sessionStorage.setItem('antigravity_active_session', currentSessionId);
      }

      // 拓扑图执行节点根据后端实际执行情况精确高亮
      highlightGraphFromResult(data);

      const control = data.control_result || {};
      if (control.action === 'clear_session' && control.status === 'completed') {
        await switchSession(data.session_id);
        loadSessions();
        return;
      }
      if (typeof control.is_recording === 'boolean') {
        setMeetingRecordingState(control.is_recording);
      }
      if (control.status === 'completed' && control.tts_voice && selectTtsVoice) {
        if (!Array.from(selectTtsVoice.options).some(option => option.value === control.tts_voice)) {
          selectTtsVoice.add(new Option(control.tts_voice, control.tts_voice));
        }
        selectTtsVoice.value = control.tts_voice;
        window.YunshanShared.preferences.set('tts_voice', control.tts_voice);
      }
      appendAgentMessage(data, currentTurnNum);

      updateEvidencePanel(data.retrieved_evidence || []);

      if (data.mindmap_markdown) {
        renderAnswerMindmap(data.mindmap_markdown, query || data.query || '当前研讨深度导图');
      }

      // 过滤规则一：仅在语音交互模式下自动播报语音；文字输入模式保持静默文本回复 (用户点击按钮仍可随时播放)
      if (isVoice && data.audio_url) {
        playTTS(data.audio_url);
      } else {
        setAssistantState('IDLE');
      }

      // 若有新调取入库的文献，自动刷新左侧经卷列表
      if (data.active_doc) {
        currentActiveDocumentName = data.active_doc;
        loadDocumentList();
      }

      loadSessions();
    } catch (err) {
      if (requestSequence !== chatRequestSequence) return;
      appendAgentMessage({
        final_answer: `⚠️ **[研讨请求发生异常]**: ${err.message}\n\n请检查网络或稍后重新发送。`,
        intent_decision: { intent: 'error' },
        target_agent: 'ErrorFallback',
      });
      setAssistantState('IDLE');
      resetGraphNodes();
    } finally {
      thinkingDiv.remove();
      if (requestSequence === chatRequestSequence) setChatPending(false);
    }
  }

  function scrollToChatTurn(turnIndex) {
    if (!turnIndex) return;
    const targetTurnEl = document.getElementById(`chat-turn-agent-${turnIndex}`) || document.getElementById(`chat-turn-user-${turnIndex}`);
    if (targetTurnEl) {
      targetTurnEl.scrollIntoView({ behavior: 'smooth', block: 'center' });
      targetTurnEl.classList.remove('turn-pulse-highlight');
      void targetTurnEl.offsetWidth; // 触发重绘
      targetTurnEl.classList.add('turn-pulse-highlight');
    }
  }

  function formatChatTimestamp(ts = null, fallbackDatePrefix = '') {
    if (ts && String(ts).trim()) {
      const s = String(ts).trim();
      if (/^\d{2}:\d{2}:\d{2}$/.test(s) && fallbackDatePrefix) {
        return `${fallbackDatePrefix} ${s}`;
      }
      return s;
    }
    const d = new Date();
    const pad = (n) => String(n).padStart(2, '0');
    return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
  }

  function appendMessage(sender, text, turnIndex = null, imageUrl = null, timestamp = null) {
    const msgDiv = document.createElement('div');
    msgDiv.className = `message-bubble ${sender}`;
    if (turnIndex) {
      msgDiv.dataset.turnIndex = turnIndex;
      msgDiv.id = `chat-turn-${sender}-${turnIndex}`;
    }

    if (sender === 'user') {
      let imgHtml = '';
      if (imageUrl) {
        imgHtml = `<img src="${imageUrl}" alt="附带截图" class="user-msg-image-thumb" onclick="openImageModal('${imageUrl}', '学者附带截图')" />`;
      }
      let userHtml = `<p>${escapeHtml(text)}</p>`;
      if (window.YunshanShared?.math && /(\$[^$\n]+\$|（[^）\n]*?\\[a-zA-Z]+[^）\n]*?）|\([^)\n]*?\\[a-zA-Z]+[^)\n]*?\))/.test(text)) {
        const rendered = text
          .replace(/（([^）\n]*?\\[a-zA-Z]+[^）\n]*?)）/g, (m, f) => {
            try {
              return `（${window.YunshanShared.math.renderFormula(f.trim(), false)}）`;
            } catch (_) { return m; }
          })
          .replace(/\(([^)\n]*?\\[a-zA-Z]+[^)\n]*?)\)/g, (m, f) => {
            try {
              return `(${window.YunshanShared.math.renderFormula(f.trim(), false)})`;
            } catch (_) { return m; }
          })
          .replace(/\$([^$\n]+)\$/g, (m, f) => {
            try {
              return window.YunshanShared.math.renderFormula(f.trim(), false);
            } catch (_) { return m; }
          });
        userHtml = `<p>${rendered}</p>`;
      }

      const tsStr = formatChatTimestamp(timestamp);
      msgDiv.innerHTML = `
        <div class="msg-identity" aria-hidden="true"><img src="img/user_avatar.jpg?v=2026_neutral_v1" alt="学者" class="msg-avatar-img"></div>
        <div class="msg-card">${imgHtml}${userHtml}<div class="msg-timestamp" style="margin-top:4px;font-size:0.68rem;color:rgba(255,255,255,0.82);text-align:right;">🕒 ${escapeHtml(tsStr)}</div></div>
      `;
    }
    chatFeed.appendChild(msgDiv);
    if (!isRestoringChatScroll) {
      if (sender === 'agent') {
        // 新研讨回答到达时停在回答开头，方便从第一部分顺着往下读
        chatFeed.scrollTop = Math.max(0, msgDiv.offsetTop - 12);
      } else {
        chatFeed.scrollTop = chatFeed.scrollHeight;
      }
      saveChatScrollProgress(currentSessionId);
    }
  }

  function sanitizeTopicTitle(rawTitle) {
    if (!rawTitle) return '核心知识脉络导图';
    const raw = String(rawTitle || '').trim();

    // 1. 优先识别天工雷达「兰台问道」或附带大段摘要的长提问，直接提取论文题名，避免整段英文摘要撑爆右侧导图标题栏
    const mZhTitle = raw.match(/【题名华译】[：:]\s*([^\n【]+)/);
    const mBook = raw.match(/[《〈]([^》〉]+)[》〉]/);
    let bookPrefix = '';
    if (mZhTitle && mZhTitle[1].trim()) {
      bookPrefix = `《${mZhTitle[1].trim()}》`;
    } else if (mBook) {
      bookPrefix = `《${mBook[1].trim()}》`;
    }

    if (bookPrefix && (/【核心摘要】|【核心要旨】|天工雷达学术论文|1\.\s*【核心思想】/.test(raw) || raw.length > 120)) {
      const shortBook = bookPrefix.length > 46 ? bookPrefix.slice(0, 44) + '…》' : bookPrefix;
      return `${shortBook} 知识脉络导图`;
    }

    // 2. 通用提问：仅取首行且截断摘要/多段说明，并控制最大标题长度
    const firstLine = raw.split(/\r?\n/)[0].replace(/【(?:核心摘要|核心要旨|题名华译)】[\s\S]*$/g, '').trim();
    let cleaned = firstLine.replace(/^(根据|结合|按照|基于)?[《〈][^》〉]+[》〉][专著论文教材材料资料]*[，,、\s]*/g, '');
    cleaned = cleaned.replace(/^(你好[，,、\s]*|您好[，,、\s]*|请问[，,、\s]*|请[您]?|帮我|麻烦|我想知道|我想了解|能不能|可以|请详细|详细|请)/g, '');
    cleaned = cleaned.replace(/^(这个|该|这份|本篇|相关|关于)*/g, '');
    cleaned = cleaned.replace(/^(介绍|分析|概述|总结|推导|解析|解释|梳理|盘点|对比)[一下]*/g, '');
    cleaned = cleaned.replace(/(用流程图直观展示|用流程图展示|流程图直观展示|直观展示|用图表展示|用图表对比|用图表|流程图|架构图|大体内容|大概是整理了什么|整理了什么|主要讲了什么|讲的是什么|核心内容|大概内容|大体介绍|主要内容|概述一下|总结一下|介绍一下|是什么|怎么样|怎么做|如何|为什么|有何区别|核心要点|要旨|有哪些|？|\?|。|！|!)+$/g, '');
    cleaned = cleaned.replace(/(资源里面|文件里面|文档里面|切片里面|内容里面|里面|中|之中|关于)*$/g, '');
    cleaned = cleaned.replace(/(资源|文档|文件|材料|课件|讲义|这本书|该书|该文献|这篇论文)$/g, '');
    cleaned = cleaned.replace(/^[，,、：: 里的中关于]+|[，,、：: 里的中关于]+$/g, '');

    if (cleaned && cleaned.length >= 2) {
      let result = (bookPrefix && !cleaned.startsWith('《')) ? `${bookPrefix}${cleaned}` : cleaned;
      if (result.length > 42) result = result.slice(0, 40) + '…';
      return `${result} 知识架构导图`;
    }

    if (bookPrefix) {
      const shortBook = bookPrefix.length > 46 ? bookPrefix.slice(0, 44) + '…》' : bookPrefix;
      return `${shortBook} 知识架构精要`;
    }
    return '研讨核心脉络导图';
  }

  function autoExtractMindmapFromAnswer(answerMd, topicTitle = '当前研讨核心脉络') {
    const cleanTitle = sanitizeTopicTitle(topicTitle);
    if (!answerMd) return `# 🧠 ${cleanTitle}\n- 暂无导图内容`;
    const lines = [`# 🧠 ${cleanTitle}`];
    const rawLines = answerMd.split('\n');
    let inCode = false;
    let currentSection = null;
    let tableNoted = false;

    for (const raw of rawLines) {
      const line = raw.trim();
      if (!line) continue;
      if (line.startsWith('```')) {
        inCode = !inCode;
        continue;
      }
      if (inCode) continue;

      // 彻底排除表格数据行
      if (line.startsWith('|') || line.includes('| ---') || (line.split('|').length > 2)) {
        if (!tableNoted && currentSection) {
          lines.push('- 📊 表格数据已在正文中以表格显示');
          tableNoted = true;
        }
        continue;
      }

      if (line.startsWith('$$') || line.startsWith('\\[') || line.startsWith('\\]')) {
        continue;
      }

      const mHead = line.match(/^(#{1,5})\s+(.+)$/);
      if (mHead) {
        const hashes = mHead[1];
        let txt = mHead[2].trim().replace(/[：:;；。]+$/, '');
        const level = Math.min(hashes.length, 3) + 1;
        lines.push(`${'#'.repeat(level)} ${txt}`);
        currentSection = txt;
        tableNoted = false;
        continue;
      }

      const mBold = line.match(/^\*\*([0-9\.\s一二三四五六七八九十]*[^*]+)\*\*/);
      if (mBold && (line.length < 60 || mBold[1].trim() === line.replace(/^\*+|\*+$/g, '').trim())) {
        let txt = mBold[1].trim().replace(/[：:;；。]+$/, '');
        if (/^[0-9一二三四五六七八九十]+[\.、\s]/.test(txt)) {
          lines.push(`## ${txt}`);
        } else if (/^[0-9]+\.[0-9]+/.test(txt)) {
          lines.push(`### ${txt}`);
        } else {
          lines.push(`## ${txt}`);
        }
        currentSection = txt;
        tableNoted = false;
        continue;
      }

      const mList = line.match(/^([-\*]|\d+[\.、])\s+(.+)$/);
      if (mList) {
        let itemTxt = mList[2].trim().replace(/[;；。]+$/, '');
        if (itemTxt.includes('|')) continue;
        if (itemTxt.length < 80) {
          if (!currentSection) {
            lines.push('## 核心要点概览');
            currentSection = '核心要点概览';
          }
          lines.push(`- ${itemTxt}`);
        }
        continue;
      }

      if (/(核心|关键|定义|公式|推导|结论|定位|出处)/.test(line) && line.length < 60 && !line.startsWith('<') && !line.includes('|')) {
        const cleanShort = line.replace(/[;；。]+$/, '');
        if (!currentSection) {
          lines.push('## 核心要点概览');
          currentSection = '核心要点概览';
        }
        lines.push(`- ${cleanShort}`);
      }
    }

    if (lines.length <= 1) {
      lines.push('## 核心要点概览');
      lines.push(`- ${cleanTitle}`);
    }
    return lines.join('\n');
  }

  function appendAgentMessage(data, turnIndex = null) {
    const welcomeCard = chatFeed.querySelector('.welcome-scroll-card, .empty-hint');
    if (welcomeCard) welcomeCard.remove();

    const msgDiv = document.createElement('div');
    msgDiv.className = 'message-bubble agent';
    if (turnIndex) {
      msgDiv.dataset.turnIndex = turnIndex;
      msgDiv.id = `chat-turn-agent-${turnIndex}`;
    }

    const intentTag = data.intent_decision ? `🎯 意图: ${data.intent_decision.intent}` : 'AI 回复';
    const agentName = data.target_agent ? `🤖 ${data.target_agent}` : '🤖 科研搭档 · 羽若';

    let formattedText = formatMarkdown(data.final_answer);

    let evidenceTagsHtml = '';

    // 渲染证据整理归纳备忘录 (去噪/分类/机制提炼)
    let evidenceSlateHtml = '';
    if (data.synthesized_evidence_slate && data.synthesized_evidence_slate.trim()) {
      evidenceSlateHtml = `
        <details class="evidence-slate-details" style="margin-top: 8px; font-size: 0.74rem; background: #f0fdfa; border: 1px solid #99f6e4; border-radius: 6px; padding: 6px 10px;">
          <summary style="cursor: pointer; font-weight: 700; color: #0f766e; user-select: none; display: flex; align-items: center; gap: 6px;">
            <span>📑 查看多源资料与证据归纳备忘录 (去噪/分类/机制提炼)</span>
          </summary>
          <div class="evidence-slate-body markdown-body-text" style="margin-top: 8px; color: var(--color-ink-regular, #334155); line-height: 1.5;">
            ${formatMarkdown(data.synthesized_evidence_slate)}
          </div>
        </details>
      `;
    }

    // 渲染学术博弈质询备忘录 (审视论据/去冗提纯)
    let dialecticalNotesHtml = '';
    if (data.dialectical_notes && data.dialectical_notes.trim()) {
      dialecticalNotesHtml = `
        <details class="dialectical-notes-details" style="margin-top: 8px; font-size: 0.74rem; background: #fef2f2; border: 1px solid #fecaca; border-radius: 6px; padding: 6px 10px;">
          <summary style="cursor: pointer; font-weight: 700; color: #991b1b; user-select: none; display: flex; align-items: center; gap: 6px;">
            <span>🧐 查看学术博弈质询备忘录 (审视论据/去冗提纯)</span>
          </summary>
          <div class="dialectical-notes-body markdown-body-text" style="margin-top: 8px; color: var(--color-ink-regular, #334155); line-height: 1.5;">
            ${formatMarkdown(data.dialectical_notes)}
          </div>
        </details>
      `;
    }

    let audioPlayBtnHtml = '';
    if (data.audio_url || data.final_answer) {
      audioPlayBtnHtml = `<button class="btn-replay-audio" data-url="${data.audio_url || ''}">🔊 播放语音</button>`;
    }

    let mindmapMd = data.mindmap_markdown;
    if (!mindmapMd && data.final_answer && (data.final_answer.includes('##') || data.final_answer.includes('###') || data.final_answer.length > 80)) {
      mindmapMd = autoExtractMindmapFromAnswer(data.final_answer, data.topicTitle || '研讨知识脉络精析');
    }

    let mindmapBtnHtml = '';
    if (mindmapMd && mindmapMd.trim() && mindmapMd.includes('\n')) {
      mindmapBtnHtml = `
        <div class="msg-mindmap-wrapper" style="margin-top: 8px; display: flex; gap: 6px; flex-wrap: wrap;">
          <button class="msg-action-chip btn-toggle-msg-mindmap">🧠 展开本轮导图</button>
          <button class="msg-action-chip btn-sync-to-desk" title="将本轮问答的知识脉络投射至右侧大案头">🎋 投射至案头</button>
          <button class="msg-action-chip btn-export-msg-obsidian" title="将本轮学术研讨与思维导图一键导出至本地 Obsidian 知识库">💎 导出到 Obsidian</button>
          <div class="msg-mindmap-card" style="display: none; width: 100%; margin-top: 6px; background: #fafbf9; border: 1px solid var(--color-silk-border); border-radius: var(--radius-sm); padding: 8px;">
            <svg class="msg-markmap-svg" style="width: 100%; min-height: 260px;"></svg>
          </div>
        </div>
      `;
    }

    let multiAgentTrackHtml = '';
    if (data.agent_dialogue_history && data.agent_dialogue_history.length > 0) {
      const items = data.agent_dialogue_history.map(item => {
        let actionBadge = '';
        let roundBadge = `<span style="display:inline-block; font-size: 0.68rem; padding: 1px 5px; border-radius: 4px; background: #e0f2fe; color: #0369a1; font-weight: 700; margin-right: 4px;">R${item.round !== undefined ? item.round : 0}</span>`;
        if (item.action === 'EVIDENCE_CLEANSING_AND_SYNTHESIS') {
          actionBadge = `<span style="font-size: 0.68rem; padding: 1px 5px; border-radius: 4px; background: #ccfbf1; color: #0f766e; font-weight: 700; margin-right: 4px;">📑 整理归纳</span>`;
        } else if (item.action === 'DELIVER_DISCIPLINARY_FOUNDATION') {
          actionBadge = `<span style="font-size: 0.68rem; padding: 1px 5px; border-radius: 4px; background: #fef3c7; color: #92400e; font-weight: 700; margin-right: 4px;">🔬 学科奠基</span>`;
        } else if (item.action === 'REQUEST_BASELINE_PAPERS') {
          actionBadge = `<span style="font-size: 0.68rem; padding: 1px 5px; border-radius: 4px; background: #ede9fe; color: #6d28d9; font-weight: 700; margin-right: 4px;">🤝 基线委托</span>`;
        } else if (item.action === 'DELIVER_BASELINE_EVIDENCE') {
          actionBadge = `<span style="font-size: 0.68rem; padding: 1px 5px; border-radius: 4px; background: #dcfce7; color: #15803d; font-weight: 700; margin-right: 4px;">🌐 基线交付</span>`;
        } else if (item.action === 'SUBMIT_INITIAL_DRAFT') {
          actionBadge = `<span style="font-size: 0.68rem; padding: 1px 5px; border-radius: 4px; background: #e0e7ff; color: #3730a3; font-weight: 700; margin-right: 4px;">📄 提交初稿</span>`;
        } else if (item.action === 'CRITIQUE_AND_REQUIRE_REVISION' || item.action === 'DIALECTICAL_INQUIRY_AND_PRUNING') {
          actionBadge = `<span style="font-size: 0.68rem; padding: 1px 5px; border-radius: 4px; background: #fee2e2; color: #991b1b; font-weight: 700; margin-right: 4px;">🧐 辩证质询</span>`;
        } else if (item.action === 'APPROVE_INITIAL') {
          actionBadge = `<span style="font-size: 0.68rem; padding: 1px 5px; border-radius: 4px; background: #d1fae5; color: #065f46; font-weight: 700; margin-right: 4px;">✅ 初审通过</span>`;
        } else if (item.action === 'SUBMIT_REVISED_DRAFT' || item.action === 'REFLECTIVE_RECONSTRUCTION') {
          actionBadge = `<span style="font-size: 0.68rem; padding: 1px 5px; border-radius: 4px; background: #fef3c7; color: #b45309; font-weight: 700; margin-right: 4px;">✍️ 反思重构</span>`;
        } else if (item.action === 'CONSENSUS_ACCEPTED') {
          actionBadge = `<span style="font-size: 0.68rem; padding: 1px 5px; border-radius: 4px; background: #d1fae5; color: #065f46; font-weight: 700; margin-right: 4px;">⚖️ 终审共识</span>`;
        }

        return `
        <li style="margin-bottom: 6px; padding: 5px 8px; background: rgba(255,255,255,0.75); border-radius: 4px; border-left: 3px solid #10b981; line-height: 1.45;">
          <div style="display: flex; align-items: center; gap: 4px; flex-wrap: wrap; margin-bottom: 2px;">
            ${roundBadge}
            ${actionBadge}
            <span style="font-weight: 700; color: #065f46;">${escapeHtml(item.sender || 'Agent')}</span>
            <span style="color: #94a3b8; font-size: 0.7rem;">➔</span>
            <span style="font-weight: 700; color: #0284c7;">${escapeHtml(item.receiver || 'Peer')}</span>
          </div>
          <div style="color: var(--color-ink-regular, #334155);">${escapeHtml(item.summary || '')}</div>
        </li>
        `;
      }).join('');

      multiAgentTrackHtml = `
        <details class="multi-agent-track-details" style="margin-top: 8px; font-size: 0.74rem; background: #f0fdf4; border: 1px solid #bbf7d0; border-radius: 6px; padding: 6px 10px;">
          <summary style="cursor: pointer; font-weight: 700; color: #15803d; user-select: none; display: flex; align-items: center; gap: 6px;">
            <span>👥 查看多智能体闭环研讨辩论与合议轨迹 (${data.agent_dialogue_history.length} 次席位交互)</span>
          </summary>
          <ul style="margin: 8px 0 0 0; padding-left: 0; list-style: none;">
            ${items}
          </ul>
        </details>
      `;
    }

    const agentTsStr = formatChatTimestamp(data.timestamp || null);
    msgDiv.innerHTML = `
      <div class="msg-identity" aria-hidden="true"><img src="img/agent_avatar.jpg?v=2026" alt="羽若" class="msg-avatar-img"></div>
      <div class="msg-card">
        <div class="message-meta-line" style="margin-bottom: 8px; font-size: 0.72rem; color: var(--color-ink-muted); display: flex; align-items: center; gap: 8px; flex-wrap: wrap;">
          <span style="font-weight: 800; color: var(--color-pine-jade);">${agentName}</span>
          <span style="background: var(--color-pine-soft); padding: 2px 8px; border-radius: 999px; border: 1px solid var(--color-silk-border); font-weight: 700;">${intentTag}</span>
          <span class="msg-timestamp" style="margin-left: auto; font-size: 0.68rem; color: var(--color-ink-muted, #64748b); opacity: 0.85;">🕒 ${escapeHtml(agentTsStr)}</span>
        </div>
        <div class="markdown-body-text">${formattedText}</div>
        ${evidenceTagsHtml}
        ${evidenceSlateHtml}
        ${dialecticalNotesHtml}
        ${multiAgentTrackHtml}
        <div style="display: flex; align-items: center; gap: 8px; flex-wrap: wrap; margin-top: 8px;">
          ${audioPlayBtnHtml}
        </div>
        ${mindmapBtnHtml}
      </div>
    `;

    chatFeed.appendChild(msgDiv);
    renderMermaidBlocks(msgDiv);
    renderChartBlocks(msgDiv);
    chatFeed.scrollTop = chatFeed.scrollHeight;

    // 绑定思维导图展开/折叠
    const toggleMindmapBtn = msgDiv.querySelector('.btn-toggle-msg-mindmap');
    if (toggleMindmapBtn && mindmapMd) {
      toggleMindmapBtn.addEventListener('click', () => {
        const card = msgDiv.querySelector('.msg-mindmap-card');
        const svg = msgDiv.querySelector('.msg-markmap-svg');
        if (card.style.display === 'none') {
          card.style.display = 'block';
          toggleMindmapBtn.textContent = '🗺️ 折叠本节知识导图';
          renderMarkmapTree(svg, mindmapMd);
        } else {
          card.style.display = 'none';
          toggleMindmapBtn.textContent = '🗺️ 展开本节深层知识导图';
        }
      });
    }

    // 绑定投射至案头
    const syncToDeskBtn = msgDiv.querySelector('.btn-sync-to-desk');
    if (syncToDeskBtn && mindmapMd) {
      syncToDeskBtn.addEventListener('click', async () => {
        activateTab('tab-mindmap');
        renderAnswerMindmap(mindmapMd, data.topicTitle || '当前研讨深度导图', (data.retrieved_evidence && data.retrieved_evidence[0]) ? data.retrieved_evidence[0].doc_name : '');
        if (turnIndex) {
          scrollToChatTurn(turnIndex);
        }
      });
    }

    // 绑定导出到 Obsidian
    const exportObsidianBtn = msgDiv.querySelector('.btn-export-msg-obsidian');
    if (exportObsidianBtn) {
      exportObsidianBtn.addEventListener('click', async () => {
        exportObsidianBtn.disabled = true;
        exportObsidianBtn.textContent = '⏳ 正在导出...';
        try {
          const resp = await fetch('/api/export/obsidian', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ session_id: currentSessionId, export_canvas: true })
          });
          const resJson = await resp.json();
          if (resp.ok && resJson.status === 'success') {
            exportObsidianBtn.textContent = '✅ 已存入 Obsidian Vault';
            alert(`🎉 导出成功！\n\n📁 Obsidian Vault 路径: ${resJson.vault_path}\n📄 双链笔记: ${resJson.note_path}\n🎨 Canvas 白板: ${resJson.canvas_path}`);
          } else {
            exportObsidianBtn.textContent = '❌ 导出失败';
            alert(`导出失败: ${resJson.detail || resJson.message}`);
          }
        } catch (e) {
          exportObsidianBtn.textContent = '❌ 网络异常';
          alert(`网络异常: ${e.message}`);
        } finally {
          setTimeout(() => {
            exportObsidianBtn.disabled = false;
            exportObsidianBtn.textContent = '💎 导出到 Obsidian';
          }, 4000);
        }
      });
    }

    // 绑定证据标签点击事件：点击切片标签直接联动右侧证据面板
    msgDiv.querySelectorAll('.evidence-badge').forEach((tag) => {
      tag.style.cursor = 'pointer';
      tag.title = '点击在右侧查看该切片详情与原图快照';
      tag.addEventListener('click', () => {
        // 激活右侧“证据与页码” Tab
        document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
        document.querySelectorAll('.tab-content').forEach(c => c.classList.remove('active'));
        const evTabBtn = document.querySelector('[data-tab="tab-evidence"]');
        const evTabContent = document.getElementById('tab-evidence');
        if (evTabBtn && evTabContent) {
          evTabBtn.classList.add('active');
          evTabContent.classList.add('active');
        }
        if (data.retrieved_evidence) {
          updateEvidencePanel(data.retrieved_evidence);
        }
        if (evTabContent) {
          evTabContent.scrollTop = 0;
        }
      });
    });

    // 允许点击正文中的 [n] 引用角标直接跳转到右侧对应证据卡片
    const bodyEl = msgDiv.querySelector('.markdown-body-text');
    if (bodyEl && data.retrieved_evidence && data.retrieved_evidence.length > 0) {
      const walker = document.createTreeWalker(bodyEl, NodeFilter.SHOW_TEXT, null);
      const textNodes = [];
      let n;
      while ((n = walker.nextNode())) {
        if (!n.parentElement.closest('a, code, pre, .mermaid-diagram-card, .mermaid-flowchart, .academic-chart-box, .code-box') && /\[\d+\]/.test(n.nodeValue)) {
          textNodes.push(n);
        }
      }
      textNodes.forEach((tn) => {
        const frag = document.createDocumentFragment();
        const parts = tn.nodeValue.split(/(\[\d+\])/g);
        parts.forEach((part) => {
          const m = part.match(/^\[(\d+)\]$/);
          if (m) {
            const idx = parseInt(m[1], 10);
            if (idx >= 1 && idx <= data.retrieved_evidence.length) {
              const btn = document.createElement('span');
              btn.className = 'inline-cite-jump';
              btn.textContent = part;
              btn.title = `点击查看右侧第 [${idx}] 条证据详情`;
              btn.style.cssText = 'color:#0284c7;cursor:pointer;font-weight:600;text-decoration:underline dotted;';
              btn.addEventListener('click', () => {
                document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
                document.querySelectorAll('.tab-content').forEach(c => c.classList.remove('active'));
                const evTabBtn = document.querySelector('[data-tab="tab-evidence"]');
                const evTabContent = document.getElementById('tab-evidence');
                if (evTabBtn && evTabContent) {
                  evTabBtn.classList.add('active');
                  evTabContent.classList.add('active');
                }
                updateEvidencePanel(data.retrieved_evidence);
                const card = document.getElementById(`evidence-card-${idx}`);
                if (card) {
                  card.scrollIntoView({ behavior: 'smooth', block: 'center' });
                  card.style.outline = '2px solid #0284c7';
                  setTimeout(() => { card.style.outline = ''; }, 1800);
                }
              });
              frag.appendChild(btn);
              return;
            }
          }
          frag.appendChild(document.createTextNode(part));
        });
        tn.parentNode.replaceChild(frag, tn);
      });
    }

    const badgesContainer = msgDiv.querySelector('.evidence-badges');
    if (badgesContainer) window.YunshanShared.math.renderElement(badgesContainer);

    const playBtn = msgDiv.querySelector('.btn-replay-audio');
    if (playBtn) {
      playBtn.addEventListener('click', async () => {
        // 若当前音频正在播放且正是本条消息，再次点击直接暂停
        if (globalAudio && !globalAudio.paused && playBtn.dataset.active === 'true') {
          globalAudio.pause();
          playBtn.textContent = '🔊 继续播放搭档语音';
          return;
        }

        // 若当前音频已暂停且正是本条消息，再次点击恢复播放
        if (globalAudio && globalAudio.paused && globalAudio.src && playBtn.dataset.active === 'true' && globalAudio.currentTime > 0 && !globalAudio.ended) {
          globalAudio.play();
          playBtn.textContent = '⏸️ 暂停播报';
          return;
        }

        document.querySelectorAll('.btn-replay-audio').forEach(b => {
          b.dataset.active = 'false';
          b.textContent = '🔊 播放搭档语音';
        });

        playBtn.dataset.active = 'true';
        playBtn.disabled = true;
        playBtn.textContent = '⏳ 正在调取语音...';

        try {
          await playTTS(playBtn.dataset.url, data.final_answer, playBtn);
        } catch (err) {
          console.error('Play audio error:', err);
          playBtn.textContent = '🔊 播放搭档语音';
        } finally {
          playBtn.disabled = false;
        }
      });
    }

  }

  async function playTTS(url, textFallback = null, triggerBtn = null) {
    let targetUrl = url;

    // 若该条历史消息未生成独立音频或为旧版公共链接，动态调取按需合成
    if ((!targetUrl || targetUrl === '/api/audio/latest') && textFallback) {
      try {
        // 过滤规则二：彻底过滤 Emoji 图标与机器人/意图标签
        const cleanSpeechText = textFallback
          .replace(/[\u{1F300}-\u{1F9FF}\u{2600}-\u{26FF}\u{2700}-\u{27BF}]/gu, '')
          .replace(/🤖\s*[\w_]+/g, '')
          .replace(/🎯\s*意图[：:]\s*[\w_]+/g, '')
          .replace(/AI\s*回复/g, '')
          .trim();

        const res = await fetch('/api/tts/synthesize', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ text: cleanSpeechText, voice: getCurrentVoice() }),
        });
        const d = await res.json();
        if (d.audio_url) {
          targetUrl = d.audio_url;
          if (triggerBtn) triggerBtn.dataset.url = d.audio_url;
        } else {
          console.warn('服务器语音合成不可用，切换到浏览器语音。');
        }
      } catch (e) {
        console.warn('服务器语音合成请求失败，切换到浏览器语音:', e);
      }
    }

    if (!targetUrl) {
      if (textFallback && playBrowserSpeech(textFallback, triggerBtn)) return;
      if (triggerBtn) {
        triggerBtn.textContent = '🔊 播放搭档语音';
        triggerBtn.disabled = false;
      }
      return;
    }

    if (globalAudio) {
      globalAudio.pause();
      globalAudio.currentTime = 0;
    }

    let currentSessionPlaybackId = Date.now();
    window.activePlaybackSessionId = currentSessionPlaybackId;

    setAssistantState('SPEAKING');
    globalAudio.src = targetUrl;

    // 自动切入右侧「🤝 伙伴座席」工作台
    if (typeof activateTab === 'function') {
      const sidebarRight = document.getElementById('sidebar-right');
      const btnToggleRight = document.getElementById('btn-toggle-right');
      if (sidebarRight && sidebarRight.classList.contains('collapsed')) {
        sidebarRight.classList.remove('collapsed');
        if (btnToggleRight) btnToggleRight.classList.add('active');
        if (typeof updateLayoutColumns === 'function') updateLayoutColumns();
      }
      activateTab('tab-avatar');
    }

    globalAudio.onplay = () => {
      setAssistantState('SPEAKING');
      if (window.digitalAvatar && typeof window.digitalAvatar.startSpeaking === 'function') {
        window.digitalAvatar.startSpeaking(globalAudio);
      }
      if (triggerBtn) {
        triggerBtn.textContent = '⏸️ 暂停播报';
        triggerBtn.disabled = false;
      }
    };

    globalAudio.onpause = () => {
      setAssistantState('IDLE');
      if (window.digitalAvatar && typeof window.digitalAvatar.stopSpeaking === 'function') {
        window.digitalAvatar.stopSpeaking();
      }
      if (triggerBtn) {
        triggerBtn.textContent = '🔊 恢复播报';
        triggerBtn.disabled = false;
      }
    };

    globalAudio.onended = () => {
      setAssistantState('IDLE');
      setOrbitNode(7, 'active', '✅ 播报完成');
      setHubStatus('可调度', false);
      if (window.digitalAvatar && typeof window.digitalAvatar.stopSpeaking === 'function') {
        window.digitalAvatar.stopSpeaking();
      }
      if (triggerBtn) {
        triggerBtn.textContent = '🔊 重新播报';
        triggerBtn.dataset.active = 'false';
        triggerBtn.disabled = false;
      }
    };

    globalAudio.onerror = (e) => {
      console.warn('Audio playback error:', e);
      setAssistantState('IDLE');
      setOrbitNode(7, 'active', '✅ 成果已交付');
      setHubStatus('可调度', false);
      if (window.digitalAvatar && typeof window.digitalAvatar.stopSpeaking === 'function') {
        window.digitalAvatar.stopSpeaking();
      }
      if (triggerBtn) {
        triggerBtn.textContent = '🔊 播放搭档语音';
        triggerBtn.disabled = false;
      }
    };

    try {
      await globalAudio.play();
    } catch (e) {
      console.log('Autoplay restriction or pause:', e);
      if (triggerBtn) {
        triggerBtn.textContent = '🔊 播放搭档语音';
        triggerBtn.disabled = false;
      }
    }
  }

  window.playTTS = playTTS;

  // =========================================================================
  // 5. 知识库、会议总结与 WebSocket 实时语音
  // =========================================================================
  if (dropzoneTrigger && fileInput) {
    dropzoneTrigger.addEventListener('click', () => fileInput.click());
  }

  if (dropzone) {
    dropzone.addEventListener('dragover', (e) => { e.preventDefault(); dropzone.classList.add('dragover'); });
    dropzone.addEventListener('dragleave', () => dropzone.classList.remove('dragover'));
    dropzone.addEventListener('drop', (e) => {
      e.preventDefault();
      dropzone.classList.remove('dragover');
      if (e.dataTransfer && e.dataTransfer.files.length > 0) uploadFile(e.dataTransfer.files[0]);
    });
  }

  if (fileInput) {
    fileInput.addEventListener('change', () => {
      if (fileInput.files && fileInput.files.length > 0) uploadFile(fileInput.files[0]);
    });
  }

  async function uploadFile(file) {
    const formData = new FormData();
    formData.append('file', file);
    uploadProgress.style.display = 'block';
    progressText.textContent = `正在切片入库 (${file.name})...`;

    try {
      const resp = await fetch('/api/documents/upload', { method: 'POST', body: formData });
      if (!resp.ok) throw new Error('Upload failed');
      const res = await resp.json();
      if (res.duplicate || res.status === 'duplicate') {
        const existName = res.existing_filename || res.filename || file.name;
        progressText.textContent = `ℹ️ 已存在相同经卷《${existName}》，已秒速跳过重复入库`;
        if (typeof window.showAcademicToast === 'function') {
          window.showAcademicToast(`该经卷与书阁中《${existName}》内容完全一致，已跳过重复入库`, 'info');
        }
        setTimeout(() => { uploadProgress.style.display = 'none'; }, 2800);
      } else {
        progressText.textContent = `✅ 入库成功！生成 ${res.chunks_count} 个切片`;
        setTimeout(() => { uploadProgress.style.display = 'none'; }, 2000);
      }
      loadDocumentList();
    } catch (err) {
      progressText.textContent = `❌ 上传失败: ${err.message}`;
      setTimeout(() => { uploadProgress.style.display = 'none'; }, 3000);
    }
  }

  async function loadDocumentList() {
    try {
      const resp = await fetch('/api/documents');
      const data = await resp.json();
      const docs = data.documents || [];
      const synced = data.synced_papers || [];
      docCountBadge.textContent = `${docs.length} 篇`;
      docCountBadge.title = synced.length > 0 ? `物理文档 ${docs.length} 篇，另有 ${synced.length} 篇在线沉淀记忆` : '';
      if (docs.length === 0 && synced.length === 0) {
        documentList.innerHTML = '<div class="empty-hint">暂未上传资料，支持随时投递专著、论文或全格式资料</div>';
        return;
      }
      if (docs.length > 0 && !currentActiveDocumentName) {
        currentActiveDocumentName = docs[0].filename;
      }
      const docsHtml = docs.map(doc => `
        <div class="doc-item" data-filename="${escapeHtml(doc.filename)}" data-asset-id="${escapeHtml(doc.asset_id || '')}" style="cursor: pointer; display: flex; align-items: center; justify-content: space-between;">
          <div style="display: flex; align-items: center; gap: 6px; flex: 1; overflow: hidden;">
            <span class="doc-name" title="${escapeHtml(doc.filename)}" style="flex: 1; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;">${escapeHtml(doc.filename)}</span>
            <span class="doc-badge ${doc.type}">${doc.type}</span>
          </div>
          <div style="display: flex; align-items: center; gap: 4px;">
            <a href="/api/documents/${encodeURIComponent(doc.filename)}/download" target="_blank" download="${escapeHtml(doc.filename)}" class="action-btn-mini btn-download-doc" title="下载或阅读该文献完整原卷" style="padding: 2px 6px; font-size: 0.65rem; text-decoration: none; color: inherit; display: inline-flex; align-items: center;" onclick="event.stopPropagation();">
              📥 下载
            </a>
            <button class="action-btn-mini btn-view-doc-mindmap" data-filename="${escapeHtml(doc.filename)}" title="在右侧展开该文献的全书深层知识脉络" style="padding: 2px 6px; font-size: 0.65rem;">
              🗺️ 脉络
            </button>
            <button class="action-btn-mini btn-delete-doc danger" data-filename="${escapeHtml(doc.filename)}" title="彻底删除该文献及对应向量切片" style="padding: 2px 5px; font-size: 0.65rem; color: #ef4444; border-color: rgba(239,68,68,0.3);">
              🗑️
            </button>
          </div>
        </div>
      `).join('');

      const syncedHtml = synced.length > 0 ? `
        <details class="synced-papers-box" style="margin-top: 8px; border-top: 1px dashed rgba(148,163,184,0.3); padding-top: 6px;">
          <summary style="cursor: pointer; font-size: 0.72rem; color: var(--text-muted, #64748b); display: flex; align-items: center; justify-content: space-between; list-style: none;">
            <span>🧠 在线沉淀记忆 (${synced.length} 篇)</span>
            <button type="button" id="btn-clear-all-synced" class="action-btn-mini danger" title="一键清空所有自动沉淀的在线论文记忆（不影响本地 PDF）" style="padding: 1px 6px; font-size: 0.64rem; color: #ef4444; border-color: rgba(239,68,68,0.3);">
              🧹 清空
            </button>
          </summary>
          <div style="margin-top: 6px; display: flex; flex-direction: column; gap: 5px;">
            ${synced.map(sp => `
              <div class="doc-item synced-item" style="display: flex; align-items: center; justify-content: space-between; padding: 6px 8px; font-size: 0.76rem; opacity: 0.92;">
                <div style="display: flex; align-items: center; gap: 4px; flex: 1; overflow: hidden;">
                  <span class="doc-name" title="${escapeHtml(sp.doc_name)}${sp.year ? ' (' + escapeHtml(sp.year) + ')' : ''}" style="flex: 1; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;">${escapeHtml(sp.doc_name)}</span>
                  ${sp.year ? `<span class="doc-badge" style="font-size: 0.62rem;">${escapeHtml(sp.year)}</span>` : ''}
                </div>
                <div style="display: flex; align-items: center; gap: 4px;">
                  ${sp.url ? `<a href="${escapeHtml(sp.url)}" target="_blank" rel="noopener noreferrer" class="action-btn-mini" title="打开在线原文链接" style="padding: 1px 5px; font-size: 0.64rem; text-decoration: none; color: inherit;">🔗</a>` : ''}
                  <button type="button" class="action-btn-mini btn-delete-synced danger" data-docname="${escapeHtml(sp.doc_name)}" title="删除该条在线沉淀记忆" style="padding: 1px 5px; font-size: 0.64rem; color: #ef4444; border-color: rgba(239,68,68,0.3);">🗑️</button>
                </div>
              </div>
            `).join('')}
          </div>
        </details>
      ` : '';

      documentList.innerHTML = docsHtml + syncedHtml;

      const clearAllBtn = document.getElementById('btn-clear-all-synced');
      if (clearAllBtn) {
        clearAllBtn.addEventListener('click', async (e) => {
          e.preventDefault();
          e.stopPropagation();
          if (!confirm(`确定要清空全部 ${synced.length} 篇在线自动沉淀论文记忆吗？\n（不会删除你手动上传的本地文档）`)) {
            return;
          }
          const r = await fetch('/api/documents/synced', { method: 'DELETE' });
          if (r.ok) await loadDocumentList();
        });
      }

      documentList.querySelectorAll('.btn-delete-synced').forEach(el => {
        el.addEventListener('click', async (e) => {
          e.stopPropagation();
          const name = el.dataset.docname;
          if (!name) return;
          const r = await fetch(`/api/documents/synced?doc_name=${encodeURIComponent(name)}`, { method: 'DELETE' });
          if (r.ok) await loadDocumentList();
        });
      });

      documentList.querySelectorAll('.btn-view-doc-mindmap').forEach(el => {
        el.addEventListener('click', (e) => {
          e.stopPropagation();
          const fn = el.dataset.filename;
          if (fn) {
            loadAndRenderBookMindmap(fn);
          }
        });
      });

      documentList.querySelectorAll('.btn-delete-doc').forEach(el => {
        el.addEventListener('click', async (e) => {
          e.stopPropagation();
          const fn = el.dataset.filename;
          if (!fn) return;
          if (!confirm(`确定要彻底删除文献《${fn}》吗？\n\n此操作将同时彻底清除向量数据库 (ChromaDB) 中的所有切片数据。`)) {
            return;
          }
          try {
            const delResp = await fetch(`/api/documents/${encodeURIComponent(fn)}`, { method: 'DELETE' });
            if (delResp.ok) {
              await loadDocumentList();
              console.log(`✅ 已成功删除文献: ${fn}`);
            } else {
              alert('删除文献失败，请检查网络或后端日志');
            }
          } catch (err) {
            console.error('Delete doc error:', err);
            alert('删除文献异常: ' + err.message);
          }
        });
      });

      documentList.querySelectorAll('.doc-item').forEach(el => {
        el.addEventListener('click', (e) => {
          if (e.target.closest('button')) return;
          const fn = el.dataset.filename;
          if (fn) {
            selectDocumentWithoutOpeningBookMap(fn, el.dataset.assetId || null);
          }
        });
      });
    } catch (err) {
      console.error('Failed to load documents:', err);
    }
  }

  window.refreshWorkspaceDocuments = async function (focusFilename = null) {
    await loadDocumentList();
    if (focusFilename) {
      selectDocumentWithoutOpeningBookMap(focusFilename);
    }
  };

  // 🌟 暴露全局经卷知识库与新建会话交互接口，支持天工雷达等跨模块联动
  window.createNewChat = createNewChat;
  window.loadDocumentList = loadDocumentList;
  window.fetchDocuments = loadDocumentList;
  window.loadAndRenderBookMindmap = loadAndRenderBookMindmap;
  window.setCurrentActiveDocument = function(fn) {
    if (!fn) return;
    selectDocumentWithoutOpeningBookMap(fn);
  };
  window.switchMindmapScope = function(scope) {
    currentMindmapScope = scope;
    updateMindmapScopeUI();
  };

  // 🌟 东方雅致学术通知条 (Academic Toast)
  window.showAcademicToast = function(msg, type = 'info', duration = 4500) {
    let container = document.getElementById('academic-toast-container');
    if (!container) {
      container = document.createElement('div');
      container.id = 'academic-toast-container';
      container.style.cssText = 'position:fixed;bottom:24px;right:24px;z-index:99999;display:flex;flex-direction:column;gap:10px;pointer-events:none;';
      document.body.appendChild(container);
    }
    const toast = document.createElement('div');
    const isSuccess = type === 'success';
    const isError = type === 'error';
    const bg = isSuccess ? '#184c43' : (isError ? '#8b2622' : '#253935');
    const border = isSuccess ? 'rgba(44,111,99,0.5)' : (isError ? 'rgba(182,76,72,0.5)' : 'rgba(179,120,48,0.4)');
    toast.style.cssText = `background:${bg};color:#ffffff;padding:10px 18px;border-radius:8px;font-size:13px;line-height:1.5;box-shadow:0 8px 24px rgba(0,0,0,0.22);border:1px solid ${border};display:flex;align-items:center;gap:8px;opacity:0;transform:translateY(12px);transition:all 0.3s cubic-bezier(0.16,1,0.3,1);pointer-events:auto;max-width:380px;font-family:system-ui,-apple-system,sans-serif;`;
    const toastSpan = document.createElement('span');
    toastSpan.textContent = String(msg || '');
    toast.appendChild(toastSpan);
    container.appendChild(toast);
    requestAnimationFrame(() => {
      toast.style.opacity = '1';
      toast.style.transform = 'translateY(0)';
    });
    setTimeout(() => {
      toast.style.opacity = '0';
      toast.style.transform = 'translateY(12px)';
      setTimeout(() => toast.remove(), 300);
    }, duration);
  };

  const _TEX_COMBINING_ACCENTS = {
    "'": '\u0301',
    '`': '\u0300',
    '^': '\u0302',
    '"': '\u0308',
    '~': '\u0303',
    '=': '\u0304',
    '.': '\u0307',
    u: '\u0306',
    v: '\u030c',
    H: '\u030b',
    c: '\u0327',
    k: '\u0328',
    r: '\u030a',
  };

  function decodeTexAccentsInPlainText(seg) {
    if (!seg || !seg.includes('\\')) return seg;
    let t = seg;
    // 1. 符号类变音转义：\'{c}, \"{o}, \'c, \"o, {\'c} 等
    t = t.replace(/\{?\\(['`^"~=.])\{?\\?([A-Za-z])\}?\}?/g, (_, acc, ch) => {
      const comb = _TEX_COMBINING_ACCENTS[acc];
      const base = ch === 'i' ? 'i' : ch === 'j' ? 'j' : ch;
      return comb ? (base + comb).normalize('NFC') : _;
    });
    // 2. 字母类变音转义：\v{s}, \c{c}, \u{g}, \H{o}, \r{a}, {\v s} 等
    t = t.replace(/\{?\\([uvHckr])(?:\{\\?([A-Za-z])\}|\s+\\?([A-Za-z]))\}?/g, (_, acc, c1, c2) => {
      const comb = _TEX_COMBINING_ACCENTS[acc];
      const ch = c1 || c2;
      return comb && ch ? (ch + comb).normalize('NFC') : _;
    });
    // 3. 常见欧洲特殊字母宏：\l, \L, \o, \O, \aa, \AA, \ae, \AE, \oe, \OE, \ss
    const specialMap = { l: 'ł', L: 'Ł', o: 'ø', O: 'Ø', aa: 'å', AA: 'Å', ae: 'æ', AE: 'Æ', oe: 'œ', OE: 'Œ', ss: 'ß' };
    t = t.replace(/\{?\\(aa|AA|ae|AE|oe|OE|ss|[lLoO])(?:\{\}|(?![A-Za-z]))\}?/g, (m, cmd) => specialMap[cmd] || m);
    return t;
  }

  // Evidence/search text often contains MathJax annotation fragments without
  // $...$ delimiters. Wrap complete balanced TeX atoms only in plain-text
  // spans; leave existing formulas and code untouched.
  function wrapUndelimitedTexAtoms(text) {
    const protectedParts = String(text || '').split(/(```[\s\S]*?```|`[^`\n]*`|\$\$[\s\S]*?\$\$|\\\[[\s\S]*?\\\]|\\\([\s\S]*?\\\)|(?<!\\)\$[^$\n]+?\$)/g);
    const renderPlain = (plain) => {
      let source = plain.replace(/\\\\(?=[A-Za-z{}])/g, '\\').replace(/\\(?:displaystyle|textstyle|scriptstyle|left|right)\b\s*/g, '');
      const symbols = {
        subset: '⊂', supset: '⊃', subseteq: '⊆', supseteq: '⊇', in: '∈', notin: '∉',
        times: '×', cdot: '·', pm: '±', mp: '∓', le: '≤', leq: '≤', ge: '≥', geq: '≥',
        neq: '≠', ne: '≠', approx: '≈', equiv: '≡', propto: '∝', to: '→', rightarrow: '→',
        leftarrow: '←', mapsto: '↦', infty: '∞', int: '∫', sum: '∑', prod: '∏',
        alpha: 'α', beta: 'β', gamma: 'γ', delta: 'δ', theta: 'θ', lambda: 'λ', mu: 'μ',
        sigma: 'σ', omega: 'ω', Gamma: 'Γ', Delta: 'Δ', Sigma: 'Σ', Omega: 'Ω',
      };
      source = source.replace(/\\([A-Za-z]+)\b/g, (match, command) => symbols[command] || match);
      const commandRe = /\\(mathfrak|mathcal|mathbb|mathbf|mathrm|mathit|boldsymbol|operatorname|frac|dfrac|tfrac|sqrt)\b/g;
      const readGroup = (input, position) => {
        while (/\s/.test(input[position] || '') && position < input.length) position++;
        if (input[position] !== '{') return -1;
        let depth = 0;
        for (let i = position; i < input.length; i++) {
          if (input[i] === '{') depth++;
          else if (input[i] === '}' && --depth === 0) return i + 1;
        }
        return -1;
      };
      let output = '', cursor = 0, match;
      while ((match = commandRe.exec(source))) {
        const start = match.index;
        if (start < cursor) continue;
        let end = readGroup(source, commandRe.lastIndex);
        if (end < 0) continue;
        if (/^(?:frac|dfrac|tfrac)$/.test(match[1])) {
          end = readGroup(source, end);
          if (end < 0) continue;
        }
        while (source[end] === '_' || source[end] === '^') {
          end++;
          if (source[end] === '{') {
            const scriptEnd = readGroup(source, end);
            if (scriptEnd < 0) break;
            end = scriptEnd;
          } else if (end < source.length) end++;
        }
        output += source.slice(cursor, start) + '$' + source.slice(start, end) + '$';
        cursor = end;
        commandRe.lastIndex = end;
      }
      source = output + source.slice(cursor);
      return source.split(/(\$[^$\n]+?\$)/g).map((part, index) => {
        if (index % 2) return part;
        return part.replace(/(?<![A-Za-z\\$])([A-Za-z])\s*([_^])\s*(\{(?:[^{}]|\{[^{}]*\})*\}|[A-Za-z0-9+.-]+)/g,
          (_, variable, script, value) => `$${variable}${script}${value.replace(/\s+/g, '')}$`);
      }).join('');
    };
    return protectedParts.map((part, index) => index % 2 ? part : renderPlain(part)).join('');
  }

  // PDF text layers frequently contain TeX commands without a math delimiter.
  // Keep delimited formulas intact and turn the remaining commands into a
  // readable, non-source representation. This prevents evidence and Markmap
  // nodes from exposing strings such as "\\displaystyle" or "\\mathcal".
  function normalizeBareTexForDisplay(text) {
    if (window.YunshanShared?.math?.normalizeBareTex) {
      return window.YunshanShared.math.normalizeBareTex(text);
    }
    const protectedParts = String(text || '').split(/(```[\s\S]*?```|`[^`\n]*`|\$\$[\s\S]*?\$\$|\\\[[\s\S]*?\\\]|\\\([\s\S]*?\\\)|(?<!\\)\$[^$\n]+?\$)/g);
    const symbols = {
      bullet: '•', times: '×', cdot: '·', pm: '±', mp: '∓', le: '≤', leq: '≤',
      ge: '≥', geq: '≥', neq: '≠', ne: '≠', approx: '≈', equiv: '≡', propto: '∝',
      to: '→', rightarrow: '→', leftarrow: '←', mapsto: '↦', infty: '∞',
      int: '∫', sum: '∑', prod: '∏', partial: '∂', nabla: '∇',
      alpha: 'α', beta: 'β', gamma: 'γ', delta: 'δ', theta: 'θ', lambda: 'λ',
      mu: 'μ', sigma: 'σ', omega: 'ω', vartheta: 'ϑ', varphi: 'φ', varpi: 'ϖ',
      varrho: 'ϱ', varkappa: 'ϰ', varepsilon: 'ϵ', upsilon: 'υ', zeta: 'ζ',
      eta: 'η', xi: 'ξ', kappa: 'κ', tau: 'τ', phi: 'φ', psi: 'ψ', rho: 'ρ',
      chi: 'χ', nu: 'ν', iota: 'ι', varnothing: '∅', emptyset: '∅', ell: 'ℓ',
      subset: '⊂', subseteq: '⊆', supset: '⊃', supseteq: '⊇', in: '∈', notin: '∉',
      cal: '', mathcal: '', mathbb: '', mathfrak: '', overline: '', underline: '',
      hat: '^', bar: '', dagger: '†', star: '⋆', circ: '∘', otimes: '⊗', oplus: '⊕',
      cong: '≅', sim: '∼', simeq: '≃', forall: '∀', exists: '∃',
    };
    const plain = (part) => {
      let out = part
        .replace(/\\(?:displaystyle|textstyle|scriptstyle|scriptscriptstyle|left|right|quad|qquad)\b\s*/g, '')
        .replace(/\\(?:,|;|:|!)\s*/g, ' ')
        .replace(/\\begin\s*\{[^{}]*\}/g, '')
        .replace(/\\end\s*\{[^{}]*\}/g, '')
        .replace(/\\(?:overline|underline|bar)\s*\{([^{}]*)\}/g, '$1')
        .replace(/\\hat\s*\{([^{}]*)\}/g, '^$1')
        .replace(/\\(?:mathrm|textrm|text|operatorname|mathbf|mathit|mathsf|mathtt|mathbb|mathcal|mathfrak|boldsymbol|cal)\s*\{([^{}]*)\}/g, '$1')
        .replace(/\\frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}/g, '($1)/($2)')
        .replace(/\\sqrt\s*(?:\[[^\]]*\])?\s*\{([^{}]*)\}/g, '√($1)')
        .replace(/\\([A-Za-z]+)\b/g, (_, command) => symbols[command] || command)
        .replace(/\\\\/g, ' ')
        .replace(/_\{([^{}]*)\}/g, '_$1')
        .replace(/\^\{([^{}]*)\}/g, '^$1')
        .replace(/[{}]/g, '')
        .replace(/&/g, ' ')
        .replace(/\s{2,}/g, ' ');
      return out;
    };
    return protectedParts.map((part, index) => index % 2 ? part : plain(part)).join('');
  }

  function cleanEvidenceDisplayText(rawText) {
    let s = String(rawText || '');
    if (!s) return '';
    // Repair the PDF text-layer artifact "$formula$$" before any other
    // delimiter handling. Valid $$formula$$ blocks are left untouched.
    s = s.replace(/(^|[^$])\$([^$\n]+?)\$\$(?=$|[\s),.;:!?，。；：）])/gm,
      (_, prefix, formula) => `${prefix}$${formula}$`);
    // 0. 仅在非 $...$ 数学区解码 arXiv 作者名/标题中的 TeX 变音符（如 Du\v{s}an Suboti\'{c} -> Dušan Subotić）
    if (s.includes('\\')) {
      s = s
        .split(/(\$[^$\n]+\$)/g)
        .map((seg, idx) => (idx % 2 === 1 ? seg : decodeTexAccentsInPlainText(seg)))
        .join('');
    }
    // 1. 清除 arXiv HTML / MathML <annotation> 残留的纯排版宏 \vphantom 与 \smash
    s = s.replace(/\{\\vphantom\{[^{}]*\}\}/g, '').replace(/\\vphantom\{[^{}]*\}/g, '');
    s = s.replace(/\\smash(?:\[[a-z]+\])?\{([^{}]*)\}/g, '$1');

    // 2. 清理 MathML 双份方程拼接（先于裸下标处理，避免在公式内部嵌套 $）
    s = s.replace(
      /[A-Za-z]\s*=\s*[^\n,;]*?[∑∫∂∇·×±≤≥≠≈∞][^\n,;]*?[,;]?\s+([A-Za-z]\s*=\s*\\[a-zA-Z]+[^\n]*?(?=\s+\(\d+\)|\s+[A-Z][a-z]{2,}|\.\s|$))/g,
      (_, tex) => `$${tex.trim()}$`
    );

    // 3. 清理 MathML 重复拼接的化学式，如 "CsBaFe 3 F 12 CsBaFe_{3}F_{12}" -> "$\mathrm{CsBaFe}_{3}\mathrm{F}_{12}$"
    s = s.replace(
      /\b([A-Z][A-Za-z0-9]*(?:\s+\d+\s+[A-Z][A-Za-z0-9]*)+(?:\s+\d+)?)\s+([A-Z][A-Za-z]*(?:[_^]\{[^{}]+\}[A-Za-z]*)+)/g,
      (_, spaced, tex) => `$${tex.replace(/([A-Za-z]+)/g, '\\mathrm{$1}')}$`
    );

    // 4. 仅在非 $...$ 区域内，清理单独残留的裸化学式（如 CsBaFe_{3}F_{12}，至少两字母化学式或含数字下标，避免误伤公式内单字母）
    s = s
      .split(/(\$[^$\n]+\$)/g)
      .map((seg, idx) => {
        if (idx % 2 === 1) return seg;
        return seg.replace(
          /\b([A-Z][A-Za-z]+(?:[_^]\{[^{}]+\}[A-Za-z]*)+)/g,
          (_, tex) => `$${tex.replace(/([A-Za-z]+)/g, '\\mathrm{$1}')}$`
        );
      })
      .join('');

    return normalizeBareTexForDisplay(wrapUndelimitedTexAtoms(s));
  }

  // 全局共享学术公式清洗与行内渲染入口（主研画卷、天工雷达、经卷精读三页统一复用）
  window.cleanAcademicMathText = cleanEvidenceDisplayText;
  window.renderInlineAcademicMath = (raw) => formatMathInText(cleanEvidenceDisplayText(raw));

  function updateEvidencePanel(evidences) {
    const visibleEvidences = (evidences || [])
      .map((ev, i) => ({ ev, origIdx: i + 1 }))
      .filter(({ ev }) => ev && !ev.excluded_as_irrelevant);
    if (visibleEvidences.length === 0) {
      evidencePanelList.innerHTML = '<div class="empty-hint">🎋 当前轮次研讨依据先验理论与第一性原理推演，暂无引用的外部切片。<br><span style="font-size:0.75rem;color:var(--color-ink-muted);">若研讨结合专著教材或文献考据，将在此处实时联动段落快照与精确页码。</span></div>';
      return;
    }
    evidencePanelList.innerHTML = visibleEvidences.map(({ ev, origIdx }) => {
      let imgHtml = '';
      let evidenceImageUrl = ev.image_url || ev.page_image_url || '';
      const imageDocName = ev.doc_name || ev.title || '';
      const isLocalPdfEvidence = Boolean(
        ev.is_local_indexed
        || ev.evidence_level === 'local_full_doc'
        || ev.evidence_level === 'local_snippet'
        || ev.page_image_url
      );
      const isPdfEvidence = isLocalPdfEvidence && (
        String(ev.doc_type || '').toLowerCase() === 'pdf' || /\.pdf$/i.test(imageDocName)
      );
      let resolvedPdfPage = null;
      if (isPdfEvidence) {
        const pageMatch = String(ev.page_or_slide || ev.location_label || '').match(/(?:第\s*)?(\d+)\s*页/);
        const page = pageMatch ? pageMatch[1] : (/^\d+$/.test(String(ev.page_or_slide || '')) ? String(ev.page_or_slide) : '');
        if (page) resolvedPdfPage = parseInt(page, 10) || null;
        if (!evidenceImageUrl && page && imageDocName) {
          evidenceImageUrl = `/api/documents/page-image?filename=${encodeURIComponent(imageDocName)}&page=${encodeURIComponent(page)}`;
        }
      }
      if (evidenceImageUrl) {
        const readerJumpBtn = (isPdfEvidence && imageDocName)
          ? `<button type="button" class="action-btn-mini" style="margin-top:6px;width:100%;justify-content:center;background:rgba(24,76,67,0.08);border-color:rgba(24,76,67,0.28);color:#184c43;font-weight:600;" onclick="event.stopPropagation(); if (typeof window.openReaderWorkspace === 'function') window.openReaderWorkspace(${escapeHtml(JSON.stringify(imageDocName))}, ${resolvedPdfPage || 1});">📖 在经卷精读高清查看${resolvedPdfPage ? `第 ${resolvedPdfPage} 页` : '此页'}</button>`
          : '';
        imgHtml = `
          <div class="evidence-img-box" onclick="openImageModal('${escapeHtml(evidenceImageUrl)}', '《${escapeHtml(ev.doc_name || '文献快照')}》 ${escapeHtml(ev.location_label || '')}')">
            <img src="${escapeHtml(evidenceImageUrl)}" alt="原图/快照" class="evidence-thumbnail" />
            <span class="img-zoom-tag">🔍 点击放大查看本页表格、图示与公式原图</span>
          </div>
          ${readerJumpBtn}
        `;
      }
      const scoreText = (typeof ev.score === 'number' && !isNaN(ev.score)) ? ` (匹配得分: ${ev.score.toFixed(4)})` : '';
      const docName = ev.doc_name || ev.title || '学术文献';
      const rawPage = ev.page_or_slide;
      const pageNumber = Number.isFinite(Number(rawPage)) && Number(rawPage) > 0 ? Number(rawPage) : null;
      const docType = String(ev.doc_type || '').toLowerCase();
      const isOnlineSynced = docType === 'online_synced_paper' || /synced online paper/i.test(String(ev.section || ''));
      const pageLabel = ev.page_label || (pageNumber
        ? (isOnlineSynced
          ? (pageNumber >= 1900 && pageNumber <= 2100 ? `${pageNumber} 年` : '')
          : (docType === 'pptx' ? `第 ${pageNumber} 张幻灯片` : docType === 'pdf' || ev.is_local_indexed ? `第 ${pageNumber} 页` : ''))
        : '');
      const sectionLabel = String(ev.section_label || ev.section || '').trim();
      const locLabel = [pageLabel, sectionLabel].filter(Boolean).join(' · ') || '页码未提供';
      const sourceLabel = ev.source_label || (ev.evidence_level === 'local_full_doc' || ev.evidence_level === 'local_snippet'
        ? '本地文献原文' : (ev.doc_type || '学术来源'));
      const stripEvidenceArtifacts = (value) => String(value || '')
        .replace(/!\[[^\]]*\]\([^)]*\)/g, '')
        .replace(/\[(?:原图\/?快照|页面快照|图表原图)\]\([^)]*\)/g, '')
        .replace(/\s*https?:\/\/localhost(?::\d+)?\/api\/documents\/page-image\?[^\s)]+/gi, '')
        .trim();
      const cleanOnlineMetaText = (value) => {
        if (!isOnlineSynced) return value;
        const lines = String(value || '').split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
        const filtered = lines.filter((l) => !/^(?:Title|Year|Source|URL|DOI|Authors?)\s*:/i.test(l));
        const body = filtered.join('\n').replace(/^Abstract\s*:\s*/i, '').trim();
        return body || value;
      };
      const previewText = cleanOnlineMetaText(stripEvidenceArtifacts(ev.preview_text || ev.summary || ev.text || ''));
      const rawEvidenceText = stripEvidenceArtifacts(ev.text || '');
      const displayEvidenceText = (value) => normalizeBareTexForDisplay(cleanEvidenceDisplayText(value));
      const hasMarkdownTable = /(?:^|\n)\s*\|[^\n]+\|\s*\n\s*\|?\s*:?-{3,}/.test(previewText);
      const hasVisualEvidence = Boolean(evidenceImageUrl);
      const evidenceBodyHtml = hasVisualEvidence
        ? ''
        : hasMarkdownTable
          ? `<div class="evidence-table-preview">${formatMarkdown(previewText)}</div>`
          : `<div class="evidence-card-body">${formatMathInText(displayEvidenceText(previewText))}</div>`;
      const rawDetailsHtml = hasVisualEvidence
        ? (rawEvidenceText
          ? `<details class="evidence-raw-details"><summary>📄 查看本页命中切片文本</summary><div>${formatMathInText(displayEvidenceText(rawEvidenceText))}</div></details>`
          : '')
        : (hasMarkdownTable || !rawEvidenceText || !ev.summary || ev.text === ev.summary
          ? ''
          : `<details class="evidence-raw-details"><summary>展开原文核对</summary><div>${formatMathInText(displayEvidenceText(rawEvidenceText))}</div></details>`);
      let linkHtml = '';
      const targetUrl = ev.pdf_url || ev.url;
      if (targetUrl) {
        linkHtml = `
          <div class="evidence-link-box" style="margin-top: 6px;">
            <a href="${escapeHtml(targetUrl)}" target="_blank" rel="noopener noreferrer" style="color: #0284c7; text-decoration: underline; font-size: 0.76rem; display: inline-flex; align-items: center; gap: 4px;">
              <span>🔗 官方文献/PDF直达</span>
            </a>
          </div>
        `;
      }
      return `
        <div class="evidence-card" id="evidence-card-${origIdx}">
          <div class="evidence-card-header">
            <span class="evidence-card-cite">[${origIdx}]</span>
            <span class="evidence-card-doc">《${formatMathInText(docName)}》</span>
            <span class="evidence-card-location">${escapeHtml(locLabel)}</span>
            <span class="evidence-card-source">${escapeHtml(sourceLabel)}</span>${scoreText}
          </div>
          ${imgHtml}
          ${evidenceBodyHtml}
          ${rawDetailsHtml}
          ${linkHtml}
        </div>
      `;
    }).join('');
  }

  let _modalZoomScale = 1.0;
  let _modalSvgBaseWidth = 1000;

  function applyModalZoom() {
    const imgEl = document.getElementById('modal-img');
    const svgBox = document.getElementById('modal-svg-container');
    const zoomLabel = document.getElementById('modal-zoom-label');
    if (zoomLabel) zoomLabel.textContent = `${Math.round(_modalZoomScale * 100)}%`;
    if (svgBox && svgBox.style.display !== 'none') {
      const svg = svgBox.querySelector('svg');
      if (svg) {
        svg.style.width = `${Math.round(_modalSvgBaseWidth * _modalZoomScale)}px`;
        svg.style.height = 'auto';
      }
    } else if (imgEl && imgEl.style.display !== 'none') {
      imgEl.style.transform = `scale(${_modalZoomScale})`;
      imgEl.style.transformOrigin = 'center center';
    }
  }

  function ensureImageModal() {
    let modal = document.getElementById('image-preview-modal');
    if (!modal) {
      modal = document.createElement('div');
      modal.id = 'image-preview-modal';
      modal.className = 'image-modal';
      modal.innerHTML = `
        <div class="modal-backdrop" onclick="closeImageModal()"></div>
        <div class="modal-content">
          <div class="modal-header">
            <span id="modal-img-title" class="modal-title"></span>
            <div class="modal-zoom-controls">
              <button type="button" class="modal-zoom-btn" id="btn-modal-zoom-out" title="缩小">➖ 缩小</button>
              <span id="modal-zoom-label" style="font-size:12px;font-weight:700;color:#475569;min-width:44px;text-align:center;">100%</span>
              <button type="button" class="modal-zoom-btn" id="btn-modal-zoom-in" title="放大">➕ 放大</button>
              <button type="button" class="modal-zoom-btn" id="btn-modal-zoom-reset" title="重置适配窗口">适配</button>
              <button type="button" class="modal-close" onclick="closeImageModal()">✕</button>
            </div>
          </div>
          <div class="modal-body">
            <img id="modal-img" src="" alt="原图大图" />
            <div id="modal-svg-container" class="modal-svg-container mermaid-flowchart"></div>
          </div>
        </div>
      `;
      document.body.appendChild(modal);
      document.getElementById('btn-modal-zoom-in').addEventListener('click', () => {
        _modalZoomScale = Math.min(6.0, Math.round((_modalZoomScale + 0.35) * 100) / 100);
        applyModalZoom();
      });
      document.getElementById('btn-modal-zoom-out').addEventListener('click', () => {
        _modalZoomScale = Math.max(0.3, Math.round((_modalZoomScale - 0.35) * 100) / 100);
        applyModalZoom();
      });
      document.getElementById('btn-modal-zoom-reset').addEventListener('click', () => {
        const svgBox = document.getElementById('modal-svg-container');
        if (svgBox && svgBox.style.display !== 'none' && _modalSvgBaseWidth > 0) {
          const fitScale = Math.min(1.0, ((svgBox.clientWidth || window.innerWidth * 0.86) * 0.94) / _modalSvgBaseWidth);
          _modalZoomScale = Math.max(0.35, Math.round(fitScale * 100) / 100);
        } else {
          _modalZoomScale = 1.0;
        }
        applyModalZoom();
      });

      const svgBoxEl = document.getElementById('modal-svg-container');
      if (svgBoxEl) {
        let isDragging = false;
        let startX = 0, startY = 0, startScrollLeft = 0, startScrollTop = 0;
        svgBoxEl.addEventListener('mousedown', (e) => {
          if (e.button !== 0) return;
          isDragging = true;
          startX = e.clientX;
          startY = e.clientY;
          startScrollLeft = svgBoxEl.scrollLeft;
          startScrollTop = svgBoxEl.scrollTop;
        });
        window.addEventListener('mousemove', (e) => {
          if (!isDragging) return;
          svgBoxEl.scrollLeft = startScrollLeft - (e.clientX - startX);
          svgBoxEl.scrollTop = startScrollTop - (e.clientY - startY);
        });
        window.addEventListener('mouseup', () => { isDragging = false; });
        svgBoxEl.addEventListener('wheel', (e) => {
          if (e.ctrlKey || e.metaKey) {
            e.preventDefault();
            const delta = e.deltaY < 0 ? 0.25 : -0.25;
            _modalZoomScale = Math.max(0.3, Math.min(6.0, Math.round((_modalZoomScale + delta) * 100) / 100));
            applyModalZoom();
          }
        }, { passive: false });
      }
      document.addEventListener('keydown', (e) => {
        if (e.key === 'Escape' && modal.classList.contains('active')) {
          closeImageModal();
        }
      });
    }
    return modal;
  }

  window.openImageModal = function(src, title) {
    const modal = ensureImageModal();
    const imgEl = document.getElementById('modal-img');
    const svgBox = document.getElementById('modal-svg-container');
    document.getElementById('modal-img-title').textContent = title || '原图与页面快照预览';
    _modalZoomScale = 1.0;
    if (svgBox) {
      svgBox.innerHTML = '';
      svgBox.style.display = 'none';
    }
    if (imgEl) {
      imgEl.style.display = 'block';
      imgEl.style.transform = '';
      imgEl.src = src;
    }
    modal.classList.add('active');
    applyModalZoom();
  };

  window.openSvgModal = function(svgEl, title) {
    const modal = ensureImageModal();
    const imgEl = document.getElementById('modal-img');
    const svgBox = document.getElementById('modal-svg-container');
    document.getElementById('modal-img-title').textContent = (title || '架构图放大预览') + '（可拖拽平移 · Ctrl+滚轮缩放）';
    if (imgEl) {
      imgEl.style.display = 'none';
      imgEl.src = '';
    }
    modal.classList.add('active');
    if (svgBox && svgEl) {
      const clone = svgEl.cloneNode(true);
      clone.removeAttribute('width');
      clone.removeAttribute('height');
      clone.style.maxWidth = 'none';
      const vb = svgEl.viewBox && svgEl.viewBox.baseVal;
      const naturalW = (vb && vb.width) ? vb.width : (svgEl.getBoundingClientRect().width || 1000);
      const boxW = svgBox.clientWidth || Math.round(window.innerWidth * 0.86);
      // 以真实自然分辨率（至少 1600px）作为 100% 基准，确保文字清晰可读，可继续放大至 600%
      _modalSvgBaseWidth = Math.max(Math.round(naturalW * 1.15), Math.round(boxW * 0.94), 1600);
      _modalZoomScale = 1.0;
      svgBox.innerHTML = '';
      svgBox.appendChild(clone);
      svgBox.style.display = 'block';
      svgBox.scrollLeft = 0;
      svgBox.scrollTop = 0;
      applyModalZoom();
    }
  };

  window.closeImageModal = function() {
    const modal = document.getElementById('image-preview-modal');
    if (modal) modal.classList.remove('active');
  };

  if (btnQuickSummary) {
    btnQuickSummary.addEventListener('click', async () => {
      setAssistantState('THINKING', '正在对当前会议流水进行 Map-Reduce 提炼与待办抽取...');
      highlightGraphStep('EXECUTING', 'MeetingSummarizer');
      try {
        const latestResp = await fetch('/api/meetings/latest');
        const latest = await latestResp.json();
        if (!latest.has_meeting || !latest.total_speeches) {
          throw new Error('暂无有效会议转写流水，请先选择音源并完成一段会议录音。');
        }
        const resp = await fetch('/api/meetings/summarize', { method: 'POST' });
        if (!resp.ok) {
          const errorData = await resp.json().catch(() => ({}));
          throw new Error(errorData.detail || '会议纪要生成失败');
        }
        const data = await resp.json();
        const report = data.report;

        const tabActionBtn = document.querySelector('[data-tab="tab-actions"]');
        if (tabActionBtn) tabActionBtn.click();
        renderActionItems(report.action_items);
        appendMessage('agent', `### 📋 会议纪要已生成：${report.title}\n\n${report.overview}`);
        setAssistantState('IDLE');
        resetGraphNodes();
      } catch (e) {
        alert('生成纪要失败: ' + e.message);
        setAssistantState('IDLE');
        resetGraphNodes();
      }
    });
  }

  function renderActionItems(items) {
    if (!items || items.length === 0) {
      actionItemsList.innerHTML = '<div class="empty-hint">当前未提取到待办事项。</div>';
      return;
    }
    actionItemsList.innerHTML = items.map(item => `
      <div class="action-card priority-${item.priority === '高' ? 'high' : 'medium'}">
        <div class="action-top">
          <span class="priority-tag ${item.priority === '高' ? 'high' : 'medium'}">${item.priority}优先级</span>
          <span class="deadline-tag">截止: ${item.deadline}</span>
        </div>
        <p class="action-task">${escapeHtml(item.task)}</p>
        <div class="action-assignee">👤 责任人: ${item.assignee}</div>
      </div>
    `).join('');
  }

  const btnToggleMeetingRecord = document.getElementById('btn-toggle-meeting-record');
  const btnHeaderRecord = document.getElementById('btn-header-record');
  const headerRecordText = document.getElementById('header-record-text');
  const headerRecordIcon = document.getElementById('header-record-icon');
  const voiceCaptureMode = document.getElementById('voice-capture-mode');
  let isMeetingRecording = false;

  function setMeetingRecordingState(recording) {
    isMeetingRecording = recording;
    const sidebarText = btnToggleMeetingRecord ? btnToggleMeetingRecord.querySelector('.record-text') : null;
    if (btnToggleMeetingRecord) btnToggleMeetingRecord.classList.toggle('recording', recording);
    if (sidebarText) sidebarText.textContent = recording ? '录音中 (点击结束)' : '开启会议录音';
    if (btnHeaderRecord) {
      btnHeaderRecord.classList.toggle('active', recording);
      btnHeaderRecord.style.color = recording ? '#dc2626' : '';
      btnHeaderRecord.style.borderColor = recording ? '#f87171' : '';
    }
    if (headerRecordText) headerRecordText.textContent = recording ? '录制中 (点击停止)' : '开启会议录制';
    if (headerRecordIcon) headerRecordIcon.textContent = recording ? '🔴' : '🎙️';
    if (voiceCaptureMode) voiceCaptureMode.disabled = recording;
  }

  async function toggleMeetingRecording() {
    const starting = !isMeetingRecording;
    const captureMode = voiceCaptureMode ? voiceCaptureMode.value : 'mic';
    try {
      const response = await fetch(starting ? '/api/voice/start' : '/api/voice/stop', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        ...(starting ? { body: JSON.stringify({ mode: captureMode }) } : {}),
      });
      if (!response.ok) throw new Error(`Server returned ${response.status}`);
      const result = await response.json();
      if (typeof result.is_recording === 'boolean') setMeetingRecordingState(result.is_recording);
      setAssistantState(isMeetingRecording ? 'LISTENING' : 'IDLE', result.message || '');
    } catch (error) {
      console.error('Voice control failed:', error);
      setAssistantState(isMeetingRecording ? 'LISTENING' : 'IDLE', '录音操作未确认，请稍后重试。');
    }
  }

  if (btnToggleMeetingRecord) {
    btnToggleMeetingRecord.addEventListener('click', toggleMeetingRecording);
  }
  if (btnHeaderRecord) {
    btnHeaderRecord.addEventListener('click', toggleMeetingRecording);
  }
  if (voiceCaptureMode) {
    voiceCaptureMode.addEventListener('change', (e) => {
      const mode = e.target.value;
      const modeText = mode === 'system' ? '🔊 系统声音（腾讯会议/视频内录）' : '🎤 麦克风';
      if (!isMeetingRecording) {
        appendStreamLog(new Date().toTimeString().split(' ')[0], '系统提示', `已切换至【${modeText}】通道。请点击上方【开启会议录音】或顶部【开启会议录制】按钮开始监听。`);
      }
    });
  }

  // WebSocket 与实时语音流
  function connectVoiceWebSocket() {
    const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const wsUrl = `${proto}//${window.location.host}/ws/voice_stream`;
    const ws = new WebSocket(wsUrl);
    ws.onmessage = (event) => {
      try {
        const data = JSON.parse(event.data);
        if (data.type === 'recording_status') {
          setMeetingRecordingState(Boolean(data.is_recording));
        }
        if (data.type === 'speech' && data.text) {
          appendStreamLog(data.timestamp, data.source, data.text);
          // 若开启了语音输入，将识别到的文本填入输入框，保留给用户确认和微调，不自动发送
          if (isRecording && data.text.trim()) {
            userInput.value = data.text.trim();
            userInput.style.height = 'auto';
            userInput.style.height = (userInput.scrollHeight) + 'px';
            userInput.focus();
            userInput.setSelectionRange(userInput.value.length, userInput.value.length);
          }
        }
      } catch (e) {}
    };
    ws.onclose = () => setTimeout(connectVoiceWebSocket, 3000);
  }

  function appendStreamLog(time, speaker, text) {
    const item = document.createElement('div');
    item.className = 'stream-item';
    item.innerHTML = `<span class="stream-time">[${time}]</span> <span class="stream-speaker">[${speaker}]</span><p class="stream-content">${escapeHtml(text)}</p>`;
    streamLogs.appendChild(item);
    streamLogs.scrollTop = streamLogs.scrollHeight;
  }

  // 智能格式化语音文本（中英文自然间隙排版与防粘连）
  function formatSpokenText(text) {
    if (!text) return '';
    return text
      .replace(/([\u4e00-\u9fa5])([a-zA-Z0-9])/g, '$1 $2')
      .replace(/([a-zA-Z0-9])([\u4e00-\u9fa5])/g, '$1 $2')
      .replace(/\s+/g, ' ')
      .trim();
  }

  // =========================================================================
  // 本地 OpenAI 官方原生 Whisper Large-v3 高保真语音研讨录音引擎 (MediaRecorder 驱动)
  // 彻底废弃易丢字、易截断、吞英文词的 Chrome 远程 Web Speech，全链路交由本地顶级 Whisper
  // =========================================================================
  let localMediaStream = null;
  let localMediaRecorder = null;
  let recordedAudioChunks = [];
  let isWhisperRecording = false;
  let whisperRecordTimer = null;
  let whisperRecordSeconds = 0;

  function formatDuration(sec) {
    const m = Math.floor(sec / 60).toString().padStart(2, '0');
    const s = (sec % 60).toString().padStart(2, '0');
    return `${m}:${s}`;
  }

  function updateWhisperRecordPrompt() {
    if (!isWhisperRecording) return;
    const durationStr = formatDuration(whisperRecordSeconds);
    userInput.placeholder = `🎙️ 正在录制学术语音 (已录制 ${durationStr}) · 支持长篇研讨与中英混杂，讲完后再次点击麦克风完成...`;
  }

  async function startWhisperRecording() {
    try {
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        alert('当前浏览器环境不支持麦克风音频采集，请检查权限或使用现代浏览器。');
        return;
      }
      localMediaStream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          sampleRate: 16000,
          echoCancellation: true,
          noiseSuppression: true
        }
      });
      recordedAudioChunks = [];
      const mimeType = MediaRecorder.isTypeSupported('audio/webm;codecs=opus')
        ? 'audio/webm;codecs=opus'
        : (MediaRecorder.isTypeSupported('audio/webm') ? 'audio/webm' : 'audio/ogg');
      
      localMediaRecorder = new MediaRecorder(localMediaStream, { mimeType });
      
      localMediaRecorder.ondataavailable = (event) => {
        if (event.data && event.data.size > 0) {
          recordedAudioChunks.push(event.data);
        }
      };

      localMediaRecorder.onstop = async () => {
        // 释放音轨硬件占用
        if (localMediaStream) {
          localMediaStream.getTracks().forEach(track => track.stop());
          localMediaStream = null;
        }

        if (recordedAudioChunks.length === 0) return;
        
        const audioBlob = new Blob(recordedAudioChunks, { type: mimeType });
        if (audioBlob.size < 1000) {
          userInput.placeholder = '向羽若垂询学术要旨、公式推导、专著论文研读，或探讨学术疑窦... (Enter 发送, Shift+Enter 换行)';
          setAssistantState('IDLE');
          return;
        }

        userInput.placeholder = '⚡ 本地 Whisper Large-v3 顶级引擎正在极速精准转录中，请稍候...';
        setAssistantState('THINKING', '本地 Whisper Large-v3 正在识别中英文长句及学术专有名词...');

        try {
          const formData = new FormData();
          formData.append('file', audioBlob, 'mic_recording.webm');
          const resp = await fetch('/api/voice/transcribe', {
            method: 'POST',
            body: formData
          });
          const result = await resp.json();
          if (result && result.status === 'success' && result.text) {
            const rawTranscribed = result.text.trim();
            const formatted = formatSpokenText(rawTranscribed);
            const currentVal = userInput.value.trim();
            const finalVal = currentVal ? `${currentVal} ${formatted}` : formatted;
            
            userInput.value = finalVal;
            userInput.dataset.voiceInput = 'true';
            userInput.style.height = 'auto';
            userInput.style.height = (userInput.scrollHeight) + 'px';
            userInput.focus();
            userInput.setSelectionRange(userInput.value.length, userInput.value.length);

            // 同步输出到左下角【临流听琴·课堂时间轴】
            const now = new Date().toTimeString().split(' ')[0];
            appendStreamLog(now, 'Whisper 麦克风录入', formatted);
            setAssistantState('IDLE', '已就绪');
          } else {
            console.warn('Whisper 转录返回异常:', result);
            setAssistantState('IDLE');
          }
        } catch (err) {
          console.error('Whisper 转录网络/服务异常:', err);
          setAssistantState('IDLE');
        } finally {
          userInput.placeholder = '向羽若垂询学术要旨、公式推导、专著论文研读，或探讨学术疑窦... (Enter 发送, Shift+Enter 换行)';
        }
      };

      localMediaRecorder.start(250); // 每 250ms 切片收集一次音频数据
      isWhisperRecording = true;
      btnMic.classList.add('recording');
      whisperRecordSeconds = 0;
      updateWhisperRecordPrompt();
      setAssistantState('LISTENING', '正在录制高清人声：支持长篇学术阐述，停顿不掐断...');

      if (whisperRecordTimer) clearInterval(whisperRecordTimer);
      whisperRecordTimer = setInterval(() => {
        whisperRecordSeconds++;
        updateWhisperRecordPrompt();
      }, 1000);

    } catch (err) {
      console.error('无法启动麦克风录制:', err);
      alert('无法开启麦克风，请检查浏览器是否已授予音频权限。');
      btnMic.classList.remove('recording');
      isWhisperRecording = false;
      setAssistantState('IDLE');
    }
  }

  function stopWhisperRecording() {
    if (!isWhisperRecording) return;
    isWhisperRecording = false;
    btnMic.classList.remove('recording');
    if (whisperRecordTimer) {
      clearInterval(whisperRecordTimer);
      whisperRecordTimer = null;
    }
    if (localMediaRecorder && localMediaRecorder.state !== 'inactive') {
      try {
        localMediaRecorder.stop();
      } catch (e) {}
    }
  }

  if (btnMic) {
    btnMic.addEventListener('click', async () => {
      if (isWhisperRecording) {
        stopWhisperRecording();
      } else {
        startWhisperRecording();
      }
    });
  }

  // 绑定表单提交与按键事件 (文字模式: isVoice = false)
  const chatForm = document.getElementById('chat-form');
  if (chatForm) {
    chatForm.addEventListener('submit', (e) => {
      e.preventDefault();
      handleSendMessage(null, false);
    });
  }

  if (!chatForm && btnSend) {
    btnSend.addEventListener('click', (e) => {
      e.preventDefault();
      handleSendMessage(null, false);
    });
  }

  if (userInput) {
    userInput.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
        e.preventDefault();
        handleSendMessage(null, false);
      }
    });
  }

  document.querySelectorAll('.chip').forEach(chip => {
    chip.addEventListener('click', () => handleSendMessage(chip.dataset.query, false));
  });

  document.querySelectorAll('.tab-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
      document.querySelectorAll('.tab-content').forEach(c => c.classList.remove('active'));
      btn.classList.add('active');
      const targetContent = document.getElementById(btn.dataset.tab);
      if (targetContent) targetContent.classList.add('active');
      if (btn.dataset.tab === 'tab-mindmap' && mainMarkmapInstance) {
        setTimeout(() => mainMarkmapInstance.fit(), 100);
      }
    });
  });

  const btnMindmapFit = document.getElementById('btn-mindmap-fit');
  if (btnMindmapFit) {
    btnMindmapFit.addEventListener('click', () => {
      if (mainMarkmapInstance) mainMarkmapInstance.fit();
    });
  }

  // 顶部「导出至 Obsidian」按钮
  const btnExportObsidianHeader = document.getElementById('btn-export-obsidian');
  if (btnExportObsidianHeader) {
    btnExportObsidianHeader.addEventListener('click', async () => {
      if (!currentSessionId || currentSessionId === 'session_ai') {
        alert('请先新建或选择一个有效的学术会话，再导出到 Obsidian。');
        return;
      }
      btnExportObsidianHeader.disabled = true;
      const originalHtml = btnExportObsidianHeader.innerHTML;
      btnExportObsidianHeader.innerHTML = '<span class="icon">⏳</span> 正在导出至 Obsidian...';
      try {
        const resp = await fetch('/api/export/obsidian', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ session_id: currentSessionId, export_canvas: true })
        });
        const resJson = await resp.json();
        if (resp.ok && resJson.status === 'success') {
          btnExportObsidianHeader.innerHTML = '<span class="icon">✅</span> 已存入 Obsidian Vault';
          alert(`🎉 研讨全景知识库与白板已成功导出！\n\n📁 Vault 路径: ${resJson.vault_path}\n📄 双链笔记: ${resJson.note_path}\n🎨 Canvas 白板: ${resJson.canvas_path}`);
        } else {
          btnExportObsidianHeader.innerHTML = '<span class="icon">❌</span> 导出失败';
          alert(`导出失败: ${resJson.detail || resJson.message}`);
        }
      } catch (e) {
        btnExportObsidianHeader.innerHTML = '<span class="icon">❌</span> 网络异常';
        alert(`网络异常: ${e.message}`);
      } finally {
        setTimeout(() => {
          btnExportObsidianHeader.disabled = false;
          btnExportObsidianHeader.innerHTML = originalHtml;
        }, 4000);
      }
    });
  }

  // 绑定多层次作用域切换 (本轮精析 / 全书宏观 / 对话全景聚合)
  document.querySelectorAll('.scope-tab-btn').forEach(btn => {
    btn.addEventListener('click', async (e) => {
      e.preventDefault();
      currentMindmapScope = btn.dataset.scope;
      await updateMindmapScopeUI();
    });
  });

  // 绑定问答轮次下拉切换 (并实现双向联动：自动定位并高亮左侧对话轮次)
  const mindmapTurnSelect = document.getElementById('mindmap-turn-select');
  if (mindmapTurnSelect) {
    mindmapTurnSelect.addEventListener('change', async (e) => {
      currentActiveTurnIndex = parseInt(e.target.value, 10) || 0;
      currentMindmapScope = 'current';
      await updateMindmapScopeUI();

      // 双向联动：右侧切换轮次时，左侧对话区自动平滑滚动并呼吸高亮对应轮次
      const selectedTurnObj = sessionTurnsMindmaps[currentActiveTurnIndex];
      const targetTurnIndex = selectedTurnObj ? selectedTurnObj.turnIndex : (currentActiveTurnIndex + 1);
      scrollToChatTurn(targetTurnIndex);
    });
  }

  // 伸缩案头宽度 (360px -> 640px -> 880px -> 360px)
  const btnMindmapExpandPanel = document.getElementById('btn-mindmap-expand-panel');
  let currentPanelWidthState = 0; // 0: 360px, 1: 640px, 2: 880px
  const panelWidths = ['360px', '640px', '880px'];
  if (btnMindmapExpandPanel) {
    btnMindmapExpandPanel.addEventListener('click', (e) => {
      e.preventDefault();
      currentPanelWidthState = (currentPanelWidthState + 1) % panelWidths.length;
      const targetW = panelWidths[currentPanelWidthState];
      
      document.documentElement.style.setProperty('--sidebar-right-width', targetW);
      if (mainLayout) {
        mainLayout.style.setProperty('--sidebar-right-width', targetW);
        updateLayoutColumns();
      }
      btnMindmapExpandPanel.textContent = currentPanelWidthState === 0 ? '📐 展宽案头' : currentPanelWidthState === 1 ? '📐 极宽视角' : '📐 恢复标准';
      setTimeout(() => {
        if (mainMarkmapInstance) mainMarkmapInstance.fit();
      }, 100);
    });
  }

  // 主研讨页左右对称拖拽调节（均支持 180px ~ 55% 屏宽，中间区保底 320px，双击恢复默认）
  function bindMainSidebarResizer(handleId, side) {
    const handle = document.getElementById(handleId);
    if (!handle || !mainLayout) return;
    let isResizing = false;

    handle.addEventListener('dblclick', () => {
      const prop = side === 'left' ? '--sidebar-left-width' : '--sidebar-right-width';
      const defVal = side === 'left' ? '280px' : '360px';
      document.documentElement.style.setProperty(prop, defVal);
      mainLayout.style.setProperty(prop, defVal);
      updateLayoutColumns();
      if (mainMarkmapInstance) setTimeout(() => mainMarkmapInstance.fit(), 60);
    });

    handle.addEventListener('mousedown', (e) => {
      if (e.button !== 0) return;
      isResizing = true;
      handle.classList.add('resizing');
      document.body.style.cursor = 'col-resize';
      document.body.style.userSelect = 'none';
      e.preventDefault();
    });

    document.addEventListener('mousemove', (e) => {
      if (!isResizing) return;
      const rect = mainLayout.getBoundingClientRect();
      const otherEl = side === 'left' ? sidebarRight : sidebarLeft;
      const otherW = otherEl && !otherEl.classList.contains('collapsed') ? otherEl.getBoundingClientRect().width : 0;
      const maxW = Math.max(180, Math.min(720, Math.round(rect.width * 0.55), Math.round(rect.width - otherW - 320)));
      const rawW = side === 'left' ? (e.clientX - rect.left) : (rect.right - e.clientX);
      const newWidth = Math.round(Math.max(180, Math.min(maxW, rawW)));
      const prop = side === 'left' ? '--sidebar-left-width' : '--sidebar-right-width';
      document.documentElement.style.setProperty(prop, `${newWidth}px`);
      mainLayout.style.setProperty(prop, `${newWidth}px`);
      updateLayoutColumns();
    });

    document.addEventListener('mouseup', () => {
      if (!isResizing) return;
      isResizing = false;
      handle.classList.remove('resizing');
      document.body.style.cursor = '';
      document.body.style.userSelect = '';
      if (mainMarkmapInstance) mainMarkmapInstance.fit();
    });
  }
  bindMainSidebarResizer('sidebar-resizer-left', 'left');
  bindMainSidebarResizer('sidebar-resizer', 'right');

  // 导出图片与复制大纲
  const btnMindmapExportPng = document.getElementById('btn-mindmap-export-png');
  if (btnMindmapExportPng) {
    btnMindmapExportPng.addEventListener('click', (e) => {
      e.preventDefault();
      const svg = document.getElementById('markmap-svg');
      exportSVGToPNG(svg, '学术知识思维导图.png');
    });
  }

  const btnMindmapCopyMd = document.getElementById('btn-mindmap-copy-md');
  if (btnMindmapCopyMd) {
    btnMindmapCopyMd.addEventListener('click', (e) => {
      e.preventDefault();
      copyActiveMindmapMarkdown();
    });
  }

  // 全屏大画卷弹窗控制
  const btnMindmapFullscreen = document.getElementById('btn-mindmap-fullscreen');
  const fullscreenModal = document.getElementById('mindmap-fullscreen-modal');
  const btnCloseMindmapModal = document.getElementById('btn-close-mindmap-modal');
  const modalMarkmapSvg = document.getElementById('modal-markmap-svg');
  const btnModalMindmapFit = document.getElementById('btn-modal-mindmap-fit');
  const btnModalExportPng = document.getElementById('btn-modal-export-png');
  const btnModalExportSvg = document.getElementById('btn-modal-export-svg');
  const modalMindmapTitle = document.getElementById('modal-mindmap-title');
  const modalMindmapBadge = document.getElementById('modal-mindmap-badge');

  async function openMindmapFullscreen() {
    if (!currentActiveMarkdown) {
      const targetDoc = currentActiveDocumentName || '大语言模型 (赵鑫 李军毅 周昆 唐天一 文继荣) (Z-Library).pdf';
      await loadAndRenderBookMindmap(targetDoc);
    }
    if (!currentActiveMarkdown) {
      alert('请先选择书籍或发起研讨提问');
      return;
    }
    const titleText = document.getElementById('mindmap-current-title')?.textContent || '经卷知识脉络';
    const badgeText = document.getElementById('mindmap-type-badge')?.textContent || '📚 经卷知识树';
    if (modalMindmapTitle) modalMindmapTitle.textContent = titleText;
    if (modalMindmapBadge) modalMindmapBadge.textContent = badgeText;

    if (fullscreenModal) {
      fullscreenModal.style.display = 'flex';
      fullscreenModal.classList.add('active');
    }
    setTimeout(() => {
      modalMarkmapInstance = renderMarkmapTree(modalMarkmapSvg, currentActiveMarkdown);
      if (modalMarkmapInstance) modalMarkmapInstance.fit();
    }, 60);
  }

  if (btnMindmapFullscreen) {
    btnMindmapFullscreen.addEventListener('click', (e) => {
      e.preventDefault();
      openMindmapFullscreen();
    });
  }
  if (btnCloseMindmapModal) {
    btnCloseMindmapModal.addEventListener('click', (e) => {
      e.preventDefault();
      if (fullscreenModal) {
        fullscreenModal.classList.remove('active');
        fullscreenModal.style.display = 'none';
      }
    });
  }
  if (fullscreenModal) {
    fullscreenModal.addEventListener('click', (e) => {
      if (e.target === fullscreenModal) {
        fullscreenModal.classList.remove('active');
        fullscreenModal.style.display = 'none';
      }
    });
  }
  if (btnModalMindmapFit) {
    btnModalMindmapFit.addEventListener('click', () => {
      if (modalMarkmapInstance) modalMarkmapInstance.fit();
    });
  }
  if (btnModalExportPng) {
    btnModalExportPng.addEventListener('click', () => {
      exportSVGToPNG(modalMarkmapSvg, '学术思维导图_高清全景.png');
    });
  }
  if (btnModalExportSvg) {
    btnModalExportSvg.addEventListener('click', () => {
      exportSVGToFile(modalMarkmapSvg, '学术思维导图_矢量全景.svg');
    });
  }

  const btnMindmapToggleMode = document.getElementById('btn-mindmap-toggle-mode');
  if (btnMindmapToggleMode) {
    btnMindmapToggleMode.addEventListener('click', () => {
      if (mindmapCurrentMode === 'answer' && currentFullBookMindmap) {
        mindmapCurrentMode = 'book';
        const titleEl = document.getElementById('mindmap-current-title');
        const badgeEl = document.getElementById('mindmap-type-badge');
        const cleanDocName = (currentActiveDocumentName || '文献').replace(/\.[^/.]+$/, '');
        if (titleEl) titleEl.textContent = `《${cleanDocName}》全景知识树`;
        if (badgeEl) badgeEl.textContent = '📚 全书宏观结构';
        currentActiveMarkdown = currentFullBookMindmap;
        const svg = document.getElementById('markmap-svg');
        mainMarkmapInstance = renderMarkmapTree(svg, currentFullBookMindmap);
      } else if (currentAnswerMindmap) {
        mindmapCurrentMode = 'answer';
        const titleEl = document.getElementById('mindmap-current-title');
        const badgeEl = document.getElementById('mindmap-type-badge');
        if (titleEl) titleEl.textContent = '当前研讨深层知识导图';
        if (badgeEl) badgeEl.textContent = '🧠 本题微观脉络';
        currentActiveMarkdown = currentAnswerMindmap;
        const svg = document.getElementById('markmap-svg');
        mainMarkmapInstance = renderMarkmapTree(svg, currentAnswerMindmap);
      } else if (currentFullBookMindmap) {
        loadAndRenderBookMindmap(currentActiveDocumentName);
      }
    });
  }

  const escapeHtml = window.YunshanShared.escapeHtml;

  // 073001 标准数学公式解析器
  function renderMathSource(source, displayMode = false) {
    let math = String(source || '').trim();
    if (!math) return '';
    // 规范化双反斜杠转义
    math = math.replace(/\\\\([a-zA-Z{}()\[\]])/g, '\\$1');
    if (window.katex) {
      try {
        return window.katex.renderToString(math, { displayMode, throwOnError: false, trust: false, output: 'html' });
      } catch (_) { /* Fall through to symbol map */ }
    }
    const symbols = {
      le: '≤', leq: '≤', ge: '≥', geq: '≥', times: '×', cdot: '·',
      pm: '±', mp: '∓', to: '→', rightarrow: '→', leftarrow: '←',
      in: '∈', notin: '∉', approx: '≈', neq: '≠', ne: '≠',
      sum: '∑', prod: '∏', alpha: 'α', beta: 'β', gamma: 'γ',
      delta: 'δ', theta: 'θ', lambda: 'λ', mu: 'μ', sigma: 'σ',
      pi: 'π', ell: 'ℓ', hat: '^', mathbf: '', mathcal: '', mathbb: '',
      Sigma: 'Σ', Pi: 'Π', Omega: 'Ω', Gamma: 'Γ', Delta: 'Δ', Theta: 'Θ',
      Lambda: 'Λ', Xi: 'Ξ', Phi: 'Φ', Psi: 'Ψ', nu: 'ν', chi: 'χ', tau: 'τ',
      rho: 'ρ', phi: 'ϕ', psi: 'ψ', omega: 'ω', eta: 'η', zeta: 'ζ',
      xi: 'ξ', kappa: 'κ', epsilon: 'ε', infty: '∞', partial: '∂',
      nabla: '∇', hbar: 'ℏ', int: '∫', langle: '⟨', rangle: '⟩',
    };
    const readable = math
      .replace(/\\(?:mathrm|mathbf|mathit|operatorname|text|mathbb|mathcal)\s*\{([^}]*)\}/g, '$1')
      .replace(/\\frac\{([^{}]*)\}\{([^{}]*)\}/g, '($1)/($2)')
      .replace(/\\([a-zA-Z]+)/g, (_, command) => symbols[command] || command)
      .replace(/[{}]/g, '');
    return `<span class="formula-fallback" data-math-source="${escapeHtml(math)}" data-math-display="${displayMode ? 'true' : 'false'}">${escapeHtml(readable)}</span>`;
  }

  // KaTeX 异步就绪后自动重水合兜底数学节点
  function rehydrateMathFallbacks() {
    if (!window.katex || typeof document === 'undefined') return;
    document.querySelectorAll('.formula-fallback').forEach(el => {
      const src = el.getAttribute('data-math-source');
      const disp = el.getAttribute('data-math-display') === 'true';
      if (src) {
        try {
          const rendered = window.YunshanShared.math.renderFormula(src, disp);
          const temp = document.createElement('span');
          temp.innerHTML = rendered;
          el.replaceWith(temp.firstElementChild || temp);
        } catch (_) {}
      }
    });
  }

  if (typeof window !== 'undefined') {
    window.addEventListener('load', () => {
      setTimeout(rehydrateMathFallbacks, 200);
      setTimeout(rehydrateMathFallbacks, 1200);
    });
    const katexWatchTimer = setInterval(() => {
      if (window.katex) {
        rehydrateMathFallbacks();
        clearInterval(katexWatchTimer);
      }
    }, 250);
  }

  // 通用文本与公式混合渲染器（用于文献标题、卡片摘要、标签与检索结果）
  function formatMathInText(text) {
    if (!text) return '';
    let src = String(text);
    // 规范化双反斜杠转义、连字符以及 KaTeX 不支持的 \ensuremath 宏
    src = src.replace(/\\\\([a-zA-Z()\[\]{}])/g, '\\$1').replace(/\\([-_])/g, '$1');
    src = src.replace(/\\ensuremath\{([^{}]*)\}/g, '$1').replace(/\\ensuremath\b\s*/g, '');
    const mathTokens = [];

    // Some PDF/MathML extractors omit the surrounding $...$ delimiters and
    // leave display environments in the evidence snippet. Protect the whole
    // balanced environment before escaping HTML so KaTeX can render it as one
    // equation instead of exposing every TeX command as plain text.
    src = src.replace(/\\begin\{([A-Za-z*]+)\}[\s\S]*?\\end\{\1\}/g, (match) => {
      const id = `___MATH_ENV_${mathTokens.length}___`;
      mathTokens.push({ id, content: match, display: true });
      return id;
    });

    // 1. 提取 display math: $$...$$, \\[...\\]
    src = src.replace(/(\$\$[\s\S]*?\$\$|\\\[[\s\S]*?\\\])/g, (match) => {
      const id = `___MATH_DISP_${mathTokens.length}___`;
      let content = match;
      if (content.startsWith('$$') && content.endsWith('$$')) content = content.slice(2, -2);
      else if (content.startsWith('\\[') && content.endsWith('\\]')) content = content.slice(2, -2);
      mathTokens.push({ id, content, display: true });
      return id;
    });

    // 2. 提取 inline math: $...$, \\(...\\)
    src = src.replace(/((?<!\\)\$([^\$\n]+?)(?<!\\)\$|\\\(([\s\S]*?)\\\))/g, (match, full, dollarContent, parenContent) => {
      const id = `___MATH_INL_${mathTokens.length}___`;
      const content = dollarContent !== undefined ? dollarContent : parenContent;
      mathTokens.push({ id, content, display: false });
      return id;
    });

    // 3. 转义非公式部分的 HTML 字符（允许安全的 <br> 换行标签还原）
    src = escapeHtml(src);
    src = src.replace(/&lt;br\s*\/?&gt;/gi, '<br/>');
    // 将 arXiv/CrossRef 标题与摘要中常见的裸 LaTeX 文本排版宏和 <tt> 标签转换为可读 HTML
    src = src.replace(/&lt;tt&gt;([\s\S]*?)&lt;\/tt&gt;/gi, '<code class="inline-code">$1</code>');
    src = src.replace(/\\texttt\{([^{}]+)\}/g, '<code class="inline-code">$1</code>');
    src = src.replace(/\\(?:emph|textit)\{([^{}]+)\}/g, '<em>$1</em>');
    src = src.replace(/\\textbf\{([^{}]+)\}/g, '<strong>$1</strong>');
    src = src.replace(/\\(?:textrm|text)\{([^{}]+)\}/g, '$1');
    // 将换行转换为 <br/>
    src = src.replace(/\n/g, '<br/>');

    // 4. 还原并渲染数学公式
    mathTokens.forEach(({ id, content, display }) => {
      const rendered = renderMathSource(content, display);
      src = src.replace(id, rendered);
    });

    return src;
  }

  // 复制代码块
  window.copyCodeToClipboard = function(btn) {
    const codeBlock = btn.closest('.code-box')?.querySelector('code');
    if (!codeBlock) return;
    const text = codeBlock.innerText;
    navigator.clipboard.writeText(text).then(() => {
      const orig = btn.innerText;
      btn.innerText = '✅ 已复制';
      setTimeout(() => { btn.innerText = orig; }, 2000);
    });
  };

  function formatInlineText(text) {
    if (!text) return '';
    let res = escapeHtml(text);
    // 允许表格与正文中的 <br> / <br/> 安全换行，并将 <tt> / \texttt 等转为行内代码
    res = res.replace(/&lt;br\s*\/?&gt;/gi, '<br/>');
    res = res.replace(/&lt;tt&gt;([\s\S]*?)&lt;\/tt&gt;/gi, '<code class="inline-code">$1</code>');
    res = res.replace(/\\texttt\{([^{}]+)\}/g, '<code class="inline-code">$1</code>');
    res = res.replace(/\\(?:emph|textit)\{([^{}]+)\}/g, '<em>$1</em>');
    res = res.replace(/\\textbf\{([^{}]+)\}/g, '<strong>$1</strong>');
    // 加粗 **text** 或 __text__ (使用单词边界，避免误匹配标识符)
    res = res.replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>');
    res = res.replace(/\b__(.+?)__\b/g, '<strong>$1</strong>');
    // 删除线 ~~text~~
    res = res.replace(/~~(.+?)~~/g, '<del>$1</del>');
    // 斜体 *text* 或 _text_
    res = res.replace(/(?<!\*)\*([^\*\n]+?)\*(?!\*)/g, '<em>$1</em>');
    res = res.replace(/\b_([^_]+?)_\b/g, '<em>$1</em>');
    // Markdown 链接 [text](url)，支持 DOI 等 URL 内含成对括号（如 jhep07(2024)063）
    res = res.replace(/\[([^\]]+)\]\((https?:\/\/(?:[^\s()]+|\([^\s()]*\))+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer" class="academic-link">$1</a>');
    return res;
  }

  // 行内代码与嵌入数学公式的智能渲染器 (解决标签中包裹公式反斜杠未渲染问题)
  function renderInlineCode(rawCode) {
    if (!rawCode) return '';
    let code = String(rawCode).replace(/\\\\([a-zA-Z()\[\]{}])/g, '\\$1').replace(/\\([-_])/g, '$1').trim();

    // 1. 显式定界符包裹的纯公式: `\[\mathbb{C}P^{N-1}\]`, `\(\theta\)`, `$\theta$`
    if (/^\\\[([\s\S]*?)\\\]$/.test(code)) {
      const math = code.slice(2, -2).trim();
      return `<code class="inline-code inline-code-math">${renderMathSource(math, false)}</code>`;
    }
    if (/^\\\(([\s\S]*?)\\\)$/.test(code)) {
      const math = code.slice(2, -2).trim();
      return `<code class="inline-code inline-code-math">${renderMathSource(math, false)}</code>`;
    }
    if (/^\$([^\$\n]+)\$$/.test(code)) {
      const math = code.slice(1, -1).trim();
      return `<code class="inline-code inline-code-math">${renderMathSource(math, false)}</code>`;
    }

    // 2. 内部嵌套行内公式: 如 `\(\theta\)-vacua` 或 `$\theta$-vacua`
    if (/(\\\([\s\S]*?\\\)|(?<!\\)\$[^\$\n]+?\$)/.test(code)) {
      let rendered = code.replace(/\\\(([\s\S]*?)\\\)/g, (m, f) => renderMathSource(f.trim(), false));
      rendered = rendered.replace(/(?<!\\)\$([^\$\n]+?)\$/g, (m, f) => renderMathSource(f.trim(), false));
      return `<code class="inline-code">${rendered}</code>`;
    }

    // 3. 裸 LaTeX 公式或带后缀 (如 `\theta-vacua`, `\mathbb{C}P^{N-1}`)
    if (/^\\([a-zA-Z]+)/.test(code) && (code.includes('^') || code.includes('_') || code.includes('{') || /^\\[a-zA-Z]+$/.test(code) || /^\\[a-zA-Z]+-/.test(code))) {
      const mHyphen = code.match(/^(\\[a-zA-Z]+)(-[a-zA-Z0-9_\-]+)$/);
      if (mHyphen) {
        return `<code class="inline-code">${renderMathSource(mHyphen[1], false)}${escapeHtml(mHyphen[2])}</code>`;
      }
      return `<code class="inline-code inline-code-math">${renderMathSource(code, false)}</code>`;
    }

    return `<code class="inline-code">${escapeHtml(code)}</code>`;
  }

  function formatMarkdown(text) {
    if (!text) return '';
    let src = String(text);

    // 1. 提取多行代码块 ```lang ... ```
    const codeBlocks = [];
    src = src.replace(/```([a-zA-Z0-9_\-]*)\s*([\s\S]*?)```/g, (match, lang, code) => {
      const lowerLang = (lang || '').toLowerCase().trim();
      const rawCode = code.replace(/^\n+|\n+$/g, '');

      // Mermaid 顶会论文级机制与方法架构图
      if (lowerLang === 'mermaid') {
        const id = `@@CODEBLOCK_${codeBlocks.length}@@`;
        codeBlocks.push(`
          <div class="mermaid-diagram-card">
            <div class="figure-card-header">
              <span class="fig-title">FIGURE · 机制与方法架构示意</span>
              <div style="display:flex;align-items:center;gap:6px;">
                <button class="btn-fig-zoom" onclick="zoomAcademicDiagram(this)" title="放大查看架构图">🔍 放大查看</button>
                <button class="btn-fig-export" onclick="exportAcademicDiagram(this)" title="导出高清矢量图 (SVG)">🖼️ 导出矢量图</button>
              </div>
            </div>
            <div class="mermaid-flowchart mermaid" data-raw-code="${escapeHtml(rawCode)}"><pre class="mermaid-raw-fallback">${escapeHtml(rawCode)}</pre></div>
          </div>
        `);
        return id;
      }

      // 学术数据可视化图表 (支持 chart, chartjs, echarts, echart)
      if (['chart', 'chartjs', 'echart', 'echarts', 'graph'].includes(lowerLang)) {
        const chartId = 'academic-chart-' + Math.random().toString(36).substring(2, 9);
        const id = `@@CODEBLOCK_${codeBlocks.length}@@`;
        codeBlocks.push(`
          <div class="academic-chart-box" id="${chartId}-box">
            <div class="chart-box-header">
              <span class="chart-tag">📊 学术数据可视化图表</span>
              <div class="chart-actions">
                <button class="btn-chart-action" onclick="zoomAcademicChart('${chartId}')" title="放大查看图表">🔍 放大</button>
                <button class="btn-chart-action" onclick="exportAcademicChart('${chartId}')" title="导出图表为高清 PNG">🖼️ 导出图片</button>
                <button class="btn-chart-action" onclick="toggleAcademicChartData('${chartId}')" title="查看/隐藏原始配置数据">📋 原始数据</button>
              </div>
            </div>
            <div class="chart-canvas-container">
              <canvas id="${chartId}" class="academic-chart-canvas"></canvas>
            </div>
            <div class="chart-raw-json-panel" id="${chartId}-json" style="display: none;">
              <pre class="chart-raw-json-code"><code>${escapeHtml(rawCode)}</code></pre>
            </div>
          </div>
        `);
        return id;
      }

      // text / plaintext / pseudocode 等非可执行代码：去掉代码框壳，渲染为格式化正文段落
      if (['text', 'plaintext', 'pseudocode', 'algorithm', 'txt', ''].includes(lowerLang)) {
        const id = `@@CODEBLOCK_${codeBlocks.length}@@`;
        const lines = rawCode.split('\n').map(l => escapeHtml(l)).join('<br/>');
        codeBlocks.push(`<div class="text-block-unwrapped">${lines}</div>`);
        return id;
      }

      const id = `@@CODEBLOCK_${codeBlocks.length}@@`;
      const displayLang = (lang || 'code').toUpperCase();
      const escaped = escapeHtml(rawCode);
      codeBlocks.push(`
        <div class="code-box">
          <div class="code-box-header">
            <span class="code-lang-tag">${escapeHtml(displayLang)}</span>
            <button class="btn-copy-code" onclick="copyCodeToClipboard(this)">📋 复制代码</button>
          </div>
          <pre><code class="language-${escapeHtml(lang || 'text')}">${escaped}</code></pre>
        </div>
      `);
      return id;
    });

    // 2. 提取行内代码 `code` (支持行内代码内嵌数学公式与特殊符号自适应渲染)
    const inlineCodes = [];
    src = src.replace(/`([^`\n]+)`/g, (match, code) => {
      const id = `@@INLINECODE_${inlineCodes.length}@@`;
      inlineCodes.push(renderInlineCode(code));
      return id;
    });

    // 3. 提取数学公式 $$...$$, \\[...\\] 与 $...$, \\(...\\) (采用无冲突占位符，杜绝被加粗/斜体语法破坏)
    const mathBlocks = [];
    // Display Math
    src = src.replace(/(\$\$[\s\S]*?\$\$|\\\[[\s\S]*?\\\])/g, (match) => {
      const id = `@@MATHBLOCK_${mathBlocks.length}@@`;
      let content = match;
      if (content.startsWith('$$') && content.endsWith('$$')) {
        content = content.slice(2, -2);
      } else if (content.startsWith('\\[') && content.endsWith('\\]')) {
        content = content.slice(2, -2);
      }
      mathBlocks.push(`<div class="math-display-wrap">${renderMathSource(content, true)}</div>`);
      return id;
    });

    // Inline Math
    src = src.replace(/((?<!\\)\$([^\$\n]+?)(?<!\\)\$|\\\(([\s\S]*?)\\\))/g, (match, full, dollarContent, parenContent) => {
      const id = `@@MATHBLOCK_${mathBlocks.length}@@`;
      const content = dollarContent !== undefined ? dollarContent : parenContent;
      mathBlocks.push(renderMathSource(content, false));
      return id;
    });

    // 仅在代码块与数学公式已被安全隔离提取后，再将非公式文本中字面量换行符转换（排除了反斜杠后跟英文字母的 LaTeX 指令）
    src = src.replace(/\\n(?![a-zA-Z])/g, '\n');

    // 合并跨行折断的 Markdown 链接 [title\n...](url)，避免参考文献标题含换行时链接失效
    src = src.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, (m, linkText, linkUrl) => `[${linkText.replace(/\s*\n\s*/g, ' ')}](${linkUrl})`);

    // 4. 解析表格与行级 Markdown
    const lines = src.split('\n');
    const htmlLines = [];
    let inList = false;
    let listType = 'ul';

    const isTableRow = (line) => line.includes('|') && line.trim().length > 1;
    const isSeparatorRow = (line) => /^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*$/.test(line);
    const cells = (line) => line.trim().replace(/^\|/, '').replace(/\|$/, '').split('|').map((cell) => cell.trim());

    for (let i = 0; i < lines.length; i++) {
      const rawLine = lines[i];
      const trimmed = rawLine.trim();

      // 表格处理
      if (i + 1 < lines.length && isTableRow(rawLine) && isSeparatorRow(lines[i + 1])) {
        if (inList) { htmlLines.push(`</${listType}>`); inList = false; }
        const headers = cells(rawLine);
        const rows = [];
        i += 2;
        while (i < lines.length && isTableRow(lines[i]) && !isSeparatorRow(lines[i])) {
          rows.push(cells(lines[i]));
          i += 1;
        }
        i -= 1;
        const thHtml = headers.map(h => `<th>${formatInlineText(h)}</th>`).join('');
        const trHtml = rows.map(r => `<tr>${headers.map((_, idx) => `<td>${formatInlineText(r[idx] || '')}</td>`).join('')}</tr>`).join('');
        htmlLines.push(`<div class="rich-table-wrap"><table class="rich-table"><thead><tr>${thHtml}</tr></thead><tbody>${trHtml}</tbody></table></div>`);
        continue;
      }

      // 空行
      if (!trimmed) {
        if (inList) { htmlLines.push(`</${listType}>`); inList = false; }
        continue;
      }

      // 分隔线 (---, ***, ___)
      if (/^(\-{3,}|\*{3,}|_{3,})$/.test(trimmed)) {
        if (inList) { htmlLines.push(`</${listType}>`); inList = false; }
        htmlLines.push('<hr class="academic-hr"/>');
        continue;
      }

      // 标题 (支持 h1 ~ h6 全层级)
      if (trimmed.startsWith('###### ')) {
        if (inList) { htmlLines.push(`</${listType}>`); inList = false; }
        htmlLines.push(`<h6>${formatInlineText(trimmed.slice(7))}</h6>`);
        continue;
      }
      if (trimmed.startsWith('##### ')) {
        if (inList) { htmlLines.push(`</${listType}>`); inList = false; }
        htmlLines.push(`<h5>${formatInlineText(trimmed.slice(6))}</h5>`);
        continue;
      }
      if (trimmed.startsWith('#### ')) {
        if (inList) { htmlLines.push(`</${listType}>`); inList = false; }
        htmlLines.push(`<h4>${formatInlineText(trimmed.slice(5))}</h4>`);
        continue;
      }
      if (trimmed.startsWith('### ')) {
        if (inList) { htmlLines.push(`</${listType}>`); inList = false; }
        htmlLines.push(`<h3>${formatInlineText(trimmed.slice(4))}</h3>`);
        continue;
      }
      if (trimmed.startsWith('## ')) {
        if (inList) { htmlLines.push(`</${listType}>`); inList = false; }
        htmlLines.push(`<h2>${formatInlineText(trimmed.slice(3))}</h2>`);
        continue;
      }
      if (trimmed.startsWith('# ')) {
        if (inList) { htmlLines.push(`</${listType}>`); inList = false; }
        htmlLines.push(`<h1>${formatInlineText(trimmed.slice(2))}</h1>`);
        continue;
      }

      // 引用块
      if (trimmed.startsWith('> ')) {
        if (inList) { htmlLines.push(`</${listType}>`); inList = false; }
        htmlLines.push(`<blockquote>${formatInlineText(trimmed.slice(2))}</blockquote>`);
        continue;
      }

      // 任务列表 / 复选框 (- [ ] / - [x])
      const taskMatch = trimmed.match(/^[-*]\s+\[([ xX])\]\s+(.*)$/);
      if (taskMatch) {
        if (!inList || listType !== 'ul') {
          if (inList) htmlLines.push(`</${listType}>`);
          htmlLines.push('<ul class="task-list">');
          inList = true;
          listType = 'ul';
        }
        const isChecked = taskMatch[1].toLowerCase() === 'x';
        htmlLines.push(`<li class="task-list-item"><input type="checkbox" ${isChecked ? 'checked' : ''} disabled /> ${formatInlineText(taskMatch[2])}</li>`);
        continue;
      }

      // 无序列表 (- or *)
      const bulletMatch = trimmed.match(/^[-*]\s+(.*)$/);
      if (bulletMatch) {
        if (!inList || listType !== 'ul') {
          if (inList) htmlLines.push(`</${listType}>`);
          htmlLines.push('<ul>');
          inList = true;
          listType = 'ul';
        }
        htmlLines.push(`<li>${formatInlineText(bulletMatch[1])}</li>`);
        continue;
      }

      // 有序列表 (1. 2.)
      const numMatch = trimmed.match(/^(\d+)\.\s+(.*)$/);
      if (numMatch) {
        if (!inList || listType !== 'ol') {
          if (inList) htmlLines.push(`</${listType}>`);
          htmlLines.push('<ol>');
          inList = true;
          listType = 'ol';
        }
        htmlLines.push(`<li>${formatInlineText(numMatch[2])}</li>`);
        continue;
      }

      // 普通段落
      if (inList) { htmlLines.push(`</${listType}>`); inList = false; }
      htmlLines.push(`<p>${formatInlineText(trimmed)}</p>`);
    }

    if (inList) { htmlLines.push(`</${listType}>`); inList = false; }

    let result = htmlLines.join('\n');

    // 5. 还原占位符 (杜绝段落包裹污染，兼容历史旧格式)
    mathBlocks.forEach((mb, idx) => {
      result = result.replace(`<p>@@MATHBLOCK_${idx}@@</p>`, () => mb);
      result = result.replace(`@@MATHBLOCK_${idx}@@`, () => mb);
      result = result.replace(`<p>__MATH_BLOCK_${idx}__</p>`, () => mb);
      result = result.replace(`__MATH_BLOCK_${idx}__`, () => mb);
    });
    inlineCodes.forEach((ic, idx) => {
      result = result.replace(`@@INLINECODE_${idx}@@`, () => ic);
      result = result.replace(`__INLINE_CODE_${idx}__`, () => ic);
    });
    codeBlocks.forEach((cb, idx) => {
      result = result.replace(`<p>@@CODEBLOCK_${idx}@@</p>`, () => cb);
      result = result.replace(`@@CODEBLOCK_${idx}@@`, () => cb);
      result = result.replace(`<p>__CODE_BLOCK_${idx}__</p>`, () => cb);
      result = result.replace(`__CODE_BLOCK_${idx}__`, () => cb);
    });

    return result;
  }

  // 暴露问答窗口成熟的 Markdown 与数学公式渲染引擎供全局组件 (如天工雷达论文全文翻译) 统一调用
  window.formatMarkdown = formatMarkdown;
  window.renderMathSource = renderMathSource;
  window.formatInlineText = formatInlineText;

  const ACADEMIC_PALETTE = {
    backgrounds: [
      'rgba(24, 76, 67, 0.78)',    // 松柏墨绿
      'rgba(44, 74, 111, 0.78)',   // 黛蓝
      'rgba(184, 134, 11, 0.78)',  // 琥珀金
      'rgba(194, 79, 77, 0.78)',   // 胭红
      'rgba(107, 82, 128, 0.78)',  // 黛紫
      'rgba(45, 133, 117, 0.78)',  // 苍绿
      'rgba(202, 138, 4, 0.78)'    // 赭石
    ],
    borders: [
      '#184c43',
      '#2c4a6f',
      '#b8860b',
      '#c24f4d',
      '#6b5280',
      '#2d8575',
      '#ca8a04'
    ]
  };

  window.exportAcademicChart = function(chartId) {
    const canvas = document.getElementById(chartId);
    if (!canvas) return;
    try {
      const link = document.createElement('a');
      link.download = `academic_chart_${chartId}_${Date.now()}.png`;
      link.href = canvas.toDataURL('image/png', 1.0);
      link.click();
    } catch (e) {
      console.warn('Export chart failed:', e);
    }
  };

  window.toggleAcademicChartData = function(chartId) {
    const panel = document.getElementById(`${chartId}-json`);
    if (!panel) return;
    const isHidden = panel.style.display === 'none';
    panel.style.display = isHidden ? 'block' : 'none';
  };

  window.zoomAcademicDiagram = function(btnOrEl) {
    const card = btnOrEl.closest('.mermaid-diagram-card');
    if (!card) return;
    const svg = card.querySelector('svg');
    if (!svg) {
      alert('流程图尚未渲染完成或当前为源码回退状态，无法放大矢量图。');
      return;
    }
    try {
      if (typeof window.openSvgModal === 'function') {
        window.openSvgModal(svg, 'FIGURE · 机制与方法架构图（放大查看）');
      }
    } catch (e) {
      console.warn('Zoom diagram failed:', e);
    }
  };

  window.zoomAcademicChart = function(chartId) {
    const canvas = document.getElementById(chartId);
    if (!canvas) return;
    try {
      const dataUrl = canvas.toDataURL('image/png', 1.0);
      if (typeof window.openImageModal === 'function') {
        window.openImageModal(dataUrl, '学术数据可视化图表（放大查看）');
      }
    } catch (e) {
      console.warn('Zoom chart failed:', e);
    }
  };

  window.exportAcademicDiagram = function(btn) {
    const card = btn.closest('.mermaid-diagram-card');
    if (!card) return;
    const svg = card.querySelector('svg');
    if (!svg) return;
    try {
      const svgData = new XMLSerializer().serializeToString(svg);
      const blob = new Blob([svgData], { type: 'image/svg+xml;charset=utf-8' });
      const url = URL.createObjectURL(blob);
      const link = document.createElement('a');
      link.download = `academic_figure_${Date.now()}.svg`;
      link.href = url;
      link.click();
      URL.revokeObjectURL(url);
    } catch (e) {
      console.warn('Export figure failed:', e);
    }
  };

  let _mermaidLoadRetryBound = false;
  async function renderMermaidBlocks(container) {
    if (!container) return;
    if (!window.mermaid) {
      if (!_mermaidLoadRetryBound) {
        _mermaidLoadRetryBound = true;
        window.addEventListener('load', () => {
          if (window.mermaid) renderMermaidBlocks(document);
        });
      }
      let waited = 0;
      while (!window.mermaid && waited < 12000) {
        await new Promise(r => setTimeout(r, 150));
        waited += 150;
      }
    }
    if (!window.mermaid) return;

    const nodes = Array.from(container.querySelectorAll('.mermaid-flowchart:not([data-processed="true"])'));
    if (!nodes.length) return;

    try {
      window.mermaid.initialize({
        startOnLoad: false,
        securityLevel: 'strict',
        theme: 'base',
        flowchart: {
          htmlLabels: true,
          curve: 'basis',
          nodeSpacing: 50,
          rankSpacing: 65,
          padding: 18
        },
        themeVariables: {
          fontFamily: '-apple-system, BlinkMacSystemFont, "PingFang SC", "Noto Sans SC", "Segoe UI", Roboto, sans-serif',
          fontSize: '12.5px',
          primaryColor: '#ffffff',
          primaryBorderColor: '#94a3b8',
          primaryTextColor: '#0f172a',
          lineColor: '#64748b',
          secondaryColor: '#f8fafc',
          secondaryBorderColor: '#cbd5e1',
          secondaryTextColor: '#334155',
          tertiaryColor: '#ffffff',
          tertiaryBorderColor: '#cbd5e1',
          tertiaryTextColor: '#475569',
          clusterBkg: '#f8fafc',
          clusterBorder: '#cbd5e1',
          edgeLabelBackground: '#ffffff',
          titleColor: '#0f172a'
        }
      });
      for (const node of nodes) {
        node.setAttribute('data-processed', 'true');
        const originalRawCode = (node.getAttribute('data-raw-code') || node.textContent || '').trim();
        try {
          const id = 'mermaid-' + Math.random().toString(36).substring(2, 9);
          let rawCode = originalRawCode;
          // 若未包含显式指令，注入高层间距配置，确保连线标签有充裕纵向呼吸空间 (rankSpacing 85px)
          if (!rawCode.includes('%%{init') && !rawCode.startsWith('---')) {
            rawCode = `%%{init: {'flowchart': {'rankSpacing': 85, 'nodeSpacing': 50, 'curve': 'basis'}}}%%\n` + rawCode;
          }
          let svgResult;
          try {
            svgResult = await window.mermaid.render(id, rawCode);
          } catch (firstErr) {
            // 回退一次：去掉注入的 %%{init:...}%% 指令直接渲染原始 Mermaid 文本
            const fallbackId = 'mermaid-' + Math.random().toString(36).substring(2, 9);
            svgResult = await window.mermaid.render(fallbackId, originalRawCode);
          }
          node.innerHTML = svgResult.svg;

          // 🌟 核心修复：SVG 依靠 DOM 顺序决定视觉层叠优先级 (后渲染覆盖先渲染)
          // Mermaid 默认先渲染 .edgeLabels，后渲染 .nodes，导致当连线紧凑时 Node 的白色方块遮挡连线文字下半部分！
          // 将 .edgeLabels 移动至 SVG 根节点的最末尾，确保连线标签卡片永远浮于最高层，绝不被下游方块裁剪或遮盖！
          const svgEl = node.querySelector('svg');
          if (svgEl) {
            const edgeLabels = svgEl.querySelector('.edgeLabels');
            if (edgeLabels && edgeLabels.parentNode) {
              edgeLabels.parentNode.appendChild(edgeLabels);
            }
          }
        } catch (err) {
          console.warn('Mermaid single node render error:', err);
          node.innerHTML = `<pre class="mermaid-raw-fallback">${escapeHtml(originalRawCode)}</pre>`;
        }
      }
    } catch (error) {
      console.warn('Mermaid flowchart rendering skipped:', error);
    }
  }

  async function renderChartBlocks(container) {
    if (!container) return;
    if (!window.Chart) {
      let waited = 0;
      while (!window.Chart && waited < 3000) {
        await new Promise(r => setTimeout(r, 100));
        waited += 100;
      }
    }
    if (!window.Chart) return;

    const boxes = Array.from(container.querySelectorAll('.academic-chart-box:not([data-processed="true"])'));
    if (!boxes.length) return;

    boxes.forEach(box => {
      box.setAttribute('data-processed', 'true');
      const canvas = box.querySelector('canvas.academic-chart-canvas');
      const rawPre = box.querySelector('.chart-raw-json-code code') || box.querySelector('.chart-raw-json-code');
      if (!canvas || !rawPre) return;

      try {
        let rawText = rawPre.textContent.trim();
        rawText = rawText.replace(/^```[a-zA-Z]*\n?/, '').replace(/\n?```$/, '').trim();
        let config = JSON.parse(rawText);

        if (!config || typeof config !== 'object') return;
        if (!config.type) config.type = 'bar';
        if (!config.data) config.data = {};
        if (!config.options) config.options = {};

        // 智能为 datasets 补充雅致的学术配色
        if (Array.isArray(config.data.datasets)) {
          config.data.datasets.forEach((ds, idx) => {
            if (!ds.backgroundColor) {
              if (['pie', 'doughnut', 'polarArea'].includes(config.type)) {
                ds.backgroundColor = ACADEMIC_PALETTE.backgrounds;
                ds.borderColor = ACADEMIC_PALETTE.borders;
                ds.borderWidth = 1;
              } else {
                const bg = ACADEMIC_PALETTE.backgrounds[idx % ACADEMIC_PALETTE.backgrounds.length];
                const border = ACADEMIC_PALETTE.borders[idx % ACADEMIC_PALETTE.borders.length];
                ds.backgroundColor = bg;
                ds.borderColor = border;
                ds.borderWidth = 1.5;
              }
            }
          });
        }

        config.options.responsive = true;
        config.options.maintainAspectRatio = false;

        new window.Chart(canvas.getContext('2d'), config);
      } catch (e) {
        console.warn('Academic chart parsing/rendering error:', e);
        const panel = box.querySelector('.chart-raw-json-panel');
        if (panel) panel.style.display = 'block';
      }
    });
  }

  function renderLatexEquations(domElement) {
    // 实时由 formatMarkdown 完成 KaTeX 渲染
  }

  async function loadSystemConfig() {
    try {
      const resp = await fetch('/api/config');
      if (resp.ok) {
        const cfg = await resp.json();
        const pill = document.getElementById('pill-model-name');
        if (pill && cfg.model_name) {
          pill.innerHTML = `<span class="dot gold"></span> ${escapeHtml(cfg.model_name)}`;
          pill.title = `当前驱动大模型: ${cfg.model_name}`;
        }
      }
    } catch (_) {
      // 降级使用通用文案，无需报错
    }
  }

  // 初始化
  loadSystemConfig();
  loadSessions(true);
  loadDocumentList();
  connectVoiceWebSocket();
});
