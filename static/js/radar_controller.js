/**
 * 云海星津 · 天工雷达 (TianGong Academic Radar Engine)
 * 东方文人雅致云山纸墨交互系统
 * 特性:
 * 1. 严格多学科隔离 (彻底修复 arXivDaily 子学科穿透 Bug);
 * 2. 万象星图子学科水墨分布画卷动态渲染;
 * 3. 闭环联动: 一键藏之石渠 (入本地向量库) + 兰台问道 (召羽若研讨).
 */

const RADAR_DISCIPLINES = [
  { key: "ALL", name_zh: "全部前沿", code: "ALL", icon: "🌐" },
  { key: "CS", name_zh: "计算机科学", code: "CS", icon: "💻" },
  { key: "PHYSICS", name_zh: "物理学", code: "PHYS", icon: "🌌" },
  { key: "MATH", name_zh: "数学", code: "MATH", icon: "📐" },
  { key: "Q-BIO", name_zh: "定量生物", code: "Q-BIO", icon: "🧬" },
  { key: "EESS", name_zh: "电气工程", code: "EESS", icon: "⚡" },
  { key: "STAT", name_zh: "统计学", code: "STAT", icon: "📊" },
  { key: "Q-FIN", name_zh: "定量金融", code: "Q-FIN", icon: "📈" },
  { key: "ECON", name_zh: "经济学", code: "ECON", icon: "💰" },
];

class TianGongRadarController {
  constructor() {
    this.taxonomy = null;
    this.currentMajor = "ALL";
    this.selectedSubCategories = [];
    this.currentPage = 1;
    this.pageSize = 25;
    this.currentQuery = "";
    this.searchIn = "all";
    this.sortBy = "submittedDate";
    this.radarOpened = false;
    this.radarHasLoaded = false;

    this.initElements();
    this.bindEvents();
    this.loadTaxonomy();
  }

  initElements() {
    // 顶层 Tab
    this.tabDialogue = document.getElementById("tab-nav-dialogue");
    this.tabRadar = document.getElementById("tab-nav-radar");
    this.mainLayoutDialogue = document.getElementById("main-layout");
    this.mainLayoutRadar = document.getElementById("radar-layout");

    // 顶级学科导航条与子学科全览按钮
    this.topMajorNavBar = document.getElementById("radar-major-nav-bar");
    this.btnDistAll = document.getElementById("btn-dist-all");

    // 雷达控制组件
    this.subTreeContainer = document.getElementById("radar-sub-tree");
    this.btnClearSub = document.getElementById("btn-radar-clear-sub");
    this.inputQuery = document.getElementById("radar-input-query");
    this.btnSearch = document.getElementById("btn-radar-search");
    this.selectSearchIn = document.getElementById("radar-search-in");
    this.selectPageSize = document.getElementById("radar-page-size");
    this.autoIngestCheckbox = document.getElementById("radar-auto-ingest");
    this.radioSorts = document.getElementsByName("radar-sort");
    this.radioBrowseScopes = document.getElementsByName("radar-browse-scope");
    this.browseScope = "latest";

    // 状态与分布容器
    this.activeMajorLabel = document.getElementById("radar-active-major-label");
    this.statusText = document.getElementById("radar-status-text");
    this.exprPill = document.getElementById("radar-expr-pill");
    this.distBarsContainer = document.getElementById("dist-bars-container");
    this.paperListContainer = document.getElementById("radar-paper-list");

    // 分页
    this.btnPrev = document.getElementById("btn-radar-prev");
    this.btnNext = document.getElementById("btn-radar-next");
    this.pageIndicator = document.getElementById("radar-page-indicator");
  }

  bindEvents() {
    // 视图切换
    if (this.tabDialogue && this.tabRadar) {
      this.tabDialogue.addEventListener("click", () => this.switchView("dialogue"));
      this.tabRadar.addEventListener("click", () => this.switchView("radar"));
    }

    // 检索按钮与回车
    if (this.btnSearch) {
      this.btnSearch.addEventListener("click", () => {
        this.currentPage = 1;
        this.doSearch();
      });
    }

    if (this.inputQuery) {
      this.inputQuery.addEventListener("keydown", (e) => {
        if (e.key === "Enter") {
          this.currentPage = 1;
          this.doSearch();
        }
      });
    }

    // 排序单选
    if (this.radioSorts) {
      this.radioSorts.forEach((r) => {
        r.addEventListener("change", (e) => {
          this.sortBy = e.target.value;
          this.currentPage = 1;
          this.doSearch();
        });
      });
    }

    // 收录范围单选（本期新发 / 全部历史）
    if (this.radioBrowseScopes) {
      this.radioBrowseScopes.forEach((r) => {
        r.addEventListener("change", (e) => {
          this.browseScope = e.target.value || "latest";
          this.currentPage = 1;
          this.doSearch();
        });
      });
    }

    // 检索范围
    if (this.selectSearchIn) {
      this.selectSearchIn.addEventListener("change", (e) => {
        this.searchIn = e.target.value;
      });
    }

    // 每卷容量变更 (15 / 25 / 50 篇)
    if (this.selectPageSize) {
      this.selectPageSize.addEventListener("change", (e) => {
        this.pageSize = parseInt(e.target.value, 10) || 25;
        this.currentPage = 1;
        this.doSearch();
      });
    }

    // 研讨联动自动纳卷入阁持久化偏好
    if (this.autoIngestCheckbox) {
      const saved = window.YunshanShared.preferences.get("radar_auto_ingest", null, ["radar_auto_ingest_enabled"]);
      if (saved !== null) {
        this.autoIngestCheckbox.checked = (saved === "true");
      }
      this.autoIngestCheckbox.addEventListener("change", (e) => {
        window.YunshanShared.preferences.set("radar_auto_ingest", e.target.checked ? "true" : "false");
      });
    }

    // 清空细选 / 还原全览
    if (this.btnClearSub) {
      this.btnClearSub.addEventListener("click", () => {
        this.selectedSubCategories = [];
        this.renderSubTree();
        this.currentPage = 1;
        this.doSearch();
      });
    }

    if (this.btnDistAll) {
      this.btnDistAll.addEventListener("click", () => {
        this.selectedSubCategories = [];
        this.renderSubTree();
        this.currentPage = 1;
        this.doSearch();
      });
    }

    // 分页控制
    if (this.btnPrev) {
      this.btnPrev.addEventListener("click", () => {
        if (this.currentPage > 1) {
          this.currentPage -= 1;
          this.doSearch();
        }
      });
    }

    if (this.btnNext) {
      this.btnNext.addEventListener("click", () => {
        this.currentPage += 1;
        this.doSearch();
      });
    }
  }

  switchView(mode) {
    const tabLibrary = document.getElementById("tab-nav-library");
    const layoutLibrary = document.getElementById("library-layout");
    if (tabLibrary) tabLibrary.classList.remove("active");
    if (layoutLibrary) layoutLibrary.style.display = "none";
    if (mode === "radar") {
      this.radarOpened = true;
      this.tabDialogue.classList.remove("active");
      this.tabRadar.classList.add("active");
      this.mainLayoutDialogue.style.display = "none";
      this.mainLayoutRadar.style.display = "grid";
      this.loadInitialRadarIfReady();
    } else {
      this.tabRadar.classList.remove("active");
      this.tabDialogue.classList.add("active");
      this.mainLayoutRadar.style.display = "none";
      this.mainLayoutDialogue.style.display = "grid";
    }
  }

  async loadTaxonomy() {
    try {
      const resp = await fetch("/api/radar/taxonomy");
      const data = await resp.json();
      this.taxonomy = data.taxonomy;
      this.renderTopMajorNavBar();
      this.renderSubTree();
      this.loadInitialRadarIfReady();
    } catch (err) {
      console.error("加载学科分类典籍失败:", err);
    }
  }

  loadInitialRadarIfReady() {
    if (this.radarOpened && this.taxonomy && !this.radarHasLoaded) {
      this.radarHasLoaded = true;
      this.doSearch(true);
    }
  }

  renderTopMajorNavBar() {
    if (!this.topMajorNavBar) return;
    this.topMajorNavBar.innerHTML = "";

    RADAR_DISCIPLINES.forEach((item) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `radar-major-tab-btn ${item.key === this.currentMajor ? "active" : ""}`;
      btn.innerHTML = `
        <span class="tab-icon">${item.icon}</span>
        <span class="tab-title">${item.name_zh}</span>
        <span class="tab-code">${item.code}</span>
      `;
      btn.addEventListener("click", () => {
        this.switchMajor(item.key);
      });
      this.topMajorNavBar.appendChild(btn);
    });
  }

  switchMajor(majorKey) {
    this.currentMajor = majorKey;
    this.selectedSubCategories = [];
    this.currentPage = 1;
    this.renderTopMajorNavBar();
    this.renderSubTree();
    this.doSearch();
  }

  renderSubTree() {
    if (!this.subTreeContainer) return;

    if (this.currentMajor === "ALL") {
      if (this.activeMajorLabel) {
        this.activeMajorLabel.innerHTML = `<span>🌐</span> <span>全部前沿 · 跨领域综合学术</span>`;
      }
      this.subTreeContainer.innerHTML = `
        <div class="empty-hint" style="padding:16px 8px;text-align:center;font-size:0.76rem;line-height:1.6;color:var(--color-ink-muted);">
          🌐 当前处于全学科综合前沿模式。<br>
          点击上方学科标签（如计算机科学、物理学、数学等）可立刻展开细分子学科。
        </div>
      `;
      return;
    }

    const item = RADAR_DISCIPLINES.find((d) => d.key === this.currentMajor);
    const majorInfo = this.taxonomy ? this.taxonomy[this.currentMajor] : null;
    const displayName = item ? item.name_zh : (majorInfo ? majorInfo.name_zh : this.currentMajor);
    const displayIcon = item ? item.icon : (majorInfo ? majorInfo.icon : "📜");

    if (this.activeMajorLabel) {
      this.activeMajorLabel.innerHTML = `<span>${displayIcon}</span> <span>${displayName} · ${this.currentMajor}</span>`;
    }

    this.subTreeContainer.innerHTML = "";
    if (!majorInfo) return;
    const groups = majorInfo.groups || {};

    Object.entries(groups).forEach(([groupKey, groupInfo]) => {
      const groupBlock = document.createElement("div");
      groupBlock.className = "sub-group-block";

      const title = document.createElement("div");
      title.className = "sub-group-title";
      title.textContent = `🎋 ${groupInfo.name_zh} (${groupInfo.arxiv_prefix})`;
      groupBlock.appendChild(title);

      const subCats = groupInfo.subcategories || {};
      Object.entries(subCats).forEach(([subCode, meta]) => {
        const label = document.createElement("label");
        label.className = "sub-item-checkbox";

        const chk = document.createElement("input");
        chk.type = "checkbox";
        chk.value = subCode;
        chk.checked = this.selectedSubCategories.includes(subCode);

        chk.addEventListener("change", (e) => {
          if (e.target.checked) {
            if (!this.selectedSubCategories.includes(subCode)) {
              this.selectedSubCategories.push(subCode);
            }
          } else {
            this.selectedSubCategories = this.selectedSubCategories.filter((c) => c !== subCode);
          }
          this.currentPage = 1;
          this.doSearch();
        });

        label.appendChild(chk);
        const txt = document.createElement("span");
        txt.innerHTML = `<strong>${subCode}</strong> · ${meta.name_zh}`;
        label.appendChild(txt);

        groupBlock.appendChild(label);
      });

      this.subTreeContainer.appendChild(groupBlock);
    });
  }

  doSearch(immediate = false) {
    if (this._searchDebounceTimer) {
      clearTimeout(this._searchDebounceTimer);
      this._searchDebounceTimer = null;
    }
    if (immediate) {
      this._executeSearch();
    } else {
      this._searchDebounceTimer = setTimeout(() => {
        this._executeSearch();
      }, 250);
    }
  }

  async _executeSearch() {
    this.currentQuery = this.inputQuery ? this.inputQuery.value.trim() : "";
    this.searchSeq = (this.searchSeq || 0) + 1;
    const reqSeq = this.searchSeq;

    // 1. 立即更新当前检索表达式预览，防止显示旧学科的标签（如 Q-FIN 残留在 ECON 视图中）
    if (this.exprPill) {
      if (this.selectedSubCategories.length > 0) {
        this.exprPill.textContent = this.selectedSubCategories.length === 1 
          ? `cat:${this.selectedSubCategories[0]}` 
          : `(${this.selectedSubCategories.map((c) => 'cat:' + c).join(' OR ')})`;
      } else if (this.currentMajor && this.currentMajor !== "ALL") {
        const majorPrefMap = {
          "CS": "cat:cs*",
          "PHYSICS": "cat:physics* / cond-mat* ...",
          "MATH": "cat:math*",
          "Q-BIO": "cat:q-bio*",
          "EESS": "cat:eess*",
          "STAT": "cat:stat*",
          "Q-FIN": "cat:q-fin*",
          "ECON": "cat:econ*",
        };
        this.exprPill.textContent = majorPrefMap[this.currentMajor] || `cat:${this.currentMajor.toLowerCase()}*`;
      } else {
        this.exprPill.textContent = "全学科宏观前沿流 (All Disciplines)";
      }
    }

    if (this.statusText) {
      this.statusText.textContent = "「墨砚微温 · 考据求索中...」";
    }

    // 2. 立即清空旧学科的论文列表，显示水墨优雅加载动画，彻底杜绝混杂错觉
    if (this.paperListContainer) {
      this.paperListContainer.innerHTML = `
        <div style="text-align:center;padding:56px 20px;color:var(--color-ink-muted);">
          <div style="font-size:2rem;margin-bottom:12px;opacity:0.85;">⏳</div>
          <div style="font-size:0.95rem;letter-spacing:1px;color:var(--color-primary-forest);">墨砚微温 · 考据求索中...</div>
          <div style="font-size:0.75rem;margin-top:6px;opacity:0.65;">正在探寻前沿卷册与细分子学科经脉分布</div>
        </div>
      `;
    }

    if (this.distBarsContainer) {
      this.distBarsContainer.innerHTML = `<span class="dist-loading-text">正在统计细分子学科分布...</span>`;
    }

    const payload = {
      query: this.currentQuery,
      major: this.currentMajor,
      sub_categories: this.selectedSubCategories,
      search_in: this.searchIn,
      sort_by: this.sortBy,
      browse_scope: this.browseScope || "latest",
      start: (this.currentPage - 1) * this.pageSize,
      max_results: this.pageSize,
    };

    try {
      const resp = await fetch("/api/radar/search", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await resp.json();
      if (reqSeq !== this.searchSeq) {
        return; // 忽略由于快速点击而过期的异步请求
      }
      if (data.status === "success" && data.data) {
        this.renderResults(data.data);
      } else {
        throw new Error(data.detail || "考据失败");
      }
    } catch (err) {
      if (reqSeq !== this.searchSeq) return;
      if (this.statusText) {
        this.statusText.textContent = `⚠️ 考据受阻: ${err.message}`;
      }
    }
  }

  renderResults(radarData) {
    const totalCount = radarData.total_results || radarData.total_fetched || 0;
    const currentBatchCount = (radarData.papers && radarData.papers.length) ? radarData.papers.length : (radarData.total_fetched || 0);
    const startIdx = totalCount > 0 ? (this.currentPage - 1) * this.pageSize + 1 : 0;
    const endIdx = totalCount > 0 ? Math.min(startIdx + currentBatchCount - 1, totalCount) : 0;

    if (this.statusText) {
      if (radarData.is_cached_snapshot) {
        this.statusText.textContent = `「🍃 经卷容灾快照 · 当前处于无缝离线快照模式 (本卷共 ${currentBatchCount} 篇)」`;
      } else if (totalCount > 0) {
        const scope = radarData.total_results_scope || '';
        if (scope === 'announcement_batch') {
          const batchDesc = radarData.feed_limit_reached
            ? `arXiv 本期新发公告（已达单次拉取上限 ${totalCount.toLocaleString()} 篇）`
            : `arXiv 本期新发公告共 ${totalCount.toLocaleString()} 篇`;
          this.statusText.textContent = `「星津澄澈 · ${batchDesc}，当前展阅第 ${startIdx} ~ ${endIdx} 篇」`;
        } else if (scope === 'openalex_arxiv_fallback') {
          this.statusText.textContent = `「星津澄澈 · OpenAlex / arXiv 总库命中 ${totalCount.toLocaleString()} 篇，当前展阅第 ${startIdx} ~ ${endIdx} 篇」`;
        } else {
          this.statusText.textContent = `「星津澄澈 · arXiv 历史总库命中 ${totalCount.toLocaleString()} 篇，当前展阅第 ${startIdx} ~ ${endIdx} 篇」`;
        }
      } else {
        this.statusText.textContent = "「星津微茫 · 暂无匹配卷册」";
      }
    }
    if (this.exprPill) {
      this.exprPill.textContent = radarData.query_expression || "All";
    }

    // 渲染水墨分布画卷 (Sub-category Distribution)
    this.renderSubDistribution(radarData.sub_distribution || []);

    // 渲染论文卡片列表
    this.renderPaperCards(radarData.papers || []);

    // 更新翻卷状态（服务端按页懒加载，只渲染当前页卡片与页码文本，总页数再大也不会卡顿）
    const maxPages = Math.ceil(totalCount / this.pageSize) || 1;
    if (this.pageIndicator) {
      this.pageIndicator.textContent = `第 ${this.currentPage.toLocaleString()} / ${maxPages.toLocaleString()} 卷`;
    }
    if (this.btnPrev) {
      this.btnPrev.disabled = this.currentPage <= 1;
    }
    if (this.btnNext) {
      this.btnNext.disabled = this.currentPage >= maxPages;
    }
  }

  renderSubDistribution(distList) {
    if (this.btnDistAll) {
      this.btnDistAll.classList.toggle("active", this.selectedSubCategories.length === 0);
    }
    if (!this.distBarsContainer) return;
    this.distBarsContainer.innerHTML = "";

    if (!distList || distList.length === 0) {
      this.distBarsContainer.innerHTML = `<span class="dist-loading-text">尚无子学科分布统计</span>`;
      return;
    }

    distList.forEach((item) => {
      const isSelected = this.selectedSubCategories.includes(item.code);
      const chip = document.createElement("div");
      chip.className = `dist-bar-chip ${isSelected ? "active" : ""}`;
      chip.title = `点击聚焦/取消过滤: ${item.code} (${item.name_zh})`;
      chip.innerHTML = `
        <span class="dist-chip-code">${item.code}</span>
        <span class="dist-chip-name">${item.name_zh}</span>
        <span class="dist-chip-count">${item.count}</span>
      `;
      // 点击分布胶囊切换选择此子学科
      chip.addEventListener("click", () => {
        if (isSelected) {
          this.selectedSubCategories = this.selectedSubCategories.filter((c) => c !== item.code);
        } else {
          this.selectedSubCategories = [item.code];
        }
        this.renderSubTree();
        this.currentPage = 1;
        this.doSearch();
      });
      this.distBarsContainer.appendChild(chip);
    });
  }

  extractCoreThesis(summary, title, primaryCat) {
    if (!summary || !summary.trim()) {
      return `聚焦于「${primaryCat || "学术前沿"}」问题，探讨核心机制与推演模型。`;
    }
    const clean = summary.replace(/\s+/g, " ").trim();

    // 1. 先保护所有 LaTeX 数学公式，避免公式内的阶乘 !、小数点 . 或 ? 导致错误断句
    const mathTokens = [];
    const masked = clean.replace(
      /\$\$[\s\S]*?\$\$|\\\[[\s\S]*?\\\]|\\\([\s\S]*?\\\)|(?<!\\)\$[^$]+?(?<!\\)\$/g,
      (m) => {
        const idx = mathTokens.length;
        mathTokens.push(m);
        return `@@RMATH_${idx}@@`;
      }
    );
    const restoreMath = (str) =>
      str.replace(/@@RMATH_(\d+)@@/g, (_, idx) => mathTokens[Number(idx)] ?? "");

    // 2. 仅在句末标点后紧跟空白或结尾时断句，避免截断公式或缩写
    const rawSentences = masked.split(/(?<=[.!?])\s+/).filter(Boolean);
    const sentences = (rawSentences.length ? rawSentences : [masked]).map((s) => restoreMath(s).trim());

    // 3. 安全截断：绝不把 $...$ / \(...\) 数学公式拦腰截断
    const safeTruncate = (text, maxLen = 280) => {
      if (text.length <= maxLen) return text;
      const mathRegex = /\$\$[\s\S]*?\$\$|\\\[[\s\S]*?\\\]|\\\([\s\S]*?\\\)|(?<!\\)\$[^$]+?(?<!\\)\$/g;
      let cutAt = maxLen - 3;
      let m;
      while ((m = mathRegex.exec(text)) !== null) {
        const start = m.index;
        const end = start + m[0].length;
        if (start < cutAt && end > cutAt) {
          // 若截断点落入公式内部：公式不长就完整保留，否则退到公式之前截断
          cutAt = end <= maxLen + 40 ? end : Math.max(0, start);
          break;
        }
      }
      return text.substring(0, cutAt).trimEnd() + "...";
    };

    const actionKeywords = [
      "we present", "we propose", "we introduce", "we show", "we demonstrate",
      "we develop", "our goal is", "we compute", "in this paper we", "in this work, we",
      "in this work we", "this work presents", "this paper presents", "we investigate",
      "we find", "our results show", "our results demonstrate", "we establish",
      "we formulate", "we perform", "here we", "this paper explores", "this study",
      "we examine", "we design", "we construct", "to this end, we", "we analyze"
    ];
    for (const s of sentences) {
      const sLower = s.toLowerCase();
      if (actionKeywords.some((kw) => sLower.includes(kw))) {
        return safeTruncate(s, 280);
      }
    }
    return safeTruncate(sentences[0], 280);
  }

  formatPublishedDate(publishedAt) {
    if (!publishedAt) return "";

    const date = new Date(publishedAt);
    if (Number.isNaN(date.getTime())) {
      return String(publishedAt).substring(0, 10);
    }

    const parts = new Intl.DateTimeFormat("zh-CN", {
      timeZone: "Asia/Shanghai",
      year: "numeric",
      month: "2-digit",
      day: "2-digit",
    }).formatToParts(date);
    const values = Object.fromEntries(
      parts
        .filter((part) => ["year", "month", "day"].includes(part.type))
        .map((part) => [part.type, part.value])
    );
    return `${values.year}-${values.month}-${values.day}`;
  }

  renderPaperCards(papers) {
    if (!this.paperListContainer) return;
    this.paperListContainer.innerHTML = "";

    if (papers.length === 0) {
      this.paperListContainer.innerHTML = `
        <div class="empty-hint" style="text-align:center; padding: 40px; color: var(--color-ink-muted);">
          🎋 沧海遗珠，当前考据经纬下暂无最新卷册。不妨调宽检索范围或清空细选。
        </div>
      `;
      return;
    }

    papers.forEach((paper) => {
      const card = document.createElement("article");
      card.className = "radar-paper-card";

      // 分类标签徽章
      const primaryCat = paper.primary_category || "Unclassified";
      const catTags = (paper.categories || [])
        .map((c) => `<span class="paper-cat-badge ${c === primaryCat ? "" : "secondary"}">${c}</span>`)
        .join(" ");

      // 作者列表与标题统一走全局 TeX 变音符与公式清洗（如 Du\v{s}an Suboti\'{c} -> Dušan Subotić）
      const cleanText = (t) => window.YunshanShared.math.clean(t || "");
      const authorsStr = cleanText((paper.authors || []).join(", ")) || "佚名学者";
      const cleanedTitle = cleanText(paper.title || "");

      // 智能查找该子学科中文名
      let catZh = "";
      if (this.taxonomy) {
        for (const maj of Object.values(this.taxonomy)) {
          for (const grp of Object.values(maj.groups || {})) {
            if (grp.subcategories && grp.subcategories[primaryCat]) {
              catZh = grp.subcategories[primaryCat].name_zh;
              break;
            }
          }
          if (catZh) break;
        }
      }

      // 智能提取该论著的独特核心创新贡献与核心要旨句子 (先走全局 MathML/LaTeX 清洗，杜绝脏宏与模板化重复)
      const cleanedSummary = window.YunshanShared.math.clean(paper.summary || "");
      const coreThesis = this.extractCoreThesis(cleanedSummary, paper.title, primaryCat);

      const publishedDate = this.formatPublishedDate(paper.published_at);
      const todayDate = this.formatPublishedDate(new Date().toISOString());
      const isLatestBatch = Boolean(publishedDate && publishedDate === todayDate);
      const dateLabel = isLatestBatch
        ? `✨ ${publishedDate} 今日新发`
        : `📅 著于 ${publishedDate || paper.year || "近期"}`;

      // 检查本地持久化缓存 (免重复消耗 Token)
      let cachedSummary = null;
      let cachedFull = null;
      try {
        const summaryStr = localStorage.getItem(`radar_trans_summary_${paper.paper_id}`)
          || localStorage.getItem(`radar_trans_${paper.paper_id}`);
        const fullStr = localStorage.getItem(`radar_trans_full_${paper.paper_id}`);
        const summaryParsed = summaryStr ? JSON.parse(summaryStr) : null;
        const fullParsed = fullStr ? JSON.parse(fullStr) : null;
        if (summaryParsed && summaryParsed.title_zh && !summaryParsed.full_text_zh) cachedSummary = summaryParsed;
        if (fullParsed && fullParsed.version >= 4 && fullParsed.full_text_zh) cachedFull = fullParsed;
      } catch (e) {}

      const escapeHtml = (value) => String(value || "")
        .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
      const safePaperId = escapeHtml(paper.paper_id);
      const safePdfUrl = /^https?:\/\//i.test(String(paper.pdf_url || "")) ? escapeHtml(paper.pdf_url) : `https://arxiv.org/pdf/${encodeURIComponent(paper.paper_id || "")}`;

      card.innerHTML = `
        <div class="radar-card-header-row">
          <span class="paper-id-tag">arXiv:${safePaperId}</span>
          <span class="paper-date-tag" title="arXiv 今日全网公开上线批次 (作者封稿于 ${escapeHtml(publishedDate)})">${escapeHtml(dateLabel)}</span>
          ${catTags}
        </div>
        <h3 class="radar-paper-title">${escapeHtml(cleanedTitle)}</h3>
        <div class="radar-paper-authors">👤 著撰：${escapeHtml(authorsStr)}</div>
        <div class="radar-ai-summary-box">
          <div class="summary-meta-header">
            <span class="summary-badge-sub">🎋 ${catZh ? escapeHtml(catZh) + " · " : ""}${escapeHtml(primaryCat)}</span>
            <button class="btn-paper-translate ${cachedSummary ? 'cached' : ''}" id="btn-summary-trans-${safePaperId}" title="按需生成中文摘要与核心解读">
              ${cachedSummary ? '📜 查看 AI 精译' : '✨ AI 摘要与精译'}
            </button>
          </div>
          <div class="summary-thesis-content">
            <strong>🎯 核心解读：</strong> <span>“${escapeHtml(coreThesis)}”</span>
          </div>
          <div class="summary-zh-box" id="summary-trans-box-${safePaperId}" aria-live="polite" style="display:none;"></div>
        </div>
        <p class="radar-paper-abstract" id="abs-${safePaperId}">
          <strong class="abs-prefix">【论文摘要 · 英文原文】：</strong>${escapeHtml(cleanedSummary)}
        </p>
        <div class="summary-zh-box full-paper-zh-box" id="full-trans-box-${safePaperId}" aria-live="polite" style="display:none;"></div>
        <div class="radar-paper-actions">
          <button class="btn-paper-action full-trans ${cachedFull ? 'cached' : ''}" id="btn-full-trans-${safePaperId}" title="按需翻译整篇论文">
            ${cachedFull ? '🇨🇳 查看中文全文' : '🇨🇳 翻译全文'}
          </button>
          <button class="btn-paper-action" id="btn-toggle-abs-${safePaperId}">📖 展开英文摘要</button>
          <a href="https://arxiv.org/abs/${encodeURIComponent(paper.paper_id || "")}" target="_blank" rel="noopener noreferrer" class="btn-paper-action">🔗 arXiv 原文</a>
          <a href="${safePdfUrl}" target="_blank" rel="noopener noreferrer" class="btn-paper-action">📄 研读经卷 (PDF)</a>
          <button class="btn-paper-action gold" id="btn-ingest-${safePaperId}">📥 藏之石渠 (入书阁)</button>
          <button class="btn-paper-action highlight" id="btn-discuss-${safePaperId}">🔬 兰台问道 (召羽若研讨)</button>
        </div>
      `;

      this.paperListContainer.appendChild(card);

      // AI 摘要与精译：保留原有能力，只在用户点击后生成/展开
      const btnSummaryTrans = document.getElementById(`btn-summary-trans-${paper.paper_id}`);
      const summaryTransBox = document.getElementById(`summary-trans-box-${paper.paper_id}`);
      const renderSummaryData = (data) => {
        const titleZh = escapeHtml((data.title_zh || "").replace(/\\\\/g, "\\"));
        const thesisZh = escapeHtml((data.thesis_zh || "").replace(/\\\\/g, "\\"));
        const abstractZh = escapeHtml((data.abstract_zh || "").replace(/\\\\/g, "\\"));
        summaryTransBox.innerHTML = `
          <div class="trans-title"><strong>🏷️ 【题名华译】</strong> <span>${titleZh}</span></div>
          <div class="trans-thesis"><strong>🎯 【核心突破】</strong> <span>${thesisZh}</span></div>
          <div class="trans-abstract"><div class="trans-abstract-header">📖 【中文摘要精译】</div><div class="trans-abstract-body">${abstractZh}</div></div>
        `;
        summaryTransBox.style.display = "block";
        summaryTransBox.dataset.loaded = "true";
        btnSummaryTrans.textContent = "📜 收起 AI 精译";
        btnSummaryTrans.classList.add("cached");
        this.renderMathEquations(summaryTransBox);
      };
      if (btnSummaryTrans && summaryTransBox) {
        btnSummaryTrans.addEventListener("click", async () => {
          if (summaryTransBox.dataset.loaded === "true") {
            const hidden = summaryTransBox.style.display === "none";
            summaryTransBox.style.display = hidden ? "block" : "none";
            btnSummaryTrans.textContent = hidden ? "📜 收起 AI 精译" : "✨ AI 摘要与精译";
            return;
          }
          if (cachedSummary) {
            renderSummaryData(cachedSummary);
            return;
          }
          btnSummaryTrans.disabled = true;
          btnSummaryTrans.textContent = "⏳ 精译生成中...";
          try {
            const resp = await fetch("/api/radar/translate", {
              method: "POST", headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ title: paper.title, text: coreThesis, abstract: paper.summary }),
            });
            const result = await resp.json();
            if (result.status !== "success" || !result.data) throw new Error(result.detail || "精译异常");
            try {
              localStorage.setItem(`radar_trans_summary_${paper.paper_id}`, JSON.stringify(result.data));
            } catch (storageError) {
              console.warn("保存 AI 精译缓存失败:", storageError);
            }
            renderSummaryData(result.data);
          } catch (err) {
            btnSummaryTrans.textContent = "✨ AI 摘要与精译";
            alert(`精译失败: ${err.message}`);
          } finally {
            btnSummaryTrans.disabled = false;
          }
        });
      }

      // 整篇论文翻译：与 AI 摘要精译完全独立，点击全文按钮后才执行
      const btnFullTrans = document.getElementById(`btn-full-trans-${paper.paper_id}`);
      const fullTransBox = document.getElementById(`full-trans-box-${paper.paper_id}`);
      const renderFullData = (data) => {
        let rawZh = (data.full_text_zh || "").trim();

        // 1. 智能预处理：美化页码标记，使其成为明显的学术分页隔断徽章
        rawZh = rawZh.replace(/(?:^|\n+)【第\s*(\d+)\s*页】/g, "\n\n---\n**📜 【第 $1 页】**\n\n");

        // 2. 接入问答窗口统一的 formatMarkdown 渲染管线 (标准 Markdown + LaTeX 规范)
        let renderedHtml = "";
        if (typeof window.formatMarkdown === "function") {
          renderedHtml = window.formatMarkdown(rawZh);
        } else if (typeof marked !== "undefined" && typeof marked.parse === "function") {
          renderedHtml = marked.parse(rawZh);
        } else {
          // 兜底基础分段
          const escaped = escapeHtml(rawZh);
          renderedHtml = escaped.replace(/\n\n+/g, "</p><p>").replace(/\n/g, "<br/>");
          renderedHtml = `<p>${renderedHtml}</p>`;
        }

        fullTransBox.innerHTML = `
          <div class="trans-full-paper-header">
            <span>📚 【中文学术全文研读画卷】</span>
            <button class="btn-refresh-full-trans" id="btn-retrans-${paper.paper_id}" title="清除旧缓存并重新翻译本篇论文">🔄 重新排版翻译</button>
          </div>
          <div class="trans-full-paper-body markdown-body">${renderedHtml}</div>
        `;
        fullTransBox.style.display = "block";
        fullTransBox.dataset.loaded = "true";
        btnFullTrans.textContent = "📜 收起中文全文";
        btnFullTrans.classList.add("cached");

        // 3. 触发数学公式高精度渲染引擎
        this.renderMathEquations(fullTransBox);
        if (typeof rehydrateMathFallbacks === "function") {
          rehydrateMathFallbacks();
        }

        // 4. 绑定重新翻译按钮事件
        const btnRetrans = document.getElementById(`btn-retrans-${paper.paper_id}`);
        if (btnRetrans) {
          btnRetrans.addEventListener("click", async (e) => {
            e.stopPropagation();
            if (confirm("确定要重新对这篇论文进行全文翻译与公式重构吗？")) {
              localStorage.removeItem(`radar_trans_full_${paper.paper_id}`);
              cachedFull = null;
              fullTransBox.dataset.loaded = "false";
              btnFullTrans.click();
            }
          });
        }
      };
      if (btnFullTrans && fullTransBox) {
        btnFullTrans.addEventListener("click", async () => {
          if (fullTransBox.dataset.loaded === "true") {
            const hidden = fullTransBox.style.display === "none";
            fullTransBox.style.display = hidden ? "block" : "none";
            btnFullTrans.textContent = hidden ? "📜 收起中文全文" : "🇨🇳 查看中文全文";
            return;
          }
          if (cachedFull) {
            renderFullData(cachedFull);
            return;
          }
          btnFullTrans.disabled = true;
          btnFullTrans.textContent = "⏳ 正在翻译全文...";
          try {
            const resp = await fetch("/api/radar/translate_full", {
              method: "POST", headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ title: paper.title, paper_id: paper.paper_id, pdf_url: paper.pdf_url, text: coreThesis, abstract: paper.summary }),
            });
            const result = await resp.json();
            if (result.status !== "success" || !result.data) throw new Error(result.detail || "翻译异常");
            localStorage.setItem(`radar_trans_full_${paper.paper_id}`, JSON.stringify(result.data));
            renderFullData(result.data);
          } catch (err) {
            btnFullTrans.textContent = "🇨🇳 翻译全文";
            alert(`全文翻译失败: ${err.message}`);
          } finally {
            btnFullTrans.disabled = false;
          }
        });
      }

      // 展开/收起英文摘要 (使用 document.getElementById 避免 arXiv ID 包含小数点引起 querySelector 语法错误)
      const btnToggleAbs = document.getElementById(`btn-toggle-abs-${paper.paper_id}`);
      const absElem = document.getElementById(`abs-${paper.paper_id}`);
      if (btnToggleAbs && absElem) {
        btnToggleAbs.addEventListener("click", () => {
          if (absElem.classList.contains("expanded")) {
            absElem.classList.remove("expanded");
            btnToggleAbs.textContent = "📖 展开英文摘要";
          } else {
            absElem.classList.add("expanded");
            btnToggleAbs.textContent = "📜 收起英文摘要";
          }
        });
      }

      // 一键入书阁
      const btnIngest = document.getElementById(`btn-ingest-${paper.paper_id}`);
      if (btnIngest) {
        btnIngest.addEventListener("click", () => {
          this.ingestPaper(paper, btnIngest, false);
        });
      }

      // 呼叫羽若深度研讨 (自动新建专属研讨会话窗口，并根据论文题名、核心要旨与所属学科动态定制研读指令)
      const btnDiscuss = document.getElementById(`btn-discuss-${paper.paper_id}`);
      if (btnDiscuss) {
        btnDiscuss.addEventListener("click", async () => {
          // 1. 提取定制研讨提示词与专属会话窗口标题 (使用 summaryTransBox 避免未定义错误)
          const discussPrompt = this.buildTargetedDiscussPrompt(paper, primaryCat, summaryTransBox);
          let zhTitle = "";
          if (summaryTransBox && summaryTransBox.dataset.loaded === "true") {
            const titleSpan = summaryTransBox.querySelector(".trans-title span");
            if (titleSpan) zhTitle = titleSpan.textContent.trim();
          }
          if (!zhTitle && paper.paper_id) {
            try {
              const cached = JSON.parse(
                localStorage.getItem(`radar_trans_summary_${paper.paper_id}`) ||
                localStorage.getItem(`radar_trans_${paper.paper_id}`) ||
                "{}"
              );
              if (cached.title_zh) zhTitle = cached.title_zh;
            } catch (e) {}
          }
          const sessionTitle = `📜 研读：${(zhTitle || paper.title || "前沿论文").slice(0, 28)}`;

          // 2. 切换回研讨对话视图，并新建独立专属学术研讨窗口 (隔离旧会话历史与旧教材上下文)
          this.switchView("dialogue");
          if (typeof window.createNewChat === "function") {
            await window.createNewChat(sessionTitle);
          }

          // 3. 检查是否开启【研讨联动自动纳卷入阁】：异步后台静默入库，不阻断首屏对话流（避免白屏干等）
          const autoIngestEnabled = this.autoIngestCheckbox ? this.autoIngestCheckbox.checked : true;
          if (autoIngestEnabled) {
            this.ingestPaper(paper, btnIngest, true);
          }

          // 4. 经卷脉络优先切至「本轮精析」视角，即刻呈现羽若本轮针对该论文的深度推演
          if (window.switchMindmapScope) {
            window.switchMindmapScope('current');
          }

          // 5. 填入并触发定制研讨提示词发送
          setTimeout(() => {
            const chatInput = document.getElementById("query-input") || document.getElementById("chat-input");
            const btnSend = document.getElementById("btn-send");
            if (chatInput) {
              chatInput.value = discussPrompt;
              chatInput.dispatchEvent(new Event('input', { bubbles: true }));
              chatInput.style.height = 'auto';
              chatInput.style.height = (chatInput.scrollHeight) + 'px';
              if (btnSend) {
                btnSend.click();
              }
            }
          }, 200);
        });
      }
    });

    // 🌟 全量渲染学术经卷标题与要旨中的 LaTeX 数学公式 (如 $\mathcal{N}=1$, $\mathcal{S}$, $\Sigma_2$ 等)
    this.renderMathEquations();
  }

  /**
   * 🌟 论文入阁统一处理（支持即时手动入库与研讨时后台静默异步入库）
   */
  async ingestPaper(paper, btnIngest, isSilent = false) {
    if (btnIngest) {
      btnIngest.disabled = true;
      btnIngest.textContent = "⏳ 采撷入阁中...";
    }
    if (isSilent && window.showAcademicToast) {
      window.showAcademicToast(`📥 正在后台采撷《${paper.title.slice(0, 30)}...》全文入书阁...`, "info");
    }
    try {
      const ingestResp = await fetch("/api/radar/ingest", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          paper_id: paper.paper_id,
          title: paper.title,
          pdf_url: paper.pdf_url,
          authors: paper.authors,
          year: paper.year,
          summary: paper.summary,
        }),
      });
      const res = await ingestResp.json();
      if (res.status === "success") {
        if (btnIngest) {
          btnIngest.textContent = "✅ 已藏入书阁";
          btnIngest.disabled = true;
        }
        const fileName = (res.result && res.result.file_name) || "";
        // 更新卡片上的 PDF 链接，指向本地极速下载/阅读端点
        const pdfLink = document.getElementById(`btn-pdf-${paper.paper_id}`);
        if (pdfLink && fileName) {
          pdfLink.href = `/api/documents/${encodeURIComponent(fileName)}/download`;
          pdfLink.textContent = "📄 研读本地卷 (PDF)";
          pdfLink.title = "已纳阁，点击直接本地高速下载与阅览";
        }
        // 1. 刷新左侧知识库经卷列表
        if (window.loadDocumentList) {
          await window.loadDocumentList();
        } else if (window.fetchDocuments) {
          await window.fetchDocuments();
        }
        // 2. 自动把当前激活经卷设为该文献
        if (fileName && window.setCurrentActiveDocument) {
          window.setCurrentActiveDocument(fileName);
        }
        if (window.showAcademicToast) {
          window.showAcademicToast(`📜 《${paper.title.slice(0, 30)}...》全文已纳库！全书宏观脉络与证据链已就绪`, "success");
        }
        return res;
      } else {
        throw new Error(res.detail || "入库失败");
      }
    } catch (err) {
      console.warn("Paper ingest error:", err);
      if (btnIngest) {
        btnIngest.disabled = false;
        btnIngest.textContent = "❌ 采撷受阻";
      }
      if (!isSilent) {
        alert(`藏入书阁失败: ${err.message}`);
      } else if (window.showAcademicToast) {
        window.showAcademicToast(`⚠️ 后台采撷受阻: ${err.message}`, "error");
      }
    }
  }

  /**
   * 🌟 基于论文真实题名、摘要及华译要旨动态构建学术研讨指令（零关键词分支硬编码）
   */
  buildTargetedDiscussPrompt(paper, primaryCat, transBox) {
    const title = (paper.title || "").replace(/\s+/g, " ").trim();
    const summary = (paper.summary || "").replace(/\s+/g, " ").trim();

    // 1. 若此前已生成【AI 提要与精译】，读取大模型生成的中文题名与核心要旨 (优先从 DOM，其次从本地缓存)
    let zhTitle = "";
    let zhThesis = "";
    if (transBox && transBox.dataset.loaded === "true") {
      const titleSpan = transBox.querySelector(".trans-title span");
      const thesisSpan = transBox.querySelector(".trans-thesis span");
      if (titleSpan) zhTitle = titleSpan.textContent.trim();
      if (thesisSpan) zhThesis = thesisSpan.textContent.trim();
    }
    if (!zhTitle && paper.paper_id) {
      try {
        const cached = JSON.parse(
          localStorage.getItem(`radar_trans_summary_${paper.paper_id}`) ||
          localStorage.getItem(`radar_trans_${paper.paper_id}`) ||
          "{}"
        );
        if (cached.title_zh) zhTitle = cached.title_zh;
        if (cached.thesis_zh) zhThesis = cached.thesis_zh;
      } catch (e) {}
    }

    // 2. 按系统化科研精读框架构建研讨指令（覆盖核心思想、问题、方法细节、理论依据、过去vs现在策略、未来方向 + 严格证据边界）
    let prompt = `羽若，请重点精读并系统拆解这篇天工雷达学术论文：\n《${title}》(arXiv:${paper.paper_id}，所属学科：${primaryCat})`;
    if (zhTitle) {
      prompt += `\n【题名华译】：${zhTitle}`;
    }
    if (zhThesis) {
      prompt += `\n【核心要旨】：${zhThesis}`;
    } else if (summary) {
      prompt += `\n【核心摘要】：${summary}`;
    }
    prompt +=
      `\n\n请优先结合已入库全文（若尚未获取全文请先明确说明），按以下结构完整梳理全篇核心与技术细节：\n` +
      `1. 【核心思想】：本文最本质的科学洞察与主旨是什么？\n` +
      `2. 【要做什么】：针对什么具体研究痛点，试图解决什么核心问题？\n` +
      `3. 【过去的策略】：既有研究与经典方法是如何处理的，存在哪些关键瓶颈与局限？\n` +
      `4. 【现在的策略与怎么做】：本文提出了什么新策略，核心方法、数理模型、控制方程与关键步骤是如何设计的？\n` +
      `5. 【理论依据】：支撑该方法成立的底层物理/数学/理论依据与前提假设是什么？\n` +
      `6. 【全篇细节与技术处理】：重点展开全文中的关键参数设置、实验/数值计算与数据处理细节、核心定量结果与稳健性检验；\n` +
      `7. 【局限与未来方向】：当前策略的适用边界在哪里，未来有哪些值得延伸的研究方向与改进思路？\n` +
      `（要求：严格依据原文与实证材料，凡已获取材料中未披露的具体数值或推导细节请如实标注“原文未披露/需核对正文”，严禁凭印象脑补。）`;
    return prompt;
  }

  renderMathEquations(targetElement) {
    const root = targetElement || this.paperListContainer;
    const doRender = () => {
      window.YunshanShared.math.renderElement(root);
    };

    if (window.renderMathInElement) {
      doRender();
    } else {
      setTimeout(doRender, 300);
    }
  }
}

// 页面加载完成后实例化控制器 (兼容直接加载与异步载入)
function initTianGongRadar() {
  if (!window.tianGongRadar) {
    window.tianGongRadar = new TianGongRadarController();
  }
}

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", initTianGongRadar);
} else {
  initTianGongRadar();
}
