/**
 * 云山问学 · 前端共享基础工具
 * 页面控制器通过此命名空间调用共用实现，避免各自复制安全转义逻辑。
 */
(function initializeYunshanShared() {
  const shared = window.YunshanShared || {};
  const preferencePrefix = 'yunshan:preferences:v1:';
  const documentListeners = new Set();
  let activeDocument = null;

  shared.escapeHtml = function escapeHtml(value) {
    return String(value == null ? '' : value).replace(/[&<>"']/g, (char) => ({
      '&': '&amp;',
      '<': '&lt;',
      '>': '&gt;',
      '"': '&quot;',
      "'": '&#39;',
    }[char]));
  };

  shared.preferences = Object.freeze({
    get(key, fallback = null, legacyKeys = []) {
      try {
        const stored = localStorage.getItem(preferencePrefix + key);
        if (stored !== null) return stored;
        for (const legacyKey of legacyKeys) {
          const legacyValue = localStorage.getItem(legacyKey);
          if (legacyValue !== null) {
            localStorage.setItem(preferencePrefix + key, legacyValue);
            return legacyValue;
          }
        }
      } catch (_) {}
      return fallback;
    },
    set(key, value) {
      try {
        localStorage.setItem(preferencePrefix + key, String(value));
        return true;
      } catch (_) {
        return false;
      }
    },
    remove(key) {
      try {
        localStorage.removeItem(preferencePrefix + key);
        return true;
      } catch (_) {
        return false;
      }
    },
  });

  shared.workspace = Object.freeze({
    getActiveDocument() {
      return activeDocument ? { ...activeDocument } : null;
    },
    selectDocument(documentInfo) {
      if (!documentInfo || (!documentInfo.assetId && !documentInfo.filename)) return null;
      activeDocument = Object.freeze({ ...documentInfo, selectedAt: Date.now() });
      documentListeners.forEach((listener) => {
        try { listener({ ...activeDocument }); } catch (_) {}
      });
      return { ...activeDocument };
    },
    subscribeDocument(listener) {
      if (typeof listener !== 'function') return () => {};
      documentListeners.add(listener);
      return () => documentListeners.delete(listener);
    },
  });

  function normalizeBareTex(value) {
    const protectedParts = String(value == null ? '' : value).split(/(```[\s\S]*?```|`[^`\n]*`|\$\$[\s\S]*?\$\$|\\\[[\s\S]*?\\\]|\\\([\s\S]*?\\\)|(?<!\\)\$[^$\n]+?\$)/g);
    const subscriptMap = {
      '0': '₀', '1': '₁', '2': '₂', '3': '₃', '4': '₄', '5': '₅', '6': '₆', '7': '₇', '8': '₈', '9': '₉',
      '+': '₊', '-': '₋', '=': '₌', '(': '₍', ')': '₎', a: 'ₐ', e: 'ₑ', h: 'ₕ', i: 'ᵢ', j: 'ⱼ',
      k: 'ₖ', l: 'ₗ', m: 'ₘ', n: 'ₙ', o: 'ₒ', p: 'ₚ', r: 'ᵣ', s: 'ₛ', t: 'ₜ', u: 'ᵤ', v: 'ᵥ', x: 'ₓ',
    };
    const superscriptMap = {
      '0': '⁰', '1': '¹', '2': '²', '3': '³', '4': '⁴', '5': '⁵', '6': '⁶', '7': '⁷', '8': '⁸', '9': '⁹',
      '+': '⁺', '-': '⁻', '=': '⁼', '(': '⁽', ')': '⁾', a: 'ᵃ', b: 'ᵇ', c: 'ᶜ', d: 'ᵈ', e: 'ᵉ', f: 'ᶠ',
      g: 'ᵍ', h: 'ʰ', i: 'ⁱ', j: 'ʲ', k: 'ᵏ', l: 'ˡ', m: 'ᵐ', n: 'ⁿ', o: 'ᵒ', p: 'ᵖ', r: 'ʳ', s: 'ˢ',
      t: 'ᵗ', u: 'ᵘ', v: 'ᵛ', w: 'ʷ', x: 'ˣ', y: 'ʸ', z: 'ᶻ',
    };
    const formatScript = (value, map, fallback) => {
      const chars = Array.from(value);
      const converted = chars.map((char) => map[char]);
      return converted.every(Boolean) ? converted.join('') : `${fallback}(${value})`;
    };
    const symbols = {
      bullet: '•', times: '×', cdot: '·', pm: '±', mp: '∓', le: '≤', leq: '≤', ge: '≥', geq: '≥',
      neq: '≠', ne: '≠', approx: '≈', equiv: '≡', propto: '∝', to: '→', rightarrow: '→', leftarrow: '←',
      mapsto: '↦', infty: '∞', int: '∫', sum: '∑', prod: '∏', partial: '∂', nabla: '∇',
      alpha: 'α', beta: 'β', gamma: 'γ', delta: 'δ', theta: 'θ', lambda: 'λ', mu: 'μ', sigma: 'σ', omega: 'ω',
      vartheta: 'ϑ', varphi: 'φ', varpi: 'ϖ', varrho: 'ϱ', varkappa: 'ϰ', varepsilon: 'ϵ', upsilon: 'υ',
      zeta: 'ζ', eta: 'η', xi: 'ξ', kappa: 'κ', tau: 'τ', phi: 'φ', psi: 'ψ', rho: 'ρ', chi: 'χ', nu: 'ν', iota: 'ι',
      varnothing: '∅', emptyset: '∅', ell: 'ℓ', subset: '⊂', subseteq: '⊆', supset: '⊃', supseteq: '⊇', in: '∈', notin: '∉',
    };
    const plain = (part) => String(part).replace(/\\(?:displaystyle|textstyle|scriptstyle|scriptscriptstyle|left|right|quad|qquad)\b\s*/g, '')
      .replace(/\\(?:,|;|:|!)\s*/g, ' ')
      .replace(/\\begin\s*\{[^{}]*\}/g, '').replace(/\\end\s*\{[^{}]*\}/g, '')
      .replace(/\\(?:overline|underline|bar)\s*\{([^{}]*)\}/g, '$1').replace(/\\hat\s*\{([^{}]*)\}/g, '^$1')
      .replace(/\\(?:mathrm|textrm|text|operatorname|mathbf|mathit|mathsf|mathtt|mathbb|mathcal|mathfrak|boldsymbol|cal)\s*\{([^{}]*)\}/g, '$1')
      .replace(/\\frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}/g, '($1)/($2)')
      .replace(/\\sqrt\s*(?:\[[^\]]*\])?\s*\{([^{}]*)\}/g, '√($1)')
      .replace(/\\([A-Za-z]+)\b/g, (_, command) => symbols[command] || command)
      .replace(/\\\\/g, ' ')
      .replace(/_\{([^{}]*)\}/g, (_, script) => formatScript(script, subscriptMap, '_'))
      .replace(/\^\{([^{}]*)\}/g, (_, script) => formatScript(script, superscriptMap, '^'))
      .replace(/_([A-Za-z0-9])/g, (_, script) => formatScript(script, subscriptMap, '_'))
      .replace(/\^([A-Za-z0-9])/g, (_, script) => formatScript(script, superscriptMap, '^'))
      .replace(/[{}]/g, '').replace(/&/g, ' ').replace(/\s{2,}/g, ' ');
    return protectedParts.map((part, index) => index % 2 ? part : plain(part)).join('');
  }

  // 全站统一学术公式入口。各视图保留自己的 Markdown/布局，只通过这里调用
  // 同一套清洗、行内渲染、单公式渲染及 DOM 自动渲染实现。
  shared.math = Object.freeze({
    clean(value) {
      return typeof window.cleanAcademicMathText === 'function'
        ? normalizeBareTex(window.cleanAcademicMathText(value == null ? '' : value))
        : normalizeBareTex(value == null ? '' : value);
    },
    renderText(value) {
      if (typeof window.renderInlineAcademicMath === 'function') {
        return window.renderInlineAcademicMath(value == null ? '' : value);
      }
      return shared.escapeHtml(value == null ? '' : value);
    },
    normalizeBareTex,
    prepareDisplayText(value) {
      return normalizeBareTex(this.clean(value == null ? '' : value));
    },
    renderFormula(source, displayMode = false) {
      if (typeof window.renderMathSource === 'function') {
        return window.renderMathSource(source, displayMode);
      }
      if (window.katex) {
        try {
          return window.katex.renderToString(String(source || ''), {
            displayMode, throwOnError: false, trust: false, output: 'html',
          });
        } catch (_) {}
      }
      return shared.escapeHtml(source == null ? '' : source);
    },
    renderElement(root, extraOptions = {}) {
      if (!root || typeof window.renderMathInElement !== 'function') return false;
      try {
        window.renderMathInElement(root, {
          delimiters: [
            { left: '$$', right: '$$', display: true },
            { left: '\\[', right: '\\]', display: true },
            { left: '\\(', right: '\\)', display: false },
            { left: '$', right: '$', display: false },
          ],
          throwOnError: false,
          ignoredTags: ['script', 'noscript', 'style', 'textarea', 'pre', 'code'],
          ignoredClasses: ['katex'],
          ...extraOptions,
        });
        return true;
      } catch (error) {
        console.warn('Academic math rendering failed:', error);
        return false;
      }
    },
  });

  window.YunshanShared = Object.freeze(shared);
})();
