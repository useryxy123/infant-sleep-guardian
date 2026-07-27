(() => {
  const pages = [...document.querySelectorAll('.page-view[data-page]')];
  const navLinks = [...document.querySelectorAll('[data-page-target]')];
  const validPages = new Set(pages.map((page) => page.dataset.page));

  const settingsBtn = document.getElementById('settingsBtn');
  const settingsCloseBtn = document.getElementById('settingsCloseBtn');
  const settingsDrawer = document.getElementById('settingsDrawer');
  const drawerBackdrop = document.getElementById('drawerBackdrop');
  const demoBtn = document.getElementById('demoBtn');
  const connectBtn = document.getElementById('connectBtn');
  const heroConnectBtn = document.getElementById('heroConnectBtn');
  const heroDemoBtn = document.getElementById('heroDemoBtn');
  const modeIndicator = document.getElementById('modeIndicator');
  const radarIndicator = document.getElementById('radarIndicator');
  const cloudIndicator = document.getElementById('cloudIndicator');
  const sampleCount = document.getElementById('sampleCountHero');
  const chartShell = document.querySelector('.chart-shell');
  let drawerHideTimer = 0;

  function setIndicator(indicator, state, label) {
    if (!indicator) return;
    indicator.dataset.state = state;
    indicator.title = label;
    indicator.setAttribute('aria-label', label);
    const text = indicator.querySelector('b');
    if (text) text.textContent = label;
  }

  function activatePage(pageName, updateHash = false, deferHash = false) {
    const target = validPages.has(pageName) ? pageName : 'overview';

    pages.forEach((page) => {
      const isActive = page.dataset.page === target;
      page.hidden = !isActive;
      page.classList.toggle('is-active', isActive);
    });

    navLinks.forEach((link) => {
      const isActive = link.dataset.pageTarget === target;
      link.classList.toggle('is-active', isActive);
      if (isActive) link.setAttribute('aria-current', 'page');
      else link.removeAttribute('aria-current');
    });

    if (updateHash && window.location.hash !== `#${target}`) {
      window.location.hash = target;
    } else if (!deferHash && (!window.location.hash || !validPages.has(window.location.hash.slice(1)))) {
      history.replaceState(null, '', `${window.location.pathname}${window.location.search}#${target}`);
    }

    document.querySelector('.main-content')?.scrollTo({ top: 0, behavior: 'auto' });
    window.scrollTo({ top: 0, behavior: 'auto' });

    // Hidden canvases have no usable width; redraw after their page becomes visible.
    requestAnimationFrame(() => requestAnimationFrame(() => {
      document.querySelector('.main-content')?.scrollTo({ top: 0, behavior: 'auto' });
      window.scrollTo({ top: 0, behavior: 'auto' });
      window.dispatchEvent(new Event('resize'));
    }));
  }

  function pageFromHash() {
    return window.location.hash.slice(1) || 'overview';
  }

  navLinks.forEach((link) => {
    link.addEventListener('click', (event) => {
      event.preventDefault();
      activatePage(link.dataset.pageTarget, true);
    });
  });

  window.addEventListener('hashchange', () => activatePage(pageFromHash()));
  const requestedPage = pageFromHash();
  const initialPage = validPages.has(requestedPage) ? requestedPage : 'overview';
  if (window.location.hash) {
    history.replaceState(null, '', `${window.location.pathname}${window.location.search}`);
  }
  activatePage(initialPage, false, true);

  const restoreInitialRoute = () => {
    history.replaceState(null, '', `${window.location.pathname}${window.location.search}#${initialPage}`);
    document.querySelector('.main-content')?.scrollTo({ top: 0, behavior: 'auto' });
    window.scrollTo({ top: 0, behavior: 'auto' });
  };
  if (document.readyState === 'complete') restoreInitialRoute();
  else window.addEventListener('load', restoreInitialRoute, { once: true });

  function openDrawer() {
    window.clearTimeout(drawerHideTimer);
    drawerBackdrop.hidden = false;
    settingsDrawer.classList.add('is-open');
    settingsDrawer.setAttribute('aria-hidden', 'false');
    settingsBtn.setAttribute('aria-expanded', 'true');
    document.body.classList.add('drawer-open');
    requestAnimationFrame(() => settingsCloseBtn.focus());
  }

  function closeDrawer() {
    settingsDrawer.classList.remove('is-open');
    settingsDrawer.setAttribute('aria-hidden', 'true');
    settingsBtn.setAttribute('aria-expanded', 'false');
    document.body.classList.remove('drawer-open');
    drawerHideTimer = window.setTimeout(() => {
      drawerBackdrop.hidden = true;
    }, 260);
  }

  settingsBtn.setAttribute('aria-controls', 'settingsDrawer');
  settingsBtn.setAttribute('aria-expanded', 'false');
  settingsBtn.addEventListener('click', openDrawer);
  settingsCloseBtn.addEventListener('click', closeDrawer);
  drawerBackdrop.addEventListener('click', closeDrawer);
  heroConnectBtn?.addEventListener('click', () => connectBtn?.click());
  heroDemoBtn?.addEventListener('click', () => demoBtn?.click());
  document.addEventListener('keydown', (event) => {
    if (event.key === 'Escape' && settingsDrawer.classList.contains('is-open')) {
      closeDrawer();
      settingsBtn.focus();
    }
  });

  function syncModeStatus() {
    const isDemo = demoBtn.textContent.includes('停止演示');
    demoBtn.classList.toggle('is-active', isDemo);
    setIndicator(modeIndicator, isDemo ? 'demo' : 'live', isDemo ? 'DEMO 演示数据' : '实时数据');
  }

  function syncHeroActions() {
    if (!heroConnectBtn || !heroDemoBtn) return;
    const isDemo = demoBtn.classList.contains('is-active');
    const isConnected = connectBtn.classList.contains('is-connected');
    const isConnecting = connectBtn.classList.contains('is-loading');

    heroConnectBtn.disabled = isConnecting || isConnected;
    heroConnectBtn.classList.toggle('is-connected', isConnected);
    heroConnectBtn.classList.toggle('is-loading', isConnecting);
    heroConnectBtn.innerHTML = isConnecting
      ? '<span aria-hidden="true">◌</span>正在连接'
      : isConnected
        ? '<span aria-hidden="true">✓</span>雷达已连接'
        : '<span aria-hidden="true">↗</span>连接雷达';

    heroDemoBtn.classList.toggle('is-active', isDemo);
    heroDemoBtn.innerHTML = isDemo
      ? '<span aria-hidden="true">Ⅱ</span>停止演示'
      : '<span aria-hidden="true">●</span>查看演示数据';
    document.body.classList.toggle('is-awaiting-data', !isDemo && !isConnected);
  }

  function syncRadarStatus() {
    const isConnected = connectBtn.textContent.includes('断开');
    const isConnecting = connectBtn.classList.contains('is-loading');
    connectBtn.classList.toggle('is-connected', isConnected);

    if (isConnected) setIndicator(radarIndicator, 'online', '雷达已连接');
    else if (isConnecting) setIndicator(radarIndicator, 'connecting', '雷达连接中');
    else setIndicator(radarIndicator, 'offline', '雷达未连接');
  }

  function syncCloudStatus() {
    const cloudBtn = document.getElementById('bemfaBtn');
    const status = document.getElementById('bemfaStatusText');
    const text = status?.textContent || '';
    const isRunning = cloudBtn?.textContent.includes('停止巴法云');

    cloudBtn?.classList.toggle('is-active', Boolean(isRunning));
    cloudBtn?.classList.toggle('is-loading', Boolean(isRunning && !/已同步|部分同步|读取失败|失败|错误|过期/.test(text)));
    if (/读取失败|失败|错误|过期/.test(text)) setIndicator(cloudIndicator, 'error', '云端数据异常');
    else if (/已同步|部分同步/.test(text)) setIndicator(cloudIndicator, 'online', '云端已连接');
    else if (isRunning || /正在/.test(text)) setIndicator(cloudIndicator, 'connecting', '云端连接中');
    else setIndicator(cloudIndicator, 'offline', '云端未连接');
  }

  function syncMirrors() {
    document.querySelectorAll('[data-mirror-source]').forEach((target) => {
      const source = document.getElementById(target.dataset.mirrorSource);
      if (source) target.textContent = source.textContent;
    });
  }

  function syncChartState() {
    if (!chartShell || !sampleCount) return;
    const count = Number.parseInt(sampleCount.textContent, 10) || 0;
    chartShell.classList.toggle('is-empty', count === 0);
  }

  const displayObserver = new MutationObserver(() => {
    syncModeStatus();
    syncRadarStatus();
    syncCloudStatus();
    syncHeroActions();
    syncMirrors();
    syncChartState();
  });

  const observedRoots = [demoBtn, connectBtn, sampleCount, document.querySelector('.actions')].filter(Boolean);
  observedRoots.forEach((root) => displayObserver.observe(root, {
    attributes: true,
    childList: true,
    characterData: true,
    subtree: true,
  }));

  document.querySelectorAll('[data-mirror-source]').forEach((target) => {
    const source = document.getElementById(target.dataset.mirrorSource);
    if (source) displayObserver.observe(source, { childList: true, characterData: true, subtree: true });
  });

  document.querySelectorAll('.progressive-panel').forEach((panel) => {
    panel.classList.toggle('is-open', panel.open);
    panel.addEventListener('toggle', () => panel.classList.toggle('is-open', panel.open));
  });

  if ('ResizeObserver' in window) {
    let canvasResizeFrame = 0;
    const canvasResizeObserver = new ResizeObserver(() => {
      window.cancelAnimationFrame(canvasResizeFrame);
      canvasResizeFrame = window.requestAnimationFrame(() => {
        window.dispatchEvent(new Event('resize'));
      });
    });
    document.querySelectorAll('canvas').forEach((canvas) => canvasResizeObserver.observe(canvas));
  }

  syncModeStatus();
  syncRadarStatus();
  syncCloudStatus();
  syncHeroActions();
  syncMirrors();
  syncChartState();

  window.setTimeout(() => {
    chartShell?.classList.remove('is-loading');
    syncChartState();
  }, 520);
})();
