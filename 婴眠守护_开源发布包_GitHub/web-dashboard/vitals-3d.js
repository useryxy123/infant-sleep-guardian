(() => {
  const scene = document.getElementById('vitalsBodyScene');
  const dashboard = scene?.closest('.vitals-dashboard');
  const art = dashboard?.querySelector('.vitals-dashboard__art');
  if (!scene || !dashboard || !art) return;

  const sources = {
    heart: document.getElementById('heroHeartValue'),
    breath: document.getElementById('heroBreathValue'),
    motion: document.getElementById('heroMoveValue'),
    posture: document.getElementById('heroPostureValue'),
    face: document.getElementById('heroFaceValue'),
  };
  const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  function numberFrom(element) {
    const value = Number.parseFloat(element?.textContent || '');
    return Number.isFinite(value) ? value : null;
  }

  function clamp(value, minimum, maximum) {
    return Math.min(maximum, Math.max(minimum, value));
  }

  function syncVitals() {
    const heart = numberFrom(sources.heart);
    const breath = numberFrom(sources.breath);
    const motion = numberFrom(sources.motion);
    const posture = sources.posture?.textContent?.trim() || '等待模型';
    const face = sources.face?.textContent?.trim() || '等待姿态模型';
    const heartDuration = heart == null ? 1.18 : clamp(60 / heart, 0.38, 1.5);
    const breathDuration = breath == null ? 4.8 : clamp(60 / breath, 1.7, 8);
    const motionLevel = motion == null ? 0 : clamp(motion / 20, 0, 1);

    dashboard.style.setProperty('--heart-duration', `${heartDuration.toFixed(2)}s`);
    dashboard.style.setProperty('--breath-duration', `${breathDuration.toFixed(2)}s`);
    dashboard.style.setProperty('--motion-level', motionLevel.toFixed(2));
    dashboard.dataset.signal = heart != null || breath != null ? 'active' : 'waiting';
    scene.setAttribute(
      'aria-label',
      `三维婴儿睡眠监护插画。姿态识别 ${posture}，${face}。心率 ${heart ?? '等待数据'} bpm，呼吸率 ${breath ?? '等待数据'} 次每分。`,
    );
  }

  const observer = new MutationObserver(syncVitals);
  Object.values(sources).forEach((source) => {
    if (source) observer.observe(source, { childList: true, characterData: true, subtree: true });
  });

  if (!reduceMotion) {
    let frame = 0;
    dashboard.addEventListener('pointermove', (event) => {
      const bounds = dashboard.getBoundingClientRect();
      const x = ((event.clientX - bounds.left) / bounds.width - 0.5) * -10;
      const y = ((event.clientY - bounds.top) / bounds.height - 0.5) * -6;
      window.cancelAnimationFrame(frame);
      frame = window.requestAnimationFrame(() => {
        art.style.setProperty('--parallax-x', `${x.toFixed(2)}px`);
        art.style.setProperty('--parallax-y', `${y.toFixed(2)}px`);
      });
    });
    dashboard.addEventListener('pointerleave', () => {
      art.style.setProperty('--parallax-x', '0px');
      art.style.setProperty('--parallax-y', '0px');
    });
  }

  art.addEventListener('load', () => scene.classList.add('is-loaded'), { once: true });
  if (art.complete) scene.classList.add('is-loaded');
  syncVitals();
})();
