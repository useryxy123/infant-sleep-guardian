const MAX_POINTS = 120;
const state = {
  connected: false,
  sourceMode: 'idle',
  sourceEpoch: 0,
  demoTimer: null,
  cloudTimer: null,
  port: null,
  reader: null,
  rawBuffer: '',
  startedAt: null,
  samples: [],
  events: [],
  cryHistory: [],
  breathWave: [],
  heartWave: [],
  lastBreathWavePayload: '',
  lastHeartWavePayload: '',
  topicMeta: Object.create(null),
  latest: {
    breath: null,
    heart: null,
    distance: null,
    presence: 0,
    bodyMove: null,
    valid: false,
    breathWaveOk: false,
    heartWaveOk: false,
    breathPacketAmplitude: null,
    heartPacketAmplitude: null,
    noiseDb: null,
    noiseLevel: null,
    cryDetected: 0,
    cryConfidence: null,
    cryNoiseDb: null,
    cryRawPayload: '',
    cryUpdatedAt: null,
    speechConfidence: null,
    speechVeto: null,
    cryModelReady: null,
    cryRecentPositive: null,
    cryRecentWindow: null,
    cryModelDiag: null,
    temperatureC: null,
    humidityPercent: null,
    mq135Alert: 0,
    airLevel: null,
    postureClass: null,
    postureConfidence: null,
    faceClass: null,
    faceConfidence: null,
  },
};

const BEMFA_TOPICS = {
  radarStatus: 'radarstatus',
  breathWave: 'breathwave',
  heartWave: 'heartwave',
  noiseLevel: 'noiselevel',
  cryStatus: 'crystatus',
  envStatus: 'envstatus',
  postureStatus: 'r1203b1posture',
};

const BEMFA_MAX_AGE_MS = {
  [BEMFA_TOPICS.radarStatus]: 15_000,
  [BEMFA_TOPICS.breathWave]: 15_000,
  [BEMFA_TOPICS.heartWave]: 15_000,
  [BEMFA_TOPICS.noiseLevel]: 15_000,
  [BEMFA_TOPICS.cryStatus]: 15_000,
  [BEMFA_TOPICS.envStatus]: 30_000,
  [BEMFA_TOPICS.postureStatus]: 10 * 60_000,
};

const el = {
  connectBtn: document.getElementById('connectBtn'),
  demoBtn: document.getElementById('demoBtn'),
  clearLogBtn: document.getElementById('clearLogBtn'),
  smoothRange: document.getElementById('smoothRange'),
  smoothValue: document.getElementById('smoothValue'),
  validPill: document.getElementById('validPill'),
  validText: document.getElementById('validText'),
  breathValue: document.getElementById('breathValue'),
  heartValue: document.getElementById('heartValue'),
  distanceValue: document.getElementById('distanceValue'),
  moveValue: document.getElementById('moveValue'),
  heroBreathValue: document.getElementById('heroBreathValue'),
  heroHeartValue: document.getElementById('heroHeartValue'),
  heroDistanceValue: document.getElementById('heroDistanceValue'),
  heroMoveValue: document.getElementById('heroMoveValue'),
  heroNoiseValue: document.getElementById('heroNoiseValue'),
  heroCryValue: document.getElementById('heroCryValue'),
  heroCryConfidence: document.getElementById('heroCryConfidence'),
  cryDebugStatus: document.getElementById('cryDebugStatus'),
  cryDebugRaw: document.getElementById('cryDebugRaw'),
  cryDebugConfidence: document.getElementById('cryDebugConfidence'),
  cryDebugNoise: document.getElementById('cryDebugNoise'),
  cryDebugSpeech: document.getElementById('cryDebugSpeech'),
  cryDebugVeto: document.getElementById('cryDebugVeto'),
  cryDebugModelReady: document.getElementById('cryDebugModelReady'),
  cryDebugRecent: document.getElementById('cryDebugRecent'),
  cryDebugDiag: document.getElementById('cryDebugDiag'),
  cryDebugTime: document.getElementById('cryDebugTime'),
  cryDebugHint: document.getElementById('cryDebugHint'),
  cryDebugHistory: document.getElementById('cryDebugHistory'),
  heroTempValue: document.getElementById('heroTempValue'),
  heroHumValue: document.getElementById('heroHumValue'),
  heroAirValue: document.getElementById('heroAirValue'),
  heroAirLevel: document.getElementById('heroAirLevel'),
  heroSmoothValue: document.getElementById('heroSmoothValue'),
  breathHint: document.getElementById('breathHint'),
  heartHint: document.getElementById('heartHint'),
  presenceText: document.getElementById('presenceText'),
  moveHint: document.getElementById('moveHint'),
  sampleCountHero: document.getElementById('sampleCountHero'),
  validRateHero: document.getElementById('validRateHero'),
  confidenceValue: document.getElementById('confidenceValue'),
  confidenceHint: document.getElementById('confidenceHint'),
  breathSignal: document.getElementById('breathSignal'),
  heartSignal: document.getElementById('heartSignal'),
  distanceSignal: document.getElementById('distanceSignal'),
  breathBar: document.getElementById('breathBar'),
  heartBar: document.getElementById('heartBar'),
  distanceBar: document.getElementById('distanceBar'),
  moveBar: document.getElementById('moveBar'),
  sessionTime: document.getElementById('sessionTime'),
  avgBreath: document.getElementById('avgBreath'),
  avgHeart: document.getElementById('avgHeart'),
  rangeBreath: document.getElementById('rangeBreath'),
  rangeHeart: document.getElementById('rangeHeart'),
  avgDistance: document.getElementById('avgDistance'),
  avgMove: document.getElementById('avgMove'),
  qualityBadge: document.getElementById('qualityBadge'),
  breathAmp: document.getElementById('breathAmp'),
  heartAmp: document.getElementById('heartAmp'),
  breathWindowAmp: document.getElementById('breathWindowAmp'),
  heartWindowAmp: document.getElementById('heartWindowAmp'),
  heroPostureValue: document.getElementById('heroPostureValue'),
  heroPostureConfidence: document.getElementById('heroPostureConfidence'),
  heroFaceValue: document.getElementById('heroFaceValue'),
  vitalsBodyScene: document.getElementById('vitalsBodyScene'),
  eventList: document.getElementById('eventList'),
  eventCount: document.getElementById('eventCount'),
  logBox: document.getElementById('logBox'),
  trendChart: document.getElementById('trendChart'),
  trendTooltip: document.getElementById('trendTooltip'),
  breathWaveChart: document.getElementById('breathWaveChart'),
  heartWaveChart: document.getElementById('heartWaveChart'),
  confidenceGauge: document.getElementById('confidenceGauge'),
};

let trendHoverIndex = null;

function clamp(value, min, max) {
  return Math.max(min, Math.min(max, value));
}

function pct(value, min, max) {
  if (!Number.isFinite(value)) return 0;
  return clamp(((value - min) / (max - min)) * 100, 0, 100);
}

function hexToRgba(hex, alpha) {
  const value = hex.replace('#', '');
  if (value.length !== 6) return hex;
  const r = parseInt(value.slice(0, 2), 16);
  const g = parseInt(value.slice(2, 4), 16);
  const b = parseInt(value.slice(4, 6), 16);
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

function smoothingAlpha() {
  const strength = Number(el.smoothRange.value) / 100;
  return 0.72 - strength * 0.58;
}

function median(values) {
  const clean = values.filter((v) => Number.isFinite(v)).sort((a, b) => a - b);
  if (!clean.length) return null;
  return clean[Math.floor(clean.length / 2)];
}

function average(values) {
  const clean = values.filter((v) => Number.isFinite(v));
  if (!clean.length) return null;
  return clean.reduce((sum, value) => sum + value, 0) / clean.length;
}

function minMax(values) {
  const clean = values.filter((v) => Number.isFinite(v));
  if (!clean.length) return null;
  return [Math.min(...clean), Math.max(...clean)];
}

function smoothSeries(key) {
  const alpha = smoothingAlpha();
  let previous = null;
  return state.samples.map((point, index) => {
    const nearby = state.samples.slice(Math.max(0, index - 2), index + 3).map((item) => item[key]);
    const filtered = median(nearby);
    if (filtered == null) return null;
    previous = previous == null ? filtered : previous + alpha * (filtered - previous);
    return previous;
  });
}

function waveAmplitude(values) {
  if (!values.length) return 0;
  return Math.max(...values) - Math.min(...values);
}

function postureLabel(value) {
  const labels = {
    supine: '仰卧',
    lateral: '侧卧',
    prone: '俯卧',
  };
  return labels[value] || '未知睡姿';
}

function faceVisibilityLabel(value) {
  const labels = {
    face_clear: '面部清晰',
    face_possibly_blocked: '疑似遮挡',
    face_not_visible: '面部不可见',
    unknown: '面部状态未知',
  };
  return labels[value] || '面部状态未知';
}

function normalizeConfidence(value) {
  const number = Number(value);
  if (!Number.isFinite(number)) return null;
  return clamp(Math.round(number <= 1 ? number * 100 : number), 0, 100);
}

function resetRealtimeData() {
  state.startedAt = null;
  state.samples = [];
  state.breathWave = [];
  state.heartWave = [];
  state.lastBreathWavePayload = '';
  state.lastHeartWavePayload = '';
  state.topicMeta = Object.create(null);
  Object.assign(state.latest, {
    breath: null,
    heart: null,
    distance: null,
    presence: 0,
    bodyMove: null,
    valid: false,
    breathWaveOk: false,
    heartWaveOk: false,
    breathPacketAmplitude: null,
    heartPacketAmplitude: null,
    noiseDb: null,
    noiseLevel: null,
    cryDetected: 0,
    cryConfidence: null,
    cryNoiseDb: null,
    temperatureC: null,
    humidityPercent: null,
    mq135Alert: 0,
    airLevel: null,
    postureClass: null,
    postureConfidence: null,
    faceClass: null,
    faceConfidence: null,
  });
  trendHoverIndex = null;
}

function stopDemoSource() {
  if (!state.demoTimer) return false;
  clearInterval(state.demoTimer);
  state.demoTimer = null;
  state.sourceMode = 'idle';
  state.sourceEpoch += 1;
  el.demoBtn.innerHTML = '<span class="btn-icon">●</span>演示数据';
  return true;
}

function stopCloudSource() {
  if (!state.cloudTimer) return false;
  clearInterval(state.cloudTimer);
  state.cloudTimer = null;
  state.sourceMode = 'idle';
  state.sourceEpoch += 1;
  const btn = document.getElementById('bemfaBtn');
  if (btn) btn.textContent = '连接巴法云';
  const status = document.getElementById('bemfaStatusText');
  if (status) status.textContent = '已停止云端读取';
  return true;
}

function appendWaveSamples(key, values, options = {}) {
  if (!Array.isArray(values) || !values.length) return;
  const clean = values
    .map((value) => Number(value))
    .filter((value) => Number.isFinite(value) && value >= 0 && value <= 255);
  if (!clean.length) return;

  const signature = clean.join(',');
  const lastKey = key === 'breathWave' ? 'lastBreathWavePayload' : 'lastHeartWavePayload';
  if (options.dedupe && state[lastKey] === signature) return;
  state[lastKey] = signature;

  state[key].push(...clean);
  const maxLength = key === 'breathWave' ? 180 : 220;
  if (state[key].length > maxLength) {
    state[key] = state[key].slice(-maxLength);
  }
}

function confidenceScore() {
  const latest = state.latest;
  let score = 0;
  if (latest.presence) score += 18;
  if (latest.valid) score += 28;
  if (latest.breathWaveOk) score += 16;
  if (latest.heartWaveOk) score += 16;
  if (Number.isFinite(latest.distance) && latest.distance >= 35 && latest.distance <= 160) score += 12;
  if (Number.isFinite(latest.bodyMove)) score += clamp(10 - latest.bodyMove * 0.65, 0, 10);
  return Math.round(clamp(score, 0, 100));
}

function validRate() {
  if (!state.samples.length) return null;
  const validCount = state.samples.filter((item) => item.valid).length;
  return Math.round((validCount / state.samples.length) * 100);
}

function addEvent(title, detail) {
  const last = state.events[0];
  if (last && last.title === title && Date.now() - last.ts < 5000) return;
  state.events.unshift({
    ts: Date.now(),
    time: new Date().toLocaleTimeString(),
    title,
    detail,
  });
  if (state.events.length > 24) state.events.pop();
}

function pushSample() {
  const latest = state.latest;
  if (!Number.isFinite(latest.breath) && !Number.isFinite(latest.heart)) return;
  if (!state.startedAt) state.startedAt = Date.now();

  const breath = Number.isFinite(latest.breath) && latest.breath > 0 && latest.breath <= 40 ? latest.breath : null;
  const heart = Number.isFinite(latest.heart) && latest.heart >= 40 && latest.heart <= 180 ? latest.heart : null;

  const sample = {
    time: new Date(),
    breath,
    heart,
    distance: Number.isFinite(latest.distance) ? latest.distance : null,
    bodyMove: Number.isFinite(latest.bodyMove) ? latest.bodyMove : null,
    valid: latest.valid,
  };

  state.samples.push(sample);
  if (state.samples.length > MAX_POINTS) state.samples.shift();

  if (!latest.valid) addEvent('信号未稳定', '波形、距离或体动不满足可信条件');
  else if (latest.bodyMove > 12) addEvent('体动偏高', `体动幅度 ${latest.bodyMove}，心率可能短时波动`);
  else if (latest.distance === 0) addEvent('距离回读为 0', '仍有波形时可参考趋势，但建议微调雷达角度');
}

function parseNumbersFromHexLine(line) {
  const hex = line.match(/\b[0-9A-F]{2}\b/g);
  if (!hex) return [];
  return hex.map((item) => parseInt(item, 16));
}

function handleLine(line) {
  const text = line.trim();
  if (!text) return;
  appendLog(text);

  let match = text.match(/\[BREATH\]\s+rate=(\d+)/);
  if (match) state.latest.breath = Number(match[1]);

  match = text.match(/\[HEART\]\s+rate=(\d+)/);
  if (match) state.latest.heart = Number(match[1]);

  match = text.match(/\[DISTANCE\]\s+(\d+)/);
  if (match) state.latest.distance = Number(match[1]);

  match = text.match(/\[BODY MOVE\]\s+value=(\d+)/);
  if (match) state.latest.bodyMove = Number(match[1]);

  if (text.includes('[PRESENCE]')) {
    state.latest.presence = text.includes('person detected') ? 1 : 0;
  }

  if (text.includes('[BREATH WAVE]')) {
    const packet = parseNumbersFromHexLine(text);
    appendWaveSamples('breathWave', packet);
    state.latest.breathPacketAmplitude = packet.length ? waveAmplitude(packet) : null;
    state.latest.breathWaveOk = text.includes('signal=YES');
  }

  if (text.includes('[HEART WAVE]')) {
    const packet = parseNumbersFromHexLine(text);
    appendWaveSamples('heartWave', packet);
    state.latest.heartPacketAmplitude = packet.length ? waveAmplitude(packet) : null;
    state.latest.heartWaveOk = text.includes('signal=YES');
  }

  match = text.match(/\[SUMMARY\].*breath=(\d+).*heart=(\d+).*presence=(\d+).*distance=(\d+).*bodyMove=(\d+).*valid=(YES|NO)/);
  if (match) {
    state.latest.breath = Number(match[1]);
    state.latest.heart = Number(match[2]);
    state.latest.presence = Number(match[3]);
    state.latest.distance = Number(match[4]);
    state.latest.bodyMove = Number(match[5]);
    state.latest.valid = match[6] === 'YES';
    pushSample();
  } else if (text.includes('[BREATH]') || text.includes('[HEART]')) {
    state.latest.valid = state.latest.presence === 1 &&
      state.latest.breathWaveOk &&
      state.latest.heartWaveOk &&
      Number.isFinite(state.latest.breath) &&
      Number.isFinite(state.latest.heart);
    pushSample();
  }

  render();
}

function parseHashPayload(payload) {
  if (!payload || typeof payload !== 'string') return [];
  const hashBlocks = payload.match(/#(?:-?\d+#){1,12}/g);
  const source = hashBlocks && hashBlocks.length ? hashBlocks[hashBlocks.length - 1] : payload;
  return source
    .split('#')
    .map((item) => item.trim())
    .filter((item) => item !== '')
    .map((item) => Number(item))
    .filter((value) => Number.isFinite(value));
}

function isRadarStatusCandidate(values) {
  return values.length >= 6 &&
    values[0] >= 40 && values[0] <= 180 &&
    values[1] > 0 && values[1] <= 40 &&
    values[2] >= 0 && values[2] <= 400 &&
    values[3] >= 0 && values[3] <= 100 &&
    (values[4] === 0 || values[4] === 1) &&
    (values[5] === 0 || values[5] === 1);
}

function normalizeRadarStatusValues(values) {
  if (!Array.isArray(values) || values.length < 3) return null;

  for (let i = 0; i <= values.length - 6; i += 1) {
    const candidate = values.slice(i, i + 6);
    if (isRadarStatusCandidate(candidate)) return candidate;
  }

  if (values.length >= 6) {
    return values.slice(0, 6);
  }

  return values;
}

function handleBemfaTopic(topic, payload, options = {}) {
  appendLog(`[Bemfa] ${topic}: ${payload}`);

  if (topic === BEMFA_TOPICS.postureStatus) {
    try {
      const posture = JSON.parse(payload);
      state.latest.postureClass = typeof posture.class === 'string' ? posture.class : null;
      state.latest.postureConfidence = normalizeConfidence(posture.confidence);
      state.latest.faceClass = typeof posture.face_visibility?.class === 'string'
        ? posture.face_visibility.class
        : null;
      state.latest.faceConfidence = normalizeConfidence(posture.face_visibility?.confidence);
      appendLog(`[Cloud Parse] posture=${state.latest.postureClass}, confidence=${state.latest.postureConfidence}, face=${state.latest.faceClass}, faceConfidence=${state.latest.faceConfidence}`);
    } catch (error) {
      state.latest.postureClass = null;
      state.latest.postureConfidence = null;
      state.latest.faceClass = null;
      state.latest.faceConfidence = null;
      throw new Error(`姿态数据不是有效 JSON：${error.message}`);
    }
    if (!options.deferRender) render();
    return;
  }

  let values = parseHashPayload(payload);

  if (topic === BEMFA_TOPICS.radarStatus && values.length >= 3) {
    const rawValues = values.slice();
    values = normalizeRadarStatusValues(values) || values;
    appendLog(`[Cloud Values] raw=${rawValues.join(',')} selected=${values.join(',')}`);
    // New ESP32 cloud format:
    // #heartRate#breathRate#distanceCm#bodyMoveAmplitude#presence#valid#
    // Old format compatibility:
    // #heartRate#breathRate#bodyMoveLevel#
    state.latest.heart = values[0];
    state.latest.breath = values[1];

    if (values.length >= 6) {
      const heart = values[0];
      const breath = values[1];
      const distance = values[2];
      const bodyMove = values[3];
      const presence = values[4];
      const valid = values[5];

      state.latest.heart = heart;
      state.latest.breath = breath;
      state.latest.distance = distance;
      state.latest.bodyMove = bodyMove;
      state.latest.presence = presence;
      state.latest.valid = valid === 1;
      appendLog(`[Cloud Parse] heart=${values[0]}, breath=${values[1]}, distance=${values[2]}, bodyMove=${values[3]}, presence=${values[4]}, valid=${values[5]}`);
    } else {
      state.latest.bodyMove = values[2];
      state.latest.presence = values[0] > 0 || values[1] > 0 ? 1 : state.latest.presence;
      state.latest.valid = state.latest.presence === 1 &&
        state.latest.breathWaveOk &&
        state.latest.heartWaveOk &&
        Number.isFinite(state.latest.breath) &&
        Number.isFinite(state.latest.heart) &&
        state.latest.heart >= 40 &&
        state.latest.breath > 0 &&
        state.latest.breath <= 40;
      appendLog(`[Cloud Parse: old] heart=${values[0]}, breath=${values[1]}, bodyMove=${values[2]}`);
    }

    if (state.latest.heart < 40) {
      state.latest.valid = false;
    }
    if (state.latest.breath <= 0 || state.latest.breath > 40) {
      state.latest.valid = false;
    }
    pushSample();
    if (!options.deferRender) render();
    return;
  }

  if (topic === BEMFA_TOPICS.breathWave && values.length > 0) {
    const packet = values.slice(0, 64);
    state.latest.breathPacketAmplitude = waveAmplitude(packet);
    appendWaveSamples('breathWave', packet, { dedupe: true });
    state.latest.breathWaveOk = state.latest.breathPacketAmplitude >= 2;
  }

  if (topic === BEMFA_TOPICS.heartWave && values.length > 0) {
    const packet = values.slice(0, 64);
    state.latest.heartPacketAmplitude = waveAmplitude(packet);
    appendWaveSamples('heartWave', packet, { dedupe: true });
    state.latest.heartWaveOk = state.latest.heartPacketAmplitude >= 2;
  }

  if (topic === BEMFA_TOPICS.noiseLevel && values.length >= 2) {
    // #noiseDb#noiseLevel#  noiseLevel: 0 quiet, 1 normal, 2 noisy
    state.latest.noiseDb = values[0];
    state.latest.noiseLevel = values[1];
    appendLog(`[Cloud Parse] noiseDb=${values[0]}, noiseLevel=${values[1]}`);
  }

  if (topic === BEMFA_TOPICS.cryStatus && values.length >= 3) {
    // #cryDetected#babyCryConfidence#noiseDb#speechConfidence#speechVeto#modelReady#recentCry#recentWindow#modelDiag#
    // Old retained payload may still be #cryDetected#confidence#noiseDb#.
    state.latest.cryDetected = values[0];
    state.latest.cryConfidence = values[1];
    state.latest.cryNoiseDb = values[2];
    state.latest.speechConfidence = values.length >= 4 ? values[3] : null;
    state.latest.speechVeto = values.length >= 5 ? values[4] : null;
    state.latest.cryModelReady = values.length >= 6 ? values[5] : null;
    state.latest.cryRecentPositive = values.length >= 7 ? values[6] : null;
    state.latest.cryRecentWindow = values.length >= 8 ? values[7] : null;
    state.latest.cryModelDiag = values.length >= 9 ? values[8] : null;
    state.latest.cryRawPayload = payload;
    state.latest.cryUpdatedAt = new Date();
    state.cryHistory.unshift({
      time: state.latest.cryUpdatedAt.toLocaleTimeString(),
      raw: payload,
      cry: values[0],
      confidence: values[1],
      noiseDb: values[2],
      speechConfidence: values.length >= 4 ? values[3] : null,
      speechVeto: values.length >= 5 ? values[4] : null,
      modelReady: values.length >= 6 ? values[5] : null,
      recentPositive: values.length >= 7 ? values[6] : null,
      recentWindow: values.length >= 8 ? values[7] : null,
      modelDiag: values.length >= 9 ? values[8] : null,
    });
    state.cryHistory = state.cryHistory.slice(0, 6);
    appendLog(`[Cloud Parse] cry=${values[0]}, babyCry=${values[1]}, noiseDb=${values[2]}, speech=${state.latest.speechConfidence ?? '--'}, veto=${state.latest.speechVeto ?? '--'}, modelReady=${state.latest.cryModelReady ?? '--'}, window=${state.latest.cryRecentPositive ?? '--'}/${state.latest.cryRecentWindow ?? '--'}, diag=${state.latest.cryModelDiag ?? '--'}`);
  }

  if (topic === BEMFA_TOPICS.envStatus && values.length >= 4) {
    // #tempC_x10#humidity_x10#mq135Alert#airLevel#
    // Old retained payload may still be #tempC_x10#humidity_x10#lux#mq135Alert#airLevel#.
    const mqIndex = values.length >= 5 ? 3 : 2;
    const airIndex = values.length >= 5 ? 4 : 3;
    const parsedTemp = values[0] <= -999 ? null : values[0] / 10;
    state.latest.temperatureC = parsedTemp != null && parsedTemp >= 5 && parsedTemp <= 45 ? parsedTemp : null;
    state.latest.humidityPercent = values[1] < 0 ? null : values[1] / 10;
    state.latest.mq135Alert = values[mqIndex];
    state.latest.airLevel = values[airIndex];
    appendLog(`[Cloud Parse] temp=${state.latest.temperatureC}, humidity=${state.latest.humidityPercent}, mq135Alert=${values[mqIndex]}, airLevel=${values[airIndex]}`);
  }

  if (!options.deferRender) render();
}

function extractBemfaRecord(json) {
  if (!json) return null;

  let source = json;
  if (Array.isArray(json.data) && json.data.length) source = json.data[0];
  else if (json.data && typeof json.data === 'object') source = json.data;
  else if (Array.isArray(json) && json.length) source = json[0];
  else if (typeof json.data === 'string') source = json.data;

  if (typeof source === 'string') {
    return { msg: source, time: null, unix: null };
  }
  if (!source || typeof source !== 'object') return null;

  const msg = typeof source.msg === 'string'
    ? source.msg
    : typeof source.message === 'string'
      ? source.message
      : typeof json.msg === 'string'
        ? json.msg
        : null;
  if (!msg) return null;

  const unix = Number(source.unix);
  return {
    msg,
    time: typeof source.time === 'string' ? source.time : null,
    unix: Number.isFinite(unix) && unix > 0 ? unix : null,
  };
}

function bemfaRecordTimestampMs(record) {
  if (Number.isFinite(record?.unix)) return record.unix * 1000;
  if (!record?.time) return null;
  const normalized = record.time.includes('T')
    ? record.time
    : `${record.time.replace(' ', 'T')}+08:00`;
  const timestamp = Date.parse(normalized);
  return Number.isFinite(timestamp) ? timestamp : null;
}

function getBemfaRecordFreshness(topic, record) {
  const timestampMs = bemfaRecordTimestampMs(record);
  const maxAgeMs = BEMFA_MAX_AGE_MS[topic] ?? 30_000;
  if (timestampMs == null) {
    return { fresh: true, ageMs: null, timestampMs: null, maxAgeMs };
  }
  const ageMs = Date.now() - timestampMs;
  return {
    fresh: ageMs >= -5 * 60_000 && ageMs <= maxAgeMs,
    ageMs,
    timestampMs,
    maxAgeMs,
  };
}

function formatDataAge(ageMs) {
  if (!Number.isFinite(ageMs)) return '时间未知';
  const seconds = Math.max(0, Math.round(ageMs / 1000));
  if (seconds < 60) return `${seconds} 秒前`;
  const minutes = Math.round(seconds / 60);
  if (minutes < 60) return `${minutes} 分钟前`;
  const hours = Math.round(minutes / 60);
  if (hours < 48) return `${hours} 小时前`;
  return `${Math.round(hours / 24)} 天前`;
}

function invalidateBemfaTopic(topic) {
  if (topic === BEMFA_TOPICS.radarStatus) {
    Object.assign(state.latest, {
      breath: null,
      heart: null,
      distance: null,
      presence: 0,
      bodyMove: null,
      valid: false,
    });
  } else if (topic === BEMFA_TOPICS.breathWave) {
    state.latest.breathWaveOk = false;
    state.latest.breathPacketAmplitude = null;
  } else if (topic === BEMFA_TOPICS.heartWave) {
    state.latest.heartWaveOk = false;
    state.latest.heartPacketAmplitude = null;
  } else if (topic === BEMFA_TOPICS.noiseLevel) {
    state.latest.noiseDb = null;
    state.latest.noiseLevel = null;
  } else if (topic === BEMFA_TOPICS.cryStatus) {
    state.latest.cryDetected = 0;
    state.latest.cryConfidence = null;
    state.latest.cryNoiseDb = null;
    state.latest.speechConfidence = null;
    state.latest.speechVeto = null;
    state.latest.cryModelReady = null;
    state.latest.cryRecentPositive = null;
    state.latest.cryRecentWindow = null;
    state.latest.cryModelDiag = null;
  } else if (topic === BEMFA_TOPICS.envStatus) {
    state.latest.temperatureC = null;
    state.latest.humidityPercent = null;
    state.latest.mq135Alert = 0;
    state.latest.airLevel = null;
  } else if (topic === BEMFA_TOPICS.postureStatus) {
    state.latest.postureClass = null;
    state.latest.postureConfidence = null;
    state.latest.faceClass = null;
    state.latest.faceConfidence = null;
  }
}

async function fetchBemfaTopic(uid, topic) {
  const url = new URL('https://apis.bemfa.com/va/getmsg');
  url.searchParams.set('uid', uid);
  url.searchParams.set('topic', topic);
  url.searchParams.set('type', '1');
  url.searchParams.set('num', '1');

  const response = await fetch(url.toString(), { cache: 'no-store' });
  if (!response.ok) {
    throw new Error(`HTTP ${response.status}`);
  }
  const json = await response.json();
  if (json.code !== undefined && Number(json.code) !== 0) {
    throw new Error(json.message || `code ${json.code}`);
  }
  const record = extractBemfaRecord(json);
  if (!record) {
    throw new Error(`empty ${topic}`);
  }
  return { topic, ...record };
}

async function pollBemfaOnce(epoch = state.sourceEpoch) {
  const uidInput = document.getElementById('bemfaUidInput');
  const status = document.getElementById('bemfaStatusText');
  const uid = uidInput ? uidInput.value.trim() : '';
  if (!uid) {
    if (status) status.textContent = '请输入巴法云私钥';
    return;
  }

  localStorage.setItem('bemfa_uid', uid);
  const topics = Object.values(BEMFA_TOPICS);
  const results = await Promise.allSettled(topics.map((topic) => fetchBemfaTopic(uid, topic)));
  if (state.sourceMode !== 'cloud' || epoch !== state.sourceEpoch) return;
  let freshCount = 0;
  let staleCount = 0;
  let failedCount = 0;

  results.forEach((result, index) => {
    const topic = topics[index];
    if (result.status === 'rejected') {
      failedCount += 1;
      const previous = state.topicMeta[topic];
      const ageMs = Number.isFinite(previous?.timestampMs) ? Date.now() - previous.timestampMs : null;
      const maxAgeMs = BEMFA_MAX_AGE_MS[topic] ?? 30_000;
      const fresh = Number.isFinite(ageMs) && ageMs >= -5 * 60_000 && ageMs <= maxAgeMs;
      state.topicMeta[topic] = {
        ...previous,
        fresh,
        ageMs,
        maxAgeMs,
        error: result.reason?.message || '读取失败',
      };
      if (!fresh) invalidateBemfaTopic(topic);
      appendLog(`[Bemfa] ${topic} 读取失败：${result.reason?.message || '未知错误'}`);
      return;
    }

    const record = result.value;
    const freshness = getBemfaRecordFreshness(topic, record);
    state.topicMeta[topic] = { ...freshness, time: record.time, unix: record.unix, error: null };
    if (!freshness.fresh) {
      staleCount += 1;
      invalidateBemfaTopic(topic);
      appendLog(`[Bemfa] ${topic} 数据已过期（${formatDataAge(freshness.ageMs)}），本轮不参与实时显示`);
      return;
    }

    try {
      handleBemfaTopic(topic, record.msg, { deferRender: true });
      freshCount += 1;
    } catch (error) {
      failedCount += 1;
      state.topicMeta[topic] = { ...state.topicMeta[topic], fresh: false, error: error.message };
      invalidateBemfaTopic(topic);
      appendLog(`[Bemfa] ${topic} 解析失败：${error.message}`);
    }
  });

  render();
  const detail = [
    staleCount ? `${staleCount} 项过期` : '',
    failedCount ? `${failedCount} 项失败` : '',
  ].filter(Boolean).join(' · ');
  if (status) {
    status.textContent = freshCount === topics.length
      ? `已同步 ${freshCount}/${topics.length} · ${new Date().toLocaleTimeString()}`
      : `部分同步 ${freshCount}/${topics.length}${detail ? ` · ${detail}` : ''}`;
  }
}

async function toggleBemfaCloud() {
  const btn = document.getElementById('bemfaBtn');
  const status = document.getElementById('bemfaStatusText');

  if (state.cloudTimer) {
    stopCloudSource();
    if (status) status.textContent = '已停止云端读取';
    addEvent('巴法云已断开', '网页停止拉取 MQTT 主题数据');
    render();
    return;
  }

  const uid = document.getElementById('bemfaUidInput')?.value.trim();
  if (!uid) {
    if (status) status.textContent = '请输入巴法云私钥';
    return;
  }

  if (state.reader) await disconnectSerial();
  const stoppedDemo = stopDemoSource();
  resetRealtimeData();
  state.sourceMode = 'cloud';
  state.sourceEpoch += 1;
  const epoch = state.sourceEpoch;
  if (btn) btn.textContent = '停止巴法云';
  if (status) status.textContent = '正在读取云端数据...';
  addEvent('巴法云读取已启动', `正在同步 7 个主题${stoppedDemo ? '，演示数据已自动停止' : ''}`);
  pollBemfaOnce(epoch);
  state.cloudTimer = setInterval(() => pollBemfaOnce(epoch), 3000);
  render();
}

function installBemfaControls() {
  const actions = document.querySelector('.actions');
  if (!actions || document.getElementById('bemfaUidInput')) return;

  const wrap = document.createElement('div');
  wrap.className = 'cloud-control';
  wrap.innerHTML = `
    <input id="bemfaUidInput" type="password" placeholder="巴法云私钥" autocomplete="off">
    <button id="bemfaBtn" class="btn" type="button">连接巴法云</button>
    <span id="bemfaStatusText">云端未连接</span>
  `;
  actions.appendChild(wrap);
  document.getElementById('bemfaUidInput').value = localStorage.getItem('bemfa_uid') || '';
  document.getElementById('bemfaBtn').addEventListener('click', toggleBemfaCloud);
}

function appendLog(line) {
  const stamp = new Date().toLocaleTimeString();
  el.logBox.textContent = `[${stamp}] ${line}\n` + el.logBox.textContent;
  const lines = el.logBox.textContent.split('\n');
  if (lines.length > 150) el.logBox.textContent = lines.slice(0, 150).join('\n');
}

async function connectSerial() {
  if (!('serial' in navigator)) {
    appendLog('当前浏览器不支持 Web Serial，请用 Chrome 或 Edge 打开。');
    return;
  }

  if (state.reader) {
    await disconnectSerial();
    return;
  }

  el.connectBtn.classList.add('is-loading');
  el.connectBtn.disabled = true;
  try {
    state.port = await navigator.serial.requestPort();
    await state.port.open({ baudRate: 115200 });
    const decoder = new TextDecoderStream();
    state.port.readable.pipeTo(decoder.writable).catch(() => {});
    state.reader = decoder.readable.getReader();
    state.connected = true;
    stopCloudSource();
    stopDemoSource();
    resetRealtimeData();
    state.sourceMode = 'serial';
    state.sourceEpoch += 1;
    el.connectBtn.innerHTML = '<span class="btn-icon">×</span>断开串口';
    addEvent('串口已连接', '等待 ESP32 输出雷达数据');
    appendLog('串口已连接，等待 ESP32 数据。');
    readLoop();
  } catch (error) {
    appendLog(`连接失败：${error.message}`);
  } finally {
    el.connectBtn.classList.remove('is-loading');
    el.connectBtn.disabled = false;
  }
}

async function disconnectSerial() {
  try {
    if (state.reader) {
      await state.reader.cancel();
      state.reader.releaseLock();
    }
    if (state.port) await state.port.close();
  } catch (error) {
    appendLog(`断开异常：${error.message}`);
  } finally {
    state.reader = null;
    state.port = null;
    state.connected = false;
    if (state.sourceMode === 'serial') {
      state.sourceMode = 'idle';
      state.sourceEpoch += 1;
    }
    el.connectBtn.innerHTML = '<span class="btn-icon">⌁</span>连接雷达串口';
    addEvent('串口已断开', '实时读取已停止');
    render();
  }
}

async function readLoop() {
  while (state.reader) {
    try {
      const { value, done } = await state.reader.read();
      if (done) break;
      state.rawBuffer += value;
      const lines = state.rawBuffer.split(/\r?\n/);
      state.rawBuffer = lines.pop() || '';
      lines.forEach(handleLine);
    } catch (error) {
      appendLog(`读取异常：${error.message}`);
      break;
    }
  }
}

async function toggleDemo() {
  if (state.demoTimer) {
    stopDemoSource();
    addEvent('演示已停止', '等待真实串口数据');
    render();
    return;
  }

  if (state.reader) await disconnectSerial();
  const stoppedCloud = stopCloudSource();
  resetRealtimeData();
  state.sourceMode = 'demo';
  state.sourceEpoch += 1;
  el.demoBtn.innerHTML = '<span class="btn-icon">Ⅱ</span>停止演示';
  addEvent('演示已启动', `正在生成模拟睡眠数据${stoppedCloud ? '，云端读取已自动停止' : ''}`);
  const demoStartedAt = Date.now();
  Object.assign(state.latest, postureForDemoElapsed(0));
  render();
  let t = 0;
  state.demoTimer = setInterval(() => {
    t += 1;
    Object.assign(state.latest, postureForDemoElapsed(Date.now() - demoStartedAt));
    const breath = Math.round(20 + Math.sin(t / 8) * 2 + (Math.random() - 0.5) * 1.4);
    const heart = Math.round(82 + Math.sin(t / 11) * 5 + (Math.random() - 0.5) * 3);
    const move = Math.max(1, Math.round(5 + Math.sin(t / 5) * 3 + Math.random() * 4));
    const distance = Math.round(74 + Math.sin(t / 18) * 5);
    const valid = move < 12;
    const breathPacket = Array.from({ length: 8 }, (_, i) => Math.round(126 + Math.sin((i + t) / 4) * 18 + Math.sin((i + t) / 1.7) * 4));
    const heartPacket = Array.from({ length: 8 }, (_, i) => Math.round(132 + Math.sin((i + t) / 2.5) * 35 + (i % 9 === 0 ? 44 : 0)));
    appendWaveSamples('breathWave', breathPacket);
    appendWaveSamples('heartWave', heartPacket);
    state.latest.breathPacketAmplitude = waveAmplitude(breathPacket);
    state.latest.heartPacketAmplitude = waveAmplitude(heartPacket);
    state.latest.breathWaveOk = true;
    state.latest.heartWaveOk = true;
    handleLine(`[SUMMARY] breath=${breath} times/min, heart=${heart} bpm, presence=1, distance=${distance} cm, bodyMove=${move}, breathWave=OK(112-139), heartWave=OK(68-178), valid=${valid ? 'YES' : 'NO'} ${valid ? '' : '- keep still in front of radar'}`);
  }, 900);
}

function resizeCanvas(canvas) {
  const rect = canvas.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  if (rect.width < 2 || rect.height < 2) {
    return { width: canvas.width, height: canvas.height, dpr };
  }
  const width = Math.max(1, Math.round(rect.width * dpr));
  const height = Math.max(1, Math.round(rect.height * dpr));
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
  return { width, height, dpr };
}

function drawGrid(ctx, width, height) {
  ctx.clearRect(0, 0, width, height);
  const gradient = ctx.createLinearGradient(0, 0, 0, height);
  gradient.addColorStop(0, 'rgba(8, 29, 58, 0.96)');
  gradient.addColorStop(1, 'rgba(3, 14, 34, 0.98)');
  ctx.fillStyle = gradient;
  ctx.fillRect(0, 0, width, height);
  ctx.strokeStyle = 'rgba(169, 220, 255, 0.085)';
  ctx.lineWidth = 1;
  for (let x = 0; x <= width; x += width / 10) {
    ctx.beginPath();
    ctx.moveTo(x, 0);
    ctx.lineTo(x, height);
    ctx.stroke();
  }
  for (let y = 0; y <= height; y += height / 6) {
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(width, y);
    ctx.stroke();
  }
}

function drawTrendGrid(ctx, width, height, dpr) {
  const padding = {
    left: 58 * dpr,
    right: 58 * dpr,
    top: 42 * dpr,
    bottom: 40 * dpr,
  };
  const plotWidth = width - padding.left - padding.right;
  const plotHeight = height - padding.top - padding.bottom;
  const background = ctx.createLinearGradient(0, 0, 0, height);
  background.addColorStop(0, '#08213d');
  background.addColorStop(1, '#061a31');

  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = background;
  ctx.fillRect(0, 0, width, height);

  ctx.save();
  ctx.strokeStyle = 'rgba(169, 189, 208, 0.09)';
  ctx.lineWidth = Math.max(1, dpr * 0.7);
  for (let column = 0; column <= 6; column += 1) {
    const x = padding.left + (column / 6) * plotWidth;
    ctx.beginPath();
    ctx.moveTo(x, padding.top);
    ctx.lineTo(x, height - padding.bottom);
    ctx.stroke();
  }
  for (let row = 0; row <= 4; row += 1) {
    const y = padding.top + (row / 4) * plotHeight;
    ctx.beginPath();
    ctx.moveTo(padding.left, y);
    ctx.lineTo(width - padding.right, y);
    ctx.stroke();
  }

  const breathTicks = [35, 28, 22, 15, 8];
  const heartTicks = [125, 105, 85, 65, 45];
  ctx.font = `${12 * dpr}px Inter, "Microsoft YaHei", sans-serif`;
  ctx.textBaseline = 'middle';
  breathTicks.forEach((value, index) => {
    const y = padding.top + (index / 4) * plotHeight;
    ctx.fillStyle = 'rgba(115, 234, 217, 0.76)';
    ctx.textAlign = 'right';
    ctx.fillText(String(value), padding.left - 12 * dpr, y);
    ctx.fillStyle = 'rgba(255, 143, 184, 0.76)';
    ctx.textAlign = 'left';
    ctx.fillText(String(heartTicks[index]), width - padding.right + 12 * dpr, y);
  });

  ctx.textBaseline = 'alphabetic';
  ctx.font = `${11 * dpr}px Inter, "Microsoft YaHei", sans-serif`;
  ctx.fillStyle = 'rgba(169, 189, 208, 0.78)';
  ctx.textAlign = 'left';
  ctx.fillText('呼吸率 / 次/分', padding.left, 25 * dpr);
  ctx.textAlign = 'right';
  ctx.fillText('心率 / bpm', width - padding.right, 25 * dpr);

  if (state.samples.length) {
    const labelCount = Math.min(5, state.samples.length);
    for (let label = 0; label < labelCount; label += 1) {
      const ratio = labelCount === 1 ? 0 : label / (labelCount - 1);
      const index = Math.round(ratio * (state.samples.length - 1));
      const sample = state.samples[index];
      const x = padding.left + ratio * plotWidth;
      ctx.fillStyle = 'rgba(169, 189, 208, 0.72)';
      ctx.textAlign = label === 0 ? 'left' : label === labelCount - 1 ? 'right' : 'center';
      ctx.fillText(sample.time.toLocaleTimeString([], { hour12: false }), x, height - 14 * dpr);
    }
  }
  ctx.restore();
  return padding;
}

function plotLine(ctx, values, min, max, color, options = {}) {
  const width = ctx.canvas.width;
  const height = ctx.canvas.height;
  const pad = options.pad || 44;
  const padLeft = options.padLeft ?? pad;
  const padRight = options.padRight ?? pad;
  const padTop = options.padTop ?? pad;
  const padBottom = options.padBottom ?? pad;
  const points = values
    .map((value, index) => ({ value, index }))
    .filter((point) => Number.isFinite(point.value));
  if (points.length < 2) return;

  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = options.width || 3;
  ctx.globalAlpha = options.alpha ?? 1;
  ctx.shadowColor = options.shadow || color;
  ctx.shadowBlur = options.shadowBlur ?? 16;
  if (options.dash) ctx.setLineDash(options.dash);
  ctx.beginPath();
  points.forEach((point, pathIndex) => {
    const x = padLeft + (point.index / Math.max(1, values.length - 1)) * (width - padLeft - padRight);
    const normalized = clamp((point.value - min) / (max - min), 0, 1);
    const y = height - padBottom - normalized * (height - padTop - padBottom);
    if (pathIndex === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();
  ctx.restore();
}

function getWaveViewport(values, maxPoints) {
  const clean = values.filter((value) => Number.isFinite(value));
  if (clean.length <= maxPoints) return clean;
  return clean.slice(-maxPoints);
}

function normalizeWave(values) {
  if (values.length < 2) return [];
  const avg = average(values) ?? 128;
  const amplitude = Math.max(10, waveAmplitude(values) / 2);
  return values.map((value) => clamp((value - avg) / amplitude, -1, 1));
}

function drawSmoothPath(ctx, points) {
  if (points.length < 2) return;
  ctx.beginPath();
  ctx.moveTo(points[0].x, points[0].y);

  for (let i = 0; i < points.length - 1; i += 1) {
    const p0 = points[Math.max(0, i - 1)];
    const p1 = points[i];
    const p2 = points[i + 1];
    const p3 = points[Math.min(points.length - 1, i + 2)];
    const cp1x = p1.x + (p2.x - p0.x) / 6;
    const cp1y = p1.y + (p2.y - p0.y) / 6;
    const cp2x = p2.x - (p3.x - p1.x) / 6;
    const cp2y = p2.y - (p3.y - p1.y) / 6;
    ctx.bezierCurveTo(cp1x, cp1y, cp2x, cp2y, p2.x, p2.y);
  }
}

function drawTrend() {
  const { width, height, dpr } = resizeCanvas(el.trendChart);
  const ctx = el.trendChart.getContext('2d');
  const padding = drawTrendGrid(ctx, width, height, dpr);

  const rawHeart = state.samples.map((item) => item.heart);
  const rawBreath = state.samples.map((item) => item.breath);
  const heart = smoothSeries('heart');
  const breath = smoothSeries('breath');
  const lineOptions = {
    padLeft: padding.left,
    padRight: padding.right,
    padTop: padding.top,
    padBottom: padding.bottom,
  };

  plotLine(ctx, rawHeart, 45, 125, 'rgba(149, 174, 198, 0.42)', { ...lineOptions, width: 1 * dpr, alpha: 0.58, shadowBlur: 0 });
  plotLine(ctx, rawBreath, 8, 35, 'rgba(149, 174, 198, 0.34)', { ...lineOptions, width: 1 * dpr, alpha: 0.5, shadowBlur: 0 });
  plotLine(ctx, heart, 45, 125, '#ff8fb8', { ...lineOptions, width: 2.3 * dpr, shadow: 'rgba(255, 143, 184, 0.24)', shadowBlur: 5 * dpr });
  plotLine(ctx, breath, 8, 35, '#73ead9', { ...lineOptions, width: 2.3 * dpr, shadow: 'rgba(115, 234, 217, 0.22)', shadowBlur: 5 * dpr });

  if (trendHoverIndex != null && state.samples.length) {
    const index = clamp(trendHoverIndex, 0, state.samples.length - 1);
    const sample = state.samples[index];
    const x = padding.left + (index / Math.max(1, state.samples.length - 1)) * (width - padding.left - padding.right);
    ctx.save();
    ctx.strokeStyle = 'rgba(244, 248, 252, 0.34)';
    ctx.lineWidth = Math.max(1, dpr);
    ctx.beginPath();
    ctx.moveTo(x, padding.top);
    ctx.lineTo(x, height - padding.bottom);
    ctx.stroke();

    [
      { value: sample.breath, min: 8, max: 35, color: '#73ead9' },
      { value: sample.heart, min: 45, max: 125, color: '#ff8fb8' },
    ].forEach((point) => {
      if (!Number.isFinite(point.value)) return;
      const normalized = clamp((point.value - point.min) / (point.max - point.min), 0, 1);
      const y = height - padding.bottom - normalized * (height - padding.top - padding.bottom);
      ctx.fillStyle = '#071d36';
      ctx.strokeStyle = point.color;
      ctx.lineWidth = 2 * dpr;
      ctx.beginPath();
      ctx.arc(x, y, 4 * dpr, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    });
    ctx.restore();
  }
}

function drawWave(canvas, values, color) {
  const { width, height } = resizeCanvas(canvas);
  const ctx = canvas.getContext('2d');
  drawGrid(ctx, width, height);

  const viewport = getWaveViewport(values, Math.max(80, Math.floor(width / 6)));
  const normalized = normalizeWave(viewport);
  if (normalized.length < 2) return;

  const padX = 24;
  const centerY = height * 0.52;
  const waveHeight = height * 0.32;
  const points = normalized.map((value, index) => ({
    x: padX + (index / Math.max(1, normalized.length - 1)) * (width - padX * 2),
    y: centerY - value * waveHeight,
  }));

  ctx.save();
  ctx.strokeStyle = 'rgba(180, 220, 255, 0.18)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(padX, centerY);
  ctx.lineTo(width - padX, centerY);
  ctx.stroke();

  const fill = ctx.createLinearGradient(0, 0, 0, height);
  fill.addColorStop(0, hexToRgba(color, 0.26));
  fill.addColorStop(1, 'rgba(0, 0, 0, 0)');
  ctx.fillStyle = fill;
  drawSmoothPath(ctx, points);
  ctx.lineTo(points[points.length - 1].x, centerY);
  ctx.lineTo(points[0].x, centerY);
  ctx.closePath();
  ctx.fill();

  ctx.strokeStyle = color;
  ctx.lineWidth = 2.4;
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  ctx.shadowColor = color;
  ctx.shadowBlur = 18;
  drawSmoothPath(ctx, points);
  ctx.stroke();
  ctx.restore();
}

function drawGauge(score) {
  const { width, height, dpr } = resizeCanvas(el.confidenceGauge);
  const ctx = el.confidenceGauge.getContext('2d');
  const cx = width / 2;
  const cy = height / 2;
  const radius = Math.min(width, height) * 0.39;
  const start = Math.PI * 0.78;
  const end = Math.PI * 2.22;
  const valueEnd = start + (end - start) * (score / 100);

  ctx.clearRect(0, 0, width, height);
  ctx.lineCap = 'round';
  ctx.lineWidth = Math.max(7 * dpr, width * 0.038);
  ctx.strokeStyle = 'rgba(126, 184, 225, 0.14)';
  ctx.beginPath();
  ctx.arc(cx, cy, radius, start, end);
  ctx.stroke();

  const grad = ctx.createLinearGradient(0, 0, width, 0);
  grad.addColorStop(0, '#ffd36c');
  grad.addColorStop(0.54, '#9ae5c8');
  grad.addColorStop(1, '#73ead9');
  ctx.strokeStyle = grad;
  ctx.shadowColor = 'rgba(115, 234, 217, 0.26)';
  ctx.shadowBlur = 7 * dpr;
  ctx.beginPath();
  ctx.arc(cx, cy, radius, start, valueEnd);
  ctx.stroke();

  ctx.shadowBlur = 0;
  ctx.fillStyle = 'rgba(117, 201, 255, 0.035)';
  ctx.beginPath();
  ctx.arc(cx, cy, radius * 0.6, 0, Math.PI * 2);
  ctx.fill();
}

function formatStat(value, suffix = '') {
  return Number.isFinite(value) ? `${Math.round(value)}${suffix}` : '--';
}

function updateStats() {
  const breath = state.samples.map((item) => item.breath);
  const heart = state.samples.map((item) => item.heart);
  const distance = state.samples.map((item) => item.distance).filter((value) => value > 0);
  const move = state.samples.map((item) => item.bodyMove);
  const breathRange = minMax(breath);
  const heartRange = minMax(heart);
  el.avgBreath.textContent = formatStat(average(breath), ' 次/分');
  el.avgHeart.textContent = formatStat(average(heart), ' bpm');
  el.rangeBreath.textContent = breathRange ? `${Math.round(breathRange[0])}-${Math.round(breathRange[1])}` : '--';
  el.rangeHeart.textContent = heartRange ? `${Math.round(heartRange[0])}-${Math.round(heartRange[1])}` : '--';
  el.avgDistance.textContent = formatStat(average(distance), ' cm');
  el.avgMove.textContent = formatStat(average(move));

  if (state.startedAt) {
    const sec = Math.floor((Date.now() - state.startedAt) / 1000);
    const mm = String(Math.floor(sec / 60)).padStart(2, '0');
    const ss = String(sec % 60).padStart(2, '0');
    el.sessionTime.textContent = `${mm}:${ss}`;
  } else {
    el.sessionTime.textContent = '00:00';
  }
}

function updateEvents() {
  el.eventCount.textContent = String(state.events.length);
  if (!state.events.length) {
    el.eventList.innerHTML = '<div class="event-item"><span class="event-time">--</span><div><span class="event-title">等待事件</span><span class="event-detail">连接串口或启动演示后开始记录</span></div></div>';
    return;
  }

  el.eventList.innerHTML = state.events.slice(0, 8).map((event) => `
    <div class="event-item">
      <span class="event-time">${event.time}</span>
      <div>
        <span class="event-title">${event.title}</span>
        <span class="event-detail">${event.detail}</span>
      </div>
    </div>
  `).join('');
}

function updateCryDebugPanel() {
  if (!el.cryDebugStatus) return;

  const latest = state.latest;
  const confidence = Number.isFinite(latest.cryConfidence) ? latest.cryConfidence : null;
  const noiseDb = Number.isFinite(latest.cryNoiseDb) ? latest.cryNoiseDb : latest.noiseDb;
  const speechConfidence = Number.isFinite(latest.speechConfidence) ? latest.speechConfidence : null;
  const speechVeto = latest.speechVeto === 1;
  const modelReady = latest.cryModelReady === 1;
  const hasModelDiag = latest.cryModelReady != null;
  const recentPositive = Number.isFinite(latest.cryRecentPositive) ? latest.cryRecentPositive : null;
  const recentWindow = Number.isFinite(latest.cryRecentWindow) ? latest.cryRecentWindow : null;
  const modelDiag = Number.isFinite(latest.cryModelDiag) ? latest.cryModelDiag : null;
  const diagTextMap = {
    1: 'READY',
    0: 'WAIT',
    '-1': 'NO PSRAM',
    '-2': 'SCHEMA',
    '-3': 'NO MEMORY',
    '-4': 'CRY TENSOR',
    '-5': 'SPEECH TENSOR',
  };
  const statusText = latest.cryDetected ? '检测到哭闹' : '未检测到哭闹';
  const statusClass = latest.cryDetected ? 'is-crying' : 'is-calm';

  el.cryDebugStatus.textContent = statusText;
  el.cryDebugStatus.classList.toggle('is-crying', statusClass === 'is-crying');
  el.cryDebugStatus.classList.toggle('is-calm', statusClass === 'is-calm');
  el.cryDebugRaw.textContent = latest.cryRawPayload || '--';
  el.cryDebugConfidence.textContent = confidence == null ? '--' : `${confidence}%`;
  el.cryDebugNoise.textContent = Number.isFinite(noiseDb) ? `${noiseDb} dB` : '--';
  if (el.cryDebugSpeech) el.cryDebugSpeech.textContent = speechConfidence == null ? '--' : `${speechConfidence}%`;
  if (el.cryDebugVeto) {
    el.cryDebugVeto.textContent = latest.speechVeto == null ? '--' : speechVeto ? '已拦截' : '未拦截';
    el.cryDebugVeto.classList.toggle('is-veto', speechVeto);
  }
  if (el.cryDebugModelReady) {
    const modelLabel = el.cryDebugModelReady.closest('.cry-debug-card')?.querySelector('span');
    if (modelLabel) modelLabel.textContent = '模型运行状态';
    el.cryDebugModelReady.textContent = hasModelDiag ? (modelReady ? 'ON' : 'OFF') : '--';
    el.cryDebugModelReady.classList.toggle('is-veto', hasModelDiag && !modelReady);
  }
  if (el.cryDebugRecent) {
    const recentLabel = el.cryDebugRecent.closest('.cry-debug-card')?.querySelector('span');
    if (recentLabel) recentLabel.textContent = '稳定判断窗口';
    el.cryDebugRecent.textContent = recentPositive == null || recentWindow == null ? '--' : `${recentPositive}/${recentWindow}`;
  }
  if (el.cryDebugDiag) {
    const diagLabel = el.cryDebugDiag.closest('.cry-debug-card')?.querySelector('span');
    if (diagLabel) diagLabel.textContent = '模型失败原因';
    el.cryDebugDiag.textContent = modelDiag == null ? '--' : (diagTextMap[modelDiag] || String(modelDiag));
    el.cryDebugDiag.classList.toggle('is-veto', modelDiag != null && modelDiag < 1);
  }
  el.cryDebugTime.textContent = latest.cryUpdatedAt ? latest.cryUpdatedAt.toLocaleTimeString() : '--';

  if (latest.cryDetected) {
    el.cryDebugHint.textContent = '模型已经判定为哭闹，网页和巴法云链路正常。';
  } else if (hasModelDiag && !modelReady) {
    const reason = modelDiag === -1
      ? '失败原因是 NO PSRAM：Arduino IDE 里把 Tools > PSRAM 设为 Enabled；如果你的板子本身没有 PSRAM，这个双模型版本跑不起来。'
      : modelDiag === -3
        ? '失败原因是 NO MEMORY：模型内存不够，需要启用 PSRAM，或改成只跑一个哭闹模型。'
        : modelDiag === -4 || modelDiag === -5
          ? '失败原因是 TENSOR：模型算子或 TensorFlowLite_ESP32 兼容性不对，需要改算子/库版本。'
          : '麦克风有声音，但哭闹模型未初始化或未运行。请检查 PSRAM 和是否烧录最新程序。';
    el.cryDebugHint.textContent = reason;
  } else if (!hasModelDiag && latest.cryRawPayload) {
    el.cryDebugHint.textContent = '当前还是旧版 crystatus 格式，只能看到噪声。请重新上传新增模型诊断字段的 ESP32 程序。';
  } else if (speechVeto) {
    el.cryDebugHint.textContent = '成人说话置信度较高，本次结果被语音拦截，不算哭闹。';
  } else if (confidence == null) {
    el.cryDebugHint.textContent = '等待 crystatus 数据。';
  } else if (confidence === 0 && Number.isFinite(noiseDb) && noiseDb >= 45) {
    el.cryDebugHint.textContent = '麦克风有声音，但模型认为不像婴儿哭闹。';
  } else if (confidence === 0) {
    el.cryDebugHint.textContent = '当前很安静，或声音离麦克风较远。';
  } else if (confidence < 84) {
    el.cryDebugHint.textContent = '有哭声特征但未达到报警阈值，继续播放 10 秒观察。';
  } else {
    el.cryDebugHint.textContent = '置信度已达阈值，等待最近 4 个窗口中 3 个稳定通过。';
  }

  if (el.cryDebugHistory) {
    el.cryDebugHistory.innerHTML = state.cryHistory.length
      ? state.cryHistory.map((item) => `
        <li class="${item.cry ? 'is-crying' : ''}">
          <span>${item.time}</span>
          <code>${item.raw}</code>
          <b>${item.cry ? 'YES' : 'NO'}</b>
          <em>哭${item.confidence}% · 说${item.speechConfidence ?? '--'}% · ${item.speechVeto ? '拦截' : '通过'}</em>
        </li>
      `).join('')
      : '<li><span>--</span><code>等待 crystatus</code><b>--</b><em>--</em></li>';
  }
}

function render() {
  const latest = state.latest;
  const score = confidenceScore();
  const rate = validRate();
  const breathWindowAmp = waveAmplitude(state.breathWave);
  const heartWindowAmp = waveAmplitude(state.heartWave);
  const radarMeta = state.topicMeta[BEMFA_TOPICS.radarStatus];
  const cryMeta = state.topicMeta[BEMFA_TOPICS.cryStatus];
  const postureMeta = state.topicMeta[BEMFA_TOPICS.postureStatus];
  const postureIsStale = postureMeta && !postureMeta.fresh;
  const postureText = latest.postureClass
    ? postureLabel(latest.postureClass)
    : postureIsStale
      ? postureMeta.error ? '读取失败' : '数据过期'
      : '等待模型';
  const faceText = latest.faceClass
    ? faceVisibilityLabel(latest.faceClass)
    : postureIsStale
      ? postureMeta.error ? '姿态数据不可用' : '等待新姿态数据'
      : '等待姿态模型';
  const displayBreath = Number.isFinite(latest.breath) && latest.breath > 0 && latest.breath <= 40 ? latest.breath : null;
  const displayHeart = Number.isFinite(latest.heart) && latest.heart >= 40 && latest.heart <= 180 ? latest.heart : null;
  const displayDistance = Number.isFinite(latest.distance) ? latest.distance : null;
  const displayMove = Number.isFinite(latest.bodyMove) ? latest.bodyMove : null;
  const displayNoise = Number.isFinite(latest.noiseDb) && latest.noiseDb > 0 ? latest.noiseDb : null;
  const displayCryConfidence = Number.isFinite(latest.cryConfidence) ? latest.cryConfidence : null;
  const displayTemp = Number.isFinite(latest.temperatureC) ? latest.temperatureC.toFixed(1) : null;
  const displayHum = Number.isFinite(latest.humidityPercent) ? latest.humidityPercent.toFixed(1) : null;

  el.smoothValue.textContent = `${el.smoothRange.value}%`;
  if (el.heroSmoothValue) el.heroSmoothValue.textContent = `${el.smoothRange.value}%`;
  el.breathValue.textContent = displayBreath ?? '--';
  el.heartValue.textContent = displayHeart ?? '--';
  el.distanceValue.textContent = displayDistance ?? '--';
  el.moveValue.textContent = displayMove ?? '--';
  if (el.heroBreathValue) el.heroBreathValue.textContent = displayBreath ?? '--';
  if (el.heroHeartValue) el.heroHeartValue.textContent = displayHeart ?? '--';
  if (el.heroDistanceValue) el.heroDistanceValue.textContent = displayDistance ?? '--';
  if (el.heroMoveValue) el.heroMoveValue.textContent = displayMove ?? '--';
  if (el.heroNoiseValue) el.heroNoiseValue.textContent = displayNoise ?? '--';
  if (el.heroCryValue) el.heroCryValue.textContent = cryMeta && !cryMeta.fresh ? '数据过期' : latest.cryDetected ? '检测到' : '未检测';
  if (el.heroCryConfidence) el.heroCryConfidence.textContent = displayCryConfidence == null ? '--' : `${displayCryConfidence}%`;
  if (el.heroTempValue) el.heroTempValue.textContent = displayTemp ?? '--';
  if (el.heroHumValue) el.heroHumValue.textContent = displayHum ?? '--';
  if (el.heroAirValue) el.heroAirValue.textContent = latest.mq135Alert ? '警告' : '正常';
  if (el.heroAirLevel) el.heroAirLevel.textContent = Number.isFinite(latest.airLevel) ? `等级 ${latest.airLevel}` : '--';
  if (el.heroPostureValue) el.heroPostureValue.textContent = postureText;
  if (el.heroPostureConfidence) {
    el.heroPostureConfidence.textContent = Number.isFinite(latest.postureConfidence)
      ? `${latest.postureConfidence}%`
      : '--';
  }
  if (el.heroFaceValue) {
    el.heroFaceValue.textContent = Number.isFinite(latest.faceConfidence)
      ? `${faceText} · ${latest.faceConfidence}%`
      : faceText;
  }
  if (el.vitalsBodyScene) {
    el.vitalsBodyScene.setAttribute(
      'aria-label',
      `三维婴儿睡眠监护插画。姿态识别 ${postureText}，${faceText}。`,
    );
  }
  el.sampleCountHero.textContent = String(state.samples.length);
  el.validRateHero.textContent = rate == null ? '--' : `${rate}%`;
  el.confidenceValue.textContent = state.samples.length ? `${score}%` : '--';
  el.confidenceHint.textContent = score >= 80 ? '波形清晰，趋势可靠' : score >= 55 ? '可参考趋势，继续稳定姿态' : '等待有效波形';

  el.presenceText.textContent = latest.presence ? '已检测到人' : '未检测到人';
  el.breathHint.textContent = latest.breathWaveOk ? breathingLabel(displayBreath) : '等待有效呼吸波形';
  el.heartHint.textContent = latest.heartWaveOk ? heartLabel(displayHeart) : '等待有效心率波形';
  el.moveHint.textContent = displayMove != null && displayMove <= 8 ? '体动较低，适合读取' : '体动偏高会影响心率';
  el.breathSignal.textContent = latest.breathWaveOk ? '稳定' : '待确认';
  el.heartSignal.textContent = latest.heartWaveOk ? '清晰' : '待确认';
  el.distanceSignal.textContent = displayDistance > 0 ? '稳定' : '待确认';
  el.qualityBadge.textContent = score >= 80 ? '优良' : score >= 55 ? '可参考' : '未稳定';
  el.breathAmp.textContent = Number.isFinite(latest.breathPacketAmplitude) ? `幅度 ${latest.breathPacketAmplitude}` : '--';
  el.heartAmp.textContent = Number.isFinite(latest.heartPacketAmplitude) ? `幅度 ${latest.heartPacketAmplitude}` : '--';
  if (el.breathWindowAmp) el.breathWindowAmp.textContent = state.breathWave.length ? String(breathWindowAmp) : '--';
  if (el.heartWindowAmp) el.heartWindowAmp.textContent = state.heartWave.length ? String(heartWindowAmp) : '--';

  el.breathBar.style.width = `${pct(displayBreath, 8, 35)}%`;
  el.heartBar.style.width = `${pct(displayHeart, 45, 125)}%`;
  el.distanceBar.style.width = `${pct(displayDistance, 30, 160)}%`;
  el.moveBar.style.width = `${pct(displayMove, 0, 40)}%`;

  el.validPill.classList.toggle('is-good', latest.valid);
  el.validPill.classList.toggle('is-bad', !latest.valid && state.samples.length > 0);
  el.validText.textContent = radarMeta && !radarMeta.fresh
    ? radarMeta.error ? '实时数据读取失败' : '实时数据已过期'
    : latest.valid
      ? '数据可信，守护中'
      : state.samples.length
        ? '信号未稳定'
        : '等待连接';

  drawGauge(score);
  drawTrend();
  drawWave(el.breathWaveChart, state.breathWave, '#73ead9');
  drawWave(el.heartWaveChart, state.heartWave, '#ff8fb8');
  updateStats();
  updateEvents();
  updateCryDebugPanel();
}

function breathingLabel(value) {
  if (!Number.isFinite(value)) return '等待呼吸率';
  if (value < 10) return '呼吸偏低';
  if (value > 25) return '呼吸偏高';
  return '呼吸处于常规范围';
}

function heartLabel(value) {
  if (!Number.isFinite(value)) return '等待心率';
  if (value < 60) return '心率偏低';
  if (value > 120) return '心率偏高';
  return '心率处于常规范围';
}

function updateTrendTooltip(event) {
  if (!state.samples.length || !el.trendTooltip) return;
  const canvasRect = el.trendChart.getBoundingClientRect();
  const shell = el.trendChart.closest('.chart-shell');
  const shellRect = shell.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  const internalX = (event.clientX - canvasRect.left) * (el.trendChart.width / canvasRect.width);
  const plotLeft = 58 * dpr;
  const plotRight = el.trendChart.width - 58 * dpr;
  const ratio = clamp((internalX - plotLeft) / Math.max(1, plotRight - plotLeft), 0, 1);
  trendHoverIndex = Math.round(ratio * (state.samples.length - 1));

  const sample = state.samples[trendHoverIndex];
  const time = sample.time.toLocaleTimeString([], { hour12: false });
  const breath = Number.isFinite(sample.breath) ? `${Math.round(sample.breath)} 次/分` : '--';
  const heart = Number.isFinite(sample.heart) ? `${Math.round(sample.heart)} bpm` : '--';
  el.trendTooltip.innerHTML = `<b>${time}</b><br>呼吸率&nbsp;&nbsp;${breath}<br>心率&nbsp;&nbsp;${heart}`;
  el.trendTooltip.classList.add('is-visible');

  const localX = event.clientX - shellRect.left;
  const localY = event.clientY - shellRect.top;
  const tooltipWidth = el.trendTooltip.offsetWidth || 170;
  const tooltipHeight = el.trendTooltip.offsetHeight || 78;
  el.trendTooltip.style.left = `${clamp(localX + 14, 12, shellRect.width - tooltipWidth - 12)}px`;
  el.trendTooltip.style.top = `${clamp(localY - tooltipHeight - 14, 12, shellRect.height - tooltipHeight - 12)}px`;
  drawTrend();
}

function hideTrendTooltip() {
  trendHoverIndex = null;
  el.trendTooltip?.classList.remove('is-visible');
  drawTrend();
}

el.connectBtn.addEventListener('click', connectSerial);
el.demoBtn.addEventListener('click', toggleDemo);
el.clearLogBtn.addEventListener('click', () => { el.logBox.textContent = ''; });
el.smoothRange.addEventListener('input', render);
el.trendChart.addEventListener('mousemove', updateTrendTooltip);
el.trendChart.addEventListener('mouseleave', hideTrendTooltip);
window.addEventListener('resize', render);
setInterval(() => {
  if (state.startedAt) updateStats();
}, 1000);

installBemfaControls();
render();

if (new URLSearchParams(window.location.search).get('demo') === '1') {
  toggleDemo();
}

window.testRadarStatus = function testRadarStatus(payload = '#81#16#59#1#1#1#') {
  handleBemfaTopic(BEMFA_TOPICS.radarStatus, payload);
};
