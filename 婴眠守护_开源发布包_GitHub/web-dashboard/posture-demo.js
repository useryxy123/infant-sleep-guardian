(function attachPostureDemoTimeline(global) {
  function postureForDemoElapsed(elapsedMs) {
    if (elapsedMs < 8_000) {
      return { postureClass: 'supine', postureConfidence: 98, faceClass: 'face_clear', faceConfidence: 97 };
    }
    if (elapsedMs < 16_000) {
      return { postureClass: 'lateral', postureConfidence: 96, faceClass: 'face_clear', faceConfidence: 94 };
    }
    return { postureClass: 'prone', postureConfidence: 97, faceClass: 'face_not_visible', faceConfidence: 95 };
  }

  global.postureForDemoElapsed = postureForDemoElapsed;
  if (typeof module !== 'undefined') module.exports = { postureForDemoElapsed };
})(typeof window !== 'undefined' ? window : globalThis);
