/* Classification metrics. Mirrors neurocore/metrics.py. */
(function (NC) {
  "use strict";

  function report(yTrue, yPred, k) {
    const cm = Array.from({ length: k }, () => new Array(k).fill(0));
    yTrue.forEach((t, i) => cm[t][yPred[i]]++);
    const support = cm.map(r => r.reduce((a, b) => a + b, 0));
    const predicted = cm[0].map((_, j) => cm.reduce((s, r) => s + r[j], 0));
    const precision = [], recall = [], f1 = [];
    for (let c = 0; c < k; c++) {
      const tp = cm[c][c];
      const p = predicted[c] ? tp / predicted[c] : 0, r = support[c] ? tp / support[c] : 0;
      precision.push(p); recall.push(r); f1.push(p + r ? 2 * p * r / (p + r) : 0);
    }
    const total = support.reduce((a, b) => a + b, 0);
    const mean = a => a.reduce((s, v) => s + v, 0) / a.length;
    const wmean = a => total ? a.reduce((s, v, i) => s + v * support[i], 0) / total : 0;
    return {
      accuracy: total ? cm.reduce((s, r, i) => s + r[i], 0) / total : 0,
      precision, recall, f1, support, confusion: cm,
      macro: { precision: mean(precision), recall: mean(recall), f1: mean(f1) },
      weighted: { precision: wmean(precision), recall: wmean(recall), f1: wmean(f1) },
    };
  }

  /** ROC curve points and AUC for a binary task (positive = class 1). */
  function roc(yTrue, scores) {
    const pairs = yTrue.map((y, i) => [scores[i], y]).sort((a, b) => b[0] - a[0]);
    const P = yTrue.filter(y => y === 1).length, N = yTrue.length - P;
    if (!P || !N) return { points: [], auc: NaN };
    const pts = [[0, 0]];
    let tp = 0, fp = 0, auc = 0;
    for (let i = 0; i < pairs.length; i++) {
      if (pairs[i][1] === 1) tp++; else fp++;
      if (i === pairs.length - 1 || pairs[i + 1][0] !== pairs[i][0]) {
        const [px, py] = pts[pts.length - 1], x = fp / N, yv = tp / P;
        auc += (x - px) * (py + yv) / 2;
        pts.push([x, yv]);
      }
    }
    return { points: pts, auc };
  }

  NC.Metrics = { report, roc };
})(typeof window !== "undefined" ? (window.NC = window.NC || {}) : (globalThis.NC = globalThis.NC || {}));
