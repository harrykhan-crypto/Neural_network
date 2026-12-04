/* NeuroCore engine: multi-layer perceptron in plain JavaScript.
 * Mirrors neurocore/model.py (same maths, same JSON model format), so a model
 * trained with the Python CLI can be loaded in the browser and vice versa.
 * Weights are flat Float64Arrays, row-major: W[l][i * nOut + j] connects
 * neuron i of layer l to neuron j of layer l + 1.
 */
(function (NC) {
  "use strict";

  const MODEL_FORMAT = "neurocore-model";
  const MODEL_VERSION = 1;
  const ACTIVATIONS = ["relu", "leaky_relu", "tanh", "sigmoid"];
  const OPTIMIZERS = ["sgd", "momentum", "adam"];

  /** Small, fast, seedable PRNG (mulberry32). */
  function rng(seed) {
    let s = (seed >>> 0) || 1;
    const next = () => {
      s = (s + 0x6d2b79f5) >>> 0;
      let t = s;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
    next.normal = () => {
      const u = next() || 1e-12, v = next();
      return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
    };
    next.int = n => Math.floor(next() * n);
    next.shuffle = arr => {
      for (let i = arr.length - 1; i > 0; i--) {
        const j = Math.floor(next() * (i + 1));
        const t = arr[i]; arr[i] = arr[j]; arr[j] = t;
      }
      return arr;
    };
    return next;
  }

  function act(name, z) {
    switch (name) {
      case "relu": return z > 0 ? z : 0;
      case "leaky_relu": return z > 0 ? z : 0.01 * z;
      case "tanh": return Math.tanh(z);
      case "sigmoid": return 1 / (1 + Math.exp(-Math.max(-500, Math.min(500, z))));
      default: throw new Error(`Unknown activation '${name}'`);
    }
  }
  function actGrad(name, z, a) {
    switch (name) {
      case "relu": return z > 0 ? 1 : 0;
      case "leaky_relu": return z > 0 ? 1 : 0.01;
      case "tanh": return 1 - a * a;
      case "sigmoid": return a * (1 - a);
      default: throw new Error(`Unknown activation '${name}'`);
    }
  }
  function softmaxInPlace(v) {
    let m = -Infinity;
    for (let i = 0; i < v.length; i++) if (v[i] > m) m = v[i];
    let s = 0;
    for (let i = 0; i < v.length; i++) { v[i] = Math.exp(v[i] - m); s += v[i]; }
    for (let i = 0; i < v.length; i++) v[i] /= s;
    return v;
  }

  class MLP {
    /** sizes: [nInput, ...hidden, nClasses]; activations: one per hidden layer. */
    constructor(sizes, activations, seed = 0) {
      sizes = sizes.map(Number);
      if (sizes.length < 2) throw new Error("Need at least an input and an output layer.");
      if (sizes.some(n => !Number.isInteger(n) || n < 1)) throw new Error("Every layer needs a whole number of neurons (>= 1).");
      if (sizes[sizes.length - 1] < 2) throw new Error("Output layer needs at least 2 classes.");
      if (activations.length !== sizes.length - 2) throw new Error(`Expected ${sizes.length - 2} hidden activations.`);
      activations.forEach(a => { if (!ACTIVATIONS.includes(a)) throw new Error(`Unknown activation '${a}'.`); });
      this.sizes = sizes;
      this.activations = activations.slice();
      const r = rng(seed + 1);
      this.W = []; this.b = [];
      for (let l = 0; l < sizes.length - 1; l++) {
        const nIn = sizes[l], nOut = sizes[l + 1];
        const a = this.activations[l];
        const scale = a === "relu" || a === "leaky_relu" ? Math.sqrt(2 / nIn) : Math.sqrt(1 / nIn);
        const W = new Float64Array(nIn * nOut);
        for (let k = 0; k < W.length; k++) W[k] = r.normal() * scale;
        this.W.push(W);
        this.b.push(new Float64Array(nOut));
      }
      this._opt = null;
    }

    get nLayers() { return this.W.length; }
    get nParams() { return this.W.reduce((s, w, l) => s + w.length + this.b[l].length, 0); }

    /** Forward one sample. Returns {z, a}; a[0] is the input, a[last] the softmax output. */
    forward(x) {
      const z = [], a = [Float64Array.from(x)];
      for (let l = 0; l < this.W.length; l++) {
        const nIn = this.sizes[l], nOut = this.sizes[l + 1], W = this.W[l], prev = a[l];
        const zl = Float64Array.from(this.b[l]);
        for (let i = 0; i < nIn; i++) {
          const v = prev[i];
          if (v === 0) continue;
          const row = i * nOut;
          for (let j = 0; j < nOut; j++) zl[j] += v * W[row + j];
        }
        z.push(zl);
        const al = new Float64Array(nOut);
        if (l === this.W.length - 1) { al.set(zl); softmaxInPlace(al); }
        else { const f = this.activations[l]; for (let j = 0; j < nOut; j++) al[j] = act(f, zl[j]); }
        a.push(al);
      }
      return { z, a };
    }

    predictProba(x) { const { a } = this.forward(x); return a[a.length - 1]; }
    predict(x) { return argmax(this.predictProba(x)); }

    /** Backprop for one sample, adding the gradient (scaled by `scale`) into gW/gb. Returns its loss. */
    _accumulate(x, y, gW, gb, scale) {
      const { z, a } = this.forward(x);
      const L = this.W.length;
      const p = a[L];
      let delta = Float64Array.from(p);
      delta[y] -= 1;
      for (let l = L - 1; l >= 0; l--) {
        const nIn = this.sizes[l], nOut = this.sizes[l + 1], W = this.W[l], al = a[l];
        const g = gW[l], gbl = gb[l];
        for (let j = 0; j < nOut; j++) gbl[j] += delta[j] * scale;
        for (let i = 0; i < nIn; i++) {
          const v = al[i] * scale;
          if (v === 0) continue;
          const row = i * nOut;
          for (let j = 0; j < nOut; j++) g[row + j] += v * delta[j];
        }
        if (l > 0) {
          const nd = new Float64Array(nIn), f = this.activations[l - 1], zp = z[l - 1];
          for (let i = 0; i < nIn; i++) {
            let s = 0; const row = i * nOut;
            for (let j = 0; j < nOut; j++) s += W[row + j] * delta[j];
            nd[i] = s * actGrad(f, zp[i], al[i]);
          }
          delta = nd;
        }
      }
      return -Math.log(p[y] + 1e-12);
    }

    /** Mean-loss gradients over a set of samples (used by tests and training). */
    gradients(X, Y, idx, l2 = 0) {
      const gW = this.W.map(w => new Float64Array(w.length));
      const gb = this.b.map(b => new Float64Array(b.length));
      const s = 1 / idx.length;
      for (const k of idx) this._accumulate(X[k], Y[k], gW, gb, s);
      if (l2) for (let l = 0; l < gW.length; l++) for (let k = 0; k < gW[l].length; k++) gW[l][k] += l2 * this.W[l][k];
      return { gW, gb };
    }

    /** One optimiser step on a mini-batch. */
    step(X, Y, idx, cfg) {
      const { gW, gb } = this.gradients(X, Y, idx, cfg.l2 || 0);
      if (!this._opt || this._opt.kind !== cfg.optimizer) {
        this._opt = {
          kind: cfg.optimizer, t: 0,
          m: [...this.W, ...this.b].map(p => new Float64Array(p.length)),
          v: [...this.W, ...this.b].map(p => new Float64Array(p.length)),
        };
      }
      const o = this._opt, lr = cfg.learningRate;
      o.t++;
      const params = [...this.W, ...this.b], grads = [...gW, ...gb];
      const b1 = 0.9, b2 = 0.999, eps = 1e-8, c1 = 1 - Math.pow(b1, o.t), c2 = 1 - Math.pow(b2, o.t);
      for (let k = 0; k < params.length; k++) {
        const p = params[k], g = grads[k], m = o.m[k], v = o.v[k];
        if (cfg.optimizer === "sgd") {
          for (let i = 0; i < p.length; i++) p[i] -= lr * g[i];
        } else if (cfg.optimizer === "momentum") {
          for (let i = 0; i < p.length; i++) { m[i] = 0.9 * m[i] + g[i]; p[i] -= lr * m[i]; }
        } else {
          for (let i = 0; i < p.length; i++) {
            m[i] = b1 * m[i] + (1 - b1) * g[i];
            v[i] = b2 * v[i] + (1 - b2) * g[i] * g[i];
            p[i] -= lr * (m[i] / c1) / (Math.sqrt(v[i] / c2) + eps);
          }
        }
      }
    }

    /** Mean cross-entropy and accuracy over samples. */
    evaluate(X, Y, idx) {
      if (!idx.length) return { loss: NaN, acc: NaN };
      let loss = 0, correct = 0;
      for (const k of idx) {
        const p = this.predictProba(X[k]);
        loss -= Math.log(p[Y[k]] + 1e-12);
        if (argmax(p) === Y[k]) correct++;
      }
      return { loss: loss / idx.length, acc: correct / idx.length };
    }

    /** d p(cls|x) / dx : gradient saliency for explanations. */
    inputGradient(x, cls) {
      const { z, a } = this.forward(x);
      const L = this.W.length, p = a[L];
      let delta = new Float64Array(p.length);
      for (let k = 0; k < p.length; k++) delta[k] = (k === cls ? p[cls] : 0) - p[cls] * p[k];
      for (let l = L - 1; l >= 0; l--) {
        const nIn = this.sizes[l], nOut = this.sizes[l + 1], W = this.W[l];
        const nd = new Float64Array(nIn);
        for (let i = 0; i < nIn; i++) {
          let s = 0; const row = i * nOut;
          for (let j = 0; j < nOut; j++) s += W[row + j] * delta[j];
          nd[i] = l > 0 ? s * actGrad(this.activations[l - 1], z[l - 1][i], a[l][i]) : s;
        }
        delta = nd;
      }
      return delta;
    }

    snapshot() { return { W: this.W.map(w => w.slice()), b: this.b.map(b => b.slice()) }; }
    restore(s) { s.W.forEach((w, l) => this.W[l].set(w)); s.b.forEach((b, l) => this.b[l].set(b)); }

    toJSON(meta = {}) {
      const layers = [{ units: this.sizes[0] }];
      for (let l = 1; l < this.sizes.length - 1; l++) layers.push({ units: this.sizes[l], activation: this.activations[l - 1] });
      layers.push({ units: this.sizes[this.sizes.length - 1], activation: "softmax" });
      const round = v => Math.round(v * 1e8) / 1e8;
      return {
        format: MODEL_FORMAT, version: MODEL_VERSION, layers,
        weights: this.W.map((w, l) => {
          const nOut = this.sizes[l + 1], rows = [];
          for (let i = 0; i < this.sizes[l]; i++) rows.push(Array.from(w.subarray(i * nOut, (i + 1) * nOut), round));
          return rows;
        }),
        biases: this.b.map(b => Array.from(b, round)),
        ...meta,
      };
    }

    static fromJSON(d) {
      if (!d || d.format !== MODEL_FORMAT) throw new Error("Not a NeuroCore model file (format field missing).");
      if (d.version !== MODEL_VERSION) throw new Error(`Unsupported model version ${d.version}.`);
      if (!Array.isArray(d.layers) || d.layers.length < 2) throw new Error("Model file has no layers.");
      const sizes = d.layers.map(l => l.units);
      const acts = d.layers.slice(1, -1).map(l => l.activation);
      const m = new MLP(sizes, acts, 0);
      if (!Array.isArray(d.weights) || d.weights.length !== m.W.length) throw new Error("Weight list does not match layers.");
      d.weights.forEach((rows, l) => {
        const nOut = sizes[l + 1];
        if (rows.length !== sizes[l] || rows.some(r => r.length !== nOut)) throw new Error(`Layer ${l + 1} weights have the wrong shape.`);
        rows.forEach((r, i) => r.forEach((v, j) => {
          if (!Number.isFinite(v)) throw new Error(`Layer ${l + 1} contains a non-numeric weight.`);
          m.W[l][i * nOut + j] = v;
        }));
        const b = d.biases[l];
        if (!b || b.length !== nOut) throw new Error(`Layer ${l + 1} biases have the wrong shape.`);
        m.b[l].set(b);
      });
      return m;
    }
  }

  function argmax(v) { let k = 0; for (let i = 1; i < v.length; i++) if (v[i] > v[k]) k = i; return k; }

  NC.MLP = MLP;
  NC.rng = rng;
  NC.argmax = argmax;
  NC.ACTIVATIONS = ACTIVATIONS;
  NC.OPTIMIZERS = OPTIMIZERS;
})(typeof window !== "undefined" ? (window.NC = window.NC || {}) : (globalThis.NC = globalThis.NC || {}));
