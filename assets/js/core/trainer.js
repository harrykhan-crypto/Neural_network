/* Training loop: mini-batches, per-epoch metrics, early stopping.
 * The UI calls runFor(ms) once per animation frame, so training never blocks
 * the page for longer than one frame budget.
 */
(function (NC) {
  "use strict";

  const DEFAULTS = { epochs: 200, learningRate: 0.01, batchSize: 32, optimizer: "adam", l2: 0, patience: 0, seed: 0 };

  function validateConfig(c) {
    const errs = [];
    if (!Number.isInteger(c.epochs) || c.epochs < 1 || c.epochs > 20000) errs.push("Epochs must be a whole number from 1 to 20000.");
    if (!(c.learningRate > 0 && c.learningRate <= 10)) errs.push("Learning rate must be above 0 and at most 10.");
    if (!Number.isInteger(c.batchSize) || c.batchSize < 1) errs.push("Batch size must be a whole number of at least 1.");
    if (!NC.OPTIMIZERS.includes(c.optimizer)) errs.push(`Optimizer must be one of ${NC.OPTIMIZERS.join(", ")}.`);
    if (!(c.l2 >= 0 && c.l2 <= 1)) errs.push("L2 must be between 0 and 1.");
    if (!Number.isInteger(c.patience) || c.patience < 0) errs.push("Patience must be a whole number (0 = off).");
    if (errs.length) throw new Error(errs.join(" "));
    return c;
  }

  class Trainer {
    constructor(model, X, y, split, config) {
      this.model = model; this.X = X; this.y = y; this.split = split;
      this.config = validateConfig({ ...DEFAULTS, ...config });
      this.epoch = 0;
      this.history = { trainLoss: [], valLoss: [], trainAcc: [], valAcc: [], ms: [] };
      this.best = { valLoss: Infinity, epoch: 0, snap: null };
      this.wait = 0;
      this.status = "ready";
      this.stopReason = "";
      this.rand = NC.rng(this.config.seed + 101);
      this.elapsed = 0;
    }

    get done() { return ["done", "stopped", "error"].includes(this.status); }
    get progress() { return this.epoch / this.config.epochs; }

    runEpoch() {
      const t0 = now();
      const { batchSize } = this.config;
      const order = this.rand.shuffle(this.split.train.slice());
      for (let s = 0; s < order.length; s += batchSize) {
        this.model.step(this.X, this.y, order.slice(s, s + batchSize), this.config);
      }
      this.epoch++;
      const tr = this.model.evaluate(this.X, this.y, this.split.train);
      const va = this.model.evaluate(this.X, this.y, this.split.val);
      const h = this.history;
      h.trainLoss.push(tr.loss); h.trainAcc.push(tr.acc); h.valLoss.push(va.loss); h.valAcc.push(va.acc);
      const dt = now() - t0;
      h.ms.push(dt); this.elapsed += dt;

      if (!Number.isFinite(tr.loss)) {
        this.status = "error";
        this.stopReason = `Training diverged at epoch ${this.epoch} (loss is not a number). Lower the learning rate and reset.`;
        return;
      }
      if (this.split.val.length) {
        if (va.loss < this.best.valLoss - 1e-6) {
          this.best = { valLoss: va.loss, epoch: this.epoch, snap: this.model.snapshot() };
          this.wait = 0;
        } else this.wait++;
      }
      if (this.config.patience && this.split.val.length && this.wait >= this.config.patience) {
        this.model.restore(this.best.snap);
        this.status = "stopped";
        this.stopReason = `Early stopping: validation loss did not improve for ${this.config.patience} epochs. Restored weights from epoch ${this.best.epoch}.`;
        return;
      }
      if (this.epoch >= this.config.epochs) {
        this.status = "done";
        this.stopReason = `Finished ${this.epoch} epochs.`;
      }
    }

    /** Train for up to `budgetMs` milliseconds. Returns number of epochs run. */
    runFor(budgetMs) {
      if (this.done) return 0;
      this.status = "running";
      const t0 = now();
      let n = 0;
      while (!this.done && now() - t0 < budgetMs) { this.runEpoch(); n++; }
      return n;
    }
  }

  const now = () => (typeof performance !== "undefined" ? performance.now() : Date.now());

  NC.Trainer = Trainer;
  NC.TRAIN_DEFAULTS = DEFAULTS;
  NC.validateConfig = validateConfig;
})(typeof window !== "undefined" ? (window.NC = window.NC || {}) : (globalThis.NC = globalThis.NC || {}));
