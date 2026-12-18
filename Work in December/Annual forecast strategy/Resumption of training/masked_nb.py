"""
masked_nb.py -- custom loss, callbacks and window helpers for the 2027 daily TFT run.

Put this file next to the notebooks (same folder as tft_checks.py). Step 2 imports it, and Step 3 must be
able to import it too: Darts pickles the likelihood and the callbacks inside the saved model, so a fresh
kernel can only load the model if this module can be found.

What is in here
---------------
MaskedNBLikelihood   Negative-binomial loss with per-day weights.
                     * TRAINING : mean(nll * weight)  (same as Darts' own weighted NB loss, so training is unchanged)
                     * VALIDATION: sum(nll * weight) / sum(weight)  -> days with weight 0 are OFF, and the number
                                   is an average over the SCORED days only (Darts would divide by all days)
                     * optional `under_penalty` (default 0 = off): extra training-only cost on under-prediction,
                       larger for high-volume days. Never added to the validation number.
LossModeCallback     Flips the likelihood between the two modes above around every validation run.
SaveAtSteps          Saves a checkpoint when the optimizer step counter reaches given values (0.7x / 1.0x / 1.3x S*).
SpeedReport          Prints measured seconds per update (compute vs waiting for data) after a few updates and projects
                     hours per epoch and for the whole planned run, so a 280-hour plan is seen in minute 2, not day 3.
ValHistory           Writes (step, val_loss) after every validation run to a json file and tracks the best step (S*).
n_windows, window_audit, scored_mask   Small pure functions used for counting and checking.
"""
import json
import math
import os

import numpy as np
import pandas as pd
import torch
from pytorch_lightning import Callback
from pytorch_lightning.callbacks import TQDMProgressBar
from pytorch_lightning.callbacks.progress.tqdm_progress import convert_inf
from darts.utils.likelihood_models import NegativeBinomialLikelihood


# --------------------------------------------------------------------------------------------------
# 1. The loss
# --------------------------------------------------------------------------------------------------
class MaskedNBLikelihood(NegativeBinomialLikelihood):
    """Negative-binomial likelihood whose weights can switch days OFF in validation.

    Weight 0 = the day contributes nothing: not to the loss, not to the gradient, not to the denominator.
    """

    def __init__(self, under_penalty: float = 0.0):
        super().__init__()
        self.under_penalty = float(under_penalty)
        self.eval_mode = False          # flipped by LossModeCallback around validation

    def _nllloss(self, params_out, target, sample_weight):
        mu, _alpha = params_out
        distr = self._distr_from_params(params_out)
        nll = -distr.log_prob(target)

        # optional, training only: extra cost when the forecast mean is below the actual,
        # scaled by log1p(actual) so high-volume days weigh more. Off unless under_penalty > 0.
        if self.under_penalty > 0.0 and not self.eval_mode:
            gap = torch.relu(torch.log1p(target) - torch.log1p(mu))
            nll = nll + self.under_penalty * torch.log1p(target) * gap

        if sample_weight is None:
            return nll.mean()

        w = sample_weight
        on = w > 0
        weighted = torch.where(on, nll * w, torch.zeros_like(nll))      # a 0-weight day can never leak in
        if self.eval_mode:
            return weighted.sum() / w.sum().clamp_min(1e-8)             # average over scored days only
        return weighted.mean()                                          # identical to Darts during training


def _likelihood_of(pl_module):
    lk = getattr(pl_module, "likelihood", None)
    if not isinstance(lk, MaskedNBLikelihood):
        raise TypeError(
            f"The model's likelihood is {type(lk).__name__}, not MaskedNBLikelihood. The validation mask would be "
            "silently ignored. Build the model with likelihood=MaskedNBLikelihood().")
    return lk


class LossModeCallback(Callback):
    """Training mode <-> validation mode for MaskedNBLikelihood. Refuses to run if the likelihood is the wrong type."""

    def on_fit_start(self, trainer, pl_module):
        _likelihood_of(pl_module).eval_mode = False

    def on_validation_start(self, trainer, pl_module):
        _likelihood_of(pl_module).eval_mode = True

    def on_validation_end(self, trainer, pl_module):
        _likelihood_of(pl_module).eval_mode = False

    def on_train_start(self, trainer, pl_module):
        _likelihood_of(pl_module).eval_mode = False


# --------------------------------------------------------------------------------------------------
# 2. Step-based callbacks
# --------------------------------------------------------------------------------------------------
class SaveAtSteps(Callback):
    """Save a full Lightning checkpoint when `trainer.global_step` (optimizer updates) reaches each value.

    steps   : {"0.7x": 16401, "1.0x": 23430, "1.3x": 30459}  (name -> step)
    dirpath : the model's checkpoint folder (darts_logs/<model>/checkpoints), so Darts can load them by file name.
    """

    def __init__(self, steps: dict, dirpath: str, already_done_through: int = 0):
        self.steps = {str(k): int(v) for k, v in steps.items()}
        self.dirpath = dirpath
        self.saved = {}
        if already_done_through:                 # resuming: snapshots up to this step exist already; do not rewrite them
            snap_file = os.path.join(dirpath, "snapshots.json")
            if os.path.exists(snap_file):
                with open(snap_file) as f:
                    self.saved = {k: v for k, v in json.load(f).items() if int(v.get("step", 0)) <= already_done_through}
            for name, step in self.steps.items():
                if step <= already_done_through and name not in self.saved:
                    self.saved[name] = dict(file=None, step=int(step))

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        for name, step in self.steps.items():
            if name not in self.saved and trainer.global_step >= step:
                os.makedirs(self.dirpath, exist_ok=True)
                fname = f"snap_{name}_step{trainer.global_step}.ckpt"
                trainer.save_checkpoint(os.path.join(self.dirpath, fname))
                self.saved[name] = dict(file=fname, step=int(trainer.global_step))
                with open(os.path.join(self.dirpath, "snapshots.json"), "w") as f:
                    json.dump(self.saved, f, indent=2)
                print(f"[SaveAtSteps] {name}: saved {fname}")


class ValHistory(Callback):
    """After every real validation run, append (step, val_loss) to a json file and track the best step."""

    def __init__(self, path: str, resume_from_step=None):
        self.path = path
        self.rows = []
        if resume_from_step is not None and os.path.exists(path):      # keep the history up to the snapshot we resume from
            with open(path) as f:
                self.rows = [r for r in json.load(f)["history"] if int(r["step"]) <= int(resume_from_step)]

    def on_validation_end(self, trainer, pl_module):
        if trainer.sanity_checking:
            return
        v = trainer.callback_metrics.get("val_loss")
        if v is None:
            return
        self.rows.append(dict(step=int(trainer.global_step), epoch=int(trainer.current_epoch), val_loss=float(v)))
        best = min(self.rows, key=lambda r: r["val_loss"])
        with open(self.path, "w") as f:
            json.dump(dict(best=best, history=self.rows), f, indent=2)

    @property
    def best_step(self):
        return min(self.rows, key=lambda r: r["val_loss"])["step"] if self.rows else None


# --------------------------------------------------------------------------------------------------
# 3. Pure helpers
# --------------------------------------------------------------------------------------------------
class ResumeAwareProgressBar(TQDMProgressBar):
    """Lightning does not call on_train_epoch_start for the unfinished epoch of a RESUMED run, so its bar reads 'Training: n/?' with
    no epoch number and no total. This bar labels that epoch ('Epoch 1') and fills in the total and the batches already done.
    It changes the display only."""

    def on_train_start(self, trainer, pl_module):
        super().on_train_start(trainer, pl_module)
        done = int(trainer.fit_loop.epoch_loop.batch_progress.current.ready)
        if done > 0:
            bar = self.train_progress_bar
            bar.reset(convert_inf(self.total_train_batches))
            bar.initial = done
            bar.n = done
            bar.set_description(f"Epoch {trainer.current_epoch}")
            bar.refresh()


class SpeedReport(Callback):
    """After `after` updates print: seconds per update, how much of it was computing and how much was waiting for
    the data loader, and the projected hours for one epoch and for the whole planned run.
    It only prints; it never stops training (use pytorch_lightning's Timer for a wall-clock cap)."""

    def __init__(self, updates_per_epoch, planned_updates, after=25, warmup=5, max_hours=None, max_wait_seconds=120):
        super().__init__()
        self.updates_per_epoch, self.planned_updates = int(updates_per_epoch), int(planned_updates)
        self.after, self.warmup, self.max_hours = int(after), int(warmup), max_hours
        self.max_wait_seconds, self._t_first = float(max_wait_seconds), None
        self._t_end_prev = None
        self._t_start = None
        self.compute, self.wait = [], []
        self.done = False

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        import time
        self._t_start = time.perf_counter()
        if self._t_end_prev is not None:
            self.wait.append(self._t_start - self._t_end_prev)

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        import time
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self._t_end_prev = time.perf_counter()
        self.compute.append(self._t_end_prev - self._t_start)
        if self._t_first is None:
            self._t_first = self._t_start
        if self.done:
            return
        slow = (self._t_end_prev - self._t_first) >= self.max_wait_seconds and len(self.compute) >= 2
        if len(self.compute) < self.after and not slow:
            return
        self.done = True
        skip = self.warmup if len(self.compute) > self.warmup + 1 else (1 if len(self.compute) > 1 else 0)
        c = float(np.mean(self.compute[skip:]))
        w = float(np.mean(self.wait[skip:])) if len(self.wait) > skip else 0.0
        per = c + w
        dev = "GPU " + torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU (no GPU found!)"
        ep_h, run_h = per * self.updates_per_epoch / 3600.0, per * self.planned_updates / 3600.0
        print("\n[SpeedReport] device: %s" % dev)
        print("[SpeedReport] %.2f s per update = %.2f s compute + %.2f s waiting for data (%.0f%% waiting)"
              % (per, c, w, 100.0 * w / max(per, 1e-9)))
        print("[SpeedReport] projected: %.1f h per epoch (%d updates); %.1f h for the planned %d updates"
              % (ep_h, self.updates_per_epoch, run_h, self.planned_updates))
        if w > 0.3 * per:
            print("[SpeedReport] more than 30%% of the time is the data loader: try NUM_WORKERS = 4.")
        elif not torch.cuda.is_available():
            print("[SpeedReport] running on CPU: that alone explains the slowness. Use a GPU machine.")
        if self.max_hours is not None and run_h > self.max_hours:
            print("[SpeedReport] the plan needs %.1f h but MAX_TRAIN_HOURS = %.1f: the timer will cut training "
                  "(fine for Stage 1: the best checkpoint is kept)." % (run_h, self.max_hours))


def n_windows(series_days: int, icl: int, ocl: int, stride: int) -> int:
    """Number of windows Darts 0.40 takes from one series: windows end at the LAST day and step back by `stride`."""
    return max(0, math.ceil((series_days - (icl + ocl) + 1) / stride))


def scored_mask(dates: pd.DatetimeIndex, scored_start, scored_end) -> np.ndarray:
    """1.0 on days in [scored_start, scored_end], 0.0 elsewhere."""
    d = pd.DatetimeIndex(dates)
    return ((d >= pd.Timestamp(scored_start)) & (d <= pd.Timestamp(scored_end))).astype(np.float32)


def window_audit(series_start, series_end, icl: int, ocl: int, stride: int) -> pd.DataFrame:
    """One row per training window: input span, output span (what Darts will actually use)."""
    s0, s1 = pd.Timestamp(series_start), pd.Timestamp(series_end)
    n_days = (s1 - s0).days + 1
    rows = []
    for k in range(n_windows(n_days, icl, ocl, stride)):
        out_end = s1 - pd.Timedelta(days=k * stride)
        out_start = out_end - pd.Timedelta(days=ocl - 1)
        in_end = out_start - pd.Timedelta(days=1)
        in_start = in_end - pd.Timedelta(days=icl - 1)
        rows.append(dict(k=k, input_start=in_start, input_end=in_end, output_start=out_start, output_end=out_end))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------------------
# 4. Offline scoring of a checkpoint on one validation window (WAPE / bias on the scored days only)
# --------------------------------------------------------------------------------------------------
def decode_nb_mean(p_ts) -> np.ndarray:
    """Mean of the predicted NB from Darts' (r, p) output, PyTorch convention: r*p/(1-p) (same as Step 3)."""
    v = p_ts.values(copy=False).astype(np.float64)
    r, pr = v[:, 0], v[:, 1]
    if not np.isfinite(v).all() or np.any(r <= 0) or np.any((pr <= 0) | (pr >= 1)):
        raise ValueError("Invalid negative-binomial parameters in the model output.")
    return r * pr / (1.0 - pr)


def score_window(model, histories, covs, actuals, ocl, window_start, scored_start, scored_end, batch_size=512):
    """Forecast `ocl` days from the end of each history in ONE shot and score only [scored_start, scored_end].

    histories : list[TimeSeries], each ending the day before `window_start`
    covs      : list[TimeSeries] future covariates covering the whole forecast span
    actuals   : list[np.ndarray] of length `ocl`: real sales from `window_start`, values after the last known day are ignored
    Returns (summary dict, per-series DataFrame with sum_actual / sum_pred / abs_err over the scored days).
    """
    days = pd.date_range(pd.Timestamp(window_start), periods=ocl, freq="D")
    mask = scored_mask(days, scored_start, scored_end).astype(bool)
    if not mask.any():
        raise ValueError("No scored day falls inside the window.")
    preds = model.predict(n=ocl, series=histories, future_covariates=covs, predict_likelihood_parameters=True,
                          num_samples=1, batch_size=batch_size, verbose=False)
    rows = []
    for i, (p, a) in enumerate(zip(preds, actuals)):
        if len(p) != ocl or p.start_time() != days[0]:
            raise ValueError(f"series {i}: forecast does not start on {days[0].date()} / has {len(p)} days")
        f = decode_nb_mean(p)[mask]
        y = np.asarray(a, dtype=np.float64)[mask]
        rows.append((float(y.sum()), float(f.sum()), float(np.abs(y - f).sum())))
    df = pd.DataFrame(rows, columns=["sum_actual", "sum_pred", "abs_err"])
    tot = df.sum()
    summary = dict(n_series=len(df), scored_days=int(mask.sum()),
                   wape=float(tot.abs_err / max(tot.sum_actual, 1e-9)),
                   bias=float(tot.sum_pred / max(tot.sum_actual, 1e-9) - 1.0),
                   total_actual=float(tot.sum_actual), total_pred=float(tot.sum_pred))
    return summary, df
