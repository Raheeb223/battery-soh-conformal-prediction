"""
Main training engine.

Run order:
    1. python inspect_data.py       (check raw file structures)
    2. python preprocessing.py      (parse + cache windowed arrays)
    3. python train.py              (this file — trains the default 'full' model once)

For baselines, ablations, multi-seed runs, and leave-one-dataset-out testing,
use experiments.py instead — it calls train_one() below with different
settings and collects everything into one results table.
"""

import os
import json
import numpy as np
import torch
import torch.nn as nn

import config
from model import build_model, mc_dropout_predict, predict_in_batches
from conformal import GroupwiseConformal, SplitConformal, NormalizedGroupwiseConformal


def load_cached(cache_path=None):
    path = cache_path or os.path.join(config.CACHE_DIR, "processed.npz")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Run preprocessing.py first to generate {path}")
    return np.load(path, allow_pickle=True)


class Batches:
    """Mini-batches of tensors that stay on the training device; shuffled anew on every pass with torch's
    seeded generator. The last, smaller batch is kept."""

    def __init__(self, X, y, batch_size, shuffle, device=None):
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.X, self.y = torch.as_tensor(X, device=device), torch.as_tensor(y, device=device)
        self.n, self.b, self.shuffle = len(self.X), batch_size, shuffle

    def __len__(self):
        return (self.n + self.b - 1) // self.b

    def __iter__(self):
        p = torch.randperm(self.n, device=self.X.device) if self.shuffle else torch.arange(self.n, device=self.X.device)
        for i in range(0, self.n, self.b):
            k = p[i:i + self.b]
            yield self.X[k], self.y[k]


def to_loader(X, y, batch_size, shuffle):
    return Batches(X, y, batch_size, shuffle)


def set_seed(seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)


def train_one(cache_path=None, model_variant="full", seed=config.RANDOM_SEED,
              conformal_mode="groupwise", run_name=None, save_outputs=True,
              verbose=True):
    """Trains one model and returns a results dict. This is the single engine
    every experiment (baseline comparison, ablation, multi-seed, LODO) calls —
    only the arguments differ between experiments, not the training logic.

    conformal_mode: 'groupwise' calibrates a separate qhat per dataset (the
    default, fixes the small-group coverage problem). 'pooled' calibrates one
    qhat across all groups together, for the pooled-vs-groupwise comparison.
    'normalized_groupwise' additionally scales each sample's interval width
    by that sample's own MC-Dropout uncertainty (still calibrated per-group
    for validity) — unlike the other two modes, this gives genuinely
    per-sample-varying interval widths instead of one fixed width per
    dataset, which is what makes interval_width_explanation.py's
    feature-attribution analysis possible at all.
    """
    set_seed(seed)
    run_name = run_name or f"{model_variant}_seed{seed}"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if verbose:
        print(f"[train:{run_name}] using device: {device}")

    data = load_cached(cache_path)
    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]
    lab_val = data["lab_val"]
    X_test, y_test = data["X_test"], data["y_test"]
    lab_test = data["lab_test"]
    # Per-window cell IDs, added in preprocessing.py's make_windows() so
    # downstream analyses can name the specific cell a test window belongs
    # to, instead of only the index range ("No cell-ID field available" in the old
    # xjtu_anomaly_report.txt). Older cache files won't have this key —
    # fall back to None so this still runs against a stale cache rather
    # than crashing, but flag it loudly since it silently loses that
    # traceability.
    if "cell_test" in data.files:
        cell_test = data["cell_test"]
    else:
        cell_test = None
        if verbose:
            print(f"[train:{run_name}] [!] WARNING: this cache has no 'cell_test' "
                  f"field (built with an older preprocessing.py) -- the saved "
                  f"predictions file will have NO per-window cell-ID tracking. "
                  f"Re-run preprocessing.py with the current version to fix this.")

    if len(X_train) == 0:
        raise RuntimeError("Training set is empty — check preprocessing.py output/cell counts.")

    train_loader = to_loader(X_train, y_train, config.BATCH_SIZE, shuffle=True)
    val_loader = to_loader(X_val, y_val, 8192, shuffle=False)

    model = build_model(model_variant).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
    criterion = nn.L1Loss()   # absolute error: robust to the abrupt capacity changes

    best_val_loss = float("inf")
    patience_counter = 0
    best_state = None
    best_epoch = 0

    # One training run per (data, architecture, seed): the calibration modes only differ after training.
    key = os.path.splitext(os.path.basename(cache_path or "processed.npz"))[0]
    stored = os.path.join(config.OUTPUT_DIR, "trained", f"{key}_{model_variant}_seed{seed}.pt")
    if os.path.exists(stored):
        d = torch.load(stored, map_location="cpu", weights_only=True)
        best_state, best_epoch, best_val_loss = d["state"], int(d["best_epoch"]), float(d["best_val_loss"])
        if verbose:
            print(f"[{run_name}] weights of the same training run loaded from {stored}")

    for epoch in range(1, 0 if best_state is not None else config.NUM_EPOCHS + 1):
        model.train()
        train_losses = []
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            pred, _ = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_losses.append(loss.detach())

        model.eval()
        val_losses = []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                pred, _ = model(xb)
                val_losses.append(criterion(pred, yb).item() * len(yb) / len(y_val))

        train_loss = float(torch.stack(train_losses).mean())
        val_loss = float(np.sum(val_losses))
        if verbose:
            print(f"[{run_name}][epoch {epoch:03d}] train_loss={train_loss:.5f}  val_loss={val_loss:.5f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= config.PATIENCE:
                if verbose:
                    print(f"[{run_name}] early stopping at epoch {epoch} (best val_loss={best_val_loss:.5f})")
                break

    model.load_state_dict(best_state)
    if not os.path.exists(stored):
        os.makedirs(os.path.dirname(stored), exist_ok=True)
        torch.save({"state": best_state, "best_epoch": best_epoch, "best_val_loss": best_val_loss}, stored)
    set_seed(seed)   # MC-Dropout draws do not depend on whether the weights were trained now or loaded

    if save_outputs:
        os.makedirs(config.OUTPUT_DIR, exist_ok=True)
        torch.save(model.state_dict(), os.path.join(config.OUTPUT_DIR, f"{run_name}_model.pt"))

    # ---- Conformal calibration on the VALIDATION set (never on test) ----
    # CALIBRATION PREDICTOR. Test intervals below are centred on the MC-Dropout
    # MEAN prediction (mc_dropout_predict). Split-conformal validity requires
    # calibration and test nonconformity scores to come from the SAME predictor,
    # so by default the validation residuals used for calibration are computed
    # from the MC-Dropout mean too. Set config.CALIBRATION_PREDICTOR =
    # "deterministic" only to reproduce the original, predictor-inconsistent
    # behaviour (dropout-off validation predictions calibrated against
    # dropout-on test predictions).
    model.eval()
    calibration_predictor = getattr(config, "CALIBRATION_PREDICTOR", "mc_mean")
    val_preds = predict_in_batches(model, torch.tensor(X_val).to(device))
    val_preds = val_preds.cpu().numpy()
    val_std_mc = None
    if calibration_predictor == "mc_mean":
        _val_mean_mc, _val_std_mc = mc_dropout_predict(model, torch.tensor(X_val).to(device))
        val_preds = _val_mean_mc.cpu().numpy()
        val_std_mc = _val_std_mc.cpu().numpy()
    elif calibration_predictor != "deterministic":
        raise ValueError("config.CALIBRATION_PREDICTOR must be 'mc_mean' or 'deterministic'")

    if conformal_mode == "groupwise":
        conformal = GroupwiseConformal(alpha=config.CONFORMAL_ALPHA)
        conformal.calibrate(y_val, val_preds, lab_val)
        predict_interval = lambda pred, std: conformal.predict_interval(pred, lab_test)
        coverage_by_group = lambda pred, std: conformal.coverage_by_group(y_test, pred, lab_test)
    elif conformal_mode == "pooled":
        conformal = SplitConformal(alpha=config.CONFORMAL_ALPHA)
        conformal.calibrate(y_val, val_preds)
        predict_interval = lambda pred, std: conformal.predict_interval(pred)
        def coverage_by_group(pred, std):
            lower, upper = conformal.predict_interval(pred)
            out = {}
            for name in np.unique(lab_test):
                mask = lab_test == name
                out[name] = float(np.mean((y_test[mask] >= lower[mask]) & (y_test[mask] <= upper[mask])))
            return out
    elif conformal_mode == "normalized_groupwise":
        if val_std_mc is None:   # deterministic-calibration mode needs its own MC pass for the std
            _val_mean_mc, _val_std_mc = mc_dropout_predict(model, torch.tensor(X_val).to(device))
            val_std_mc = _val_std_mc.cpu().numpy()
        conformal = NormalizedGroupwiseConformal(alpha=config.CONFORMAL_ALPHA)
        conformal.calibrate(y_val, val_preds, val_std_mc, lab_val)
        predict_interval = lambda pred, std: conformal.predict_interval(pred, std, lab_test)
        coverage_by_group = lambda pred, std: conformal.coverage_by_group(y_test, pred, std, lab_test)
    else:
        raise ValueError(f"Unknown conformal_mode '{conformal_mode}'")

    # ---- Final test evaluation, with both MC-Dropout and conformal intervals ----
    mean_pred, mc_std = mc_dropout_predict(model, torch.tensor(X_test).to(device))
    mean_pred = mean_pred.cpu().numpy()
    mc_std_np = mc_std.cpu().numpy()
    lower, upper = predict_interval(mean_pred, mc_std_np)
    coverage_by_grp = coverage_by_group(mean_pred, mc_std_np)
    overall_coverage = float(np.mean((y_test >= lower) & (y_test <= upper)))

    mae = float(np.mean(np.abs(y_test - mean_pred)))
    rmse = float(np.sqrt(np.mean((y_test - mean_pred) ** 2)))

    per_dataset_mae = {}
    for name in np.unique(lab_test):
        mask = lab_test == name
        per_dataset_mae[name] = float(np.mean(np.abs(y_test[mask] - mean_pred[mask])))

    if verbose:
        print(f"\n[{run_name}][test] overall MAE={mae:.5f}  RMSE={rmse:.5f}")
        print(f"[{run_name}][test] overall coverage @ {1 - config.CONFORMAL_ALPHA:.0%} target: {overall_coverage:.2%}")
        for name in per_dataset_mae:
            print(f"  {name}: MAE={per_dataset_mae[name]:.5f}  coverage={coverage_by_grp.get(name, float('nan')):.2%}")

    results = {
        "run_name": run_name,
        "model_variant": model_variant,
        "seed": seed,
        "conformal_mode": conformal_mode,
        "calibration_predictor": calibration_predictor,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "test_mae": mae,
        "test_rmse": rmse,
        "overall_coverage": overall_coverage,
        "per_dataset_mae": per_dataset_mae,
        "per_dataset_coverage": coverage_by_grp,
        # datasets present in this run's test set — lets a resume mechanism
        # detect "this result was computed on a DIFFERENT dataset composition
        # than what's currently configured" and force a retrain instead of
        # silently reusing a stale result (this is exactly the bug that
        # produced a summary mixing 4-dataset and 7-dataset results after
        # BIT/XJTU/RWTH were added but old result files weren't invalidated).
        "dataset_signature": sorted(np.unique(lab_test).tolist()),
    }

    if save_outputs:
        os.makedirs(config.OUTPUT_DIR, exist_ok=True)
        with open(os.path.join(config.OUTPUT_DIR, f"{run_name}_results.json"), "w") as fh:
            json.dump(results, fh, indent=2)

        predictions_payload = dict(
            y_test=y_test, mean_pred=mean_pred, mc_std=mc_std.cpu().numpy(),
            lower=lower, upper=upper, lab_test=lab_test,
        )
        # Only add cell_test if this cache actually had it (see the
        # cell_test-loading block above) -- keeps this working against
        # older caches instead of crashing, just without the per-window
        # cell-ID field in that case.
        if cell_test is not None:
            predictions_payload["cell_test"] = cell_test
        np.savez(os.path.join(config.OUTPUT_DIR, f"{run_name}_predictions.npz"),
                 **predictions_payload)

    return results


def train():
    """Backward-compatible entry point: trains the default full model once,
    exactly like before. Run `python train.py` for this."""
    return train_one(run_name="best")


if __name__ == "__main__":
    train()