"""
TAHAP 3 — DEEP NEURAL NETWORK (DNN)
===================================
Arsitektur: fully-connected deep network (MLP) di atas window fitur yang
diratakan (lookback x n_fitur), dengan BatchNorm + Dropout + regularisasi L2,
output softmax 3 kelas (SHORT / FLAT / LONG).

Backend:
  * keras   — TensorFlow/Keras (dipakai bila terpasang). Mendukung opsi
              arsitektur MLP maupun LSTM, class_weight, early stopping.
  * sklearn — MLPClassifier sebagai fallback agar pipeline tetap jalan
              di lingkungan tanpa TensorFlow (tetap deep: 3 hidden layer).

Wrapper `DNNModel` menyeragamkan API: fit / predict_proba / save / load.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from shared.config import Config

N_CLASSES = 3


# ----------------------------------------------------------------- util
def _keras_available() -> bool:
    try:
        import tensorflow  # noqa: F401
        return True
    except Exception:                                  # noqa: BLE001
        return False


def resolve_backend(requested: str = "auto") -> str:
    if requested == "keras":
        if not _keras_available():
            raise RuntimeError("backend 'keras' diminta tetapi TensorFlow tidak terpasang")
        return "keras"
    if requested == "sklearn":
        return "sklearn"
    return "keras" if _keras_available() else "sklearn"


def class_weights(y: np.ndarray) -> dict[int, float]:
    counts = np.bincount(y, minlength=N_CLASSES).astype("float64")
    counts[counts == 0] = 1.0
    w = counts.sum() / (N_CLASSES * counts)
    return {i: float(w[i]) for i in range(N_CLASSES)}


def oversample(X: np.ndarray, y: np.ndarray, seed: int = 42):
    """Seimbangkan kelas dengan resampling (dipakai backend sklearn)."""
    rng = np.random.default_rng(seed)
    target = int(np.bincount(y, minlength=N_CLASSES).max())
    parts_X, parts_y = [], []
    for c in range(N_CLASSES):
        idx = np.flatnonzero(y == c)
        if idx.size == 0:
            continue
        pick = rng.choice(idx, size=target, replace=idx.size < target)
        parts_X.append(X[pick])
        parts_y.append(y[pick])
    Xb = np.concatenate(parts_X)
    yb = np.concatenate(parts_y)
    perm = rng.permutation(len(yb))
    return Xb[perm], yb[perm]


# ============================================================== wrapper
class DNNModel:
    """Model DNN klasifikasi arah harga dengan backend yang bisa ditukar."""

    def __init__(self, cfg: Config, input_dim: int, backend: str | None = None,
                 arch: str = "mlp", seq_shape: tuple | None = None):
        self.cfg = cfg
        self.input_dim = int(input_dim)
        self.arch = arch
        self.seq_shape = seq_shape
        self.backend = backend or resolve_backend(cfg.backend)
        self.model = None
        self.history: dict[str, list[float]] = {}

    # ------------------------------------------------------ pembangunan
    def _build_keras(self):
        import tensorflow as tf
        from tensorflow import keras
        from tensorflow.keras import layers, regularizers

        tf.random.set_seed(self.cfg.random_state)
        reg = regularizers.l2(self.cfg.l2_reg)

        if self.arch == "lstm" and self.seq_shape is not None:
            inp = keras.Input(shape=self.seq_shape)
            x = layers.LSTM(96, return_sequences=True, kernel_regularizer=reg)(inp)
            x = layers.Dropout(self.cfg.dropout)(x)
            x = layers.LSTM(48, kernel_regularizer=reg)(x)
            x = layers.Dropout(self.cfg.dropout)(x)
        else:
            inp = keras.Input(shape=(self.input_dim,))
            x = layers.BatchNormalization()(inp)
            for units in self.cfg.hidden_units:
                x = layers.Dense(units, kernel_regularizer=reg,
                                 kernel_initializer="he_normal")(x)
                x = layers.BatchNormalization()(x)
                x = layers.Activation("relu")(x)
                x = layers.Dropout(self.cfg.dropout)(x)

        out = layers.Dense(N_CLASSES, activation="softmax")(x)
        model = keras.Model(inp, out, name="btc_dnn")
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.cfg.learning_rate),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        return model

    def _build_sklearn(self):
        from sklearn.neural_network import MLPClassifier
        return MLPClassifier(
            hidden_layer_sizes=tuple(self.cfg.hidden_units),
            activation="relu",
            solver="adam",
            alpha=self.cfg.l2_reg,
            batch_size=self.cfg.batch_size,
            learning_rate_init=self.cfg.learning_rate,
            max_iter=self.cfg.epochs,
            early_stopping=True,
            n_iter_no_change=self.cfg.patience,
            validation_fraction=0.12,
            random_state=self.cfg.random_state,
            verbose=False,
        )

    # ------------------------------------------------------------- fit
    def fit(self, X_train, y_train, X_val=None, y_val=None, verbose: bool = True):
        if self.backend == "keras":
            from tensorflow import keras
            self.model = self._build_keras()
            if verbose:
                self.model.summary()
            cbs = [
                keras.callbacks.EarlyStopping(
                    monitor="val_loss" if X_val is not None else "loss",
                    patience=self.cfg.patience, restore_best_weights=True),
                keras.callbacks.ReduceLROnPlateau(
                    monitor="val_loss" if X_val is not None else "loss",
                    factor=0.5, patience=max(self.cfg.patience // 3, 2), min_lr=1e-6),
            ]
            hist = self.model.fit(
                X_train, y_train,
                validation_data=(X_val, y_val) if X_val is not None and len(X_val) else None,
                epochs=self.cfg.epochs, batch_size=self.cfg.batch_size,
                class_weight=class_weights(y_train), callbacks=cbs,
                shuffle=True, verbose=2 if verbose else 0,
            )
            self.history = {k: [float(v) for v in vals]
                            for k, vals in hist.history.items()}
        else:
            Xb, yb = oversample(X_train, y_train, self.cfg.random_state)
            self.model = self._build_sklearn()
            self.model.fit(Xb, yb)
            self.history = {"loss": [float(v) for v in getattr(self.model, "loss_curve_", [])],
                            "val_accuracy": [float(v) for v in
                                             getattr(self.model, "validation_scores_", []) or []]}
            if verbose:
                print(f"   sklearn MLP — layer {self.cfg.hidden_units}, "
                      f"iterasi {getattr(self.model, 'n_iter_', '?')}")
        return self

    # --------------------------------------------------------- predict
    def predict_proba(self, X) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("model belum dilatih / dimuat")
        if self.backend == "keras":
            return np.asarray(self.model.predict(X, verbose=0), dtype="float64")
        proba = self.model.predict_proba(X)
        # pastikan urutan kolom = 0,1,2 walau ada kelas yang hilang saat fit
        full = np.zeros((len(X), N_CLASSES))
        for j, c in enumerate(self.model.classes_):
            full[:, int(c)] = proba[:, j]
        return full

    def predict(self, X) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)

    # ------------------------------------------------- simpan / muat
    def save(self, out_dir: Path | str) -> Path:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        meta = {"backend": self.backend, "arch": self.arch,
                "input_dim": self.input_dim,
                "seq_shape": list(self.seq_shape) if self.seq_shape else None,
                "history": self.history}
        if self.backend == "keras":
            self.model.save(out_dir / "model.keras")
        else:
            import joblib
            joblib.dump(self.model, out_dir / "model.joblib")
        (out_dir / "model_meta.json").write_text(json.dumps(meta, indent=2),
                                                 encoding="utf-8")
        return out_dir

    @classmethod
    def load(cls, out_dir: Path | str, cfg: Config) -> "DNNModel":
        out_dir = Path(out_dir)
        meta = json.loads((out_dir / "model_meta.json").read_text(encoding="utf-8"))
        obj = cls(cfg, meta["input_dim"], backend=meta["backend"],
                  arch=meta.get("arch", "mlp"),
                  seq_shape=tuple(meta["seq_shape"]) if meta.get("seq_shape") else None)
        if obj.backend == "keras":
            from tensorflow import keras
            obj.model = keras.models.load_model(out_dir / "model.keras")
        else:
            import joblib
            obj.model = joblib.load(out_dir / "model.joblib")
        obj.history = meta.get("history", {})
        return obj
