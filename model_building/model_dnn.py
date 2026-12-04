"""
TAHAP 3 — DEEP NEURAL NETWORK: CNN-BiGRU
========================================
Arsitektur utama (arch="cnn_bigru") bekerja di atas input SEKUENS
berbentuk (lookback, n_fitur) — bukan vektor yang diratakan:

    Input (N candle x fitur OHLCV+RSI+MACD+ATR+...)
        |
    Conv1D (causal) x2  -> membaca pola candlestick LOKAL
        |                  (kernel 3 = pola 3 candle berurutan)
    BatchNorm + ReLU + MaxPooling + Dropout
        |
    BiGRU x2            -> menganalisis tren DUA ARAH di dalam window
        |                  (maju & mundur, lalu dirangkum)
    Dense + Dropout
        |
    Dense(3, softmax)   -> probabilitas sinyal [SELL, HOLD, BUY]

Catatan: Conv1D memakai padding "causal" sehingga setiap posisi waktu hanya
melihat candle sebelumnya di dalam window (tidak mencampur informasi dari
masa depan window). Arah mundur pada BiGRU tetap sah karena hanya membaca
ulang candle-candle di DALAM window yang seluruhnya berada di masa lalu
relatif terhadap titik keputusan.

Arsitektur alternatif: "lstm" dan "mlp" (fully-connected pada window datar).

Backend:
  * keras   — TensorFlow/Keras; mendukung cnn_bigru, lstm, mlp,
              class_weight, early stopping, ReduceLROnPlateau.
  * sklearn — MLPClassifier sebagai fallback agar pipeline tetap jalan
              di lingkungan tanpa TensorFlow (tetap deep: 3 hidden layer,
              tetapi TANPA Conv1D/BiGRU — kemampuannya lebih terbatas).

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


# Semua arsitektur menerima input yang sama (window 48 candle x 50 fitur) dan
# mengeluarkan 3 peluang (SELL, HOLD, BUY). Hanya "mlp" yang meratakan window.
ARCHITECTURES = {
    "mlp":         "DNN fully-connected (window diratakan jadi satu vektor)",
    "cnn":         "CNN 1D: konvolusi pola lokal + global average pooling",
    "lstm":        "LSTM 2 lapis",
    "gru":         "GRU 2 lapis",
    "bilstm":      "LSTM dua arah (bidirectional) 2 lapis",
    "cnn_lstm":    "Conv1D + LSTM",
    "cnn_bigru":   "Conv1D + GRU dua arah (model utama)",
    "tcn":         "Temporal Convolutional Network: konvolusi kausal ber-dilasi + residual",
    "transformer": "Transformer encoder: self-attention antar candle",
}


ARCH_LABEL = {"mlp": "MLP", "cnn": "CNN", "lstm": "LSTM", "gru": "GRU",
              "bilstm": "BiLSTM", "cnn_lstm": "CNN-LSTM", "cnn_bigru": "CNN-BiGRU",
              "tcn": "TCN", "transformer": "Transformer"}


def arch_label(arch: str) -> str:
    """Nama tampilan arsitektur, mis. 'cnn_bigru' -> 'CNN-BiGRU'."""
    return ARCH_LABEL.get(arch, arch)


def needs_sequence(arch: str, backend: str) -> bool:
    """
    True bila model menerima input 3D (sampel, lookback, fitur).
    Semua arsitektur kecuali MLP butuh sekuens; MLP memakai window yang diratakan.
    """
    return backend == "keras" and arch != "mlp"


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


_POS_LAYER = None


def _positional_embedding_layer():
    """
    Embedding posisi yang dipelajari untuk Transformer (self-attention sendiri
    tidak tahu urutan candle). Didefinisikan malas agar modul ini tetap bisa
    diimpor tanpa TensorFlow, dan didaftarkan agar model .keras bisa dimuat.
    """
    global _POS_LAYER
    if _POS_LAYER is not None:
        return _POS_LAYER
    from tensorflow import keras

    @keras.utils.register_keras_serializable(package="btc")
    class PositionalEmbedding(keras.layers.Layer):
        def __init__(self, length, dim, **kw):
            super().__init__(**kw)
            self.length, self.dim = int(length), int(dim)

        def build(self, input_shape):
            self.pos = self.add_weight(name="pos", shape=(self.length, self.dim),
                                       initializer="random_normal", trainable=True)

        def call(self, x):
            return x + self.pos

        def get_config(self):
            return {**super().get_config(), "length": self.length, "dim": self.dim}

    _POS_LAYER = PositionalEmbedding
    return _POS_LAYER


# ============================================================== wrapper
class DNNModel:
    """Model DNN klasifikasi arah harga dengan backend yang bisa ditukar."""

    def __init__(self, cfg: Config, input_dim: int, backend: str | None = None,
                 arch: str | None = None, seq_shape: tuple | None = None,
                 seed: int | None = None):
        self.cfg = cfg
        self.seed = cfg.random_state if seed is None else int(seed)
        self.input_dim = int(input_dim)
        self.arch = arch or cfg.arch
        self.seq_shape = seq_shape
        self.backend = backend or resolve_backend(cfg.backend)
        self.model = None
        self.history: dict[str, list[float]] = {}

        if self.arch not in ARCHITECTURES:
            raise ValueError(f"arsitektur '{self.arch}' tidak dikenal. "
                             f"Pilih: {', '.join(ARCHITECTURES)}")
        # backend sklearn hanya punya MLP -> turun ke MLP dengan peringatan
        if self.backend == "sklearn" and self.arch != "mlp":
            print(f"   [warn] arch '{self.arch}' butuh TensorFlow. "
                  f"Pasang 'tensorflow-cpu', atau pipeline memakai MLP sklearn.")
            self.arch = "mlp"
            self.seq_shape = None

    # ------------------------------------------------------ pembangunan
    def _build_keras(self):
        from tensorflow import keras
        from tensorflow.keras import layers, regularizers

        keras.utils.set_random_seed(self.seed)
        reg = regularizers.l2(self.cfg.l2_reg)

        if self.arch == "cnn_bigru" and self.seq_shape is not None:
            # ---- Conv1D: membaca pola candlestick lokal (beberapa candle berurutan)
            inp = keras.Input(shape=self.seq_shape, name="window_fitur")
            x = layers.BatchNormalization()(inp)
            for i, f in enumerate(self.cfg.conv_filters):
                x = layers.Conv1D(f, self.cfg.conv_kernel, padding="causal",
                                  kernel_regularizer=reg,
                                  kernel_initializer="he_normal",
                                  name=f"conv1d_{i+1}")(x)
                x = layers.BatchNormalization()(x)
                x = layers.Activation("relu")(x)
                # pooling hanya bila panjang sekuens masih memadai
                if self.cfg.conv_pool > 1 and x.shape[1] and x.shape[1] >= 2 * self.cfg.conv_pool:
                    x = layers.MaxPooling1D(self.cfg.conv_pool)(x)
                x = layers.Dropout(self.cfg.dropout)(x)

            # ---- BiGRU: menganalisis tren dari dua arah (maju & mundur)
            n_gru = len(self.cfg.gru_units)
            for i, u in enumerate(self.cfg.gru_units):
                x = layers.Bidirectional(
                    layers.GRU(u, return_sequences=(i < n_gru - 1),
                               kernel_regularizer=reg,
                               recurrent_dropout=self.cfg.recurrent_dropout),
                    name=f"bigru_{i+1}")(x)
                x = layers.Dropout(self.cfg.dropout)(x)

            # ---- Dense: mengeluarkan probabilitas sinyal
            for u in self.cfg.dense_units:
                x = layers.Dense(u, activation="relu", kernel_regularizer=reg)(x)
                x = layers.Dropout(self.cfg.dropout)(x)

        elif self.arch == "cnn" and self.seq_shape is not None:
            # ---- CNN murni: tiga blok konvolusi, lalu rata-rata seluruh waktu
            inp = keras.Input(shape=self.seq_shape)
            x = layers.BatchNormalization()(inp)
            for f in (64, 128):
                x = layers.Conv1D(f, 3, padding="causal", kernel_regularizer=reg,
                                  kernel_initializer="he_normal")(x)
                x = layers.BatchNormalization()(x)
                x = layers.Activation("relu")(x)
                x = layers.MaxPooling1D(2)(x)
                x = layers.Dropout(self.cfg.dropout)(x)
            x = layers.Conv1D(128, 3, padding="causal", kernel_regularizer=reg,
                              kernel_initializer="he_normal")(x)
            x = layers.BatchNormalization()(x)
            x = layers.Activation("relu")(x)
            x = layers.GlobalAveragePooling1D()(x)
            x = layers.Dense(64, activation="relu", kernel_regularizer=reg)(x)
            x = layers.Dropout(self.cfg.dropout)(x)

        elif self.arch in ("gru", "bilstm") and self.seq_shape is not None:
            # ---- RNN 2 lapis: GRU, atau LSTM dua arah
            inp = keras.Input(shape=self.seq_shape)
            x = layers.BatchNormalization()(inp)
            if self.arch == "gru":
                x = layers.GRU(96, return_sequences=True, kernel_regularizer=reg)(x)
                x = layers.Dropout(self.cfg.dropout)(x)
                x = layers.GRU(48, kernel_regularizer=reg)(x)
            else:
                x = layers.Bidirectional(layers.LSTM(64, return_sequences=True,
                                                     kernel_regularizer=reg))(x)
                x = layers.Dropout(self.cfg.dropout)(x)
                x = layers.Bidirectional(layers.LSTM(32, kernel_regularizer=reg))(x)
            x = layers.Dropout(self.cfg.dropout)(x)
            x = layers.Dense(64, activation="relu", kernel_regularizer=reg)(x)
            x = layers.Dropout(self.cfg.dropout)(x)

        elif self.arch == "cnn_lstm" and self.seq_shape is not None:
            # ---- blok konvolusi yang sama dengan CNN-BiGRU, lalu LSTM satu arah
            inp = keras.Input(shape=self.seq_shape)
            x = layers.BatchNormalization()(inp)
            for f in self.cfg.conv_filters:
                x = layers.Conv1D(f, self.cfg.conv_kernel, padding="causal",
                                  kernel_regularizer=reg, kernel_initializer="he_normal")(x)
                x = layers.BatchNormalization()(x)
                x = layers.Activation("relu")(x)
                x = layers.MaxPooling1D(self.cfg.conv_pool)(x)
                x = layers.Dropout(self.cfg.dropout)(x)
            x = layers.LSTM(96, return_sequences=True, kernel_regularizer=reg)(x)
            x = layers.Dropout(self.cfg.dropout)(x)
            x = layers.LSTM(48, kernel_regularizer=reg)(x)
            x = layers.Dropout(self.cfg.dropout)(x)
            x = layers.Dense(64, activation="relu", kernel_regularizer=reg)(x)
            x = layers.Dropout(self.cfg.dropout)(x)

        elif self.arch == "tcn" and self.seq_shape is not None:
            # ---- TCN: blok residual konvolusi kausal dengan dilasi 1,2,4,8.
            # Jangkauan pandang = 1 + 2*(3-1)*(1+2+4+8) = 61 candle >= 48 (window)
            inp = keras.Input(shape=self.seq_shape)
            x = layers.BatchNormalization()(inp)
            x = layers.Conv1D(64, 1, kernel_regularizer=reg)(x)
            for d in (1, 2, 4, 8):
                y = x
                for _ in range(2):
                    y = layers.Conv1D(64, 3, padding="causal", dilation_rate=d,
                                      kernel_regularizer=reg, kernel_initializer="he_normal")(y)
                    y = layers.BatchNormalization()(y)
                    y = layers.Activation("relu")(y)
                    y = layers.Dropout(self.cfg.dropout)(y)
                x = layers.Activation("relu")(layers.Add()([x, y]))
            # ambil langkah waktu terakhir (sudah melihat seluruh window)
            x = layers.Cropping1D((self.seq_shape[0] - 1, 0))(x)
            x = layers.Flatten()(x)
            x = layers.Dense(64, activation="relu", kernel_regularizer=reg)(x)
            x = layers.Dropout(self.cfg.dropout)(x)

        elif self.arch == "transformer" and self.seq_shape is not None:
            # ---- Transformer encoder: tiap candle "memperhatikan" candle lain
            PositionalEmbedding = _positional_embedding_layer()
            inp = keras.Input(shape=self.seq_shape)
            x = layers.BatchNormalization()(inp)
            x = layers.Dense(64, kernel_regularizer=reg)(x)
            x = PositionalEmbedding(self.seq_shape[0], 64)(x)
            for _ in range(2):
                attn = layers.MultiHeadAttention(num_heads=4, key_dim=16,
                                                 dropout=self.cfg.dropout)(x, x)
                x = layers.LayerNormalization(epsilon=1e-6)(
                    layers.Add()([x, layers.Dropout(self.cfg.dropout)(attn)]))
                ff = layers.Dense(128, activation="relu", kernel_regularizer=reg)(x)
                ff = layers.Dense(64, kernel_regularizer=reg)(ff)
                x = layers.LayerNormalization(epsilon=1e-6)(
                    layers.Add()([x, layers.Dropout(self.cfg.dropout)(ff)]))
            x = layers.GlobalAveragePooling1D()(x)
            x = layers.Dense(64, activation="relu", kernel_regularizer=reg)(x)
            x = layers.Dropout(self.cfg.dropout)(x)

        elif self.arch == "lstm" and self.seq_shape is not None:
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
            random_state=self.seed,
            verbose=False,
        )

    # ------------------------------------------------------------- fit
    def fit(self, X_train, y_train, X_val=None, y_val=None, verbose: bool = True):
        if self.backend == "keras":
            from tensorflow import keras
            self.model = self._build_keras()
            if verbose:
                self.model.summary()
            # monitor harus sama dengan data yang benar-benar tersedia; bila val
            # kosong tetapi monitor="val_loss", early stopping tidak pernah aktif
            has_val = X_val is not None and len(X_val) > 0
            monitor = "val_loss" if has_val else "loss"
            cbs = [
                keras.callbacks.EarlyStopping(
                    monitor=monitor, patience=self.cfg.patience,
                    restore_best_weights=True),
                keras.callbacks.ReduceLROnPlateau(
                    monitor=monitor, factor=0.5,
                    patience=max(self.cfg.patience // 3, 2), min_lr=1e-6),
            ]
            hist = self.model.fit(
                X_train, y_train,
                validation_data=(X_val, y_val) if has_val else None,
                epochs=self.cfg.epochs, batch_size=self.cfg.batch_size,
                class_weight=class_weights(y_train), callbacks=cbs,
                shuffle=True, verbose=2 if verbose else 0,
            )
            self.history = {k: [float(v) for v in vals]
                            for k, vals in hist.history.items()}
        else:
            Xb, yb = oversample(X_train, y_train, self.seed)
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

    def count_params(self) -> int:
        if self.model is None:
            return 0
        if self.backend == "keras":
            return int(self.model.count_params())
        return int(sum(w.size for w in self.model.coefs_) +
                   sum(b.size for b in self.model.intercepts_))

    # ------------------------------------------------- simpan / muat
    def save(self, out_dir: Path | str) -> Path:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        meta = {"backend": self.backend, "arch": self.arch,
                "input_dim": self.input_dim,
                "seq_shape": list(self.seq_shape) if self.seq_shape else None,
                "seed": self.seed,
                "history": self.history}
        if self.backend == "keras":
            # simpan TANPA state optimizer (Adam menyimpan 2x jumlah bobot) —
            # tidak diperlukan untuk prediksi, dan membuat file ~3x lebih kecil
            from tensorflow import keras
            # (clone_model ikut menyalin optimizer, jadi bangun ulang dari config)
            lean = keras.Model.from_config(self.model.get_config())
            lean.set_weights(self.model.get_weights())
            lean.save(out_dir / "model.keras")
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
                  seq_shape=tuple(meta["seq_shape"]) if meta.get("seq_shape") else None,
                  seed=meta.get("seed"))
        if obj.backend == "keras":
            from tensorflow import keras
            _positional_embedding_layer()          # daftarkan lapisan kustom
            obj.model = keras.models.load_model(out_dir / "model.keras", compile=False)
        else:
            import joblib
            obj.model = joblib.load(out_dir / "model.joblib")
        obj.history = meta.get("history", {})
        return obj


# ============================================================== ensemble
class DNNEnsemble:
    """
    Rata-rata probabilitas dari K model identik dengan seed berbeda.

    Jaringan dalam pada data finansial (sinyal lemah, noise tinggi) sangat
    sensitif terhadap inisialisasi bobot acak: dua kali training bisa memberi
    sinyal yang cukup berbeda. Merata-ratakan beberapa model menurunkan varians
    prediksi tanpa menambah bias — praktik standar di desk kuantitatif.
    """

    def __init__(self, cfg: Config, input_dim: int, backend: str | None = None,
                 arch: str | None = None, seq_shape: tuple | None = None,
                 n_members: int | None = None):
        n = max(int(n_members or cfg.ensemble), 1)
        self.cfg = cfg
        self.members = [DNNModel(cfg, input_dim, backend=backend, arch=arch,
                                 seq_shape=seq_shape,
                                 seed=cfg.random_state + 1009 * k)
                        for k in range(n)]

    # atribut yang dibaca kode lain
    @property
    def arch(self) -> str:
        return self.members[0].arch

    @property
    def backend(self) -> str:
        return self.members[0].backend

    @property
    def history(self) -> dict:
        return self.members[0].history

    def fit(self, X_train, y_train, X_val=None, y_val=None, verbose: bool = False):
        for k, m in enumerate(self.members):
            m.fit(X_train, y_train, X_val, y_val, verbose=verbose and k == 0)
            if verbose and len(self.members) > 1:
                ep = len(m.history.get("loss", []))
                print(f"      anggota ensemble {k+1}/{len(self.members)} selesai ({ep} epoch)")
        return self

    def predict_proba(self, X) -> np.ndarray:
        return np.mean([m.predict_proba(X) for m in self.members], axis=0)

    def predict(self, X) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)

    def count_params(self) -> int:
        """Jumlah parameter SATU anggota ensemble (ukuran arsitektur)."""
        return self.members[0].count_params()

    def save(self, out_dir: Path | str) -> Path:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        for k, m in enumerate(self.members):
            m.save(out_dir / f"member_{k}")
        (out_dir / "ensemble_meta.json").write_text(
            json.dumps({"n_members": len(self.members), "arch": self.arch,
                        "backend": self.backend}, indent=2), encoding="utf-8")
        return out_dir

    @classmethod
    def load(cls, out_dir: Path | str, cfg: Config) -> "DNNEnsemble":
        out_dir = Path(out_dir)
        meta_path = out_dir / "ensemble_meta.json"
        obj = cls.__new__(cls)
        obj.cfg = cfg
        if meta_path.exists():
            n = json.loads(meta_path.read_text(encoding="utf-8"))["n_members"]
            obj.members = [DNNModel.load(out_dir / f"member_{k}", cfg) for k in range(n)]
        else:                                    # artifact lama: satu model
            obj.members = [DNNModel.load(out_dir, cfg)]
        return obj
