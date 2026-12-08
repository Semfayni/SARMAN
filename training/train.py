from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sarman.config import CLASSES, PATCH  # noqa: E402
from sarman.preprocess import db3_features, legacy_patch, simulate_coarse  # noqa: E402

BLOCK = 16
CACHE = Path(__file__).resolve().parent / "cache"
DATASETS = {"manual": CACHE / "dataset.npz", "auto": CACHE / "auto_dataset.npz"}


def load(name: str) -> dict:
    d = dict(np.load(DATASETS[name]))
    d["name"] = name
    return d


def block_split(rows, cols, seed: int = 42, frac=(0.7, 0.15, 0.15)) -> np.ndarray:
    block = (np.asarray(rows) // BLOCK) * 1000 + (np.asarray(cols) // BLOCK)
    u = (np.sin(block * 12.9898 + seed * 78.233) * 43758.5453) % 1.0
    return np.where(u < frac[0], 0, np.where(u < frac[0] + frac[1], 1, 2))


def features(d: dict, kind: str, speckle: str = "none") -> np.ndarray:
    key = f"_x_{kind}_{speckle}"
    if key not in d:
        if kind == "legacy":
            d[key] = np.stack([legacy_patch(p[0].astype(np.float64), p[1].astype(np.float64)) for p in d["dn"]])
        elif kind == "db3":
            pad = int(d["pad"])
            d[key] = np.stack([db3_features(p[0], p[1], None, speckle, pad) for p in d["gamma0"]])
        elif kind == "db3_30":
            pad = int(d["pad"])
            d[key] = np.stack([db3_features(simulate_coarse(p[0]), simulate_coarse(p[1]),
                                          None, speckle, pad) for p in d["gamma0"]])
        else:
            raise ValueError(kind)
    return d[key]


def norm_stats(x: np.ndarray) -> dict:
    flat = x.reshape(-1, x.shape[-1])
    return {"mean": flat.mean(0).round(4).tolist(), "std": (flat.std(0) + 1e-6).round(4).tolist()}


def apply_norm(x: np.ndarray, norm: dict | None) -> np.ndarray:
    if not norm:
        return x.astype(np.float32)
    return ((x - np.array(norm["mean"], np.float32)) / np.array(norm["std"], np.float32)).astype(np.float32)


def handcrafted(d: dict, kind: str = "db3") -> np.ndarray:
    x = features(d, kind)
    return np.concatenate([x.mean((1, 2)), x.std((1, 2)), np.percentile(x, 10, axis=(1, 2)),
                           np.percentile(x, 90, axis=(1, 2))], axis=1)


def build_model(arch: str, n_classes: int, input_shape=(PATCH, PATCH, 3)):
    import keras
    from keras import layers

    if arch == "v2":
        return keras.Sequential([
            keras.Input(input_shape),
            layers.Conv2D(32, 3, activation="relu"), layers.MaxPooling2D(),
            layers.Conv2D(64, 3, activation="relu"), layers.MaxPooling2D(),
            layers.Conv2D(128, 3, activation="relu"), layers.MaxPooling2D(),
            layers.Flatten(), layers.Dense(64, activation="relu"),
            layers.Dense(n_classes, activation="softmax"),
        ], name="sarman_v2")
    if arch == "v3":
        reg = keras.regularizers.l2(1e-4)

        def conv(x, f):
            x = layers.Conv2D(f, 3, padding="same", use_bias=False, kernel_regularizer=reg)(x)
            x = layers.BatchNormalization()(x)
            return layers.Activation("relu")(x)

        inp = keras.Input(input_shape)
        x = conv(inp, 16)
        x = layers.MaxPooling2D()(x)
        x = conv(conv(x, 32), 32)
        x = layers.MaxPooling2D()(x)
        x = conv(conv(x, 64), 64)
        x = layers.MaxPooling2D()(x)
        x = conv(conv(x, 128), 128)
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dropout(0.4)(x)
        out = layers.Dense(n_classes, activation="softmax")(x)
        return keras.Model(inp, out, name="sarman_v3")
    raise ValueError(arch)


def tf_dataset(x, y, n_classes, batch, augment=False, shuffle=False, seed=0, gain_std=None):
    import tensorflow as tf

    ds = tf.data.Dataset.from_tensor_slices((x, tf.one_hot(y, n_classes)))
    if shuffle:
        ds = ds.shuffle(len(x), seed=seed, reshuffle_each_iteration=True)
    if augment:
        def aug(img, lab):
            img = tf.image.random_flip_left_right(img)
            img = tf.image.random_flip_up_down(img)
            img = tf.image.rot90(img, tf.random.uniform([], 0, 4, dtype=tf.int32))
            if gain_std is not None:
                g = tf.random.normal([], 0.0, 1.0)
                img = img + tf.stack([g * gain_std[0], g * gain_std[1], 0.0])
            return img, lab
        ds = ds.map(aug, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch).prefetch(tf.data.AUTOTUNE)


def metrics(y_true, y_pred) -> dict:
    from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, precision_recall_fscore_support

    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=range(len(CLASSES)), zero_division=0)
    present = s > 0
    return {
        "n": int(len(y_true)),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f[present].mean()), 4),
        "kappa": round(float(cohen_kappa_score(y_true, y_pred)), 4),
        "per_class": {c: {"precision": round(float(p[i]), 4), "recall": round(float(r[i]), 4),
                          "f1": round(float(f[i]), 4), "support": int(s[i])} for i, c in enumerate(CLASSES)},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=range(len(CLASSES))).tolist(),
    }


def eval_sets(manual: dict, auto: dict) -> dict:
    out = {}
    sm = block_split(manual["rows"], manual["cols"])
    sa = block_split(auto["rows"], auto["cols"])
    out["manual"] = (manual, sm == 2)
    out["auto"] = (auto, sa == 2)
    out["auto_30m"] = (auto, sa == 2, "_30")
    wc_file = CACHE / "worldcover_labels.npz"
    if wc_file.exists():
        frac = np.load(wc_file)["frac"]
        agree = frac.argmax(1) == manual["y"]
        out["consensus"] = (manual, (sm == 2) & agree)
    return out


def evaluate(predict_fn, sets: dict, feature_kind: str, norm) -> dict:
    res = {}
    for name, (d, mask, *suffix) in sets.items():
        if mask.sum() == 0 or (suffix and feature_kind != "db3"):
            continue
        x = apply_norm(features(d, feature_kind + (suffix[0] if suffix else ""))[mask], norm)
        res[name] = metrics(d["y"][mask], predict_fn(x))
    return res


def run_cnn(train: dict, sets: dict, feature_kind="db3", arch="v3", seed=0, epochs=None, verbose=0,
            save: str | None = None, label_note: str = "", multires: bool = False,
            init: str | None = None) -> dict:
    import keras

    keras.utils.set_random_seed(seed)
    if multires and feature_kind != "db3":
        raise ValueError("resolution augmentation requires calibrated db3 features")
    n_cls = len(CLASSES)
    split = block_split(train["rows"], train["cols"])
    x_all = features(train, feature_kind)
    y = train["y"]
    tr, va = split == 0, split == 1
    norm = norm_stats(x_all[tr]) if feature_kind == "db3" else None
    if init:
        init_card = json.loads(Path(init).with_suffix(".json").read_text(encoding="utf-8"))
        if init_card["input"]["features"] != feature_kind:
            raise ValueError("initial model and training features must match")
        norm = init_card["input"].get("norm")
    x_tr, x_va = apply_norm(x_all[tr], norm), apply_norm(x_all[va], norm)
    y_tr, y_va = y[tr], y[va]
    if multires:
        x30 = features(train, "db3_30")
        x_tr = np.concatenate([x_tr, apply_norm(x30[tr], norm)])
        x_va = np.concatenate([x_va, apply_norm(x30[va], norm)])
        y_tr, y_va = np.tile(y_tr, 2), np.tile(y_va, 2)

    model = keras.models.load_model(init, compile=False) if init else build_model(arch, n_cls)
    counts = np.bincount(y[tr], minlength=n_cls)
    if arch == "v2":
        epochs = epochs or 30
        model.compile("adam", "categorical_crossentropy", metrics=["accuracy"])
        train_ds = tf_dataset(x_tr, y_tr, n_cls, 30, shuffle=True, seed=seed)
        callbacks, class_weight = [], None
    else:
        epochs = epochs or 60
        model.compile(keras.optimizers.Adam(2e-4 if init else 2e-3), keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
                      metrics=["accuracy"])
        gain = [1.0 / norm["std"][0], 1.0 / norm["std"][1]] if norm else None
        train_ds = tf_dataset(x_tr, y_tr, n_cls, 128, augment=True, shuffle=True, seed=seed, gain_std=gain)
        callbacks = [
            keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-5),
        ]
        class_weight = {k: float(len(y[tr]) / (n_cls * max(c, 1))) for k, c in enumerate(counts)}
    t0 = time.time()
    hist = model.fit(train_ds, validation_data=tf_dataset(x_va, y_va, n_cls, 512), epochs=epochs,
                     callbacks=callbacks, class_weight=class_weight, verbose=verbose)
    train_time = time.time() - t0

    def predict(x):
        return model.predict(x, batch_size=1024, verbose=0).argmax(1)

    res = {
        "model": f"CNN {arch}", "features": feature_kind, "labels": train["name"], "seed": seed,
        "epochs_run": len(hist.history["loss"]), "train_time_s": round(train_time, 1),
        "n_train": int(tr.sum()), "n_val": int(va.sum()),
        "train_accuracy": round(float((predict(x_tr) == y_tr).mean()), 4), "multires": bool(multires),
        "initial_model": Path(init).name if init else None,
        "test": evaluate(predict, sets, feature_kind, norm),
    }
    if save:
        save = Path(save)
        save.parent.mkdir(parents=True, exist_ok=True)
        model.save(save.with_suffix(".keras"))
        card = {
            "name": (f"SARMAN-CNN v3 ({label_note or train['name']} labels{', 10+30 m' if multires else ''})"
                     if arch == "v3" else f"SARMAN-CNN {arch}"),
            "file": save.with_suffix(".keras").name,
            "classes": CLASSES,
            "created": datetime.now().isoformat(timespec="seconds"),
            "input": {"patch": PATCH, "features": feature_kind,
                      "radiometry": "gamma0" if feature_kind == "db3" else "dn",
                      "denoise": True, "speckle": "none", "norm": norm, "jpeg": feature_kind == "legacy",
                      "multires": bool(multires), "pixel_spacing_m": 10.0},
            "training": {"scene": "S1C_IW_GRDH_1SDV_20251124T154507_20251124T154532_005158_00A3AF_5ED7",
                         "labels": train["name"], "split": "spatial blocks 16x16 patches (~10 km)",
                         "class_counts_train": counts.tolist(),
                         "history": {k: [round(float(v), 4) for v in vals] for k, vals in hist.history.items()}},
            "metrics": res,
        }
        save.with_suffix(".json").write_text(json.dumps(card, indent=2, ensure_ascii=False), encoding="utf-8")
    keras.backend.clear_session()
    return res


def run_forest(train: dict, sets: dict, seed=0) -> dict:
    from sklearn.ensemble import RandomForestClassifier

    split = block_split(train["rows"], train["cols"])
    f = handcrafted(train)
    clf = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=seed, n_jobs=-1)
    clf.fit(f[split == 0], train["y"][split == 0])
    res = {"model": "Random Forest (no CNN)", "features": "patch statistics of dB", "labels": train["name"],
           "seed": seed, "test": {}}
    for name, (d, mask, *suffix) in sets.items():
        if mask.sum():
            res["test"][name] = metrics(d["y"][mask], clf.predict(handcrafted(d, "db3" + (suffix[0] if suffix else ""))[mask]))
    return res


def run_saved(model_path: str, sets: dict, feature_kind="legacy", exclude: dict | None = None) -> dict:
    import keras

    model = keras.models.load_model(model_path, compile=False)
    res = {"model": Path(model_path).name, "features": feature_kind, "labels": "manual (original split)",
           "test": {}}
    for name, (d, mask, *suffix) in sets.items():
        if suffix:
            continue
        m = mask.copy()
        if exclude and name in exclude:
            m &= ~exclude[name]
        if m.sum():
            x = features(d, feature_kind)[m].astype(np.float32)
            res["test"][name] = metrics(d["y"][m], model.predict(x, batch_size=1024, verbose=0).argmax(1))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", default="auto", choices=list(DATASETS))
    ap.add_argument("--features", default="db3", choices=["db3", "legacy"])
    ap.add_argument("--arch", default="v3", choices=["v3", "v2"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--save", default=None, help="path prefix, e.g. models/sarman_v3")
    ap.add_argument("--multires", action="store_true", help="also train on simulated coarse-resolution patches")
    ap.add_argument("--init", help="fine-tune an existing .keras model with its model card")
    ap.add_argument("--note", default="", help="label provenance for the model card")
    args = ap.parse_args()
    manual, auto = load("manual"), load("auto")
    sets = eval_sets(manual, auto)
    train = auto if args.labels == "auto" else manual
    res = run_cnn(train, sets, args.features, args.arch, args.seed, args.epochs, verbose=2, save=args.save,
                  label_note=args.note, multires=args.multires, init=args.init)
    for name, m in res["test"].items():
        print(f"[{name:9s}] n={m['n']:5d} acc={m['accuracy']:.3f} macroF1={m['macro_f1']:.3f} kappa={m['kappa']:.3f}")


if __name__ == "__main__":
    main()
