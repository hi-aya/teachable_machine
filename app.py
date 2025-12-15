import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.ensemble import RandomForestClassifier
import joblib

import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from tensorflow.keras.datasets import mnist, cifar10
from tensorflow.keras.utils import to_categorical


st.set_page_config(page_title="Teachable Machine Pro++", layout="wide")
st.title("🤖 Teachable Machine Pro++ (ML/DL Image Model Builder)")
st.caption("MNIST / CIFAR-10 / Custom ZIP dataset • Baseline ML • Better CNN • Transfer Learning • Export & Download")


def plot_confusion(cm, class_names, normalize=False, title="Confusion Matrix"):
    cm_plot = cm.astype("float")
    if normalize:
        row_sums = cm_plot.sum(axis=1, keepdims=True) + 1e-9
        cm_plot = cm_plot / row_sums

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm_plot, interpolation="nearest")
    ax.set_title(title + (" (Normalized)" if normalize else ""))
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ticks = np.arange(len(class_names))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_ylabel("True")
    ax.set_xlabel("Predicted")

    thresh = cm_plot.max() / 2.0 if cm_plot.size else 0.0
    for i in range(cm_plot.shape[0]):
        for j in range(cm_plot.shape[1]):
            txt = f"{cm_plot[i, j]:.2f}" if normalize else f"{int(cm_plot[i, j])}"
            ax.text(j, i, txt, ha="center", va="center",
                    color="white" if cm_plot[i, j] > thresh else "black", fontsize=8)

    fig.tight_layout()
    return fig


def get_misclassified_images(X, y_true, y_pred, max_items=12):
    wrong = np.where(y_true != y_pred)[0]
    if len(wrong) == 0:
        return []
    pick = wrong[:max_items]
    return [(int(i), X[i], int(y_true[i]), int(y_pred[i])) for i in pick]


def ensure_4d(X):
    return np.expand_dims(X, -1) if X.ndim == 3 else X


def standardize_images(X):
    return X.astype("float32") / 255.0


def load_builtin_dataset(choice):
    if choice == "MNIST (Digits)":
        (X_train, y_train), (X_test, y_test) = mnist.load_data()
        X_train = ensure_4d(X_train)
        X_test = ensure_4d(X_test)
        class_names = [str(i) for i in range(10)]
    else:
        (X_train, y_train), (X_test, y_test) = cifar10.load_data()
        y_train = y_train.flatten()
        y_test = y_test.flatten()
        class_names = ["airplane","automobile","bird","cat","deer","dog","frog","horse","ship","truck"]

    X_train = standardize_images(X_train)
    X_test = standardize_images(X_test)
    return X_train, y_train, X_test, y_test, len(class_names), class_names


def load_custom_zip(zip_bytes, image_size=(128, 128), max_per_class=None):
    import PIL.Image as Image

    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as z:
        members = [m for m in z.namelist() if not m.endswith("/")]
        exts = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
        img_members = [m for m in members if m.lower().endswith(exts)]

        class_to_files = {}
        for m in img_members:
            parts = Path(m).parts
            if len(parts) < 2:
                continue
            class_to_files.setdefault(parts[0], []).append(m)

        class_names = sorted(class_to_files.keys())
        if len(class_names) < 2:
            raise ValueError("ZIP invalide: il faut au moins 2 dossiers de classes (ex: cats/, dogs/).")

        X, y = [], []
        for idx, cls in enumerate(class_names):
            files = sorted(class_to_files[cls])
            if max_per_class is not None:
                files = files[:max_per_class]
            for f in files:
                with z.open(f) as fp:
                    img = Image.open(fp).convert("RGB").resize(image_size)
                    arr = np.asarray(img, dtype=np.float32) / 255.0
                    X.append(arr)
                    y.append(idx)

        X = np.stack(X, axis=0)
        y = np.array(y, dtype=np.int64)

        perm = np.random.permutation(len(X))
        X, y = X[perm], y[perm]

        n_train = int(0.8 * len(X))
        return X[:n_train], y[:n_train], X[n_train:], y[n_train:], len(class_names), class_names


def build_better_cnn(input_shape, num_classes):
    return models.Sequential([
        layers.Input(shape=input_shape),

        layers.Conv2D(32, 3, padding="same"),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.Conv2D(32, 3, padding="same"),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.MaxPooling2D(),
        layers.Dropout(0.25),

        layers.Conv2D(64, 3, padding="same"),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.Conv2D(64, 3, padding="same"),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.MaxPooling2D(),
        layers.Dropout(0.25),

        layers.Conv2D(128, 3, padding="same"),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.MaxPooling2D(),
        layers.Dropout(0.35),

        layers.Flatten(),
        layers.Dense(256),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.Dropout(0.5),

        layers.Dense(num_classes, activation="softmax"),
    ])


def build_transfer_model(input_shape, num_classes):
    base = tf.keras.applications.MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights="imagenet",
    )
    preprocess = tf.keras.applications.mobilenet_v2.preprocess_input
    base.trainable = False

    inputs = layers.Input(shape=input_shape)
    x = layers.Lambda(lambda t: t * 255.0)(inputs)
    x = layers.Lambda(preprocess)(x)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.25)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs)
    return model, base


# Session state
for k in ["clf", "dl_model", "history", "dataset", "class_names", "num_classes", "X_train", "y_train", "X_test", "y_test"]:
    st.session_state.setdefault(k, None)

# Sidebar
st.sidebar.header("📦 Dataset")
dataset_mode = st.sidebar.radio("Source", ["Built-in (MNIST/CIFAR-10)", "Custom ZIP (folders by class)"])

if dataset_mode == "Built-in (MNIST/CIFAR-10)":
    dataset_choice = st.sidebar.selectbox("Choisir", ["MNIST (Digits)", "CIFAR-10 (Objects)"])
    if st.sidebar.button("🔄 Charger dataset"):
        X_train, y_train, X_test, y_test, num_classes, class_names = load_builtin_dataset(dataset_choice)
        st.session_state.update({
            "dataset": dataset_choice,
            "class_names": class_names,
            "num_classes": num_classes,
            "X_train": X_train, "y_train": y_train,
            "X_test": X_test, "y_test": y_test,
            "clf": None, "dl_model": None, "history": None
        })
        st.sidebar.success("Dataset chargé ✅")
else:
    uploaded = st.sidebar.file_uploader("Upload dataset.zip", type=["zip"])
    image_size = st.sidebar.selectbox("Taille image", [(64,64), (96,96), (128,128), (160,160)], index=2)
    max_per_class = st.sidebar.number_input("Max images / classe (0 = all)", min_value=0, value=0, step=50)
    max_per_class = None if int(max_per_class) == 0 else int(max_per_class)

    if uploaded is not None and st.sidebar.button("🔄 Charger ZIP"):
        X_train, y_train, X_test, y_test, num_classes, class_names = load_custom_zip(
            uploaded.read(), image_size=image_size, max_per_class=max_per_class
        )
        st.session_state.update({
            "dataset": "Custom ZIP",
            "class_names": class_names,
            "num_classes": num_classes,
            "X_train": X_train, "y_train": y_train,
            "X_test": X_test, "y_test": y_test,
            "clf": None, "dl_model": None, "history": None
        })
        st.sidebar.success("ZIP chargé ✅")

if st.session_state["X_train"] is None:
    st.info("➡️ Charge un dataset depuis la sidebar pour commencer.")
    st.stop()

X_train = st.session_state["X_train"]
y_train = st.session_state["y_train"]
X_test = st.session_state["X_test"]
y_test = st.session_state["y_test"]
class_names = st.session_state["class_names"]
num_classes = st.session_state["num_classes"]

tab_data, tab_train, tab_eval = st.tabs(["1) Dataset", "2) Train", "3) Evaluate & Export"])

with tab_data:
    st.subheader("👀 Aperçu & stats")
    st.write(f"**Dataset:** {st.session_state['dataset']} | **Train:** {len(X_train)} | **Test:** {len(X_test)} | **Classes:** {num_classes}")

    dist = pd.Series(y_train).value_counts().sort_index()
    dist.index = [class_names[i] for i in dist.index]
    st.bar_chart(dist)

    st.markdown("**Exemples (train)**")
    cols = st.columns(6)
    for i in range(6):
        img = X_train[i]
        cap = class_names[int(y_train[i])]
        if img.shape[-1] == 1:
            cols[i].image(img.squeeze(-1), caption=cap, width=110)
        else:
            cols[i].image(img, caption=cap, width=110)

with tab_train:
    st.subheader("⚙ Choisir et entraîner un modèle")
    model_family = st.radio(
        "Famille de modèle",
        ["Machine Learning (RandomForest)", "Deep Learning (Better CNN)", "Transfer Learning (MobileNetV2)"],
        horizontal=True
    )

    st.markdown("### 🔧 Hyperparamètres")
    colA, colB, colC, colD = st.columns(4)
    seed = colA.number_input("random_state", min_value=0, value=42, step=1)

    if model_family == "Machine Learning (RandomForest)":
        n_estimators = colB.slider("n_estimators", 10, 300, 120, 10)
        max_samples = colC.slider("max_samples (fraction)", 0.1, 1.0, 0.3, 0.05)
        train_cap = colD.number_input("limite train samples (0=all)", min_value=0, value=12000, step=1000)
    else:
        epochs = colB.slider("epochs", 1, 50, 12, 1)
        batch_size = colC.selectbox("batch_size", [16, 32, 64, 128], index=1)
        lr = colD.selectbox("learning_rate", [1e-4, 3e-4, 1e-3, 3e-3], index=2)
        use_aug = st.checkbox("Data augmentation (recommandé)", value=True)

    if st.button("🚀 Lancer l'entraînement", type="primary"):
        tf.keras.utils.set_random_seed(int(seed))

        with st.spinner("Entraînement en cours..."):
            if model_family == "Machine Learning (RandomForest)":
                Xtr = X_train.reshape(len(X_train), -1)
                Xte = X_test.reshape(len(X_test), -1)

                if int(train_cap) > 0:
                    cap = min(int(train_cap), len(Xtr))
                    Xtr_use, ytr_use = Xtr[:cap], y_train[:cap]
                else:
                    Xtr_use, ytr_use = Xtr, y_train

                clf = RandomForestClassifier(
                    n_estimators=int(n_estimators),
                    random_state=int(seed),
                    n_jobs=-1,
                    max_samples=float(max_samples),
                )
                clf.fit(Xtr_use, ytr_use)

                st.session_state["clf"] = clf
                st.session_state["dl_model"] = None
                st.session_state["history"] = None

                y_pred = clf.predict(Xte)
                st.success(f"✅ RandomForest — Accuracy: {accuracy_score(y_test, y_pred)*100:.2f}%")
                st.text(classification_report(y_test, y_pred, target_names=class_names))

            elif model_family == "Deep Learning (Better CNN)":
                y_train_cat = to_categorical(y_train, num_classes)
                y_test_cat = to_categorical(y_test, num_classes)

                data_aug = tf.keras.Sequential([
                    layers.RandomFlip("horizontal"),
                    layers.RandomRotation(0.05),
                    layers.RandomZoom(0.10),
                ]) if use_aug else None

                def augment_batch(x, y):
                    return (data_aug(x, training=True), y) if data_aug is not None else (x, y)

                train_ds = (tf.data.Dataset.from_tensor_slices((X_train, y_train_cat))
                            .shuffle(4096).batch(batch_size).map(augment_batch).prefetch(tf.data.AUTOTUNE))
                val_ds = (tf.data.Dataset.from_tensor_slices((X_test, y_test_cat))
                          .batch(batch_size).prefetch(tf.data.AUTOTUNE))

                model = build_better_cnn(X_train.shape[1:], num_classes)
                model.compile(
                    optimizer=tf.keras.optimizers.Adam(float(lr)),
                    loss="categorical_crossentropy",
                    metrics=["accuracy", tf.keras.metrics.TopKCategoricalAccuracy(k=3, name="top3")],
                )

                cb = [
                    callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
                    callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5),
                ]
                hist = model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=cb, verbose=0)

                st.session_state["dl_model"] = model
                st.session_state["clf"] = None
                st.session_state["history"] = hist.history
                st.success("✅ Better CNN entraîné !")

            else:
                # ensure 3 channels for MobileNetV2
                if X_train.shape[-1] == 1:
                    Xtr3 = np.repeat(X_train, 3, axis=-1)
                    Xte3 = np.repeat(X_test, 3, axis=-1)
                    input_shape = (Xtr3.shape[1], Xtr3.shape[2], 3)
                else:
                    Xtr3, Xte3 = X_train, X_test
                    input_shape = X_train.shape[1:]

                y_train_cat = to_categorical(y_train, num_classes)
                y_test_cat = to_categorical(y_test, num_classes)

                data_aug = tf.keras.Sequential([
                    layers.RandomFlip("horizontal"),
                    layers.RandomRotation(0.05),
                    layers.RandomZoom(0.10),
                ]) if use_aug else None

                def augment_batch(x, y):
                    return (data_aug(x, training=True), y) if data_aug is not None else (x, y)

                train_ds = (tf.data.Dataset.from_tensor_slices((Xtr3, y_train_cat))
                            .shuffle(4096).batch(batch_size).map(augment_batch).prefetch(tf.data.AUTOTUNE))
                val_ds = (tf.data.Dataset.from_tensor_slices((Xte3, y_test_cat))
                          .batch(batch_size).prefetch(tf.data.AUTOTUNE))

                model, _base = build_transfer_model(input_shape, num_classes)
                model.compile(
                    optimizer=tf.keras.optimizers.Adam(float(lr)),
                    loss="categorical_crossentropy",
                    metrics=["accuracy", tf.keras.metrics.TopKCategoricalAccuracy(k=3, name="top3")],
                )

                cb = [
                    callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
                    callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6),
                ]
                hist = model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=cb, verbose=0)

                st.session_state["dl_model"] = model
                st.session_state["clf"] = None
                st.session_state["history"] = hist.history
                st.success("✅ Transfer Learning (MobileNetV2) entraîné !")

    if st.session_state["history"] is not None:
        h = st.session_state["history"]
        st.markdown("### 📈 Courbes")
        fig, ax = plt.subplots(figsize=(9, 4))
        if "loss" in h: ax.plot(h["loss"], label="train loss")
        if "val_loss" in h: ax.plot(h["val_loss"], label="val loss")
        ax.legend(); ax.set_title("Loss")
        st.pyplot(fig)

        fig, ax = plt.subplots(figsize=(9, 4))
        if "accuracy" in h: ax.plot(h["accuracy"], label="train acc")
        if "val_accuracy" in h: ax.plot(h["val_accuracy"], label="val acc")
        if "top3" in h: ax.plot(h["top3"], label="train top3")
        if "val_top3" in h: ax.plot(h["val_top3"], label="val top3")
        ax.legend(); ax.set_title("Accuracy / Top-3")
        st.pyplot(fig)

with tab_eval:
    st.subheader("🧪 Évaluation, erreurs typiques & export")

    has_ml = st.session_state["clf"] is not None
    has_dl = st.session_state["dl_model"] is not None
    if not (has_ml or has_dl):
        st.warning("Entraîne un modèle dans l'onglet **Train** d'abord.")
        st.stop()

    if has_ml:
        Xte = X_test.reshape(len(X_test), -1)
        y_pred = st.session_state["clf"].predict(Xte)
        model_label = "RandomForest"
    else:
        model = st.session_state["dl_model"]
        X_in = X_test
        if X_test.shape[-1] == 1 and model.input_shape[-1] == 3:
            X_in = np.repeat(X_test, 3, axis=-1)
        probs = model.predict(X_in, verbose=0)
        y_pred = np.argmax(probs, axis=1)
        model_label = "Deep Model"

    st.metric("Accuracy", f"{accuracy_score(y_test, y_pred)*100:.2f}%")
    st.text(classification_report(y_test, y_pred, target_names=class_names))

    cm = confusion_matrix(y_test, y_pred)
    c1, c2 = st.columns(2)
    with c1:
        st.pyplot(plot_confusion(cm, class_names, normalize=False, title=model_label))
    with c2:
        st.pyplot(plot_confusion(cm, class_names, normalize=True, title=model_label))

    st.markdown("### ❌ Exemples mal classés")
    wrongs = get_misclassified_images(X_test, y_test, y_pred, max_items=12)
    if not wrongs:
        st.success("Aucune erreur sur le test 🎉")
    else:
        cols = st.columns(6)
        for k, (idx, img, yt, yp) in enumerate(wrongs):
            col = cols[k % 6]
            cap = f"#{idx} | true={class_names[yt]} → pred={class_names[yp]}"
            if img.shape[-1] == 1:
                col.image(img.squeeze(-1), caption=cap, width=110)
            else:
                col.image(img, caption=cap, width=110)

    st.divider()
    st.subheader("🧩 Test interactif")
    idx = st.slider("Index image test", 0, int(len(X_test)-1), 0)
    img = X_test[idx]
    st.image(img.squeeze(-1) if img.shape[-1] == 1 else img,
             caption=f"true: {class_names[int(y_test[idx])]}", width=160)

    if st.button("🔍 Prédire cette image"):
        if has_ml:
            pred_img = st.session_state["clf"].predict(img.reshape(1, -1))[0]
            st.success(f"Prédit: **{class_names[int(pred_img)]}**")
        else:
            X_one = np.expand_dims(img, 0)
            if img.shape[-1] == 1 and model.input_shape[-1] == 3:
                X_one = np.repeat(X_one, 3, axis=-1)
            p = st.session_state["dl_model"].predict(X_one, verbose=0)[0]
            st.success(f"Prédit: **{class_names[int(np.argmax(p))]}** (proba={float(np.max(p)):.3f})")

    st.divider()
    st.subheader("💾 Export & Download")
    colA, colB = st.columns(2)

    with colA:
        if has_ml:
            buf = io.BytesIO()
            joblib.dump(st.session_state["clf"], buf)
            buf.seek(0)
            st.download_button("⬇️ Télécharger modèle ML (.pkl)", data=buf, file_name="model_rf.pkl",
                               mime="application/octet-stream")
        else:
            st.info("Modèle DL actif.")

    with colB:
        if has_dl:
            import tempfile
            with tempfile.TemporaryDirectory() as td:
                path = Path(td) / "model.keras"
                st.session_state["dl_model"].save(path)
                data = path.read_bytes()
            st.download_button("⬇️ Télécharger modèle DL (.keras)", data=data, file_name="model_dl.keras",
                               mime="application/octet-stream")
        else:
            st.info("Modèle ML actif.")
