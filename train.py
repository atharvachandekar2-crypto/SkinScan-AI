"""Train a MobileNetV2 classifier on HAM10000 with lesion-level data splitting."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.utils.class_weight import compute_class_weight
import tensorflow as tf

from predict import BASE_DIR, CLASS_NAMES, IMG_SIZE, MODEL_PATH

RANDOM_SEED = 42
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train SkinScan AI (MobileNetV2) on the HAM10000 dataset."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=BASE_DIR / "data",
        help="Directory containing HAM10000_metadata.csv and image folders.",
    )
    parser.add_argument(
        "--output-model",
        type=Path,
        default=MODEL_PATH,
        help="Output path for the trained .keras model.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=15,
        help="Epochs for training the classification head.",
    )
    parser.add_argument(
        "--fine-tune-epochs",
        type=int,
        default=5,
        help="Additional epochs for fine-tuning top MobileNetV2 layers (0 to skip).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Training batch size.",
    )
    return parser.parse_args()


def load_ham10000_dataframe(data_dir: Path) -> pd.DataFrame:
    """Load HAM10000 metadata and match each image_id to its file path."""
    metadata_path = data_dir / "HAM10000_metadata.csv"
    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"Metadata file not found at '{metadata_path}'.\n"
            "Please download the HAM10000 dataset and place 'HAM10000_metadata.csv' "
            f"and the image folders inside '{data_dir}'."
        )

    image_paths = {
        path.stem: str(path)
        for path in data_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    }
    if not image_paths:
        raise FileNotFoundError(
            f"No image files (.jpg/.jpeg/.png) found under '{data_dir}'.\n"
            "Please extract HAM10000_images_part_1 and HAM10000_images_part_2 "
            f"inside '{data_dir}'."
        )

    df = pd.read_csv(metadata_path)
    required_cols = {"lesion_id", "image_id", "dx"}
    if not required_cols.issubset(df.columns):
        raise ValueError(
            f"Expected columns {required_cols} in {metadata_path}, found {set(df.columns)}."
        )

    df["dx_upper"] = df["dx"].astype(str).str.strip().str.upper()
    df = df[df["dx_upper"].isin(CLASS_NAMES)].copy()
    df["image_path"] = df["image_id"].map(image_paths)
    df = df.dropna(subset=["image_path"]).reset_index(drop=True)

    if df.empty:
        raise ValueError(
            "None of the image_ids in HAM10000_metadata.csv matched files in "
            f"'{data_dir}'."
        )

    label_to_idx = {name: idx for idx, name in enumerate(CLASS_NAMES)}
    df["label"] = df["dx_upper"].map(label_to_idx)
    return df


def split_by_lesion(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split dataset into train (64%), val (16%), and test (20%) grouped by lesion_id.
    Grouping ensures multiple photos of the same skin lesion never cross splits.
    """
    outer_splitter = StratifiedGroupKFold(
        n_splits=5, shuffle=True, random_state=RANDOM_SEED
    )
    train_val_idx, test_idx = next(
        outer_splitter.split(df, df["label"], groups=df["lesion_id"])
    )
    train_val_df = df.iloc[train_val_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    inner_splitter = StratifiedGroupKFold(
        n_splits=5, shuffle=True, random_state=RANDOM_SEED
    )
    train_idx, val_idx = next(
        inner_splitter.split(
            train_val_df, train_val_df["label"], groups=train_val_df["lesion_id"]
        )
    )
    train_df = train_val_df.iloc[train_idx].reset_index(drop=True)
    val_df = train_val_df.iloc[val_idx].reset_index(drop=True)

    # Sanity check against lesion-level data leakage
    train_lesions = set(train_df["lesion_id"])
    val_lesions = set(val_df["lesion_id"])
    test_lesions = set(test_df["lesion_id"])
    assert train_lesions.isdisjoint(val_lesions), "Leakage between train and val!"
    assert train_lesions.isdisjoint(test_lesions), "Leakage between train and test!"
    assert val_lesions.isdisjoint(test_lesions), "Leakage between val and test!"

    return train_df, val_df, test_df


def build_dataset(
    df: pd.DataFrame, batch_size: int, training: bool
) -> tf.data.Dataset:
    """Create a tf.data.Dataset that loads, augments (if training), and preprocesses images."""
    augmenter = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal_and_vertical"),
            tf.keras.layers.RandomRotation(0.15),
            tf.keras.layers.RandomZoom(0.1),
        ],
        name="augmentation",
    )

    def load_and_resize(path: tf.Tensor, label: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        raw = tf.io.read_file(path)
        image = tf.io.decode_image(raw, channels=3, expand_animations=False)
        image = tf.image.resize(image, IMG_SIZE)
        image = tf.cast(image, tf.float32)
        return image, label

    ds = tf.data.Dataset.from_tensor_slices(
        (df["image_path"].values, df["label"].values)
    )
    if training:
        ds = ds.shuffle(buffer_size=len(df), seed=RANDOM_SEED)

    ds = ds.map(load_and_resize, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size)

    if training:
        ds = ds.map(
            lambda x, y: (augmenter(x, training=True), y),
            num_parallel_calls=tf.data.AUTOTUNE,
        )

    ds = ds.map(
        lambda x, y: (tf.keras.applications.mobilenet_v2.preprocess_input(x), y),
        num_parallel_calls=tf.data.AUTOTUNE,
    )
    return ds.prefetch(tf.data.AUTOTUNE)


def build_model(num_classes: int) -> tuple[tf.keras.Model, tf.keras.Model]:
    """Build a MobileNetV2 transfer-learning classifier."""
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(*IMG_SIZE, 3),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    inputs = tf.keras.Input(shape=(*IMG_SIZE, 3))
    x = base_model(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs, name="skinscan_mobilenetv2")
    return model, base_model


def main() -> None:
    tf.keras.utils.set_random_seed(RANDOM_SEED)
    args = parse_args()

    try:
        df = load_ham10000_dataframe(args.data_dir)
    except (FileNotFoundError, ValueError) as exc:
        print(f"\n[Setup Required] {exc}")
        raise SystemExit(1) from exc

    train_df, val_df, test_df = split_by_lesion(df)
    print(f"Loaded {len(df)} images across {df['lesion_id'].nunique()} unique lesions.")
    print(
        f"Train: {len(train_df)} images ({train_df['lesion_id'].nunique()} lesions) | "
        f"Val: {len(val_df)} images ({val_df['lesion_id'].nunique()} lesions) | "
        f"Test: {len(test_df)} images ({test_df['lesion_id'].nunique()} lesions)"
    )

    class_weights_arr = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(len(CLASS_NAMES)),
        y=train_df["label"].values,
    )
    class_weights = {idx: float(w) for idx, w in enumerate(class_weights_arr)}

    train_ds = build_dataset(train_df, args.batch_size, training=True)
    val_ds = build_dataset(val_df, args.batch_size, training=False)
    test_ds = build_dataset(test_df, args.batch_size, training=False)

    args.output_model.parent.mkdir(parents=True, exist_ok=True)
    model, base_model = build_model(num_classes=len(CLASS_NAMES))

    def make_callbacks(checkpoint_path: Path) -> list[tf.keras.callbacks.Callback]:
        return [
            tf.keras.callbacks.ModelCheckpoint(
                filepath=str(checkpoint_path),
                monitor="val_loss",
                save_best_only=True,
                verbose=1,
            ),
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=4,
                restore_best_weights=True,
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,
                patience=2,
                min_lr=1e-6,
            ),
        ]

    print("\nStage 1: Training classification head (MobileNetV2 backbone frozen)...")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    history1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        class_weight=class_weights,
        callbacks=make_callbacks(args.output_model),
    )
    best_val_loss = min(history1.history["val_loss"])

    if args.fine_tune_epochs > 0:
        print("\nStage 2: Fine-tuning top MobileNetV2 layers...")
        base_model.trainable = True
        for layer in base_model.layers[:-30]:
            layer.trainable = False
        # Keep BatchNormalization layers frozen during fine-tuning for stability.
        for layer in base_model.layers[-30:]:
            if isinstance(layer, tf.keras.layers.BatchNormalization):
                layer.trainable = False

        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        stage2_path = args.output_model.with_name(f"{args.output_model.stem}_ft.keras")
        history2 = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=args.fine_tune_epochs,
            class_weight=class_weights,
            callbacks=make_callbacks(stage2_path),
        )
        if stage2_path.is_file():
            if min(history2.history["val_loss"]) < best_val_loss:
                stage2_path.replace(args.output_model)
            else:
                stage2_path.unlink()

    best_model = tf.keras.models.load_model(args.output_model)
    test_loss, test_acc = best_model.evaluate(test_ds, verbose=0)
    print(f"\nHeld-out lesion-level test accuracy: {test_acc:.4f} (loss: {test_loss:.4f})")

    y_prob = best_model.predict(test_ds, verbose=0)
    y_pred = np.argmax(y_prob, axis=1)
    y_true = test_df["label"].values
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES, digits=3))
    print(f"Saved best model to '{args.output_model}'.")


if __name__ == "__main__":
    main()
