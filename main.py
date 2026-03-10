"""
Parkinson's Detection from Spiral Drawings using Deep Features + ML

Dataset structure (relative to this script):

parkinsons/
├── Dataset/
│    ├── Healthy/
│    │    ├── Meander_Healthy/
│    │    ├── Spiral_Healthy/
│    │    └── Waves_Healthy/
│    └── Parkinson/
│         ├── Meander_Parkinson/
│         ├── Spiral_Parkinson/
│         └── Waves_Parkinson/
└── main.py

Dataset Path is used as:
    dataset_path = "Dataset"

Dataset Folder (Dataset/)
↓
Image Loading
↓
Image Preprocessing
↓
MobileNetV2 Feature Extraction
↓
Feature Vector Generation
↓
Train/Test Split
↓
Machine Learning Models
↓
Model Training
↓
Model Testing
↓
Accuracy Comparison
↓
Best Model Selection
"""

import os
import time
import warnings
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd

import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from sklearn.svm import SVC
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB

try:
    from xgboost import XGBClassifier

    XGBOOST_AVAILABLE = True
except Exception:
    XGBOOST_AVAILABLE = False

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# ==========================
# configuration
# ==========================

dataset_path = "Dataset"
IMG_SIZE = (224, 224)
RANDOM_STATE = 42
TEST_SIZE = 0.2
BATCH_SIZE = 32
N_JOBS = -1

# set True only if you want feature-level augmentation (slower)
USE_AUGMENTATION = False

# where to cache extracted deep features
FEATURES_FILE = "mobilenet_features.npz"


# ==========================
# dataset loading
# ==========================

def scan_dataset(root_dir: str) -> Tuple[List[str], List[int]]:
    # Healthy -> 0, Parkinson -> 1
    if not os.path.isdir(root_dir):
        raise FileNotFoundError(
            f"Dataset directory not found: {root_dir}\n"
            f"Run this script from the 'parkinsons' folder that contains '{root_dir}\\'."
        )

    valid_exts = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
    image_paths: List[str] = []
    labels: List[int] = []

    for dirpath, _, filenames in os.walk(root_dir):
        for fname in filenames:
            if not fname.lower().endswith(valid_exts):
                continue

            fpath = os.path.join(dirpath, fname)
            parts = os.path.normpath(fpath).split(os.sep)

            if "Healthy" in parts:
                label = 0
            elif "Parkinson" in parts:
                label = 1
            else:
                continue

            image_paths.append(fpath)
            labels.append(label)

    if not image_paths:
        raise ValueError(f"No images found under: {root_dir}")

    print(f"Total images: {len(image_paths)}")
    print(f"Healthy (0): {labels.count(0)}, Parkinson (1): {labels.count(1)}")
    return image_paths, labels


# ==========================
# image preprocessing
# ==========================

def load_and_preprocess(path: str) -> np.ndarray:
    # resize 224x224, normalize for MobileNetV2, handle corrupted images
    try:
        img = cv2.imread(path)
        if img is None:
            raise ValueError("cv2.imread returned None")

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, IMG_SIZE, interpolation=cv2.INTER_AREA)
        img = img.astype("float32")
        img = preprocess_input(img)  # [-1, 1]
        return img
    except Exception as e:
        print(f"Warning: skipping corrupted/unreadable image: {path} ({e})")
        return np.zeros((IMG_SIZE[0], IMG_SIZE[1], 3), dtype="float32")


def augment_image(img: np.ndarray) -> List[np.ndarray]:
    # simple geometric augmentation
    augmented = [img]

    augmented.append(cv2.flip(img, 1))

    h, w = img.shape[:2]
    center = (w // 2, h // 2)
    for angle in (-10, 10):
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        rot = cv2.warpAffine(
            img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
        )
        augmented.append(rot)

    return augmented


# ==========================
# feature extraction using MobileNetV2
# ==========================

def build_feature_extractor() -> tf.keras.Model:
    model = MobileNetV2(
        input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
        include_top=False,
        weights="imagenet",
        pooling="avg",
    )
    model.trainable = False
    return model


def extract_features(
    model: tf.keras.Model,
    paths: List[str],
    labels: List[int],
    batch_size: int,
    augment: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    X_chunks: List[np.ndarray] = []
    y_out: List[int] = []

    n = len(paths)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        batch_paths = paths[start:end]
        batch_labels = labels[start:end]

        batch_imgs: List[np.ndarray] = []
        batch_y: List[int] = []

        for p, lab in zip(batch_paths, batch_labels):
            img = load_and_preprocess(p)
            if augment:
                for aug_img in augment_image(img):
                    batch_imgs.append(aug_img)
                    batch_y.append(lab)
            else:
                batch_imgs.append(img)
                batch_y.append(lab)

        batch_arr = np.array(batch_imgs, dtype="float32")
        feats = model.predict(batch_arr, verbose=0)

        X_chunks.append(feats)
        y_out.extend(batch_y)

        print(f"Extracted features: {start}..{end - 1} / {n} (aug={augment})")

    X = np.vstack(X_chunks)
    y = np.array(y_out, dtype=int)
    print(f"Feature matrix: {X.shape}, Labels: {y.shape}")
    return X, y


# ==========================
# train test split
# ==========================

def make_split(paths: List[str], labels: List[int]) -> Dict[str, List]:
    X_train_paths, X_test_paths, y_train, y_test = train_test_split(
        paths,
        labels,
        test_size=TEST_SIZE,
        stratify=labels,
        random_state=RANDOM_STATE,
    )
    print(f"Train images: {len(X_train_paths)}, Test images: {len(X_test_paths)}")
    return {
        "train_paths": X_train_paths,
        "test_paths": X_test_paths,
        "y_train": y_train,
        "y_test": y_test,
    }


# ==========================
# model training
# ==========================

def get_models() -> Dict[str, object]:
    models: Dict[str, object] = {
        "SVM": SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE),
        "RandomForest": RandomForestClassifier(
            n_estimators=200, random_state=RANDOM_STATE, n_jobs=N_JOBS
        ),
        "LogisticRegression": LogisticRegression(
            max_iter=2000, random_state=RANDOM_STATE
        ),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "DecisionTree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "GradientBoosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
        "AdaBoost": AdaBoostClassifier(random_state=RANDOM_STATE),
        "ExtraTrees": ExtraTreesClassifier(
            n_estimators=200, random_state=RANDOM_STATE, n_jobs=N_JOBS
        ),
        "NaiveBayes": GaussianNB(),
    }

    if XGBOOST_AVAILABLE:
        models["XGBoost"] = XGBClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=N_JOBS,
        )
    else:
        print("XGBoost not available (skipping). Install with: pip install xgboost")

    return models


def tune_svm(X_train: np.ndarray, y_train: np.ndarray):
    param_grid = {
        # lighter grid to speed up tuning
        "C": [0.1, 1],
        "gamma": ["scale"],
        "kernel": ["rbf"],
    }
    svm = SVC(probability=True, random_state=RANDOM_STATE)
    grid = GridSearchCV(
        svm, param_grid, cv=2, scoring="accuracy", n_jobs=N_JOBS, verbose=1
    )
    grid.fit(X_train, y_train)
    print(f"SVM best params: {grid.best_params_}")
    return grid.best_estimator_


def tune_rf(X_train: np.ndarray, y_train: np.ndarray):
    param_dist = {
        # lighter search space to reduce total fits
        "n_estimators": [100, 200],
        "max_depth": [None, 10],
        "min_samples_split": [2, 5],
        "min_samples_leaf": [1, 2],
    }
    rf = RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=N_JOBS)
    search = RandomizedSearchCV(
        rf,
        param_distributions=param_dist,
        n_iter=5,
        cv=2,
        scoring="accuracy",
        n_jobs=N_JOBS,
        random_state=RANDOM_STATE,
        verbose=1,
    )
    search.fit(X_train, y_train)
    print(f"RandomForest best params: {search.best_params_}")
    return search.best_estimator_


def tune_gb(X_train: np.ndarray, y_train: np.ndarray):
    param_grid = {
        # smaller grid for faster tuning
        "n_estimators": [100],
        "learning_rate": [0.05, 0.1],
        "max_depth": [3, 4],
    }
    gb = GradientBoostingClassifier(random_state=RANDOM_STATE)
    grid = GridSearchCV(
        gb, param_grid, cv=2, scoring="accuracy", n_jobs=N_JOBS, verbose=1
    )
    grid.fit(X_train, y_train)
    print(f"GradientBoosting best params: {grid.best_params_}")
    return grid.best_estimator_


# ==========================
# model evaluation
# ==========================

def evaluate(name: str, model, X_train, y_train, X_test, y_test) -> Dict[str, float]:
    print("\n" + "=" * 70)
    print(f"Model: {name}")
    print("=" * 70)

    t0 = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - t0

    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    train_acc = accuracy_score(y_train, y_train_pred)
    test_acc = accuracy_score(y_test, y_test_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_test_pred, average="binary", zero_division=0
    )
    cm = confusion_matrix(y_test, y_test_pred)

    print(f"Training Accuracy: {train_acc:.4f}")
    print(f"Test Accuracy:     {test_acc:.4f}")
    print(f"Precision:         {precision:.4f}")
    print(f"Recall:            {recall:.4f}")
    print(f"F1 Score:          {f1:.4f}")
    print(f"Train Time (s):    {train_time:.2f}")

    print("\nConfusion Matrix (rows=true, cols=pred):")
    print(cm)

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            y_test_pred,
            target_names=["Healthy (0)", "Parkinson (1)"],
            zero_division=0,
        )
    )

    return {
        "Model": name,
        "Train_Accuracy": train_acc,
        "Test_Accuracy": test_acc,
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1,
        "Train_Time_sec": train_time,
    }


# ==========================
# model comparison
# ==========================

def print_comparison(results: List[Dict[str, float]]):
    df = pd.DataFrame(results).sort_values(by="Test_Accuracy", ascending=False)
    print("\n" + "#" * 70)
    print("MODEL COMPARISON (sorted by Test Accuracy)")
    print("#" * 70)
    # only show requested columns in a clean table
    cols = ["Model", "Train_Accuracy", "Test_Accuracy", "Precision", "Recall", "F1_Score"]
    print("Model Name | Train Accuracy | Test Accuracy | Precision | Recall | F1 Score")
    print("-" * 70)
    for _, row in df[cols].iterrows():
        print(
            f"{row['Model']:20s} | "
            f"{row['Train_Accuracy']:.4f} | "
            f"{row['Test_Accuracy']:.4f} | "
            f"{row['Precision']:.4f} | "
            f"{row['Recall']:.4f} | "
            f"{row['F1_Score']:.4f}"
        )

    best = df.iloc[0].to_dict()
    print("\nBest performing model:")
    print(best)


# ==========================
# main pipeline
# ==========================

def main():
    print("Starting Parkinson's ML pipeline...")
    print(f"Working directory: {os.getcwd()}")
    print(f"Dataset path: {os.path.abspath(dataset_path)}")

    # dataset loading
    paths, labels = scan_dataset(dataset_path)

    # train test split
    split = make_split(paths, labels)
    train_paths = split["train_paths"]
    test_paths = split["test_paths"]
    y_train = split["y_train"]
    y_test = split["y_test"]

    # feature dataset creation (with caching)
    if os.path.exists(FEATURES_FILE):
        print(f"\nLoading cached features from '{FEATURES_FILE}'...")
        data = np.load(FEATURES_FILE)
        X_train = data["X_train"]
        X_test = data["X_test"]
        y_train = data["y_train"]
        y_test = data["y_test"]
        print(f"Loaded cached features: X_train {X_train.shape}, X_test {X_test.shape}")
    else:
        # feature extraction using MobileNetV2
        extractor = build_feature_extractor()

        print("\nExtracting TRAIN features...")
        X_train, y_train = extract_features(
            extractor,
            train_paths,
            y_train,
            batch_size=BATCH_SIZE,
            augment=USE_AUGMENTATION,
        )
        print("\nExtracting TEST features...")
        X_test, y_test = extract_features(
            extractor, test_paths, y_test, batch_size=BATCH_SIZE, augment=False
        )

        # save to .npz for future fast runs
        np.savez(
            FEATURES_FILE,
            X_train=X_train,
            X_test=X_test,
            y_train=y_train,
            y_test=y_test,
        )
        print(f"Saved extracted features to '{FEATURES_FILE}'.")

    # scaling (always done fresh)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # model training
    models = get_models()

    print("\nHyperparameter tuning: SVM...")
    models["SVM_Tuned"] = tune_svm(X_train, y_train)

    print("\nHyperparameter tuning: RandomForest...")
    models["RandomForest_Tuned"] = tune_rf(X_train, y_train)

    print("\nHyperparameter tuning: GradientBoosting...")
    models["GradientBoosting_Tuned"] = tune_gb(X_train, y_train)

    # model evaluation
    results: List[Dict[str, float]] = []
    for name, model in models.items():
        results.append(evaluate(name, model, X_train, y_train, X_test, y_test))

    # model comparison
    print_comparison(results)


if __name__ == "__main__":
    main()
