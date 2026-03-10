# Parkinson's Detection from Spiral Drawings

This project detects Parkinson’s disease from **spiral / meander / wave drawing images** using:

* **MobileNetV2** (pretrained on ImageNet) as a deep feature extractor
* Multiple **classical ML classifiers**
* Automatic **model comparison** and **best model selection**

Classifiers used:

* SVM
* Random Forest
* Logistic Regression
* KNN
* Decision Tree
* Gradient Boosting
* AdaBoost
* Extra Trees
* Naive Bayes
* XGBoost

---

# 1. Project Structure

Expected folder layout:

```text
parkinsons/
├── Dataset/
│   ├── Healthy/
│   │   ├── Meander_Healthy/
│   │   ├── Spiral_Healthy/
│   │   └── Waves_Healthy/
│   │
│   └── Parkinson/
│       ├── Meander_Parkinson/
│       ├── Spiral_Parkinson/
│       ├── Waves_Parkinson/
│
├── main.py
└── tf_test.py   (optional TensorFlow test)
```

Labels used:

```text
Healthy/...   → 0
Parkinson/... → 1
```

Supported image formats:

```text
PNG / JPG / BMP / TIFF
```

---

# 2. Environment Setup (Anaconda)

Create and activate the environment:

```bash
conda create -n parkinsons-ml python=3.10
conda activate parkinsons-ml
```

Install required packages:

```bash
pip install "numpy<2" "tensorflow==2.16.1"
pip install scikit-learn opencv-python pillow pandas matplotlib xgboost
```

Optional: verify TensorFlow works

```bash
cd path/to/parkinsons
python tf_test.py
```

You should see TensorFlow logs without errors.

---

# 3. Running the Pipeline

Always run inside the **parkinsons folder** with the environment activated.

```bash
conda activate parkinsons-ml
cd path/to/parkinsons
```

---

# 3.1 First Full Run (Feature Extraction)

```bash
python main.py
```

During the first run the script will:

* Scan the dataset in `Dataset/`
* Assign labels (Healthy=0, Parkinson=1)
* Perform **train/test split (stratified)**

Image preprocessing:

* Resize images to **224 × 224**
* Normalize pixel values
* Apply MobileNetV2 preprocessing
* Handle corrupted images safely

Feature extraction:

* MobileNetV2 with `include_top=False`
* `pooling="avg"`
* Pretrained **ImageNet weights (frozen)**

Features are cached into:

```text
mobilenet_features.npz
```

Saved arrays:

```text
X_train
X_test
y_train
y_test
```

Features are then scaled using:

```text
StandardScaler
```

---

# 4. Model Training

The following models are trained:

* SVM
* Random Forest
* Logistic Regression
* KNN
* Decision Tree
* Gradient Boosting
* AdaBoost
* Extra Trees
* Naive Bayes
* XGBoost

Hyperparameter tuning is performed for:

```text
SVM
Random Forest
Gradient Boosting
```

using:

```text
GridSearchCV / RandomizedSearchCV
```

---

# 5. Evaluation Metrics

For each model the script prints:

* Training Accuracy
* Test Accuracy
* Precision
* Recall
* F1 Score
* Confusion Matrix
* Classification Report

At the end a **comparison table** is printed:

```text
Model Name | Train Accuracy | Test Accuracy | Precision | Recall | F1 Score
```

The **best performing model** is automatically identified.

---

# 6. Faster Re-runs Using Cached Features

After the first run, features are stored in:

```text
mobilenet_features.npz
```

Future runs skip feature extraction:

```bash
conda activate parkinsons-ml
cd path/to/parkinsons
python main.py
```

The script will:

* Load cached `X_train, X_test, y_train, y_test`
* Scale features
* Train and evaluate all classifiers again

This makes execution **much faster**.

---

# 7. Recomputing Features After Dataset Changes

If the dataset is modified, delete the cached features.

Windows:

```bash
del mobilenet_features.npz
```

Linux / macOS:

```bash
rm mobilenet_features.npz
```

Then run again:

```bash
python main.py
```

The script will:

* Re-extract features from the dataset
* Overwrite `mobilenet_features.npz`
* Retrain and evaluate all models
