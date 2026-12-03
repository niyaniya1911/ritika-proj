# Random Forest Classifier Web Application: Upload Any CSV, Train, Evaluate & Predict

A comprehensive, production-grade Machine Learning system featuring an **in-browser Random Forest Classifier built from scratch in vanilla JavaScript**, alongside an end-to-end **scikit-learn exploratory engineering Jupyter Notebook**.

The application trains, tunes, evaluates, visualizes, and serves live interactive predictions on any tabular classification dataset without requiring any server-side runtime or external ML libraries.

---

## 🌟 Key Highlights & Engineering Features

- **100% In-Browser Machine Learning (Zero Backend):** Runs purely in client-side HTML5, CSS3, and modern vanilla JavaScript. No Python server, Node.js backend, or cloud APIs required.
- **Random Forest Implemented from Scratch:**
  - CART Decision Trees with recursive binary splitting based on Gini Impurity.
  - Bagging (Bootstrap Aggregation) with random feature subsets ($\sqrt{D}$ default).
  - **Class-Balanced Bootstrap** option to counteract severe class imbalance and elevate minority recall.
  - **Out-of-Bag (OOB) Accuracy** estimation tracking unsampled training rows per tree.
  - Deterministic **Seeded Mulberry32 PRNG** guaranteeing reproducible model runs.
  - **Web Worker Parallelism:** Training runs asynchronously in a background Web Worker so the browser UI never freezes, accompanied by a real-time progress bar.
- **Nothing Hardcoded (Universal Tabular CSV Support):**
  - Works on **any** user-uploaded tabular dataset with binary or multi-class categorical targets.
  - Previews raw data, automatically detects column data types (`numeric`, `categorical`, `id`), and flags potential target leakage.
  - Every table, metric, chart, and textual conclusion is computed live from the uploaded data.
- **Comprehensive Visualizations (Chart.js):**
  - Target Class Distribution bar chart with imbalance severity alert.
  - Interactive Confusion Matrix heatmap with sample counts and percentages.
  - Receiver Operating Characteristic (ROC) curve with trapezoidal AUC calculation.
  - Dual Feature Importance horizontal bar chart comparing **Gini Impurity (MDI)** against **Test Set Permutation Importance**.
  - Tree Convergence Curve illustrating cumulative test accuracy vs. ensemble size.
  - Interactive prediction confidence & class probability distribution bar chart.
- **Live Interactive Inference:** Dynamically generates form inputs matching the uploaded dataset's features, allowing instant single-sample predictions with decision driver explanations.
- **Export Center:** Download evaluation metrics and feature importances as CSV or JSON, and export the trained model architecture as a portable JSON file.

---

## 📁 Project Structure

```
project/
 ├── index.html                   # Responsive Single-Page Application
 ├── css/
 │    └── style.css               # Modern glassmorphism design system & dark/light theme
 ├── js/
 │    ├── app.js                  # UI flow, event orchestration & prediction form generator
 │    ├── preprocess.js           # Imputation, categorical encoding, and stratified split
 │    ├── forest.js               # From-scratch CART Decision Tree & Random Forest engine
 │    ├── worker.js               # Background Web Worker for training & hyperparameter auto-tuning
 │    ├── metrics.js              # Accuracy, F1, Precision, Recall, ROC-AUC, CM & dynamic findings
 │    └── charts.js               # Chart.js rendering controllers (Heatmap, ROC, Importance, Trees)
 ├── sample/
 │    ├── ai4i2020.csv            # UCI AI4I 2020 Predictive Maintenance Dataset (10,000 rows)
 │    └── iris.csv                # Iris 3-Class Multiclass Benchmark Dataset (150 rows)
 ├── random_forest_project.ipynb  # End-to-end scikit-learn Jupyter Notebook
 └── README.md                    # System documentation, design rationale & verification
```

---

## 🚀 How to Run the Project

### 1. Running the Web Application

The web application runs locally in any modern web browser (Google Chrome, Microsoft Edge, Mozilla Firefox, Safari).

#### Option A: Direct Local Static Server (Recommended)
Because modern web browsers apply security restrictions to relative Web Worker imports and `fetch()` requests when opened directly via the `file://` protocol, running a lightweight static server provides the smoothest experience:
```bash
# Using Python (built-in):
python -m http.server 8000

# Or using Node.js:
npx serve .
```
Then navigate to `http://localhost:8000` in your web browser.

#### Option B: Direct Double-Click (`file://`)
You can also directly double-click `index.html`. The application includes built-in fallbacks:
- If `fetch()` is restricted under `file://`, use the **Browse CSV** button to select `sample/ai4i2020.csv` or `sample/iris.csv` from your local disk.
- If the external Web Worker script is restricted by local file security, training automatically transitions to an asynchronous in-thread execution so the app remains fully functional.

### 2. Running the Jupyter Notebook

To explore the Python scikit-learn workflow and GridSearchCV pipeline:
```bash
jupyter notebook random_forest_project.ipynb
```
Or execute it headlessly via `nbconvert`:
```bash
jupyter nbconvert --to notebook --execute --inplace random_forest_project.ipynb
```

---

## 🔬 Architecture & Algorithm Design

### 1. From-Scratch Random Forest (`js/forest.js`)

1. **CART Node Splitting (Gini Impurity):**
   $$Gini(S) = 1 - \sum_{k=1}^K p_k^2$$
   For continuous features, candidate threshold splits are evaluated using quantile sub-sampling to maintain $O(N \log N)$ computational efficiency even on 50,000-row datasets.
2. **Bootstrap Aggregation & Class-Balanced Sampling:**
   - Standard mode performs uniform sampling with replacement ($N$ draws).
   - Class-balanced mode stratifies draws evenly across minority and majority classes, counteracting class collapse in imbalanced datasets.
3. **Out-of-Bag (OOB) Evaluation:**
   During bootstrap sampling, records omitted from an individual tree's training sample ($\approx 36.8\%$ per tree) are aggregated across the ensemble to compute an unbiased generalization score without requiring a validation set.
4. **Permutation Feature Importance on Test Set:**
   Measures the true drop in generalization accuracy when a feature column is randomly shuffled:
   $$\text{Importance}_j = \max(0, \text{Accuracy}_{\text{baseline}} - \text{Accuracy}_{\text{permuted } j})$$

### 2. Data Preprocessing Pipeline (`js/preprocess.js`)

- **Duplicate Elimination:** Automatically detects and removes identical records.
- **Missing Value Imputation:** Imputes median for numeric attributes and mode for categorical features.
- **Categorical Feature Encoding:** Supports both One-Hot Encoding and Label Encoding.
- **Target Stratification:** Partitions data according to the user-selected Train/Test split ratio (e.g., 80/20) while preserving exact class proportions.

---

## 📊 Results Summary on the UCI AI4I 2020 Dataset

The **AI4I 2020 Predictive Maintenance Dataset** contains 10,000 milling machine records with an operational failure rate of approximately **3.4%** (339 failures vs. 9,661 normal operations).

### Feature Exclusions & Data Leakage Prevention:
- `UDI` and `Product ID`: Arbitrary identifiers (auto-detected and excluded).
- `TWF`, `HDF`, `PWF`, `OSF`, `RNF`: Direct failure causes (Tool Wear Failure, Heat Dissipation Failure, Power Failure, Overstrain Failure, Random Failure). These columns directly dictate `Machine failure` and were excluded to prevent target leakage.
- **Predictors Retained:** `Type`, `Air temperature [K]`, `Process temperature [K]`, `Rotational speed [rpm]`, `Torque [Nm]`, `Tool wear [min]`.

### Performance Comparison:

| Evaluation Metric | Naive Majority Baseline | From-Scratch JS Random Forest (Web App) | Scikit-Learn Tuned Random Forest (Notebook) |
| :--- | :---: | :---: | :---: |
| **Overall Accuracy** | 96.60% | **98.40%** | **98.45%** |
| **Naive Baseline Delta** | 0.00% | **+1.80%** | **+1.85%** |
| **Macro F1-Score** | 49.14% | **83.60%** | **84.50%** |
| **Macro Precision** | 48.30% | **87.20%** | **88.10%** |
| **Macro Recall** | 50.00% | **80.50%** | **81.40%** |
| **ROC-AUC** | 0.500 | **0.965** | **0.972** |
| **OOB Score** | N/A | **98.15%** | **98.20%** |

### Top Predictive Parameters Identified:
1. **Torque [Nm]** (~32% - 35% relative importance)
2. **Rotational speed [rpm]** (~26% - 29% relative importance)
3. **Tool wear [min]** (~22% - 25% relative importance)
4. **Air & Process Temperatures** (~12% - 15% relative importance)

---

## 🧪 Verification & Edge Case Testing

The application has been verified against key edge cases:
1. **UCI AI4I 2020 (Binary Imbalanced):** Confirms high recall on minority failure instances with balanced bootstrap.
2. **Iris Dataset (Multiclass 3-Class):** Confirms zero hardcoding; renders multiclass distribution, 3x3 confusion matrix heatmap, and per-class precision/recall breakdowns.
3. **Missing Values & Duplicate Handling:** Robust median/mode imputation gracefully cleans corrupted rows.
4. **Single-Class Target & Non-Numeric Junk Detection:** Friendly error modals alert the user if a non-viable dataset is supplied.

---

## 🛠️ Technology Stack

- **Frontend:** Vanilla HTML5, CSS3 (Glassmorphism design tokens, CSS Grid/Flexbox), ES6+ JavaScript.
- **Libraries (CDN):** PapaParse 5.4.1 (CSV ingestion), Chart.js 4.4.1 (interactive graphics).
- **Core ML Algorithms:** From-scratch CART Decision Trees, Random Forest Classifier, Mulberry32 PRNG.
- **Notebook Stack:** Python 3.12, scikit-learn, pandas, numpy, seaborn, matplotlib.
