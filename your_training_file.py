import os
import json
import warnings
warnings.filterwarnings("ignore")
#python -m streamlit run app.py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from heapq import heappush, heappop

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, classification_report, roc_curve, auc
)
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_class_weight

import joblib

# Optional packages
try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except Exception:
    XGBOOST_AVAILABLE = False

try:
    import shap
    SHAP_AVAILABLE = True
except Exception:
    SHAP_AVAILABLE = False

try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Dense, Dropout, Conv1D, MaxPooling1D, GlobalMaxPooling1D, BatchNormalization, Input
    from tensorflow.keras.callbacks import EarlyStopping
    TF_AVAILABLE = True
except Exception:
    TF_AVAILABLE = False

# =============================
# CONFIG
# =============================
CSV_PATH = r"C:\Users\rjpiy\Downloads\Student Depression Dataset.csv"   # change if needed
OUTPUT_DIR = r"C:\Users\rjpiy\OneDrive\Desktop\depression"
RANDOM_STATE = 42
TEST_SIZE = 0.2

ASTAR_MAX_FEATURES = 6
ASTAR_MAX_EXPANSIONS = 40
PSO_PARTICLES = 3
PSO_ITERS = 2
CV_FOLDS = 2

os.makedirs(OUTPUT_DIR, exist_ok=True)
sns.set_theme(style="whitegrid")

# =============================
# LOAD DATA
# =============================
df = pd.read_csv(CSV_PATH)
df.columns = [c.strip() for c in df.columns]
df = df.drop_duplicates().reset_index(drop=True)

print("Shape:", df.shape)
print("Columns:", df.columns.tolist())
print(df.head())

# =============================
# TARGET DETECTION + ENCODING
# =============================
def detect_target_column(df):
    candidates = ["depression", "target", "label", "is_depressed", "depressed", "mental_health", "depression_status", "status"]
    lower_map = {c.lower().replace(" ", "_"): c for c in df.columns}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    return df.columns[-1]

def encode_target(y):
    if y.dtype == "O" or str(y.dtype).startswith("category"):
        s = y.astype(str).str.strip().str.lower()
        mapping = {
            "yes": 1, "y": 1, "true": 1, "1": 1, "depressed": 1, "positive": 1, "present": 1,
            "no": 0, "n": 0, "false": 0, "0": 0, "not depressed": 0, "negative": 0, "absent": 0
        }
        mapped = s.map(mapping)
        if mapped.isna().any():
            uniq = s.dropna().unique()
            if len(uniq) == 2:
                codes, uniques = pd.factorize(s)
                print("Target labels factorized:", list(uniques))
                return pd.Series(codes, index=y.index)
            raise ValueError("Target column is not binary. This script is for binary prediction.")
        return mapped.astype(int)
    vals = sorted(pd.unique(y.dropna()))
    if len(vals) <= 2:
        if set(vals) == {0, 1}:
            return y.astype(int)
        codes, uniques = pd.factorize(y)
        print("Target labels factorized:", list(uniques))
        return pd.Series(codes, index=y.index)
    raise ValueError("Target column is not binary. This script is for binary prediction.")

target_col = detect_target_column(df)
print("Target column:", target_col)

y = encode_target(df[target_col])
X = df.drop(columns=[target_col])

# Force object columns that look numeric to stay usable later
for col in X.columns:
    if X[col].dtype == "O":
        X[col] = X[col].astype(str)

# =============================
# EDA GRAPHS
# =============================
plt.figure(figsize=(6,4))
ax = sns.countplot(x=y)
plt.title("Target Distribution")
plt.xlabel("Class (0/1)")
plt.ylabel("Count")
for p in ax.patches:
    ax.annotate(f"{int(p.get_height())}", (p.get_x() + 0.25, p.get_height() + 1))
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "target_distribution.png"), dpi=200)
plt.show()

missing = X.isnull().sum().sort_values(ascending=False)
missing = missing[missing > 0]
if len(missing) > 0:
    plt.figure(figsize=(10,5))
    missing.plot(kind="bar")
    plt.title("Missing Values per Feature")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "missing_values.png"), dpi=200)
    plt.show()

num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
if len(num_cols) >= 2:
    plt.figure(figsize=(10,8))
    corr_df = X[num_cols].copy()
    corr_df[target_col] = y
    sns.heatmap(corr_df.corr(numeric_only=True), cmap="coolwarm", linewidths=0.5)
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "correlation_heatmap.png"), dpi=200)
    plt.show()

# =============================
# TRAIN/TEST SPLIT
# =============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
)

# =============================
# PREPROCESSOR
# =============================
def build_preprocessor(X_df):
    numeric_features = X_df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = X_df.select_dtypes(exclude=[np.number]).columns.tolist()

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features)
        ],
        remainder="drop"
    )

# =============================
# FEATURE SELECTION FITNESS
# =============================
def evaluate_subset_cv(X_train, y_train, subset):
    subset = list(subset)
    if len(subset) == 0:
        return 0.0

    estimator = RandomForestClassifier(
        n_estimators=80,
        random_state=RANDOM_STATE,
        class_weight="balanced"
    )

    pipe = Pipeline(steps=[
        ("preprocessor", build_preprocessor(X_train[subset])),
        ("model", estimator)
    ])

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_val_score(pipe, X_train[subset], y_train, cv=cv, scoring="accuracy", n_jobs=-1)
    return float(np.mean(scores))

# =============================
# A* FEATURE SELECTION
# =============================
def astar_feature_selection(X_train, y_train, max_features=ASTAR_MAX_FEATURES, max_expansions=ASTAR_MAX_EXPANSIONS, penalty=0.01):
    features = list(X_train.columns)
    n_total = len(features)
    max_features = min(max_features, n_total)

    heap = []
    visited = set()

    for f in features:
        subset = (f,)
        score = evaluate_subset_cv(X_train, y_train, subset)
        priority = score - penalty * (len(subset) / max(1, n_total))
        heappush(heap, (-priority, subset, score))
        visited.add(subset)

    best_subset = None
    best_score = -1.0
    expansions = 0

    while heap and expansions < max_expansions:
        _, subset, score = heappop(heap)

        if score > best_score:
            best_score = score
            best_subset = subset

        if len(subset) >= max_features:
            continue

        for f in features:
            if f in subset:
                continue
            new_subset = tuple(sorted(subset + (f,)))
            if new_subset in visited:
                continue
            visited.add(new_subset)

            new_score = evaluate_subset_cv(X_train, y_train, new_subset)
            priority = new_score - penalty * (len(new_subset) / max(1, n_total))
            heappush(heap, (-priority, new_subset, new_score))
            expansions += 1
            if expansions >= max_expansions:
                break

    if best_subset is None:
        best_subset = tuple(features[:min(3, len(features))])
        best_score = evaluate_subset_cv(X_train, y_train, best_subset)

    return list(best_subset), float(best_score)

# =============================
# PSO FEATURE SELECTION
# =============================
def pso_feature_selection(X_train, y_train, num_particles=PSO_PARTICLES, num_iters=PSO_ITERS, w=0.7, c1=1.4, c2=1.4, penalty=0.01):
    features = list(X_train.columns)
    n_features = len(features)
    rng = np.random.default_rng(RANDOM_STATE)

    def fitness(mask):
        selected = [features[i] for i in range(n_features) if mask[i] == 1]
        if len(selected) == 0:
            return 0.0
        score = evaluate_subset_cv(X_train, y_train, selected)
        return score - penalty * (len(selected) / max(1, n_features))

    positions = rng.integers(0, 2, size=(num_particles, n_features))
    for i in range(num_particles):
        if positions[i].sum() == 0:
            positions[i, rng.integers(0, n_features)] = 1

    velocities = rng.normal(0, 1, size=(num_particles, n_features))

    pbest_positions = positions.copy()
    pbest_scores = np.array([fitness(pos) for pos in positions], dtype=float)

    g_idx = int(np.argmax(pbest_scores))
    gbest_position = pbest_positions[g_idx].copy()
    gbest_score = float(pbest_scores[g_idx])

    for _ in range(num_iters):
        for i in range(num_particles):
            r1 = rng.random(n_features)
            r2 = rng.random(n_features)

            velocities[i] = (
                w * velocities[i]
                + c1 * r1 * (pbest_positions[i] - positions[i])
                + c2 * r2 * (gbest_position - positions[i])
            )

            prob = 1.0 / (1.0 + np.exp(-velocities[i]))
            new_pos = (rng.random(n_features) < prob).astype(int)

            if new_pos.sum() == 0:
                new_pos[rng.integers(0, n_features)] = 1

            positions[i] = new_pos
            score = fitness(new_pos)

            if score > pbest_scores[i]:
                pbest_scores[i] = score
                pbest_positions[i] = new_pos.copy()

            if score > gbest_score:
                gbest_score = float(score)
                gbest_position = new_pos.copy()

    selected = [features[i] for i in range(n_features) if gbest_position[i] == 1]
    if len(selected) == 0:
        selected = features[:min(3, len(features))]
    return selected, float(gbest_score)

print("\nRunning A* feature selection...")
astar_features, astar_score = astar_feature_selection(X_train, y_train)
print("A* selected:", astar_features, "score:", astar_score)

print("\nRunning PSO feature selection...")
pso_features, pso_score = pso_feature_selection(X_train, y_train)
print("PSO selected:", pso_features, "score:", pso_score)

selection_summary = pd.DataFrame([
    {"Method": "A*", "CV_Score": astar_score, "Num_Features": len(astar_features)},
    {"Method": "PSO", "CV_Score": pso_score, "Num_Features": len(pso_features)}
])
print(selection_summary)

plt.figure(figsize=(6,4))
sns.barplot(data=selection_summary, x="Method", y="CV_Score")
plt.ylim(0, 1.05)
plt.title("A* vs PSO Feature Selection Score")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "astar_vs_pso.png"), dpi=200)
plt.show()

# choose best subset
if pso_score >= astar_score:
    selected_features = pso_features
    selected_by = "PSO"
else:
    selected_features = astar_features
    selected_by = "A*"

print("\nSelected by:", selected_by)
print("Final selected features:", selected_features)

X_train_sel = X_train[selected_features].copy()
X_test_sel = X_test[selected_features].copy()

# =============================
# CLASSICAL MODELS
# =============================
models = {
    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        random_state=RANDOM_STATE,
        class_weight="balanced"
    ),
    "SVM": SVC(
        kernel="rbf",
        probability=True,
        class_weight="balanced",
        random_state=RANDOM_STATE
    ),
    "AdaBoost": AdaBoostClassifier(
        estimator=DecisionTreeClassifier(max_depth=1, random_state=RANDOM_STATE),
        n_estimators=200,
        learning_rate=0.8,
        random_state=RANDOM_STATE
    )
}

if XGBOOST_AVAILABLE:
    pos = max(int(y_train.sum()), 1)
    neg = max(int(len(y_train) - y_train.sum()), 1)
    models["XGBoost"] = XGBClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        eval_metric="logloss",
        random_state=RANDOM_STATE,
        scale_pos_weight=neg / pos
    )
else:
    print("XGBoost not available, skipping.")

def get_scores_from_model(pipe, X_data):
    model = pipe.named_steps["model"]
    transformed = pipe.named_steps["preprocessor"].transform(X_data)

    if hasattr(model, "predict_proba"):
        return model.predict_proba(transformed)[:, 1]
    if hasattr(model, "decision_function"):
        raw = np.asarray(model.decision_function(transformed)).ravel()
        mn, mx = raw.min(), raw.max()
        if mx - mn == 0:
            return raw
        return (raw - mn) / (mx - mn)
    return None

trained_pipelines = {}
results = []

for name, estimator in models.items():
    print(f"\nTraining: {name}")
    pipe = Pipeline(steps=[
        ("preprocessor", build_preprocessor(X_train_sel)),
        ("model", estimator)
    ])
    pipe.fit(X_train_sel, y_train)
    pred = pipe.predict(X_test_sel)

    scores = get_scores_from_model(pipe, X_test_sel)
    row = {
        "Model": name,
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred, zero_division=0),
        "Recall": recall_score(y_test, pred, zero_division=0),
        "F1-Score": f1_score(y_test, pred, zero_division=0),
        "ROC-AUC": np.nan
    }
    if scores is not None:
        try:
            row["ROC-AUC"] = roc_auc_score(y_test, scores)
        except:
            pass

    results.append(row)
    trained_pipelines[name] = pipe

    print(classification_report(y_test, pred, zero_division=0))

results_df = pd.DataFrame(results).sort_values("Accuracy", ascending=False).reset_index(drop=True)
print(results_df)
results_df.to_csv(os.path.join(OUTPUT_DIR, "classical_model_comparison.csv"), index=False)

plt.figure(figsize=(10,5))
plot_df = results_df.melt(id_vars="Model", value_vars=["Accuracy", "Precision", "Recall", "F1-Score"])
sns.barplot(data=plot_df, x="Model", y="value", hue="variable")
plt.ylim(0, 1.05)
plt.title("Classical Model Comparison")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "classical_model_comparison.png"), dpi=200)
plt.show()

best_classical_model_name = results_df.iloc[0]["Model"]
best_classical_pipe = trained_pipelines[best_classical_model_name]
print("\nBest classical model:", best_classical_model_name)

# Confusion matrix
best_pred = best_classical_pipe.predict(X_test_sel)
cm = confusion_matrix(y_test, best_pred)

plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False)
plt.title(f"Confusion Matrix - {best_classical_model_name}")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix_best_classical.png"), dpi=200)
plt.show()

# ROC curves
plt.figure(figsize=(8,6))
for name, pipe in trained_pipelines.items():
    scores = get_scores_from_model(pipe, X_test_sel)
    if scores is None:
        continue
    fpr, tpr, _ = roc_curve(y_test, scores)
    roc_val = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f"{name} (AUC={roc_val:.3f})")
plt.plot([0,1], [0,1], "k--", alpha=0.5)
plt.title("ROC Curves - Classical Models")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "roc_curves_classical.png"), dpi=200)
plt.show()

# Feature importance for Random Forest
if "Random Forest" in trained_pipelines:
    rf_pipe = trained_pipelines["Random Forest"]
    try:
        feature_names = rf_pipe.named_steps["preprocessor"].get_feature_names_out()
        importances = rf_pipe.named_steps["model"].feature_importances_
        fi = pd.DataFrame({"Feature": feature_names, "Importance": importances}).sort_values("Importance", ascending=False).head(15)
        print(fi)
        plt.figure(figsize=(10,6))
        sns.barplot(data=fi, x="Importance", y="Feature")
        plt.title("Top Feature Importances - Random Forest")
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, "feature_importance_rf.png"), dpi=200)
        plt.show()
        fi.to_csv(os.path.join(OUTPUT_DIR, "rf_feature_importance.csv"), index=False)
    except Exception as e:
        print("Feature importance skipped:", e)

# =============================
# CNN MODEL
# =============================
cnn_metrics = None
cnn_model = None

if TF_AVAILABLE:
    print("\nTraining CNN...")
    cnn_preprocessor = build_preprocessor(X_train_sel)
    X_train_cnn = cnn_preprocessor.fit_transform(X_train_sel)
    X_test_cnn = cnn_preprocessor.transform(X_test_sel)

    if hasattr(X_train_cnn, "toarray"):
        X_train_cnn = X_train_cnn.toarray()
        X_test_cnn = X_test_cnn.toarray()

    X_train_cnn = X_train_cnn.reshape((X_train_cnn.shape[0], X_train_cnn.shape[1], 1))
    X_test_cnn = X_test_cnn.reshape((X_test_cnn.shape[0], X_test_cnn.shape[1], 1))

    class_weights = compute_class_weight(class_weight="balanced", classes=np.unique(y_train), y=y_train)
    class_weight_dict = {i: w for i, w in zip(np.unique(y_train), class_weights)}

    def build_cnn_model(input_shape):
        model = Sequential([
            Input(shape=input_shape),
            Conv1D(32, kernel_size=2, padding="same", activation="relu"),
            BatchNormalization(),
            MaxPooling1D(pool_size=2),
            Dropout(0.2),

            Conv1D(64, kernel_size=2, padding="same", activation="relu"),
            BatchNormalization(),
            GlobalMaxPooling1D(),
            Dropout(0.3),

            Dense(64, activation="relu"),
            Dropout(0.3),
            Dense(1, activation="sigmoid")
        ])
        model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy", tf.keras.metrics.AUC(name="auc")])
        return model

    cnn_model = build_cnn_model((X_train_cnn.shape[1], 1))
    early_stop = EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)

    history = cnn_model.fit(
        X_train_cnn, y_train.values,
        validation_split=0.2,
        epochs=20,
        batch_size=16,
        callbacks=[early_stop],
        class_weight=class_weight_dict,
        verbose=1
    )

    cnn_probs = cnn_model.predict(X_test_cnn).ravel()
    cnn_pred = (cnn_probs >= 0.5).astype(int)

    cnn_metrics = {
        "Model": "CNN",
        "Accuracy": accuracy_score(y_test, cnn_pred),
        "Precision": precision_score(y_test, cnn_pred, zero_division=0),
        "Recall": recall_score(y_test, cnn_pred, zero_division=0),
        "F1-Score": f1_score(y_test, cnn_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, cnn_probs)
    }

    print("\nCNN report:")
    print(classification_report(y_test, cnn_pred, zero_division=0))

    plt.figure(figsize=(6,5))
    sns.heatmap(confusion_matrix(y_test, cnn_pred), annot=True, fmt="d", cmap="Greens", cbar=False)
    plt.title("Confusion Matrix - CNN")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "cnn_confusion_matrix.png"), dpi=200)
    plt.show()

    fpr, tpr, _ = roc_curve(y_test, cnn_probs)
    plt.figure(figsize=(7,5))
    plt.plot(fpr, tpr, label=f"CNN (AUC={cnn_metrics['ROC-AUC']:.3f})")
    plt.plot([0,1], [0,1], "k--", alpha=0.5)
    plt.title("ROC Curve - CNN")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "cnn_roc_curve.png"), dpi=200)
    plt.show()
else:
    print("TensorFlow not available; CNN skipped.")

# =============================
# SHAP EXPLAINER
# =============================
tree_candidates = [m for m in ["Random Forest", "XGBoost", "AdaBoost"] if m in trained_pipelines]
best_tree_model_name = None
best_tree_pipe = None
if tree_candidates:
    tree_subset = results_df[results_df["Model"].isin(tree_candidates)].copy()
    best_tree_model_name = tree_subset.sort_values("Accuracy", ascending=False).iloc[0]["Model"]
    best_tree_pipe = trained_pipelines[best_tree_model_name]

if SHAP_AVAILABLE and best_tree_pipe is not None:
    try:
        print("\nRunning SHAP for:", best_tree_model_name)
        prep = best_tree_pipe.named_steps["preprocessor"]
        mdl = best_tree_pipe.named_steps["model"]

        X_shap = prep.transform(X_train_sel)
        if hasattr(X_shap, "toarray"):
            X_shap = X_shap.toarray()

        feature_names = prep.get_feature_names_out()
        explainer = shap.TreeExplainer(mdl)
        shap_values = explainer.shap_values(X_shap)

        plt.figure()
        if isinstance(shap_values, list):
            shap.summary_plot(shap_values[1], X_shap, feature_names=feature_names, show=False)
        else:
            shap.summary_plot(shap_values, X_shap, feature_names=feature_names, show=False)
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, "shap_summary.png"), dpi=200, bbox_inches="tight")
        plt.show()
    except Exception as e:
        print("SHAP skipped:", e)
else:
    print("SHAP not available or tree model missing.")

# =============================
# FINAL COMPARISON
# =============================
all_results = results.copy()
if cnn_metrics is not None:
    all_results.append(cnn_metrics)

final_df = pd.DataFrame(all_results).sort_values("Accuracy", ascending=False).reset_index(drop=True)
print(final_df)
final_df.to_csv(os.path.join(OUTPUT_DIR, "final_model_comparison.csv"), index=False)

plt.figure(figsize=(10,5))
plot_df = final_df.melt(id_vars="Model", value_vars=["Accuracy", "Precision", "Recall", "F1-Score"])
sns.barplot(data=plot_df, x="Model", y="value", hue="variable")
plt.ylim(0, 1.05)
plt.title("Final Model Comparison (Classical + CNN)")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "final_model_comparison.png"), dpi=200)
plt.show()

# choose deployment model = best classical
best_model_name = best_classical_model_name
best_model_pipe = best_classical_pipe

# =============================
# SAVE ARTIFACTS
# =============================
artifacts_dir = os.path.join(OUTPUT_DIR, "artifacts")
os.makedirs(artifacts_dir, exist_ok=True)

joblib.dump(best_model_pipe, os.path.join(artifacts_dir, "best_model.pkl"))

metadata = {
    "target_col": target_col,
    "selected_by": selected_by,
    "selected_features": selected_features,
    "best_model_name": best_model_name,
    "feature_info": {}
}

for col in selected_features:
    info = {}
    if pd.api.types.is_numeric_dtype(X[col]):
        info["kind"] = "numeric"
        series = pd.to_numeric(X[col], errors="coerce")
        info["default"] = float(series.median()) if not np.isnan(series.median()) else 0.0
    else:
        info["kind"] = "categorical"
        cats = X[col].dropna().astype(str).unique().tolist()
        cats = sorted(list(dict.fromkeys(cats)))
        info["categories"] = cats
        info["default"] = cats[0] if len(cats) > 0 else ""
    metadata["feature_info"][col] = info

with open(os.path.join(artifacts_dir, "metadata.json"), "w") as f:
    json.dump(metadata, f, indent=2)

print("\nSaved artifacts to:", artifacts_dir)
print("best_model.pkl saved")
print("metadata.json saved")

# Optional: download artifacts in Colab
# from google.colab import files
# files.download(os.path.join(artifacts_dir, "best_model.pkl"))
# files.download(os.path.join(artifacts_dir, "metadata.json"))
