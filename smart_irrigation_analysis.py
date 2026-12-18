"""
Smart Irrigation Prediction - full analysis pipeline
====================================================
Predicts irrigation need (Low / Medium / High) from soil, weather and
crop-management measurements using Decision Tree, Random Forest and SVM.

Run:  python smart_irrigation_analysis.py [path/to/irrigation_prediction.csv]
Outputs: figures/*.png, results/*.csv, results/summary.json
"""
import sys, json, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

# Set to True to pop up each chart in a window while the script runs
# (close a window to continue). Charts are ALWAYS saved to the figures/ folder.
SHOW_PLOTS = True
if not SHOW_PLOTS:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt


def finish(fig):
    """Show the chart in a window (if enabled), then release it."""
    if SHOW_PLOTS:
        plt.show()
    plt.close(fig)

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.dummy import DummyClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, f1_score, precision_recall_fscore_support,
                             confusion_matrix, classification_report)

warnings.filterwarnings("ignore")
SEED = 42
DATA = sys.argv[1] if len(sys.argv) > 1 else "irrigation_prediction.csv"
FIG, RES = Path("figures"), Path("results")
FIG.mkdir(exist_ok=True); RES.mkdir(exist_ok=True)

LABELS = ["Low", "Medium", "High"]
COL = {"Low": "#5FAD56", "Medium": "#F2B134", "High": "#D1495B"}
NAVY, TEAL, GREY = "#0B3C49", "#1B998B", "#6B7C85"
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": GREY,
                     "axes.labelcolor": NAVY, "xtick.color": NAVY, "ytick.color": NAVY,
                     "axes.titleweight": "bold", "axes.titlecolor": NAVY, "figure.dpi": 150})

# ------------------------------------------------------------------ 1. LOAD
df = pd.read_csv(DATA)
summary = {"rows": int(df.shape[0]), "cols": int(df.shape[1]),
           "missing": int(df.isnull().sum().sum()), "duplicates": int(df.duplicated().sum()),
           "class_counts": df["Irrigation_Need"].value_counts().to_dict()}
print(summary)

# ------------------------------------------------------------------ 2. EDA FIGURES
vc = df["Irrigation_Need"].value_counts().reindex(LABELS)
fig, ax = plt.subplots(figsize=(5.5, 3.6))
bars = ax.bar(vc.index, vc.values, color=[COL[l] for l in vc.index], width=.6)
for b, v in zip(bars, vc.values):
    ax.text(b.get_x()+b.get_width()/2, v+90, f"{v:,}\n({v/len(df):.1%})", ha="center", color=NAVY, fontsize=9)
ax.set_ylim(0, vc.max()*1.2); ax.set_ylabel("Records"); ax.set_title("Target class distribution")
fig.tight_layout(); fig.savefig(FIG/"01_class_distribution.png"); finish(fig)

key = ["Soil_Moisture", "Rainfall_mm", "Temperature_C", "Wind_Speed_kmh"]
fig, axes = plt.subplots(1, 4, figsize=(10, 3.4))
for ax, c in zip(axes, key):
    data = [df.loc[df.Irrigation_Need == l, c] for l in LABELS]
    bp = ax.boxplot(data, patch_artist=True, widths=.6, medianprops={"color": NAVY}, showfliers=False)
    for p, l in zip(bp["boxes"], LABELS): p.set_facecolor(COL[l]); p.set_alpha(.85)
    ax.set_xticklabels(LABELS); ax.set_title(c.replace("_", " "), fontsize=10)
fig.tight_layout(); fig.savefig(FIG/"02_drivers_by_class.png"); finish(fig)

num = df.select_dtypes(include="number")
corr = num.corr()
fig, ax = plt.subplots(figsize=(6.4, 5.2))
im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(corr))); ax.set_yticks(range(len(corr)))
ax.set_xticklabels([c.replace("_", " ") for c in corr.columns], rotation=60, ha="right", fontsize=7)
ax.set_yticklabels([c.replace("_", " ") for c in corr.columns], fontsize=7)
fig.colorbar(im, shrink=.8); ax.set_title("Correlation of numeric features")
fig.tight_layout(); fig.savefig(FIG/"03_correlation.png"); finish(fig)

# ------------------------------------------------------------------ 3. LABEL-GENERATION CHECK
flags = pd.DataFrame({
    "Soil_Moisture < 25": (df.Soil_Moisture < 25).astype(int),
    "Rainfall < 300 mm": (df.Rainfall_mm < 300).astype(int),
    "Temperature > 30 C": (df.Temperature_C > 30).astype(int),
    "Wind > 10 km/h": (df.Wind_Speed_kmh > 10).astype(int),
    "Stage Flowering/Vegetative": df.Crop_Growth_Stage.isin(["Flowering", "Vegetative"]).astype(int),
    "No mulching": (df.Mulching_Used == "No").astype(int)})
weights = [2, 2, 1, 1, 2, 1]
score = (flags * weights).sum(axis=1)
rule_pred = np.where(score <= 3, "Low", np.where(score <= 6, "Medium", "High"))
rule_acc = float((rule_pred == df.Irrigation_Need).mean())
tab = pd.crosstab(score, df.Irrigation_Need).reindex(columns=LABELS).fillna(0).astype(int)
tab.to_csv(RES/"rule_score_vs_class.csv")
summary["rule_accuracy"] = rule_acc
summary["rule_weights"] = dict(zip(flags.columns, weights))
print("Rule reproduces labels:", rule_acc)

fig, ax = plt.subplots(figsize=(6.2, 3.6))
bottom = np.zeros(len(tab))
for l in LABELS:
    ax.bar(tab.index.astype(str), tab[l], bottom=bottom, color=COL[l], label=l, width=.7); bottom += tab[l].values
ax.axvline(3.5, color=NAVY, ls="--", lw=1); ax.axvline(6.5, color=NAVY, ls="--", lw=1)
ax.set_ylim(0, tab.sum(axis=1).max()*1.12)
ax.set_xlabel("Weighted risk score"); ax.set_ylabel("Records"); ax.legend(frameon=False)
ax.set_title("Risk score separates the classes perfectly")
fig.tight_layout(); fig.savefig(FIG/"04_rule_score.png"); finish(fig)

# ------------------------------------------------------------------ 4. MODELLING SETUP
X_all = df.drop(columns="Irrigation_Need"); y = df["Irrigation_Need"]
FEATURE_SETS = {
    "All 19 features": list(X_all.columns),
    "6 rule-relevant features": ["Soil_Moisture", "Rainfall_mm", "Temperature_C", "Wind_Speed_kmh",
                                 "Crop_Growth_Stage", "Mulching_Used"],
    "4 weather/soil features": ["Soil_Moisture", "Rainfall_mm", "Temperature_C", "Wind_Speed_kmh"],
}
idx_tr, idx_te = train_test_split(df.index, test_size=.2, random_state=SEED, stratify=y)

def make_pre(cols):
    Xs = X_all[cols]
    num_c = Xs.select_dtypes(include="number").columns.tolist()
    cat_c = Xs.select_dtypes(exclude="number").columns.tolist()
    parts = [("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_c)]
    if cat_c:
        parts.append(("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                                       ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat_c))
    return ColumnTransformer(parts)

def default_models():
    return {"Baseline (majority)": DummyClassifier(strategy="most_frequent"),
            "Decision Tree": DecisionTreeClassifier(random_state=SEED),
            "Random Forest": RandomForestClassifier(n_estimators=100, random_state=SEED, class_weight="balanced"),
            "SVM": SVC(class_weight="balanced")}

GRIDS = {
    "Decision Tree": (DecisionTreeClassifier(random_state=SEED, class_weight="balanced"),
                      {"classifier__max_depth": [4, 6, 8, 10, 12, None], "classifier__min_samples_leaf": [1, 3, 5]}),
    "Random Forest": (RandomForestClassifier(n_estimators=200, random_state=SEED, class_weight="balanced", n_jobs=-1),
                      {"classifier__max_depth": [None, 12], "classifier__min_samples_leaf": [1, 3]}),
    "SVM": (SVC(class_weight="balanced"),
            {"classifier__C": [1, 10, 100], "classifier__gamma": ["scale", 0.1]}),
}
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

def evaluate(pipe, Xtr, ytr, Xte, yte):
    tr_acc = accuracy_score(ytr, pipe.predict(Xtr))
    yp = pipe.predict(Xte)
    p, r, f, _ = precision_recall_fscore_support(yte, yp, labels=LABELS, zero_division=0)
    return {"train_acc": tr_acc, "test_acc": accuracy_score(yte, yp),
            "macro_f1": f1_score(yte, yp, average="macro"), "weighted_f1": f1_score(yte, yp, average="weighted"),
            "f1_Low": f[0], "f1_Medium": f[1], "f1_High": f[2],
            "recall_Low": r[0], "recall_Medium": r[1], "recall_High": r[2],
            "precision_High": p[2],
            "cm": confusion_matrix(yte, yp, labels=LABELS).tolist(), "y_pred": yp}

rows, cms, fitted, reports = [], {}, {}, {}
t0 = time.time()
for fs_name, cols in FEATURE_SETS.items():
    Xtr, Xte = X_all.loc[idx_tr, cols], X_all.loc[idx_te, cols]
    ytr, yte = y.loc[idx_tr], y.loc[idx_te]
    # default models
    for m_name, model in default_models().items():
        pipe = Pipeline([("pre", make_pre(cols)), ("classifier", model)]).fit(Xtr, ytr)
        ev = evaluate(pipe, Xtr, ytr, Xte, yte)
        rows.append({"Feature set": fs_name, "Model": m_name, "Setting": "Default", "cv_macro_f1": np.nan,
                     **{k: v for k, v in ev.items() if k not in ("cm", "y_pred")}})
        cms[(fs_name, m_name, "Default")] = ev["cm"]
    # tuned models
    for m_name, (model, grid) in GRIDS.items():
        pipe = Pipeline([("pre", make_pre(cols)), ("classifier", model)])
        gs = GridSearchCV(pipe, grid, cv=cv, scoring="f1_macro", n_jobs=-1).fit(Xtr, ytr)
        ev = evaluate(gs.best_estimator_, Xtr, ytr, Xte, yte)
        rows.append({"Feature set": fs_name, "Model": m_name, "Setting": "Tuned", "cv_macro_f1": gs.best_score_,
                     "best_params": str({k.split('__')[1]: v for k, v in gs.best_params_.items()}),
                     **{k: v for k, v in ev.items() if k not in ("cm", "y_pred")}})
        cms[(fs_name, m_name, "Tuned")] = ev["cm"]
        fitted[(fs_name, m_name)] = gs.best_estimator_
        reports[(fs_name, m_name)] = classification_report(yte, ev["y_pred"], labels=LABELS, digits=3, zero_division=0)
    print(f"{fs_name} done ({time.time()-t0:.0f}s)")

res = pd.DataFrame(rows)
res.to_csv(RES/"model_results.csv", index=False)
json.dump({f"{k[0]} | {k[1]} | {k[2]}": v for k, v in cms.items()}, open(RES/"confusion_matrices.json", "w"), indent=1)
with open(RES/"classification_reports.txt", "w") as fh:
    for (fs, m), rep in reports.items(): fh.write(f"=== {fs} | {m} (tuned) ===\n{rep}\n")
print(res[["Feature set", "Model", "Setting", "train_acc", "test_acc", "macro_f1", "f1_High", "recall_High"]].round(4).to_string())

# ------------------------------------------------------------------ 5. COMPARISON FIGURES
t = res[(res.Setting == "Tuned")]
models = ["Decision Tree", "Random Forest", "SVM"]
fig, ax = plt.subplots(figsize=(7, 3.8)); w = .26
for i, (fs, c) in enumerate(zip(FEATURE_SETS, [NAVY, TEAL, "#9BC4CB"])):
    v = [t[(t["Feature set"] == fs) & (t.Model == m)].macro_f1.iloc[0] for m in models]
    bars = ax.bar(np.arange(3)+(i-1)*w, v, w, label=fs, color=c)
    for b, x in zip(bars, v): ax.text(b.get_x()+b.get_width()/2, x+.01, f"{x:.3f}", ha="center", fontsize=7, color=NAVY)
ax.set_xticks(range(3)); ax.set_xticklabels(models); ax.set_ylim(0, 1.28); ax.set_ylabel("Macro F1 (test)")
ax.legend(frameon=False, fontsize=8, loc="upper center", ncol=3); ax.set_title("Macro F1 by model and feature set (tuned)")
fig.tight_layout(); fig.savefig(FIG/"05_model_comparison.png"); finish(fig)

def cm_panel(keys, titles, fname, suptitle):
    fig, axes = plt.subplots(1, len(keys), figsize=(3.4*len(keys), 3.5))
    for ax, k, ttl in zip(np.atleast_1d(axes), keys, titles):
        cm = np.array(cms[k]); ax.imshow(cm / cm.sum(1, keepdims=True), cmap="GnBu", vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", fontsize=10,
                        color="white" if cm[i, j]/cm[i].sum() > .55 else NAVY)
        ax.set_xticks(range(3)); ax.set_yticks(range(3)); ax.set_xticklabels(LABELS); ax.set_yticklabels(LABELS)
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(ttl, fontsize=10)
    fig.suptitle(suptitle, color=NAVY, fontweight="bold", fontsize=11); fig.tight_layout()
    fig.savefig(FIG/fname); finish(fig)

A = "All 19 features"; F = "4 weather/soil features"
cm_panel([(A, m, "Tuned") for m in models], models, "06_confusion_all_features.png", "Confusion matrices - all 19 features (tuned)")
cm_panel([(F, m, "Tuned") for m in models], models, "07_confusion_four_features.png", "Confusion matrices - 4 weather/soil features (tuned)")

# per-class F1 (all features, tuned)
fig, ax = plt.subplots(figsize=(6.5, 3.6)); w = .26
for i, l in enumerate(LABELS):
    v = [t[(t["Feature set"] == A) & (t.Model == m)][f"f1_{l}"].iloc[0] for m in models]
    ax.bar(np.arange(3)+(i-1)*w, v, w, color=COL[l], label=l)
ax.set_xticks(range(3)); ax.set_xticklabels(models); ax.set_ylim(0, 1.25); ax.set_ylabel("F1-score")
ax.legend(frameon=False, ncol=3, loc="upper center"); ax.set_title("Per-class F1 (all features, tuned)")
fig.tight_layout(); fig.savefig(FIG/"08_per_class_f1.png"); finish(fig)

# train vs test (default models, all features)
d = res[(res.Setting == "Default") & (res["Feature set"] == A) & (res.Model.isin(models))]
fig, ax = plt.subplots(figsize=(5.8, 3.5)); w = .35
ax.bar(np.arange(3)-w/2, d.train_acc, w, color="#9BC4CB", label="Train"); ax.bar(np.arange(3)+w/2, d.test_acc, w, color=NAVY, label="Test")
ax.set_xticks(range(3)); ax.set_xticklabels(models); ax.set_ylim(.5, 1.15); ax.set_ylabel("Accuracy")
ax.legend(frameon=False, loc="upper center", ncol=2); ax.set_title("Train vs test accuracy (default settings)")
fig.tight_layout(); fig.savefig(FIG/"09_train_vs_test.png"); finish(fig)

# ------------------------------------------------------------------ 6. FEATURE IMPORTANCE
best_name = t[t["Feature set"] == A].sort_values("macro_f1", ascending=False).Model.iloc[0]
best = fitted[(A, best_name)]
pi = permutation_importance(best, X_all.loc[idx_te], y.loc[idx_te], scoring="f1_macro", n_repeats=10, random_state=SEED)
imp = pd.Series(pi.importances_mean, index=X_all.columns).sort_values(ascending=False)
imp.to_csv(RES/"permutation_importance.csv", header=["importance"])
top = imp.head(10)[::-1]
fig, ax = plt.subplots(figsize=(6.2, 3.8))
ax.barh([c.replace("_", " ") for c in top.index], top.values, color=TEAL)
ax.set_xlabel("Drop in macro F1 when shuffled"); ax.set_title(f"Top features ({best_name}, all features)")
fig.tight_layout(); fig.savefig(FIG/"10_feature_importance.png"); finish(fig)

summary.update({"best_model_all_features": best_name,
                "feature_importance_top": imp.head(8).round(4).to_dict(),
                "n_train": int(len(idx_tr)), "n_test": int(len(idx_te))})
json.dump(summary, open(RES/"summary.json", "w"), indent=1, default=str)
print("Best (all features):", best_name); print(imp.head(8).round(4))
print("DONE", f"{time.time()-t0:.0f}s")