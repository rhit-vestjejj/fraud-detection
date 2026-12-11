import os, joblib, pandas as pd, xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import average_precision_score, classification_report

CSV_PATH  = os.getenv("CSV_OUT", "tx_features.csv")
MODEL_OUT = os.getenv("MODEL_OUT", "tx_model.joblib")

df = pd.read_csv(CSV_PATH).fillna(0)

y = df["fraud"].astype(int)
drop_cols = [c for c in ["txId","timestamp","fraud","A_id","B_id"] if c in df.columns]
X = df.drop(columns=drop_cols, errors="ignore")

Xtr, Xte, ytr, yte = train_test_split(X, y, stratify=y, test_size=0.3, random_state=42)

model = xgb.XGBClassifier(
    n_estimators=700,
    max_depth=7,
    learning_rate=0.05,
    subsample=0.9,
    colsample_bytree=0.9,
    reg_lambda=1.0,
    scale_pos_weight=max(1.0, (len(ytr)-ytr.sum())/max(1, ytr.sum())),
    n_jobs=-1,
    tree_method="hist",
    eval_metric="logloss",
)
model.fit(Xtr, ytr)

probs = model.predict_proba(Xte)[:,1]
pr_auc = average_precision_score(yte, probs)
print("Behavior PR-AUC:", round(pr_auc, 4))
print(classification_report(yte, (probs>=0.5).astype(int), digits=4))

joblib.dump({"model": model, "columns": X.columns.tolist()}, MODEL_OUT)
print(" Saved →", MODEL_OUT)
