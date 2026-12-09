"""Educational re-evaluation of the UCI blood transfusion benchmark."""
from pathlib import Path
from urllib.request import urlopen
from io import BytesIO
import zipfile
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import (roc_auc_score, average_precision_score, brier_score_loss,
                             confusion_matrix, precision_score, recall_score, f1_score)

RAW = ['Recency', 'Frequency', 'Monetary', 'Time']
FEATURES = ['Recency', 'Frequency', 'Time', 'Monetary_log', 'Donation_Rate', 'Recency_ratio']
URL = 'https://archive.ics.uci.edu/ml/machine-learning-databases/blood-transfusion/transfusion.data'
ZIP_URL = 'https://archive.ics.uci.edu/static/public/176/blood+transfusion+service+center.zip'
ROOT = Path(__file__).resolve().parent

def validate(df):
    if df.shape != (748, 5):
        raise ValueError(f'Expected original UCI shape (748, 5), got {df.shape}')
    df = df.copy(); df.columns = RAW + ['target']
    df = df.apply(pd.to_numeric, errors='raise')
    if not np.isfinite(df.to_numpy()).all() or (df < 0).any().any():
        raise ValueError('Invalid values in dataset')
    if df.target.value_counts().to_dict() != {0:570, 1:178}:
        raise ValueError('Unexpected class counts')
    if not (df.Monetary == 250 * df.Frequency).all():
        raise ValueError('Unexpected volume/frequency relationship')
    return df

def load_data():
    for path in [ROOT/'transfusion.data', ROOT/'data'/'transfusion.data']:
        if path.exists():
            return validate(pd.read_csv(path))
    try:
        with urlopen(URL, timeout=12) as response:
            return validate(pd.read_csv(BytesIO(response.read())))
    except Exception:
        with urlopen(ZIP_URL, timeout=12) as response:
            z = zipfile.ZipFile(BytesIO(response.read()))
            name = next(n for n in z.namelist() if n.endswith('transfusion.data'))
            return validate(pd.read_csv(z.open(name)))

def engineer(df):
    return df.assign(Monetary_log=np.log1p(df.Monetary),
                     Donation_Rate=df.Frequency/df.Time.clip(lower=3),
                     Recency_ratio=df.Recency/(df.Time+1))[FEATURES]

def evaluate(df):
    x = engineer(df); y = df.target
    groups = pd.factorize(pd.MultiIndex.from_frame(df[RAW]))[0]
    outer = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=42)
    tr, te = next(outer.split(x, y, groups))
    assert not set(groups[tr]).intersection(groups[te])
    xtr, xte, ytr, yte = x.iloc[tr], x.iloc[te], y.iloc[tr], y.iloc[te]
    models = {
        'Logistic Regression': make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=1000)),
        'Random Forest': RandomForestClassifier(n_estimators=150, max_depth=6, min_samples_leaf=5, random_state=42, n_jobs=1),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, learning_rate=.05, max_depth=2, random_state=42),
        'SVM (RBF)': make_pipeline(StandardScaler(), SVC(C=1, probability=False, random_state=42)),
    }
    # SVM decision scores are not probabilities. Use only AUC/AP for that model.
    cv = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42).split(xtr,ytr,groups[tr]))
    for a,b in cv:
        assert not set(groups[tr][a]).intersection(groups[tr][b])
    results=[]; scores={}; fitted={}
    for name, model in models.items():
        c = cross_val_score(model, xtr, ytr, cv=cv, scoring='roc_auc', n_jobs=1)
        model.fit(xtr, ytr)
        is_prob = hasattr(model, 'predict_proba')
        p = model.predict_proba(xte)[:,1] if is_prob else model.decision_function(xte)
        scores[name]=p; fitted[name]=model
        results.append({'Model':name,'CV AUC':float(c.mean()),'CV SD':float(c.std()),
                        'Test AUC':roc_auc_score(yte,p),'Average precision':average_precision_score(yte,p),
                        'Brier score':brier_score_loss(yte,p) if is_prob else np.nan})
    return dict(results=pd.DataFrame(results), models=fitted, scores=scores, y=yte,
                train_n=len(tr),test_n=len(te),groups=len(set(groups)), train_rate=float(ytr.mean()),
                baseline_brier=brier_score_loss(yte,np.full(len(te),ytr.mean())))

def threshold_metrics(y,p,t):
    pred=(p>=t).astype(int); tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return dict(TN=int(tn),FP=int(fp),FN=int(fn),TP=int(tp),precision=precision_score(y,pred,zero_division=0),
                recall=recall_score(y,pred,zero_division=0),f1=f1_score(y,pred,zero_division=0))

def scenario(model,r,f,t):
    if r>t or min(r,f,t)<0 or f<1 or t<2:
        raise ValueError('Recency must not exceed Time; frequency must be positive and Time at least 2.')
    df=pd.DataFrame([[r,f,250*f,t]],columns=RAW); x=engineer(df)
    z=model.named_steps['standardscaler'].transform(x)[0]
    lr=model.named_steps['logisticregression']; contributions=z*lr.coef_[0]
    return float(model.predict_proba(x)[0,1]),pd.DataFrame({'Feature':FEATURES,'Log-odds contribution':contributions}),x
