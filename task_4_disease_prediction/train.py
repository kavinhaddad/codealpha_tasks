from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, ConfusionMatrixDisplay, RocCurveDisplay, classification_report)
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.svm import SVC
import joblib
ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
SEED = 42

def benchmark(X, y, models, labels):
    Xtr, Xte, ytr, yte = train_test_split(X,y,test_size=.25,random_state=SEED,stratify=y)
    cv = StratifiedKFold(5,shuffle=True,random_state=SEED)
    scores = {}
    for name, model in models.items():
        s=cross_validate(model,Xtr,ytr,cv=cv,scoring=("roc_auc","f1","balanced_accuracy"),n_jobs=1)
        scores[name]={k.removeprefix("test_"):float(np.mean(v)) for k,v in s.items() if k.startswith("test_")}
    best=max((n for n in models if n != "Baseline"), key=lambda n:scores[n]["roc_auc"])
    model=models[best].fit(Xtr,ytr)
    pred=model.predict(Xte); prob=model.predict_proba(Xte)[:,1]
    metrics=dict(accuracy=accuracy_score(yte,pred), balanced_accuracy=balanced_accuracy_score(yte,pred),
        precision=precision_score(yte,pred,zero_division=0),recall=recall_score(yte,pred),
        f1=f1_score(yte,pred),roc_auc=roc_auc_score(yte,prob))
    results={"dataset_size":len(y),"training_rows":len(ytr),"test_rows":len(yte),"selected_model":best,
        "training_cv":scores,"held_out_test":metrics,"classification_report":classification_report(yte,pred,target_names=labels,output_dict=True,zero_division=0)}
    (OUT/"metrics.json").write_text(json.dumps(results,indent=2))
    (OUT/"holdout_scores.json").write_text(json.dumps({"labels":np.asarray(yte).tolist(),"probabilities":prob.tolist()}))
    fig,ax=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    ConfusionMatrixDisplay.from_predictions(yte,pred,display_labels=labels,cmap="Blues",colorbar=False,ax=ax[0])
    ax[0].set_title("Held-out confusion matrix")
    RocCurveDisplay.from_predictions(yte,prob,ax=ax[1],name=best)
    ax[1].plot([0,1],[0,1],"--",color="grey"); ax[1].set_title("Held-out ROC curve")
    fig.savefig(OUT/"evaluation.png",dpi=160); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,3.5),layout="constrained")
    names=list(scores); vals=[scores[n]["roc_auc"] for n in names]
    ax.barh(names,vals,color=["#94a3b8" if n!=best else "#0d9488" for n in names]); ax.set_xlim(0,1)
    for i,v in enumerate(vals): ax.text(v-.015,i,f"{v:.3f}",ha="right",va="center",color="white",fontweight="bold")
    ax.set_xlabel("Mean 5-fold training CV ROC-AUC"); fig.savefig(OUT/"comparison.png",dpi=160); plt.close(fig)
    joblib.dump(model,OUT/"model.joblib")
    print(json.dumps(results["held_out_test"],indent=2))
    return model,results

from sklearn.datasets import load_breast_cancer
from sklearn.inspection import permutation_importance

def main():
    data=load_breast_cancer(as_frame=True)
    X=data.data; y=(data.target==0).astype(int)
    models={"Baseline":DummyClassifier(strategy="prior"),
      "Logistic regression":make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000)),
      "Random forest":RandomForestClassifier(n_estimators=250,min_samples_leaf=3,random_state=42,n_jobs=2),
      "SVM":make_pipeline(StandardScaler(),SVC(probability=True,random_state=42))}
    benchmark(X,y,models,["Benign","Malignant"])
if __name__=="__main__": main()
