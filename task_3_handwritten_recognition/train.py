"""A small trainable convolutional neural network implemented in NumPy."""
from pathlib import Path
from urllib.request import urlretrieve
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, accuracy_score, f1_score
from numpy.lib.stride_tricks import sliding_window_view
ROOT=Path(__file__).resolve().parent
OUT=ROOT/"results"; OUT.mkdir(exist_ok=True)
RNG=np.random.default_rng(42)
DATA=ROOT/"mnist.npz"
def patches(x):
    return sliding_window_view(x,(5,5),axis=(1,2))[:,::2,::2].reshape(len(x),144,25)
def forward(x,p):
    a=patches(x)
    z=a@p["conv"]+p["cb"]
    h=np.maximum(z,0).reshape(len(x),-1)
    s=h@p["dense"]+p["db"]
    s-=s.max(axis=1,keepdims=True)
    probs=np.exp(s); probs/=probs.sum(axis=1,keepdims=True)
    return a,z,h,probs
def predict(x,p):
    return np.concatenate([forward(x[i:i+256],p)[-1] for i in range(0,len(x),256)])
def main():
    if not DATA.exists(): urlretrieve("https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz",DATA)
    d=np.load(DATA)
    x=d["x_train"].astype("float32")/255; y=d["y_train"]
    xt=d["x_test"].astype("float32")/255; yt=d["y_test"]
    order=RNG.permutation(len(x)); train=order[:24000]; val=order[24000:29000]
    n_filters=12
    p={"conv":RNG.normal(0,np.sqrt(2/25),(25,n_filters)).astype("float32"),
       "cb":np.zeros(n_filters,dtype="float32"),
       "dense":RNG.normal(0,np.sqrt(2/(144*n_filters)),(144*n_filters,10)).astype("float32"),
       "db":np.zeros(10,dtype="float32")}
    m={k:np.zeros_like(v) for k,v in p.items()}; v={k:np.zeros_like(w) for k,w in p.items()}
    step=0; history=[]; best=-1; best_p=None; best_epoch=0
    for epoch in range(1,9):
        for i in range(0,len(train),128):
            if i==0: ix=RNG.permutation(train)
            idx=ix[i:i+128]; a,z,h,prob=forward(x[idx],p)
            ds=prob.copy(); ds[np.arange(len(idx)),y[idx]]-=1; ds/=len(idx)
            dz=(ds@p["dense"].T).reshape(z.shape)*(z>0)
            g={"dense":h.T@ds,"db":ds.sum(0),"conv":a.reshape(-1,25).T@dz.reshape(-1,n_filters),"cb":dz.sum((0,1))}
            step+=1
            for k in p:
                m[k]=.9*m[k]+.1*g[k]; v[k]=.999*v[k]+.001*g[k]**2
                p[k]-=.001*(m[k]/(1-.9**step))/(np.sqrt(v[k]/(1-.999**step))+1e-8)
        pred=predict(x[val],p)
        acc=float((pred.argmax(1)==y[val]).mean()); loss=float(-np.log(np.maximum(pred[np.arange(len(val)),y[val]],1e-9)).mean())
        history.append({"epoch":epoch,"val_accuracy":acc,"val_loss":loss})
        if acc>best: best=acc; best_p={k:w.copy() for k,w in p.items()}; best_epoch=epoch
        print(epoch,acc,flush=True)
    p=best_p
    pred=predict(xt,p).argmax(1)
    metrics={"training_examples":len(train),"validation_examples":len(val),"official_test_examples":len(yt),
             "epochs":8,"best_epoch":best_epoch,"test_accuracy":accuracy_score(yt,pred),"test_macro_f1":f1_score(yt,pred,average="macro"),
             "history":history,"classification_report":classification_report(yt,pred,output_dict=True)}
    (OUT/"metrics.json").write_text(json.dumps(metrics,indent=2))
    np.savez_compressed(OUT/"weights.npz",**p)
    (OUT/"weights.json").write_text(json.dumps({k:w.tolist() for k,w in p.items()},separators=(",",":")))
    fig,ax=plt.subplots(figsize=(7,6),layout="constrained"); ConfusionMatrixDisplay.from_predictions(yt,pred,cmap="Blues",ax=ax,colorbar=False); ax.set_title("Official MNIST test set"); fig.savefig(OUT/"confusion.png",dpi=150); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4),layout="constrained"); ax.plot([h["epoch"] for h in history],[h["val_accuracy"] for h in history],marker="o",color="#0d9488"); ax.set(xlabel="Epoch",ylabel="Validation accuracy",title="Learning curve",ylim=(.85,1)); fig.savefig(OUT/"learning.png",dpi=150); plt.close(fig)
    print(metrics["test_accuracy"],metrics["test_macro_f1"],flush=True)
if __name__=="__main__":main()
