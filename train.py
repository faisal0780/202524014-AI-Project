"""Reproducible student risk classification; run from the repository root."""
import argparse
import io
import json
import platform
import urllib.request
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.inspection import permutation_importance

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
FEATURES = ['studytime', 'failures', 'G1', 'G2']


def load_full():
    """Retrieve the original mathematics CSV from the official UCI archive."""
    url = 'https://archive.ics.uci.edu/static/public/320/student+performance.zip'
    with urllib.request.urlopen(url, timeout=60) as response:
        z = zipfile.ZipFile(io.BytesIO(response.read()))
    # UCI has distributed both direct and nested ZIP layouts.
    for name in z.namelist():
        if name.endswith('student-mat.csv'):
            return pd.read_csv(z.open(name), sep=';')
    for name in z.namelist():
        if name.endswith('.zip'):
            nested = zipfile.ZipFile(io.BytesIO(z.read(name)))
            for member in nested.namelist():
                if member.endswith('student-mat.csv'):
                    return pd.read_csv(nested.open(member), sep=';')
    raise ValueError('Mathematics CSV not found in UCI archive')


def metrics(y, pred, probability):
    return dict(accuracy=accuracy_score(y,pred), precision=precision_score(y,pred,zero_division=0),
                recall=recall_score(y,pred,zero_division=0), f1=f1_score(y,pred,zero_division=0),
                auroc=roc_auc_score(y,probability))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--full',action='store_true',help='Download and use all 395 mathematics records')
    parser.add_argument('--csv',type=Path,help='Use a locally downloaded original mathematics CSV')
    parser.add_argument('--out',type=Path,help='Output directory')
    args=parser.parse_args()
    out=args.out or ROOT/'results'/('full' if args.full or args.csv else '')
    out.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(args.csv,sep=None,engine='python') if args.csv else load_full() if args.full else pd.read_csv(ROOT/'data/pilot_math.csv')
    cols=FEATURES+['G3','sex']
    assert not df[cols].isna().any().any(), 'Missing values require review'
    assert df[['G1','G2','G3']].apply(lambda c:c.between(0,20).all()).all()
    X=df[FEATURES]
    y=(df.G3<10).astype(int)  # 1 = at risk of failing, 0 = pass
    train,test=train_test_split(np.arange(len(df)),test_size=.2,random_state=SEED,stratify=y)
    Xtr,Xte=X.iloc[train],X.iloc[test]
    ytr,yte=y.iloc[train],y.iloc[test]
    cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=SEED)
    specs={
        'Random Forest':(RandomForestClassifier(n_estimators=200,random_state=SEED,n_jobs=1),{'max_depth':[3,6,None],'min_samples_leaf':[2,4]}),
        'Neural Network':(make_pipeline(StandardScaler(),MLPClassifier(solver='lbfgs',max_iter=2000,random_state=SEED)),{'mlpclassifier__hidden_layer_sizes':[(8,),(16,)],'mlpclassifier__alpha':[.1,1,10]})}
    base=(Xte.G2<10).astype(int).to_numpy()
    predictions={'Grade rule':(base, 1-Xte.G2.to_numpy()/20)}
    validation={}
    fitted={}
    for name,(model,grid) in specs.items():
        search=GridSearchCV(model,grid,scoring='f1',cv=cv,n_jobs=1,refit=True)
        search.fit(Xtr,ytr)
        fitted[name]=search.best_estimator_
        predictions[name]=(search.predict(Xte),search.predict_proba(Xte)[:,1])
        i=search.best_index_
        validation[name]={'best_params':search.best_params_,'cv_mean_f1':search.best_score_,'cv_sd':search.cv_results_['std_test_score'][i]}
        pd.DataFrame(search.cv_results_).to_csv(out/(name.lower().replace(' ','_')+'_cv.csv'),index=False)
    rows=[]; matrices={}; audit=[]
    rng=np.random.default_rng(SEED)
    for name,(pred,prob) in predictions.items():
        m=metrics(yte,pred,prob)
        # Stratified bootstrap: resample the positive and negative test groups separately.
        pos=np.flatnonzero(yte.to_numpy()==1); neg=np.flatnonzero(yte.to_numpy()==0)
        boot=[]
        for _ in range(2000):
            idx=np.r_[rng.choice(pos,len(pos),replace=True),rng.choice(neg,len(neg),replace=True)]
            boot.append(f1_score(yte.to_numpy()[idx],pred[idx],zero_division=0))
        m['f1_ci_low'],m['f1_ci_high']=np.quantile(boot,[.025,.975])
        rows.append({'model':name,**m})
        matrices[name]=confusion_matrix(yte,pred,labels=[0,1]).tolist()
        for sex in sorted(df.sex.unique()):
            mask=df.sex.iloc[test].to_numpy()==sex
            actual=yte.to_numpy()[mask]; predicted=pred[mask]
            audit.append({'model':name,'group':sex,'n':int(mask.sum()),'risk_n':int(actual.sum()),'risk_recall':recall_score(actual,predicted,zero_division=0) if actual.sum() else None})
    result=pd.DataFrame(rows)
    result.to_csv(out/'metrics.csv',index=False)
    pd.DataFrame(audit).to_csv(out/'subgroup_audit.csv',index=False)
    info={'n':len(df),'train_n':len(train),'test_n':len(test),'risk_n':int(y.sum()),'test_risk_n':int(yte.sum()),'missing':int(df[cols].isna().sum().sum()),'seed':SEED,'validation':validation,'confusion_matrices':matrices,'versions':{'python':platform.python_version(),'sklearn':sklearn.__version__,'pandas':pd.__version__,'numpy':np.__version__,'matplotlib':matplotlib.__version__}}
    (out/'experiment.json').write_text(json.dumps(info,indent=2,default=lambda x:x.item() if hasattr(x,'item') else x))
    # Plots contain aggregate results only, not individual student records.
    plt.style.use('default')
    ax=result.set_index('model')[['accuracy','precision','recall','f1','auroc']].plot.bar(figsize=(9,4.3),rot=0,color=['#315a78','#2b8c85','#e3a13b','#6c77a6','#9c6581'])
    ax.set_ylim(0,1.06);ax.set_ylabel('Score');ax.legend(loc='lower center',bbox_to_anchor=(.5,-.30),ncol=5,frameon=False);ax.grid(axis='y',alpha=.2)
    plt.tight_layout();plt.savefig(out/'metrics.png',dpi=160,bbox_inches='tight');plt.close()
    fig,axes=plt.subplots(1,3,figsize=(9,3.2))
    for ax,(name,mat) in zip(axes,matrices.items()):
        ax.imshow(mat,cmap='Blues',vmin=0,vmax=len(test));ax.set_title(name,fontsize=10)
        for i in range(2):
            for j in range(2): ax.text(j,i,mat[i][j],ha='center',va='center',fontsize=14)
        ax.set_xticks([0,1],['Pass','Risk']);ax.set_yticks([0,1],['Pass','Risk']);ax.set_xlabel('Predicted')
    axes[0].set_ylabel('Actual');fig.tight_layout();fig.savefig(out/'confusion.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(5.5,3));ax.bar(['Pass','At risk'],[(y==0).sum(),y.sum()],color=['#315a78','#e3a13b']);ax.set_ylabel('Records');ax.set_title('Target distribution');fig.tight_layout();fig.savefig(out/'distribution.png',dpi=160);plt.close(fig)
    print(result.to_string(index=False));print(json.dumps(info,indent=2))

if __name__=='__main__': main()
