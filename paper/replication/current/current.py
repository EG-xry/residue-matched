"""Offline replication of current-score contrasts in Ng et al. KCNH2 exon 2.
Input is published, heterozygous, normalized peak tail current. Higher and lower
are amplitude bins only. No clinical gain-of-function assignment is made.
"""
import json
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from prepare import ROOT,SRC,SCORE,LG,sha,assay

B=5000
SEED=20261212
# The Jiang Fig 3A caption gives mean 1.00, SD .11 on sqrt-scaled current.
# The upper tail here is our own analytical rule. Ng used only the lower limit.
def thomson_bounds():
    """Sensitivity based on 30 published rounded benign means in Table S3."""
    assert sha(SRC/'Thomson2024.xlsx') == json.loads((SRC/'sources.json').read_text())['sha256']['Thomson2024.xlsx']
    tab=pd.read_excel(SRC/'Thomson2024.xlsx',sheet_name='Table S3_Patch_Clamp_data',header=None)
    assert tab.iloc[1,1]=='Benign Controls' and tab.iloc[36,1]=='Pathogenic Controls'
    roots=tab.iloc[4:34,2].str.split().str[0].astype(float)
    assert len(roots)==30 and roots.notna().all()
    return tuple((roots.mean()+np.array([-2,2])*roots.std(ddof=1))**2)
CUTS={'sqrt_2sd':(.6084,1.4884),'thomson_2sd':thomson_bounds(),'emerge':(.75,1.25),'linear':(.61,1.39),
      'reciprocal':(.61,1/.61),'min30cells':(.6084,1.4884),'ng_loss':(.61,np.inf)}
METHODS=['AlphaMissense','LoGoFunc','ESM-1b','REVEL','MutPred2','CADD','PrimateAI']
EXTRA=['LoGoFunc margin','LoGoFunc neutral','LoGoFunc conditional']
HIGH_ROW='high_vs_reference'
LOW_ROW='low_vs_reference'
DIRECTION='high_vs_low'

def load():
    provenance=json.loads((SRC/'sources.json').read_text())
    for f in ['Ng2022_KCNH2_TableS1.xlsx','KCNH2_alleles.csv']:
        assert sha(SRC/f)==provenance['sha256'][f]
    allele=pd.read_csv(SRC/'KCNH2_alleles.csv')
    assert allele.grch38.nunique()==len(allele)==501
    d=assay()
    agg=allele.groupby('variant')[list(SCORE)+LG].mean()
    agg['n_snv']=allele.groupby('variant').size()
    d=d.merge(agg,how='left',on='variant',validate='one_to_one')
    assert d[[*SCORE,*LG]].notna().all().all()
    d['current_bin']=classify(d.current,'sqrt_2sd')
    d['logofunc_call']=d[LG].idxmax(axis=1).str.replace('logofunc_','',regex=False)
    return d

def classify(x,rule):
    lo,hi=CUTS[rule]
    return np.select([x<=lo if rule=='ng_loss' else x<lo,x>hi],['low','high'],default='reference')

def values(t):
    neutral=t.logofunc_neutral
    gof,lof=t.logofunc_gof,t.logofunc_lof
    scores=[t.alphamissense,1-neutral,-t.esm1b_llr,t.revel,t.mutpred2,t.cadd_phred,t.primateai,
            gof-lof,neutral,gof/(gof+lof)]
    return {name:s.to_numpy() for name,s in zip(METHODS+EXTRA,scores)}

def ratio(a,b):
    return np.divide(a,b,out=np.full_like(a,np.nan,dtype=float),where=b>0)

class Comparison:
    """Bootstrap pooled pairwise concordance and conditional strata on fixed site scores."""
    def __init__(self,sites,A,C,boot):
        self.i=sites[A]
        self.j=sites[C]
        self.A,self.C=A,C
        self.boot=boot
        self.k=boot.shape[1]
        self.n=np.bincount(self.i,minlength=self.k)
        self.m=np.bincount(self.j,minlength=self.k)
        self.v=self.n*self.m/(self.n+self.m+1)
        self.ok=self.v>0
        self.pair=self.i[:,None]*self.k+self.j[None,:]
        assert self.ok.any() and not (A&C).any()
        self.den=(boot@self.n)*(boot@self.m)

    def measure(self,x,scope,common=None):
        assert np.isfinite(x).all()
        u,v=x[self.A],x[self.C]
        q=(u[:,None]>v).astype(float)+.5*(u[:,None]==v)
        mat=np.bincount(self.pair.ravel(),weights=q.ravel(),minlength=self.k**2).reshape(self.k,self.k)
        if scope=='pooled':
            point=q.mean()
            assert np.isclose(point,mannwhitneyu(u,v,method='asymptotic').statistic/q.size)
            sampled=ratio(((self.boot@mat)*self.boot).sum(1),self.den)
            active=self.n+self.m>0
            pairs=q.size
        else:
            wt=self.v if common is None else common.astype(float)
            active=wt>0
            assert np.all(self.ok[active])
            within=np.diag(mat)/np.maximum(1,self.n*self.m)
            point=np.average(within,weights=wt)
            sampled=ratio(self.boot@(wt*within),self.boot@wt)
            pairs=(self.n*self.m)[active].sum()
        return int(self.n[active].sum()),int(self.m[active].sum()),int(active.sum()),int(pairs),point,sampled

def generate(d):
    x=values(d)
    site_ids,site=np.unique(d.position,return_inverse=True)
    k=len(site_ids)
    rng=np.random.default_rng(SEED)
    boot=rng.multinomial(k,np.repeat(1/k,k),size=B).astype(float)
    results=[]
    draws={}
    def record(rule,name,contrast,scope,measure):
        n,m,n_sites,n_pairs,point,rep=measure
        valid=rep[np.isfinite(rep)]
        assert len(valid)>=.95*B
        lo,hi=np.quantile(valid,[.025,.975])
        results.append([rule,name,contrast,scope,n,m,n_sites,n_pairs,point,lo,hi,len(valid)])
        draws[rule,name,contrast,scope]=(point,rep)
    count=[]
    for rule in CUTS:
        labels=classify(d.current,rule)
        if rule=='min30cells': labels[d.n_cells<30]='exclude'
        high,low,ref=[labels==a for a in ['high','low','reference']]
        masks={LOW_ROW:(low,ref)}
        if high.any():
            masks.update({HIGH_ROW:(high,ref),DIRECTION:(high,low)})
        if rule=='sqrt_2sd':
            masks.update({'high_vs_partial_low':(high,low&(d.current.to_numpy()>=.32))})
        sh,sl,sr=[set(site[z]) for z in [high,low,ref]]
        common=np.isin(np.arange(k),list(sh&sl&sr))
        count.append([rule,int(high.sum()),int(low.sum()),int(ref.sum()),len(sh),len(sl),len(sr),len(sh&sr),len(sl&sr),len(sh&sl),len(sh&sl&sr)])
        for contrast,(a,c) in masks.items():
            z=Comparison(site,a,c,boot)
            meth=METHODS if contrast in (HIGH_ROW,LOW_ROW) else METHODS+EXTRA
            for method in meth:
                for scope in ['pooled','within_residue']:
                    record(rule,method,contrast,scope,z.measure(x[method],scope))
                if rule=='sqrt_2sd' and contrast in (HIGH_ROW,LOW_ROW):
                    ok=z.ok[site]
                    record(rule,method,contrast,'eligible_pool',Comparison(site,a&ok,c&ok,boot).measure(x[method],'pooled'))
                    record(rule,method,contrast,'common_sites_equal',z.measure(x[method],'common_sites_equal',common))
    res=pd.DataFrame(results,columns=['rule','score','contrast','scope','n_pos','n_neg','residues','pairs','auroc','lo','hi','valid_bootstraps'])
    pd.DataFrame(count,columns='rule high low reference high_sites low_sites ref_sites high_ref_sites low_ref_sites high_low_sites all_three_sites'.split()).to_csv(ROOT/'support.csv',index=False)
    paired=[]
    def diff(name,scope,key1,key2):
        a,aa=draws['sqrt_2sd',key1[0],key1[1],scope]
        b,bb=draws['sqrt_2sd',key2[0],key2[1],scope]
        lo,hi=np.nanquantile(aa-bb,[.025,.975])
        paired.append([name,scope,*key1,*key2,a,b,a-b,lo,hi,int(np.isfinite(aa-bb).sum())])
    for scope in ['pooled','within_residue','eligible_pool','common_sites_equal']:
        for score in METHODS:
            diff('low_minus_high_detection',scope,(score,LOW_ROW),(score,HIGH_ROW))
        if scope in ('pooled','within_residue'):
            for contrast in [DIRECTION,'high_vs_partial_low']:
                diff('margin_minus_neutral',scope,('LoGoFunc margin',contrast),('LoGoFunc neutral',contrast))
    paired=pd.DataFrame(paired,columns='comparison scope score_a contrast_a score_b contrast_b auc_a auc_b difference lo hi valid_bootstraps'.split())
    return res,paired

if __name__=='__main__':
    d=load()
    t,b=generate(d)
    d.to_csv(ROOT/'kcnh2_variants.csv',index=False)
    t.to_csv(ROOT/'kcnh2_auroc.csv',index=False)
    b.to_csv(ROOT/'kcnh2_differences.csv',index=False)
    checks={'seed':SEED,'B':B,'bounds':{k:[float(lo),float(hi) if np.isfinite(hi) else None] for k,(lo,hi) in CUTS.items()},
            'thomson_doi':'https://doi.org/10.1016/j.xhgg.2024.100270','thomson_sha256':sha(SRC/'Thomson2024.xlsx'),
            'n_cells':d.groupby('current_bin').n_cells.agg(['min','median','max']).to_dict('index'),
            'current_ranges':d.groupby('current_bin').current.agg(['min','median','max']).to_dict('index'),
            'calls':pd.crosstab(d.current_bin,d.logofunc_call).reindex(columns=['lof','neutral','gof'],fill_value=0).to_dict('index'),
            'n_above_2.08':int((d.current>2.08).sum())}
    (ROOT/'summary.json').write_text(json.dumps(checks,indent=2)+'\n')
    print(pd.read_csv(ROOT/'support.csv').to_string(index=False))
    print(t[(t.rule=='sqrt_2sd')&t.score.isin(['AlphaMissense','LoGoFunc margin','LoGoFunc neutral'])].round(4).to_string(index=False))
    print(b[b.scope.isin(['common_sites_equal','within_residue'])].round(4).to_string(index=False))
    print(d.groupby('current_bin').n_cells.agg(['min','median','max']))
    print(pd.crosstab(d.current_bin,d.logofunc_call))
