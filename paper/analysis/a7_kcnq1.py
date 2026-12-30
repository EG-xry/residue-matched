"""Exploratory external benchmark. See replication/kcnq1/PLAN.md.
Run after a0. A missing public input may be retrieved with --fetch.
"""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import a0_scores as db
from a1_build_kcnq4_table import one_letter, pick
from a2_kcnq4_tests import Boot, PREDICTORS, ci
from a5_kcnq4_followup import strata, within_residue

BASE = Path(__file__).resolve().parents[1]
SRC = BASE / 'replication' / 'kcnq1'
SUP = BASE / 'supplement'
N, SEED = 5000, 20261212
MANE = 'ENST00000155840'
REGION = '11:2440000-2860000'
GITHUB = 'https://raw.githubusercontent.com/GlazerLab/KCNQ1_MAVE/a174fe641d07000d98495af0eff8bd638fedf322/Analysis/'
RAW, PRED = 'KCNQ1Scores2_6.1.26.csv', 'KCNQ1_compPred.csv'
URLS = {RAW:GITHUB+RAW, PRED:GITHUB+PRED, 'P51787.json':'https://rest.uniprot.org/uniprotkb/P51787.json',
        'DBNSFP.tsv':db.DBNSFP, 'LOGOFUNC.tsv':db.LOGOFUNC}
CONTRASTS = {'high_normal':(['high'],['normal']), 'low_normal':(['partial','low'],['normal']),
             'high_low':(['high'],['low','partial']), 'high_partial':(['high'],['partial'])}

def inputs(fetch):
    manifest=json.loads((SRC/'sha256.json').read_text())
    for name,url in URLS.items():
        p=SRC/name
        if not p.exists() and fetch:
            if name.endswith('.tsv'):
                db.tabix(url, REGION, str(p))
            else:
                with urllib.request.urlopen(url,timeout=60) as r: p.write_bytes(r.read())
        if hashlib.sha256(p.read_bytes()).hexdigest()!=manifest[name]:
            raise ValueError(f'Changed reference input {name}, review before recomputing')

def scores(seq):
    hdr=(BASE/'data/dbnsfp_header.tsv').read_text().strip().split('\t')
    d=pd.read_csv(SRC/'DBNSFP.tsv',sep='\t',header=None,names=hdr,usecols=db.USE,dtype=str)
    z=[]
    for row in d.to_dict('records'):
        tx=row['Ensembl_transcriptid'].split(';')
        if MANE not in tx: continue
        i=tx.index(MANE)
        h=row['HGVSp_VEP'].split(';')
        aa=one_letter(h[i] if i<len(h) else h[0])
        if aa is None: continue
        assert seq[int(aa[1:-1])-1]==aa[0]
        key='_'.join(row[k] for k in ['#chr','pos(1-based)','ref','alt'])
        z.append(dict(mutation=aa,key=key,am_db=pick(row['AlphaMissense_score'],i),
                      esm1b_neg_llr=-pick(row['ESM1b_score'],i),revel=pick(row['REVEL_score'],i),
                      mutpred2=pick(row['MutPred2_score'],i),primateai=pick(row['PrimateAI_score'],0),
                      cadd_phred=pick(row['CADD_phred'],0)))
    lg=pd.read_csv(SRC/'LOGOFUNC.tsv',sep='\t',header=None,
                   names=['chr','pos','ref','alt','key','call','neutral','gof','lof'])
    # The optional identifier uses two separators in this release (e.g. P53A).
    genomic=lg[['chr','pos','ref','alt']].astype(str).agg('_'.join,axis=1)
    assert genomic.equals(lg.key.str.replace('-','_',regex=False))
    lg['key']=genomic
    merged=pd.DataFrame(z).merge(lg[['key','neutral','gof','lof']],how='left',on='key',validate='one_to_one')
    assert merged[['neutral','gof','lof']].notna().all().all()
    assert np.allclose(merged[['neutral','gof','lof']].dropna().sum(axis=1),1)
    x=merged.groupby('mutation')
    means=x.mean(numeric_only=True)
    means['snvs']=x.size()
    means['snv_keys']=x.key.agg('|'.join)
    return means.reset_index()

def prepare():
    u=json.loads((SRC/'P51787.json').read_text())
    assert any(m['database']=='MANE-Select' and m['id'].split('.')[0]==MANE for m in u['uniProtKBCrossReferences'])
    seq=u['sequence']['value']
    raw=pd.read_csv(SRC/RAW)
    syn=raw[raw.mut_type=='synon'].function_score.dropna()
    s=raw[raw.mut_type=='missense']
    assert s.loc[s.drugBindingTF,'function_score'].isna().all()
    lower,upper=np.round(syn.mean()+np.array([-1.96,1.96])*syn.std(),3)
    assert (lower,upper)==(.580,1.391)
    t=s.dropna(subset=['function_score']).copy()
    assert all(seq[r.pos-1]==r.orig and r.mutation==r.orig+str(r.pos)+r.new for r in t.itertuples())
    t=t[['mutation','pos','function_score','function_score_sem','peakCurrent_lit']].rename(columns={'pos':'position'})
    t=t.merge(pd.read_csv(SRC/PRED)[['mutation','alpha_missense']],on='mutation',how='left',
              validate='one_to_one').rename(columns={'alpha_missense':'alphamissense'})
    t=t.merge(scores(seq),how='left',on='mutation',validate='one_to_one')
    matched=t.dropna(subset=['am_db','alphamissense'])
    delta=(matched.am_db-matched.alphamissense).abs().max()
    print('Matched AlphaMissense',len(matched),'max absolute difference',delta,flush=True)
    assert len(matched)>2700 and delta<1e-6
    assert t.loc[t.alphamissense.isna(),'position'].eq(1).all()
    t['logofunc_path']=1-t.neutral
    t['margin']=t.gof-t.lof
    t['conditional']=t.gof/(t.gof+t.lof)
    f=t.function_score
    assert not f.isin([.25,lower,upper]).any()
    t['assay_class']=np.select([f<.25,f<lower,f>upper],['low','partial','high'],'normal')
    t['strict_high']=(f-2*t.function_score_sem>upper)
    counts=t.assay_class.value_counts().to_dict()
    assert counts=={'low':1362,'partial':1259,'normal':8010,'high':339}
    c=t.dropna(subset=['peakCurrent_lit'])
    out={'all_classes':counts,'assayed':len(t),'n_syn':len(syn),'syn_high':int((syn>upper).sum()),
         'syn_low':int((syn<lower).sum()),'flagged_unscored':int(s.drugBindingTF.sum()),
         'high_pct':100*counts['high']/len(t),'syn_high_pct':float(100*(syn>upper).mean()),
         'am_overlap':len(matched),'am_max_error':float(delta),'am_count':int(t.alphamissense.notna().sum()),
         'strict_count':int(t.strict_high.sum()),'peak_overlap':len(c),
         'peak_rho':float(spearmanr(c.peakCurrent_lit,c.function_score).statistic)}
    return t.sort_values(['position','mutation']).reset_index(drop=True),out

def estimate(p,v,**extra):
    lo,hi=ci(v)
    return dict(estimate=float(p),lo=lo,hi=hi,n_boot=int(np.isfinite(v).sum()),**extra)

def bench(t,full):
    boot=Boot(t,n=N,seed=SEED)
    d=boot.df
    sites,idx=np.unique(d.position,return_index=True)
    mult=boot.W[:,idx]
    lookup={k:i for i,k in enumerate(sites)}
    saved={}
    def put(scope,contrast,score,result):
        saved.setdefault(scope,{}).setdefault(contrast,{})[score]=result
    for score,col in ({'AlphaMissense':'alphamissense'} if full else PREDICTORS).items():
        per_site={}
        by_scope={'pooled':{},'eligible':{},'within':{}}
        for con,(a,b) in CONTRASTS.items():
            k=d[col].notna() & d.assay_class.isin(a+b)
            nsite=int(d.loc[k,'position'].nunique())
            p,v,na,nb=boot.auc(col,a,b)
            put('pooled',con,score,estimate(p,v,n_sites=nsite,n_pos=na,n_neg=nb))
            by_scope['pooled'][con]=(p,v)
            p,v,ns,na,nb=within_residue(d,col,a,b,mult,lookup)
            put('within',con,score,estimate(p,v,n_sites=ns,n_pos=na,n_neg=nb))
            by_scope['within'][con]=(p,v)
            if con in ['low_normal','high_normal']:
                g=strata(d,col,a,b)
                per_site[con]=g
                d['_eligible']=d[col].where(d.position.isin(g))
                p,v,na,nb=boot.auc('_eligible',a,b)
                put('eligible',con,score,estimate(p,v,n_sites=len(g),n_pos=na,n_neg=nb))
                by_scope['eligible'][con]=(p,v)
        for scope,parts in by_scope.items():
            low,low_b=parts['low_normal']
            high,high_b=parts['high_normal']
            put(scope,'low_minus_high',score,estimate(low-high,low_b-high_b))
        hi,lo=per_site['high_normal'],per_site['low_normal']
        shared=sorted(hi.keys() & lo.keys())
        w=mult[:,[lookup[i] for i in shared]].astype(float)
        arr=np.array([lo[i][0]-hi[i][0] for i in shared])
        put('common','low_minus_high',score,estimate(arr.mean(),(w@arr)/w.sum(1),n_sites=len(arr)))
    if full:
        d['_strict']=d.alphamissense.where(d.strict_high | (d.assay_class=='normal'))
        a,b=CONTRASTS['high_normal']
        p,v,na,nb=boot.auc('_strict',a,b)
        put('strict_pooled','high_normal','AlphaMissense',estimate(p,v,n_pos=na,n_neg=nb,
            n_sites=int(d.loc[d._strict.notna(),'position'].nunique())))
        if na and len(strata(d,'_strict',a,b)):
            p,v,ns,na,nb=within_residue(d,'_strict',a,b,mult,lookup)
            put('strict_within','high_normal','AlphaMissense',estimate(p,v,n_sites=ns,n_pos=na,n_neg=nb))
    else:
        for con in ['high_low','high_partial']:
            a,b=CONTRASTS[con]
            for scope in ['pooled','within']:
                refs={}
                for col in ['neutral','margin','conditional','gof']:
                    if scope=='pooled':
                        p,v,na,nb=boot.auc(col,a,b)
                        ns=int(d.loc[d[col].notna() & d.assay_class.isin(a+b),'position'].nunique())
                    else:
                        p,v,ns,na,nb=within_residue(d,col,a,b,mult,lookup)
                    refs[col]=(p,v)
                    put(scope,con,col,estimate(p,v,n_sites=ns,n_pos=na,n_neg=nb))
                p,v=refs['margin']
                pn,vn=refs['neutral']
                put(scope,con,'margin_minus_neutral',estimate(p-pn,v-vn,n_sites=ns,n_pos=na,n_neg=nb))
    return saved

def main():
    arg=argparse.ArgumentParser()
    arg.add_argument('--fetch',action='store_true')
    inputs(arg.parse_args().fetch)
    t,out=prepare()
    snv=t[t.snvs.notna()].copy()
    out.update(snv_count=len(snv),snv_classes=snv.assay_class.value_counts().to_dict(),
               snv_sites=int(snv.position.nunique()),snv_min=int(snv[list(PREDICTORS.values())].count().min()),
               all_sites=int(t.position.nunique()))
    print(out,flush=True)
    t.rename(columns={c:'q1_'+c for c in t}).to_csv(SUP/'Table_S9a_kcnq1.csv',index=False)
    rows=[]
    for key,df in [('snv',snv),('all',t)]:
        z=out[key]=bench(df,key=='all')
        for scope,sets in z.items():
            for con,entry in sets.items():
                for score,v in entry.items():
                    rows.append(dict(q1_set=key,q1_comparison=scope,q1_contrast=con,q1_score=score,**v))
        print(key,z['pooled']['high_normal']['AlphaMissense'],z['within']['high_normal']['AlphaMissense'],flush=True)
    pd.DataFrame(rows).rename(columns={'estimate':'q1_estimate'}).to_csv(SUP/'Table_S9b_kcnq1_auroc.csv',index=False)
    (BASE/'results/kcnq1.json').write_text(json.dumps(out,allow_nan=False,indent=2)+'\n')

if __name__=='__main__':
    main()
