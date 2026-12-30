"""Optional fetch. Regenerate the compact KCNH2 score snapshot used offline by current.py."""
from pathlib import Path
import argparse, hashlib, json, subprocess, tempfile, sys, shutil
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent
SRC = ROOT / 'source'
MANUSCRIPT = ROOT.parent.parent
sys.path.insert(0,str(MANUSCRIPT / 'analysis'))
import a0_scores as api

REGION = '7:150944064-150978394'
TRANSCRIPT = 'ENST00000262186'
RAW = ['#chr','pos(1-based)','ref','alt','genename','Ensembl_transcriptid','MANE','HGVSp_VEP']
SCORE = {'alphamissense':'AlphaMissense_score','esm1b_llr':'ESM1b_score','revel':'REVEL_score',
         'mutpred2':'MutPred2_score','primateai':'PrimateAI_score','cadd_phred':'CADD_phred'}
LG = ['logofunc_neutral','logofunc_gof','logofunc_lof']

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def assay():
    df = pd.read_excel(SRC/'Ng2022_KCNH2_TableS1.xlsx',sheet_name='Table S1',header=3)
    assert list(df.columns[[1,2,8,9,10,11]]) == ['KCNH2','n','Current density','Deactivation','Inactivation','from WT']
    df = df[df.iloc[:,0].notna()].copy()
    assert df.iloc[:,0].tolist() == list(range(1,459))
    d = pd.DataFrame({'hgvs_protein':df.KCNH2,'variant':df.KCNH2.map(api.one_letter),
                      'current':pd.to_numeric(df['Current density']),'n_cells':df.n.astype(int),
                      'deactivation':pd.to_numeric(df['Deactivation'].mask(df['Deactivation']=='X')),
                      'inactivation':pd.to_numeric(df['Inactivation'].mask(df['Inactivation']=='X')),
                      'dv':pd.to_numeric(df['from WT'].mask(df['from WT']=='X'))})
    d['position'] = d.variant.str.extract(r'(\d+)')[0].astype(int)
    assert len(d) == d.variant.nunique() == 458
    assert set(d.position) == set(range(27,104))
    assert (d.current <= .61).sum() == 190 and d.n_cells.min()==13 and d.n_cells.max()==97
    assert np.max(abs(np.sqrt(d.current)-np.sqrt(d.current).round(4)))<1e-12
    return d

def fetch(folder):
    for name, url in [('KCNH2_dbnsfp.tsv',api.DBNSFP),('KCNH2_lgf.tsv',api.LOGOFUNC)]:
        idx=Path(api.ROOT)/(url.split('/')[-1]+'.tbi')
        if idx.exists(): shutil.copy2(idx,folder/idx.name)
        with (folder/name).open('wb') as f:
            subprocess.run(['tabix',url,REGION],cwd=folder,stdout=f,check=True,timeout=600)

def prepare(folder):
    assay_df=assay()
    valid=set(assay_df.hgvs_protein)
    header=MANUSCRIPT/'data/dbnsfp_header.tsv'
    names=header.read_text().strip().split('\t')
    db=pd.read_csv(folder/'KCNH2_dbnsfp.tsv',header=None,sep='\t',names=names,usecols=RAW+list(SCORE.values()),dtype=str,keep_default_na=False)
    out=[]
    for item in db.to_dict(orient='records'):
        tt=item['Ensembl_transcriptid'].split(';')
        if TRANSCRIPT not in tt: continue
        i=tt.index(TRANSCRIPT)
        assert item['genename'].split(';')[i]=='KCNH2' and item['MANE'].split(';')[i]=='Select'
        v=item['HGVSp_VEP'].split(';')[i]
        if v not in valid:continue
        row={'variant':api.one_letter(v),'enst':TRANSCRIPT,'grch38':'_'.join(item[k] for k in RAW[:4])}
        for key,col in SCORE.items():
            row[key]=api.at(item[col],0 if key in ['primateai','cadd_phred'] else i)
        out.append(row)
    kept=pd.DataFrame(out)
    lf=pd.read_csv(folder/'KCNH2_lgf.tsv',sep='\t',header=None,names=['chr','pos','ref','alt','grch38','call']+LG,dtype={'chr':str})
    assert (lf[LG].idxmax(axis=1)=="logofunc_"+lf.call.str.lower()).all()
    lf["grch38"]=lf.grch38.str.replace("-","_",regex=False)
    assert (lf.grch38==lf[['chr','pos','ref','alt']].astype(str).agg('_'.join,axis=1)).all()
    assert set(kept.variant)==set(assay_df.variant)
    data=kept.merge(lf[['grch38']+LG],on='grch38',how='left',validate='one_to_one')
    print('Missing scores by column',data.isna().sum().to_dict())
    assert np.allclose(data[LG].sum(axis=1),1)
    assert data.groupby('variant').alphamissense.nunique().max()==1
    output=SRC/'KCNH2_alleles.csv'
    data.to_csv(output,index=False)
    provenance={'assay':'https://doi.org/10.1016/j.ajhg.2022.05.003','source':'Table S1, sheet Table S1, nonempty serial IDs 1 to 458','grch38':REGION,'transcript':TRANSCRIPT,
        'dbNSFP':'dbNSFP 5.3.1a, academic access using analysis/a0_scores.py','logofunc':'https://doi.org/10.5281/zenodo.10126185',
        'controls':'https://pmc-oa-opendata.s3.amazonaws.com/PMC10840334.1/mmc2.xlsx',
        'db_rows':len(db),'lgf_rows':len(lf),'assayed_variants':len(assay_df),'alleles':len(data),
        'sha256':{f.name:sha(f) for f in [SRC/'Ng2022_KCNH2_TableS1.xlsx',SRC/'Thomson2024.xlsx',header,folder/'KCNH2_dbnsfp.tsv',folder/'KCNH2_lgf.tsv',output]}}
    (SRC/'sources.json').write_text(json.dumps(provenance,indent=2)+'\n')
    print(provenance)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--raw-dir',type=Path,help='Local cache of tabix slices (KCNH2_dbnsfp.tsv and KCNH2_lgf.tsv)')
    args=p.parse_args()
    if args.raw_dir: prepare(args.raw_dir)
    else:
        with tempfile.TemporaryDirectory() as temp:
            fetch(Path(temp))
            prepare(Path(temp))
