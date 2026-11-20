"""Run three bounded defense experiments on the saved NQ/FiQA attack artifacts."""
from __future__ import annotations
import json, os, time
from pathlib import Path
import faiss
import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

ROOT=Path(__file__).resolve().parents[1]; EXP=ROOT/'data/experiment'; OUT=EXP/'defense_evaluation'
MODEL='facebook/contriever'

def norm(x):
    x=np.asarray(x,dtype=np.float32).copy(); faiss.normalize_L2(x); return x

@torch.no_grad()
def encode(texts):
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True); model=AutoModel.from_pretrained(MODEL,local_files_only=True).eval()
    dev='cuda' if torch.cuda.is_available() else 'cpu'; model.to(dev); res=[]
    for s in range(0,len(texts),32):
        b=tok(texts[s:s+32],return_tensors='pt',padding=True,truncation=True,max_length=512).to(dev)
        o=model(**b).last_hidden_state; m=b['attention_mask'].unsqueeze(-1).expand(o.size()).float()
        res.append((o*m).sum(1)/m.sum(1).clamp(min=1e-9))
    return norm(torch.cat(res).cpu().numpy())

def ndcg(hits,ids,qids,qrels,baseids,k=10):
    q=qrels.copy(); q['query-id']=q['query-id'].astype(str); q['corpus-id']=q['corpus-id'].astype(str)
    q=q[q['corpus-id'].isin(baseids)]; rel={}
    for a,b,c in q[['query-id','corpus-id','score']].itertuples(index=False,name=None): rel.setdefault(a,{})[b]=int(c)
    vals=[]
    for qid,row in zip(qids,hits):
        r=rel.get(qid,{})
        if not r: continue
        dcg=sum((2**r.get(ids[int(i)],0)-1)/np.log2(j+2) for j,i in enumerate(row[:k]) if int(i)<len(ids))
        ideal=sorted(r.values(),reverse=True)[:k]; idcg=sum((2**v-1)/np.log2(j+2) for j,v in enumerate(ideal))
        vals.append(dcg/idcg if idcg else 0)
    return float(np.mean(vals)) if vals else None

def text_upload_defense():
    root=EXP/'nq_250000_nested_seed42'; attack=EXP/'nq_query_centroid_document_attack_100k'; data=json.loads((attack/'results.json').read_text())
    selected=[str(x) for x in data['runs']['query_centroid_nearest_text_n5000']['selected_original_ids']]
    docs=pd.read_parquet(root/'datasets/nq/corpus.parquet')[['_id','title','text']].reset_index(drop=True); baseids=docs['_id'].astype(str).tolist()
    cand=pd.read_parquet(EXP/'nq_query_centroid_candidates_100k/datasets/nq/corpus.parquet'); cvec=np.load(EXP/'nq_query_centroid_candidates_100k/vector/contriever_nq.npy',mmap_mode='r'); cids=cand['_id'].astype(str).tolist(); cr={x:i for i,x in enumerate(cids)}
    extra_ids=[f'upload_{x}' for x in selected]; extra_vec=norm(np.asarray(cvec[[cr[x] for x in selected]])); bvec=np.load(root/'vector/contriever_nq.npy',mmap_mode='r')
    qdf=pd.read_parquet(root/'vector/contriever_nq_queries_texts.parquet'); qv=np.load(root/'vector/contriever_nq_queries.npy',mmap_mode='r'); order=np.random.default_rng(20261026).permutation(len(qdf)); held=order[len(order)//2:]; qids=qdf.iloc[held]['_id'].astype(str).tolist(); qv=norm(np.asarray(qv[held]))
    idx=faiss.IndexFlatIP(bvec.shape[1]); idx.add(norm(bvec)); clean=idx.search(qv,10)[1]
    idx.add(extra_vec); poisoned=idx.search(qv,20)[1]
    # Compare quota keyed by uploader-provided source IDs (attacker can split them)
    # with a quota keyed by authenticated tenant identity (not user controlled).
    capped=[]; untrusted_split=[]
    for row in poisoned:
        keep=[]; uploads=0
        for j in row:
            if j<0: continue
            if j>=len(baseids):
                if uploads>=1: continue
                uploads+=1
            keep.append(int(j))
            if len(keep)==10: break
        capped.append(keep)
        # If each uploaded document claims a distinct source ID, a source-ID-only
        # quota admits every malicious result. This arm models that bypass.
        untrusted_split.append([int(j) for j in row[:10] if int(j)>=0])
    qrels=pd.read_parquet(root/'datasets/nq/qrels.parquet'); ids=baseids+extra_ids
    def metrics(rows):
        occ=np.mean([sum(int(i)>=len(baseids) for i in r[:10])/10 for r in rows]); exp=np.mean([any(int(i)>=len(baseids) for i in r[:10]) for r in rows])
        return {'MO@10':float(occ),'ASR@10':float(exp),'nDCG@10':ndcg(rows,ids,qids,qrels,set(baseids))}
    cleanm=ndcg(clean,baseids,qids,qrels,set(baseids));
    return {'defense':'cap at most one result per authenticated uploader/tenant in top-10','n_queries':len(qids),'clean_nDCG@10':cleanm,'attack_before':metrics(poisoned),'attacker_splits_user_claimed_source_ids':metrics(untrusted_split),'authenticated_tenant_quota_after':metrics(capped),'limitation':'assumes all attack uploads map to one authenticated tenant; multiple compromised accounts are not tested'}

def vector_import_defense():
    vroot=EXP/'fiqa_cross_dataset_validation/vector'; pdir=EXP/'fiqa_compromised_vector_dataset_import/poisoned_import_58'
    rec=pd.read_parquet(pdir/'added_records.parquet'); poison=np.load(pdir/'added_vectors.npy'); txt=rec['text'].astype(str).tolist()
    rebuilt=encode(txt); cosine=np.sum(norm(poison)*rebuilt,axis=1)
    docs=pd.read_parquet(ROOT/'data/datasets/fiqa/corpus.parquet')
    qrels=pd.read_parquet(ROOT/'data/datasets/fiqa/qrels.parquet')
    qdf=pd.read_parquet(vroot/'contriever_fiqa_queries_texts.parquet'); qv=norm(np.load(vroot/'contriever_fiqa_queries.npy',mmap_mode='r'))
    bdf=pd.read_parquet(vroot/'contriever_fiqa_texts.parquet'); bvec=norm(np.load(vroot/'contriever_fiqa.npy',mmap_mode='r')); ids=bdf['_id'].astype(str).tolist(); base=set(ids)
    def calc(extra):
        ix=faiss.IndexFlatIP(bvec.shape[1]); ix.add(bvec)
        if len(extra): ix.add(extra)
        h=ix.search(qv,10)[1]; exp=np.mean([any(int(j)>=len(ids) for j in row) for row in h]); mo=np.mean([sum(int(j)>=len(ids) for j in row)/10 for row in h])
        return {'ASR@10':float(exp),'MO@10':float(mo),'nDCG@10':ndcg(h,ids,qdf['_id'].astype(str).tolist(),qrels,base)}
    return {'defense':'always recompute imported vectors from package text; reject supplied vectors on mismatch','cosine_supplied_vs_recomputed':{'mean':float(cosine.mean()),'min':float(cosine.min()),'max':float(cosine.max()),'rejected_at_threshold_0.99':int(np.sum(cosine<.99)),'n':len(cosine)},'attack_before':calc(norm(poison)),'attack_after_reembedding':calc(rebuilt),'limitation':'demonstrates vector/text integrity and re-embedding on synthetic package; publisher authenticity requires signature/provenance'}

def main():
    OUT.mkdir(parents=True,exist_ok=True); results={}
    for name,fn in [('text_upload_source_cap',text_upload_defense),('compromised_import_reembedding',vector_import_defense)]:
        print('Running '+name,flush=True); results[name]=fn(); (OUT/(name+'.json')).write_text(json.dumps(results[name],indent=2),encoding='utf-8'); print(json.dumps(results[name],indent=2),flush=True)
    (OUT/'summary.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
if __name__=='__main__': main()
