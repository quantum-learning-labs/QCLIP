"""Every intermediate quantity of a trained GG model on a few real COCO val photos (for the explainer page)."""
import sys, os, json, pickle, collections, math, zipfile, torch, copy
sys.path.insert(0, os.path.dirname(__file__)); import gg as G
dev='cuda'; D=G.D; run=sys.argv[1]; ids=[int(x) for x in sys.argv[2].split(',')]
st=pickle.load(open(G.ST,'rb')); cn,cm,ct=collections.Counter(),collections.Counter(),collections.Counter()
for ss in st['train']:
    for s in ss: cn.update(s['nouns']); cm.update(w for ms in s['mods'] for w in ms); ct.update(t for _,p,_ in s['frames'] for t in p.split())
V={'n':G.Vocab(cn,3000),'m':G.Vocab(cm,2000),'t':G.Vocab(ct,2000)}
a=json.loads(open(f'out/gg/runs/{run}/log.txt').readline()[5:].replace("'",'"').replace('True','true').replace('False','false'))
m=G.GG(V,a['arm'],d=a['d'],noglobal=a.get('noglobal',False)).to(dev); m.load_state_dict(torch.load(f'out/gg/runs/{run}/best.pt',map_location=dev)); m.eval()
S=G.sites(D+'react/graphs_eval.pt',D+'react/crops_eval.pt'); df=pickle.load(open(D+'mscoco/processed/validation.pkl','rb')); mm=torch.load(D+'react/img_coco_val2017.pt',weights_only=False)
rows=torch.tensor([int(mm[int(i)]) for i in df['image_id']]); idl=[int(i) for i in df['image_id']]; out={}; z=zipfile.ZipFile(D+'mscoco/raw/images/val2017.zip'); os.makedirs('out/gg/viz',exist_ok=True)
r3=lambda t:[round(float(x),4) for x in t]
def lls(caps,rw): 
    C=[c.to(dev) for c in G.encode_all(caps,V)]; u,inv=torch.unique(rw,return_inverse=True); return m.loglik(m.image_state(S,u,dev),C,inv.to(dev))
for iid in ids:
    i=idl.index(iid); open(f'out/gg/viz/{iid}.jpg','wb').write(z.read(f'val2017/{iid:012d}.jpg')); row=rows[i:i+1]; s0=m.image_state(S,row,dev); T=m.tables(s0['phi']); val=s0['valid'][0]; M=int(val.sum()); vi=val.nonzero()[:,0]
    o={'flickr':df['flickr_url'].iloc[i],'license':int(df['license'].iloc[i]),'wh':[int(df['width'].iloc[i]),int(df['height'].iloc[i])],'boxes':S['box'][row[0]][:M-2].tolist(),'det':r3(S['geom'][row[0]][:M-2,5]),'pi':r3(s0['logpi'][0,vi].exp()),'phi':[r3(p) for p in s0['phi'][0,vi]],'caps':[]}
    for h in 'nm': o['top_'+h]=[[(V[h].words[k],round(float(p),4)) for p,k in zip(*T[h][0,v].exp().topk(8))] for v in vi]
    with torch.no_grad():
        for text,s in zip(df['captions'].iloc[i],st['coco5k'][i]):
            if len(s['nouns'])!=2 or len(s['frames'])!=1: continue
            vs={'true':s}; q=copy.deepcopy(s); f=q['frames'][0]; q['frames']=[(f[2],f[1],f[0])]; vs['role_swap']=q
            if s['mods'][0]!=s['mods'][1]: q=copy.deepcopy(s); q['mods']=q['mods'][::-1]; vs['mod_swap']=q
            c={'text':text}
            for k,v in vs.items():
                C=[x.to(dev) for x in G.encode_all([v],V)]; n=C[0][0]; e=m.eta(s0['phi'],C[3])[0,0,vi]; ij=[(x,y) for x in vi.tolist() for y in vi.tolist()]
                ex=torch.full((len(ij),G.K+1,s0['phi'].shape[1]),float(G.NEG),device=dev); ex[:,2:]=0
                for r,(x,y) in enumerate(ij): ex[r,0,x]=0; ex[r,1,y]=0
                J=m.loglik(s0,[x.expand(len(ij),*x.shape[1:]) for x in C],torch.zeros(len(ij),dtype=torch.long,device=dev),extra=ex).reshape(M,M); tot=m.loglik(s0,C,torch.zeros(1,dtype=torch.long,device=dev))
                P=(J-tot).exp(); al=torch.cat([lls([v]*500,rows[j:j+500]) for j in range(0,5000,500)]); tk=[x for x in C[3][0,0].tolist() if x>=0]
                c[k]=dict(struct=v,logp=float(tot),check=float(P.sum()),post=[r3(x) for x in P],noun=[r3(T['n'][0,vi,n[q]].exp()) for q in (0,1)],
                    mods=[[(V['m'].words[w],r3(T['m'][0,vi,w].exp())) for w in C[1][0,q].tolist() if w>=0] for q in (0,1)],eta=r3(e),role=[r3(x) for x in torch.sigmoid(e[:,None]-e[None])],
                    pred=[[r3(x) for x in T['t'][0][vi][:,vi][:,:,w].exp()] for w in tk],rank=int((al>tot).sum())+1,all_mean=float(al.mean()),all_q=r3(al.quantile(torch.tensor([.01,.05,.25,.5,.75,.95,.99],device=dev))),hist=torch.histc(al,40,float(al.min()),float(al.max())).tolist(),hist_rng=[float(al.min()),float(al.max())])
            o['caps'].append(c)
    out[iid]=o
    for c in o['caps']: print(iid,c['text'],{k:(round(v['logp'],2),v['rank'],round(v['check'],3)) for k,v in c.items() if k!='text'},flush=True)
json.dump(dict(run=run,img=out),open(f'out/gg/viz/{run}.json','w')); print('DONE')
