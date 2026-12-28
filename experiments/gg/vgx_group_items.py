"""Regrouping test items: two instances of a noun in one photo, each with two facts of its own (Visual Genome labels) -> out/gg/vgx/group_items.json"""
import json, collections, itertools, os, time, torch, random, pickle
t0=time.time(); D='/cs/research/pplv/comp_bridge/qclip/data/'
mp=lambda f:set(int(k) for k in torch.load(f'{D}react/{f}.pt',weights_only=False))
vgx=mp('img_vgx'); aro=mp('img_aro')
R=json.load(open(D+'vg/raw/relationships.json'))
ACT=('holding','carrying','riding','sitting on','sitting in','standing on','lying on','laying on','sits on','rides','holds','swinging','hitting','throwing','catching','pulling','pushing','eating','drinking','reading','using','looking at','talking on','walking','feeding','petting','kicking','leaning on','next to','beside','near','behind','in front of','under','touching','flying','playing with','standing next to','standing by','by')
PART=set('hair head hand hands arm arms leg legs face eye eyes nose ear ears mouth foot feet tail neck finger shoulder beard mustache wheel wheels tire tires window windows shadow ground grass floor field snow water beach street road sand dirt sidewalk court background shirt pants shorts jacket hat cap shoes shoe jeans coat helmet glasses sunglasses tie dress gloves uniform'.split())
def iou(a,b):
    x=max(0,min(a[0]+a[2],b[0]+b[2])-max(a[0],b[0])); y=max(0,min(a[1]+a[3],b[1]+b[3])-max(a[1],b[1])); i=x*y; return i/max(1e-9,a[2]*a[3]+b[2]*b[3]-i)
nm=lambda o:(o.get('name') or (o.get('names') or [''])[0]).lower().strip(); bx=lambda s:(s['x'],s['y'],s['w'],s['h'])

import math
def put(L,b,q=None):
    for z in L:
        if iou(z[0],b)>.5:
            if q: z[1].append(q)
            return
    L.append([b,[q] if q else []])
WEAR=('wearing','wears','in','with','has','have','having')
def gap(a,b):       # distance between two boxes over the size of the hub box
    dx=max(0,max(a[0],b[0])-min(a[0]+a[2],b[0]+b[2])); dy=max(0,max(a[1],b[1])-min(a[1]+a[3],b[1]+b[3])); return math.hypot(dx,dy)/max(1,math.sqrt(a[2]*a[3]))
def cen(a,b): return math.hypot(a[0]+a[2]/2-b[0]-b[2]/2,a[1]+a[3]/2-b[1]-b[3]/2)/max(1,math.sqrt(a[2]*a[3]))
def delta(sites,x,y,dist,k=2.):
    f=[math.exp(-k*dist(s,x)) for s in sites]; g=[math.exp(-k*dist(s,y)) for s in sites]; n=len(sites); return math.log(sum(a*b for a,b in zip(f,g))/n)-math.log(sum(f)/n)-math.log(sum(g)/n)
random.seed(0); T={}; Q=collections.Counter()
for im in R:
    i=im['image_id']; pool=0 if i in vgx else 1 if i in aro else 2
    cnt=collections.defaultdict(list)
    for r in im['relationships']:
        for o in (r['subject'],r['object']): put(cnt[nm(o)],bx(o))
    for mode in ('strict','loose'):
        inst=collections.defaultdict(list)
        for r in im['relationships']:
            s,o,p=r['subject'],r['object'],r['predicate'].lower().strip(); n,m=nm(s),nm(o)
            if not n or not m or n==m or n in PART or len(cnt[m])!=1: continue
            if mode=='strict' and (p not in ACT or m in PART): continue
            put(inst[n],bx(s),(p,m,bx(o)))
        for n,v in inst.items():
            if len(cnt[n])<2: continue
            c=[]
            for (b1,q1),(b2,q2) in itertools.combinations(v,2):
                if iou(b1,b2)>=.3: continue
                m1={q[1] for q in q1}; m2={q[1] for q in q2}
                q1_=[q for q in q1 if q[1] not in m2]; q2_=[q for q in q2 if q[1] not in m1]
                for x,y in itertools.combinations(q1_,2):
                    for z,w in itertools.combinations(q2_,2):
                        if len({x[1],y[1],z[1],w[1]})==4 and all(iou(a[2],b[2])<.5 for a,b in itertools.combinations((x,y,z,w),2)): c.append((n,x,y,z,w))
            if c: T.setdefault((mode,pool),[]).append((i,random.choice(c),[z[0] for z in cnt[n]],len(c)))

import re
SZ={x['image_id']:(x['width'],x['height']) for x in json.load(open(D+'vg/raw/image_data.json'))}
json.dump([dict(i=i,pool=pool,size=SZ[i],noun=c[0],men=S,facts=[dict(p=q[0],o=q[1],box=q[2]) for q in c[1:]],n=k) for (mode,pool),t in sorted(T.items()) if mode=='loose' and pool<2 for i,c,S,k in t],open('/cs/research/pplv/comp_bridge/qclip_wt/gg/out/gg/vgx/group_items.json','w')); print('GROUP ITEMS',{k:len(v) for k,v in T.items()},'%.0fs'%(time.time()-t0))
