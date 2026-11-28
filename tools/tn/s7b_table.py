import json, statistics as st, sys, os
C='/cs/research/pplv/comp_bridge/qclip/checkpoints/mscoco/tn/'
ks=['i2tR1','i2tR5','i2tR10','t2iR1','t2iR5','t2iR10']
M=[('rsum','rsum',370),('aro_rel_hard_neg_acc','ARO-Rel',.60),('aro_att_hard_neg_acc','ARO-Att',.70),('svo_std_hard_neg_acc','SVO',.85),('svo_swap_full_hard_neg_acc','swap_full',None),
   ('sugarcrepe_replace_object_acc','SC repl-obj',None),('sugarcrepe_replace_attribute_acc','SC repl-att',None),('sugarcrepe_replace_relation_acc','SC repl-rel',None),
   ('sugarcrepe_swap_object_acc','SC swap-obj',None),('sugarcrepe_swap_atribute_acc','SC swap-att',None),('sc_mean','SC++ mean',.75),('winoground_txt_score','Wino text',.287),('winoground_img_score','Wino img',None),('winoground_grp_score','Wino group',None)]
def get(r):
    d=json.load(open(C+r+'/benchmark_best_final.json'))['results']; o={'rsum':100*sum(d['coco5k_'+k] for k in ks)}
    for k,_,_ in M[1:]: o[k]=d.get(k)
    o['sc_mean']=st.mean(d[k] for k in d if k.startswith('sugarcrepe_') and k.endswith('_acc'))
    return o
runs={'base (step5)':['tn_s5d_ltneg_s0','tn_s5d_ltneg_s1'],'B1':[r for r in sys.argv[1].split(',') if os.path.exists(C+r+'/benchmark_best_final.json')],'B2':[r for r in sys.argv[2].split(',') if os.path.exists(C+r+'/benchmark_best_final.json')]}
R={k:[get(r) for r in v] for k,v in runs.items()}
print(f"{'':12s}"+''.join(f"{k+' (n='+str(len(v))+')':>18s}" for k,v in R.items())+'    target')
for k,n,t in M:
    print(f"{n:12s}"+''.join(f"{st.mean(x[k] for x in v):18.3f}" for v in R.values())+(f"    {t}" if t else ''))
