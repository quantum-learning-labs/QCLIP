"""What does an average COCO test caption name?  (parsed val2017 captions used everywhere in this report)   prints only; CPU only     arr_shape.py <struct pickle>"""
import pickle, sys
S = [s for ss in pickle.load(open(sys.argv[1], 'rb'))['coco5k'] for s in ss]; n = len(S); N = [len(s['nouns']) for s in S]; A = [sum(len(x) for x in s['mods']) for s in S]; H = [sum(len(x) > 0 for x in s['mods']) for s in S]; F = [len(s['frames']) for s in S]
av = lambda x: sum(x) / n; d = lambda x: ' '.join('%.2f' % (sum(min(h, 3) == k for h in x) / n) for k in range(4)); print(f'{n} parsed captions: nouns {av(N):.2f}, attributes {av(A):.2f} on {av(H):.2f} nouns, relations {av(F):.2f}'); print('nouns with an attribute 0/1/2/3+:', d(H), '  relations 0/1/2/3+:', d(F))
