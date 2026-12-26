"""arr_own.py with GPT-2 (fine-tuned on COCO captions) as the text-only guess: ceiling of OUR form when only questions whose nouns are read on two different boxes can be answered.   arr_own2.py <seed> -> out/gg/arr/own2_s<seed>.json"""
import os, sys, json
here = os.path.dirname(os.path.abspath(__file__)); src = open(os.path.join(here, 'arr_score.py')).read(); seed_ = sys.argv[1]; cut = src.index('# one bit = half the gallery'); go = src.index("# perfect reader of the arrangement on top of the words"); end = src.index("print('share of open questions the photo settles")
exec(compile(src[:cut] + "g = torch.Generator(device=dev).manual_seed(1)\n" + src[go:end], 'arr_score_part', 'exec'))
Z = torch.load(OUT + 'lm.pt', weights_only=False)['lp']; two = ('holder', 'direction'); box = {k: json.load(open(f'{OUT}form_s{seed_}.json'))[k]['groups']['on two different boxes']['share'] for k in two}
for k in two: cs = [c for c, q in Z if q == k]; lists[k] = (torch.tensor(cs, device=dev), torch.tensor([Z[c, k] for c in cs], device=dev))
print('questions', {k: len(lists[k][0]) for k in two}, 'mean bits per caption', {k: round(-lists[k][1].sum().item() / len(ci) / math.log(2), 3) for k in two})
perfect('GPT-2: all questions, visible as often as people agree', two, share); perfect('GPT-2: only questions on two boxes, visible as often as people agree', two, {k: share[k] * box[k] for k in two}); json.dump({k: v for k, v in R.items() if k.startswith('GPT-2')}, open(f'{OUT}own2_s{seed_}.json', 'w'), indent=1); print('OWN2 DONE')
