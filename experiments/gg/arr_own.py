"""Ceiling of OUR form: by Theorem 4 an arrangement question can only be answered when the two nouns are read on two different boxes.  A perfect reader that answers exactly those questions (and only if the photo settles them), on C256's own words.
   arr_own.py <seed>   -> out/gg/arr/own_s<seed>.json       needs form_s<seed>.json, people.json, guess.pt"""
import os, sys, json
here = os.path.dirname(os.path.abspath(__file__)); src = open(os.path.join(here, 'arr_score.py')).read(); seed_ = sys.argv[1]; cut = src.index('# one bit = half the gallery'); go = src.index("# perfect reader of the arrangement on top of the words"); end = src.index("print('share of open questions the photo settles")
exec(compile(src[:cut] + "g = torch.Generator(device=dev).manual_seed(1)\n" + src[go:end], 'arr_score_part', 'exec'))
two = ('holder', 'direction'); box = {k: json.load(open(f'{OUT}form_s{seed_}.json'))[k]['groups']['on two different boxes']['share'] for k in two}; print('read on two different boxes:', box)
perfect('all questions, visible as often as people agree', two, share); perfect('only questions on two boxes, visible as often as people agree', two, {k: share[k] * box[k] for k in two}); perfect('only questions on two boxes, all visible', two, box); perfect('only half of those answered', two, {k: share[k] * box[k] / 2 for k in two})
json.dump(R, open(f'{OUT}own_s{seed_}.json', 'w'), indent=1); print('OWN DONE')
