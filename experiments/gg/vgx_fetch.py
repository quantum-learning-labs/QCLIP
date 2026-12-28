"""Fetch the photos of out/gg/vgx/items.json from the Visual Genome site into ONE zip (file quota), and copy the photos of the first test out of the ARO zip as a pipeline control.  Resumes.   -> data/vg/natural_pairs.zip"""
import json, sys, time, zipfile, urllib.request; from concurrent.futures import ThreadPoolExecutor
D = '/cs/research/pplv/comp_bridge/qclip/data/'; I = json.load(open('out/gg/vgx/items.json')); Z = D + 'vg/natural_pairs.zip'; z = zipfile.ZipFile(Z, 'a', zipfile.ZIP_STORED); have = set(z.namelist()); t0 = time.time()
def get(i):
    for k in range(4):
        try:
            b = urllib.request.urlopen(I['url'][str(i)], timeout=30).read()
            if b[:2] == b'\xff\xd8' and len(b) > 2000: return i, b
        except Exception as e: err = e
        time.sleep(1.5 * (k + 1))
    return i, None
want = [i for i in I['photos'] if f'{i}.jpg' not in have]; bad = []; print('to fetch', len(want), flush=True)
with ThreadPoolExecutor(12) as ex:
    for s in range(0, len(want), 600):
        for i, b in ex.map(get, want[s:s + 600]): z.writestr(f'{i}.jpg', b) if b else bad.append(i)
        print(s + 600, f'{time.time() - t0:.0f}s', 'failed', len(bad), flush=True)
A = zipfile.ZipFile(D + 'aro/raw/images.zip'); nm = {x.split('/')[-1]: x for x in A.namelist() if '__MACOSX' not in x}; [z.writestr(f'{i}.jpg', A.read(nm[f'{i}.jpg'])) for i in I['old'] if f'{i}.jpg' not in have]
z.close(); print('photos in the zip', len(zipfile.ZipFile(Z).namelist()), 'failed', bad[:20], len(bad), 'FETCH DONE')
