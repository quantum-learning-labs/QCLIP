"""The 953 fresh photos from the Visual Genome site into one zip; resumes"""
import json, sys, time, zipfile, urllib.request; from concurrent.futures import ThreadPoolExecutor
G = '/cs/research/pplv/comp_bridge/qclip_wt/gg/'; S = '/cs/research/pplv/comp_bridge/qclip_wt/enc/out/enc/sam/'; url = {int(r['image_id']): r['url'] for r in json.load(open(G + 'data/vg/raw/image_data.json'))}; ids = [x['i'] for x in json.load(open(S + 'fresh2_items.json'))]; z = zipfile.ZipFile(S + 'fresh2_photos.zip', 'a', zipfile.ZIP_STORED); have = set(z.namelist())
def get(i):
    for k in range(4):
        try:
            b = urllib.request.urlopen(url[i], timeout=30).read()
            if b[:2] == b'\xff\xd8' and len(b) > 2000: return i, b
        except Exception: pass
        time.sleep(1.5 * (k + 1))
    return i, None
bad = []
with ThreadPoolExecutor(8) as ex:
    for i, b in ex.map(get, [i for i in ids if f'{i}.jpg' not in have]): z.writestr(f'{i}.jpg', b) if b else bad.append(i)
z.close(); print('photos in the zip', len(zipfile.ZipFile(S + 'fresh2_photos.zip').namelist()), 'of', len(ids), 'failed', bad[:10], 'FETCH DONE')
