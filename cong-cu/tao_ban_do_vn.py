"""Đóng gói bản đồ Việt Nam từ dữ liệu Overture Maps thành các mảnh nhỏ: bd/0/0_0.bin (tổng quan), bd/1 (mức 8), bd/2 (mức 11, đủ mọi đường).
Cách dùng: python3 tao_ban_do_vn.py <thư mục dữ liệu> <thư mục bd>. Cần roads.pkl, vn.pkl (đã lọc theo Việt Nam) và các file parquet."""
import sys, os, re, json, struct, math, pickle, time, collections, shutil
import numpy as np, shapely, shapely.ops as so, pyarrow.parquet as pq
from multiprocessing import get_context
SRC, OUT = (sys.argv + ["", ""])[1:3]; U = 100000
CLS = ['trunk', 'primary', 'secondary', 'tertiary', 'unclassified', 'residential', 'track', 'rail', 'river', 'stream', 'water', 'commune', 'province', 'service']; CI = {c: i for i, c in enumerate(CLS)}
LV = {1: (8, {'trunk', 'primary', 'secondary', 'tertiary', 'rail', 'river', 'water', 'commune', 'province'}, 0.0003, 4e-7), 2: (11, set(CLS), 0.00005, 0)}
def lon2x(l, z): return (l / 360 + .5) * 2 ** z
def lat2y(l, z): s = math.sin(math.radians(l)); return (.5 - math.log((1 + s) / (1 - s)) / (4 * math.pi)) * 2 ** z
def x2lon(x, z): return (x / 2 ** z - .5) * 360
def y2lat(y, z): return math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / 2 ** z))))
def nm(n):
    if not n: return ''
    for k, v in (n.get('common') or []):
        if k == 'vi': return v
    return n.get('primary') or ''
def parts(g): return [] if g is None or g.is_empty else list(getattr(g, 'geoms', [g]))
def encode(feats, extra=None):
    """feats: [(lớp, tên, toạ độ Nx2)] -> cùng định dạng map.bin cũ."""
    names = ['']; nid = {'': 0}; b = bytearray(); px = py = pts = n = 0; feats.sort(key=lambda f: (f[0], f[2][0][0] // 0.02, f[2][0][1] // 0.02, f[1], f[2].tobytes()))
    def uv(v):
        while v > 127: b.append(v & 127 | 128); v >>= 7
        b.append(v)
    for c, name, q in feats:
        q = np.rint(np.asarray(q) * U).astype(np.int64); keep = np.ones(len(q), bool); keep[1:] = (q[1:] != q[:-1]).any(1); q = q[keep]
        if len(q) < 2: continue
        if name not in nid: nid[name] = len(names); names.append(name)
        b.append(c); uv(nid[name]); uv(len(q)); d = np.diff(q, axis=0, prepend=[[px, py]]); px, py = int(q[0][0]), int(q[0][1]); n += 1; pts += len(q)
        for v in np.where(d >= 0, d * 2, -d * 2 - 1).ravel().tolist():
            if v < 128: b.append(v)
            else: uv(v)
    h = {'unit': U, 'cls': CLS, 'n': n, 'pts': pts, 'names': names, 'labels': []}; h.update(extra or {}); h = json.dumps(h, ensure_ascii=False, separators=(',', ':')).encode()
    return struct.pack('<I', len(h)) + h + b, n, pts
def merged(geoms, cls, names, tol):
    grp = collections.defaultdict(list); out = []
    for g, c, n in zip(geoms, cls, names):
        for p in parts(g):
            if p.geom_type == 'LineString': grp[c, n].append(p)
    for (c, n), l in grp.items():
        l.sort(key=lambda p: p.wkb)      # thứ tự cố định để mảnh không đổi thì file cũng không đổi
        m = parts(so.linemerge(l)) if len(l) > 1 else l
        for p, s in zip(m, shapely.simplify(m, tol)):
            if len(s.coords) > 1: out.append((CI[c], n, shapely.get_coordinates(s)))
    return out
def chunk(a):
    lv, x, y = a; z, use, tol, amin = LV[lv]; w, e = x2lon(x, z), x2lon(x + 1, z); n, s = y2lat(y, z), y2lat(y + 1, z); m = (e - w) * 0.025; box = shapely.box(w - m, s - m, e + m, n + m)
    ix = np.sort(TREE.query(box)); f = []
    if len(ix):
        ix = ix[[CLSN[i] in use for i in ix]]
        if len(ix): f += merged(shapely.clip_by_rect(GEO[ix], *box.bounds), [CLSN[i] for i in ix], [NAM[i] for i in ix], tol)
    ix = np.sort(WT.query(box))
    if len(ix):
        ix = ix[WA[ix] >= amin]
        for i, g in zip(ix, shapely.clip_by_rect(WG[ix], *box.bounds)):
            for p in parts(g):
                if p.geom_type != 'Polygon': continue
                p = p.simplify(max(tol, 0.00006))
                if p.geom_type == 'Polygon' and len(p.exterior.coords) > 3: f.append((CI['water'], WN[i], shapely.get_coordinates(p.exterior))); f += [(CI['water'], '', shapely.get_coordinates(r)) for r in p.interiors if r.length > tol * 20]
    if not f: return 0, 0, 0
    b, k, p = encode(f); os.makedirs(f'{OUT}/{lv}', exist_ok=True); open(f'{OUT}/{lv}/{x}_{y}.bin', 'wb').write(b); return len(b), k, p
if __name__ == '__main__':
    t = time.time(); shutil.rmtree(OUT, ignore_errors=True); os.makedirs(OUT + '/0')
    VN = pickle.load(open(SRC + '/vn.pkl', 'rb')); W, C, N = pickle.load(open(SRC + '/roads.pkl', 'rb')); G = list(shapely.from_wkb(W)); del W; NR = len(G)
    A = [x for x in pq.read_table(SRC + '/division_area.parquet').to_pylist() if x['is_land']]
    com = [(nm(x['names']), shapely.make_valid(shapely.from_wkb(x['geometry']))) for x in A if x['subtype'] == 'locality']; reg = [shapely.make_valid(shapely.from_wkb(x['geometry'])) for x in A if x['subtype'] == 'region']
    for c, l in (('commune', [g for _, g in com]), ('province', reg)):
        u = parts(so.linemerge(shapely.union_all([p.boundary for p in l]))); G += u; C += [c] * len(u); N += [''] * len(u)
    T = pq.read_table(SRC + '/water.parquet').to_pylist(); wg = []; wn = []
    for x in T:
        if x['subtype'] == 'ocean' or x['class'] in ('swimming_pool', 'wastewater', 'fountain'): continue
        g = shapely.from_wkb(x['geometry'])
        if g.geom_type == 'Point' or not VN.intersects(g): continue
        if 'Polygon' in g.geom_type: wg.append(shapely.make_valid(g)); wn.append(nm(x['names']))
        else: k = 'river' if x['class'] in ('river', 'canal') else 'stream'; G.append(g); C.append(k); N.append(nm(x['names']))
    for x in pq.read_table(SRC + '/ocean.parquet').to_pylist():
        g = shapely.from_wkb(x['geometry'])
        if 'Polygon' in g.geom_type: wg.append(shapely.make_valid(g)); wn.append('')
    print('nạp', len(G), 'đường', len(wg), 'mặt nước', round(time.time() - t), 's', flush=True)
    GEO = np.array(G, dtype=object); CLSN = C; NAM = N; TREE = shapely.STRtree(GEO); WG = np.array(wg, dtype=object); WN = wn; WA = shapely.area(WG); WT = shapely.STRtree(WG)
    # Nhãn cả nước nằm trong mảnh tổng quan
    strip = lambda s: re.sub(r'^(Xã|Phường|Thị trấn|Thị xã|Thành phố|Đặc khu)\s+', '', s); lab = []; R = {'city': 0, 'town': 1, 'village': 3, 'hamlet': 4}
    for n, g in com: p = g.representative_point(); lab.append([n, round(p.x, 5), round(p.y, 5), 2])
    for x in pq.read_table(SRC + '/division.parquet').to_pylist():
        n = nm(x['names']); p = shapely.from_wkb(x['geometry'])
        if not n or x['subtype'] in ('region', 'country'): continue
        r = R.get(x['class'], 4)
        if r > 1 and re.match(r'(Xã|Phường|Đặc khu) ', n): continue
        lab.append([strip(n) if r < 2 else n, round(p.x, 5), round(p.y, 5), r])
    have = ' '.join(l[0] for l in lab); print('Hoàng Sa' in have, 'Trường Sa' in have)
    lab += [['Quần đảo Hoàng Sa', 112.0, 16.5, 0], ['Quần đảo Trường Sa', 113.8, 9.6, 0]]; lab.sort(key=lambda l: l[3])
    big = [i for i in range(len(G)) if C[i] in ('trunk', 'primary', 'province')]; f = merged(GEO[big], [C[i] for i in big], ['' for i in big], 0.0015); f = [q for q in f if len(q[2]) > 2 or np.ptp(q[2], axis=0).max() > 0.004]
    sea = shapely.union_all([g.simplify(0.0008) for g in WG[WA > 2e-4]]).simplify(0.0015)
    for p in parts(sea):
        if p.geom_type == 'Polygon' and p.area > 1e-4: f.append((CI['water'], '', shapely.get_coordinates(p.exterior))); f += [(CI['water'], '', shapely.get_coordinates(r)) for r in p.interiors if r.length > 0.01]
    b, k, p = encode(f, {'labels': lab}); open(OUT + '/0/0_0.bin', 'wb').write(b); print('tổng quan', len(b) >> 10, 'KB', k, p, len(lab), 'nhãn', round(time.time() - t), 's', flush=True)
    # Cắt lưới: chỉ những ô chạm đất liền và đảo của Việt Nam
    jobs = []; x0, y0, x1, y1 = VN.bounds; shapely.prepare(VN)
    for lv, (z, *_ ) in LV.items():
        for x in range(int(lon2x(x0, z)), int(lon2x(x1, z)) + 1):
            for y in range(int(lat2y(y1, z)), int(lat2y(y0, z)) + 1):
                if VN.intersects(shapely.box(x2lon(x, z), y2lat(y + 1, z), x2lon(x + 1, z), y2lat(y, z))): jobs.append((lv, x, y))
    print(len(jobs), 'mảnh', flush=True)
    with get_context("fork").Pool(4) as P: r = P.map(chunk, jobs, 4)
    for lv in LV: q = [v for v, j in zip(r, jobs) if j[0] == lv]; print('mức', lv, len(q), 'mảnh', sum(v[0] for v in q) >> 20, 'MB, lớn nhất', max(v[0] for v in q) >> 10, 'KB', max(v[2] for v in q), 'điểm; tổng', sum(v[2] for v in q))
    json.dump({'l': {str(lv): [f'{j[1]}_{j[2]}' for v, j in zip(r, jobs) if j[0] == lv and v[0]] for lv in LV}}, open(OUT + '/ds.json', 'w')); print(round(time.time() - t), 's')
