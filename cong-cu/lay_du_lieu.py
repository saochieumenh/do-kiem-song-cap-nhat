"""Tải dữ liệu Overture Maps của Việt Nam: python3 lay_du_lieu.py <bản phát hành> <thư mục>. Không có tham số: in tên bản mới nhất."""
import sys, os, time, collections, pickle
import numpy as np, shapely, pyarrow.dataset as ds, pyarrow.compute as pc, pyarrow.fs as fs, pyarrow.parquet as pq
from concurrent.futures import ThreadPoolExecutor
S3 = fs.S3FileSystem(region='us-west-2', anonymous=True, proxy_options=os.environ.get('HTTPS_PROXY') or None); KHO = 'overturemaps-us-west-2/release'
W, S, N = 102.1, 7.3, 23.45
def moi_nhat(): return max(x.base_name for x in S3.get_file_info(fs.FileSelector(KHO)) if x.type == fs.FileType.Directory and x.base_name[:2] == '20')
def tai(rel, d, theme, typ, out, cols, E, them=None):
    f = (pc.field('bbox', 'xmin') < E) & (pc.field('bbox', 'xmax') > W) & (pc.field('bbox', 'ymin') < N) & (pc.field('bbox', 'ymax') > S)
    if them is not None: f = f & them
    t = time.time(); w = None; n = 0
    for b in ds.dataset(f'{KHO}/{rel}/theme={theme}/type={typ}/', filesystem=S3, format='parquet').scanner(columns=cols.split(','), filter=f, batch_size=65536).to_batches():
        if b.num_rows: w = w or pq.ParquetWriter(f'{d}/{out}', b.schema, compression='zstd'); w.write_batch(b); n += b.num_rows
    w.close(); print(out, n, round(time.time() - t), 's', flush=True)
LOAI = {'motorway': 'trunk', 'trunk': 'trunk', 'primary': 'primary', 'secondary': 'secondary', 'tertiary': 'tertiary', 'unclassified': 'unclassified', 'unknown': 'track', 'residential': 'residential', 'living_street': 'residential', 'pedestrian': 'residential', 'service': 'service', 'track': 'track'}
def nm(n):
    if not n: return ''
    for k, v in (n.get('common') or []):
        if k == 'vi': return v
    return n.get('primary') or ''
def loc(d):
    """Giữ đường nằm trong Việt Nam (mở rộng khoảng 1 km)."""
    A = pq.read_table(d + '/division_area.parquet'); g = shapely.from_wkb(A['geometry'].to_numpy(zero_copy_only=False))
    vn = shapely.union_all([shapely.simplify(shapely.make_valid(x), 0.002) for x, s in zip(g, A['subtype'].to_pylist()) if s == 'region']).buffer(0.01).simplify(0.003); shapely.prepare(vn); pickle.dump(vn, open(d + '/vn.pkl', 'wb'))
    G, C, M = [], [], []; f = pq.ParquetFile(d + '/segment.parquet')
    for i in range(f.num_row_groups):
        T = f.read_row_group(i); k = ['rail' if a == 'rail' else LOAI.get(b) if a == 'road' else None for a, b in zip(T['subtype'].to_pylist(), T['class'].to_pylist())]; ix = np.array([j for j, x in enumerate(k) if x], int)
        if not len(ix): continue
        gg = shapely.from_wkb(T['geometry'].take(ix).to_numpy(zero_copy_only=False)); m = shapely.intersects(vn, gg); ix = ix[m]; gg = gg[m]
        if not len(ix): continue
        for j, x, n, r in zip(ix, gg, T['names'].take(ix).to_pylist(), T['routes'].take(ix).to_pylist()):
            q = nm(n)
            if not q and k[j] in ('trunk', 'primary', 'secondary') and r: q = next((z['ref'] for z in r if z.get('ref')), '') or ''
            G.append(x); C.append(k[j]); M.append(q)
    print(len(G), 'đường', collections.Counter(C).most_common(4), flush=True); pickle.dump((shapely.to_wkb(np.array(G, dtype=object)), C, M), open(d + '/roads.pkl', 'wb'), protocol=4)
if __name__ == '__main__':
    if len(sys.argv) < 3: print(moi_nhat()); sys.exit()
    rel, d = sys.argv[1:3]; os.makedirs(d, exist_ok=True); vn = pc.field('country') == 'VN'
    L = [('transportation', 'segment', 'segment.parquet', 'geometry,class,subtype,names,routes', 109.6), ('base', 'water', 'water.parquet', 'geometry,class,subtype,names', 109.6), ('base', 'water', 'ocean.parquet', 'geometry,class,subtype', 117.9, pc.field('subtype') == 'ocean'),
         ('divisions', 'division', 'division.parquet', 'geometry,class,subtype,names', 117.9, vn), ('divisions', 'division_area', 'division_area.parquet', 'geometry,class,subtype,names,is_land', 117.9, vn)]
    with ThreadPoolExecutor(3) as P: list(P.map(lambda a: tai(rel, d, *a), L))
    loc(d)
