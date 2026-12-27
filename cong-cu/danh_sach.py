"""Lập ds.json (tên mảnh: [dung lượng, CRC-32]) và chặn bản bất thường. python3 danh_sach.py <bản phát hành> <thư mục bd> [ds.json đang dùng]"""
import sys, os, json, zlib, time
v, d = sys.argv[1:3]; m = {}
for lv in ('0', '1', '2'):
    for f in sorted(os.listdir(f'{d}/{lv}')): b = open(f'{d}/{lv}/{f}', 'rb').read(); m[f'{lv}/{f[:-4]}'] = [len(b), zlib.crc32(b)]
t = sum(x[0] for x in m.values()); print(len(m), 'mảnh', t >> 20, 'MB')
assert '0/0_0' in m and len(m) > 1500 and 40 << 20 < t < 110 << 20, 'dữ liệu bất thường, không đăng'
if len(sys.argv) > 3 and os.path.exists(sys.argv[3]):
    c = json.load(open(sys.argv[3])); o = sum(x[0] for x in c['m'].values()); print('khác', sum(c['m'].get(k) != x for k, x in m.items()), 'mảnh so với', c['v']); assert 0.8 < t / o < 1.4 and len(m) > len(c['m']) * 0.95, 'lệch quá nhiều so với bản trước, không đăng'
json.dump({'v': v, 'luc': int(time.time()), 'm': m}, open(d + '/ds.json', 'w'), separators=(',', ':'))
