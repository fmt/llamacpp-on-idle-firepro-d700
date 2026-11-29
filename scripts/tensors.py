import struct, os, collections, sys
p = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "~/ai_models/qwen2.5-coder-7b-instruct-q4_0.gguf")
f = open(p, 'rb')
assert f.read(4) == b'GGUF', "not a GGUF file"
ver, nt, nkv = struct.unpack('<IQQ', f.read(20))
def rs():
    n, = struct.unpack('<Q', f.read(8)); return f.read(n).decode()
def skip(t):
    sz = {0:1, 1:1, 2:2, 3:2, 4:4, 5:4, 6:4, 7:1, 10:8, 11:8, 12:8}
    if t in sz: f.read(sz[t])
    elif t == 8: rs()
    elif t == 9:
        it, n = struct.unpack('<IQ', f.read(12))
        for _ in range(n): skip(it)
    else: raise Exception("unknown value type %d" % t)
for _ in range(nkv):
    rs(); t, = struct.unpack('<I', f.read(4)); skip(t)

# ggml type id: (name, elements per block, bytes per block, weight GB/s measured on a D700, or None)
T = {0:('f32',1,4,92), 1:('f16',1,2,105), 2:('q4_0',32,18,37), 3:('q4_1',32,20,38),
     6:('q5_0',32,22,37), 7:('q5_1',32,24,40), 8:('q8_0',32,34,32),
     12:('q4_K',256,144,22), 13:('q5_K',256,176,19), 14:('q6_K',256,210,29)}
rows = []
for _ in range(nt):
    n = rs(); nd, = struct.unpack('<I', f.read(4)); dims = struct.unpack('<%dQ' % nd, f.read(8*nd))
    ty, off = struct.unpack('<IQ', f.read(12))
    name, el, by, gbs = T.get(ty, ('type%d' % ty, 1, 0, None))
    n_el = 1
    for d in dims: n_el *= d
    rows.append((n, name, dims, n_el // el * by, gbs))

print("tensors:", nt)
agg = collections.defaultdict(lambda: [0, 0])
for n, name, dims, nb, gbs in rows:
    k = (name, 'blk' if n.startswith('blk.') else n)
    agg[k][0] += 1; agg[k][1] += nb
print("\ncount and size by (type, blk-or-name):")
for k, (c, b) in sorted(agg.items(), key=lambda x: -x[1][1]):
    print("  %-6s %-16s x%-4d %8.1f MiB" % (k[0], k[1], c, b / 2**20))

print("\nevery tensor that is not q4_0 or f32:")
for n, name, dims, nb, gbs in rows:
    if name not in ('q4_0', 'f32'): print("  %-28s %-6s %s" % (n, name, dims))
print("\noutput.weight present:", any(r[0] == 'output.weight' for r in rows))

# ESTIMATE only, from standalone kernel tests. Not a measurement.
print("\nrough decode weight-read time per token (estimate):")
tot = 0.0
for n, name, dims, nb, gbs in rows:
    if n == 'token_embd.weight' or name == 'f32' or not gbs: continue
    rate = 115 if (name == 'q4_0' and n.startswith('blk.')) else gbs
    tot += nb / (rate * 1e9) * 1000
print("  about %.0f ms  ->  weights-only ceiling about %.0f t/s (attention and overhead come on top)" % (tot, 1000 / tot))
