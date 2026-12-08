"""Agglomerative strict rung generator. usage: gen2.py <rungs.zig in> <out> R vecfile[:weight] ..."""
import re,sys,collections
sys.path.insert(0,'.')
from strict_rung_fit import fit, segs, load_rungs, rows
R=int(sys.argv[3])
def key(v): return (v[0], v[12], v[36]!=0)
items=collections.defaultdict(lambda: collections.defaultdict(lambda:[0,None]))  # fam -> (vec,counts) -> weight
for spec in sys.argv[4:]:
    fn,w=(spec.split(':')+['1'])[:2]
    for b,fam,cnt,v in segs(fn):
        e=items[fam][(tuple(v),tuple(cnt))]; e[0]+=float(w)
table={}
for fam in ('cpu_first','cpu_middle','cpu_last'):
    its=items[fam]
    clusters=[]  # [env, members(list of (v,cnt,w)), key]
    for (v,cnt),(w,_) in its.items():
        clusters.append([list(v),[(v,cnt,w)],key(v)])
    def env(ms): return [max(m[0][c] for m in ms) for c in range(41)]
    def cost(ms,e): return sum(m[2] for m in ms)*rows(e)
    # exact duplicates merge first
    while True:
        nkeys=len({c[2] for c in clusters})
        if len(clusters)<=R: break
        best=None
        for i in range(len(clusters)):
            for j in range(i+1,len(clusters)):
                a,b=clusters[i],clusters[j]
                if a[2]!=b[2]: continue
                ms=a[1]+b[1]; e=env(ms)
                if not all(fit(list(m[0]),e,list(m[1]),True) for m in ms): continue
                d=cost(ms,e)-cost(a[1],a[0])-cost(b[1],b[0])
                if best is None or d<best[0]: best=(d,i,j,e,ms)
        if best is None:
            # cannot merge further: drop lightest cluster
            clusters.sort(key=lambda c:sum(m[2] for m in c[1]))
            print('DROP',fam,clusters[0][2],sum(m[2] for m in clusters[0][1]),file=sys.stderr); clusters.pop(0); continue
        d,i,j,e,ms=best
        clusters[i]=[e,ms,clusters[i][2]]; clusters.pop(j)
    rs=sorted([c[0] for c in clusters],key=lambda r:(rows(r),r))
    while len(rs)<R: rs.append(rs[-1])
    table[fam]=rs
    act=pad=0
    for (v,cnt),(w,_) in its.items():
        p=next((r for r in rs if fit(list(v),r,list(cnt),True)),None)
        if p is None: print('NOFIT',fam,v,file=sys.stderr); continue
        act+=w*rows(v); pad+=w*rows(p)
    print(f"{fam}: distinct={len(its)} rungs={len(set(map(tuple,rs)))} overhead_x={pad/act:.3f}")
src=open(sys.argv[1]).read()
cpu="pub const CPU = [_]Entry{\n"
for fam,rs in table.items():
    cpu+=f"    .{{ .family = .{fam}, .rungs = &[_]C.CpuVector{{\n"
    for r in rs: cpu+="        .{ "+", ".join(map(str,r))+" },\n"
    cpu+="    } },\n"
cpu+="};\n"
out=re.sub(r"pub const CPU = \[_\]Entry\{.*?\n\};\n",cpu,src,flags=re.S)
open(sys.argv[2],'w').write(out)
