import re,sys,collections
PAIRS=[(1,2,0),(3,4,0),(5,6,0),(10,11,1),(38,39,1)]
def load_rungs(fn):
    t={};fam=None
    for l in open(fn):
        m=re.search(r'\.family = \.(cpu_\w+)',l)
        if m: fam=m.group(1); t[fam]=[]; continue
        m=re.match(r'\s*\.\{ ([\d, ]+) \},',l)
        if m and fam: t[fam].append([int(x) for x in m.group(1).split(',')])
    return t
def fit(actual,rung,counts,sponge_exact=False):
    paired={p for a,b,_ in PAIRS for p in (a,b)}
    for c,(a,r) in enumerate(zip(actual,rung)):
        if c in paired: continue
        if c in (0,12):
            if r!=a: return False
            continue
        if c==8 and a==0:  # omit_empty_division assumed when 0
            if r==0: return False
            continue
        if sponge_exact and c in (36,37) and a==0 and r!=0: return False
        if a!=0 and (r==0 or r<a): return False
    for (h,t,res),cnt in zip(PAIRS,counts):
        if rung[h]==0:
            if actual[h]!=0 or cnt!=0: return False
            continue
        cap=(1<<rung[h])-res; rest=max(0,cnt-cap)
        if rest and rung[t]==0: return False
        if rung[t] and rest+res>(1<<rung[t]): return False
    return True
def segs(fn):
    for l in open(fn):
        b=re.search(r'block=(\d+)',l); b=b.group(1) if b else '?'
        fam=re.search(r"family=(\w+)",l).group(1)
        c=[int(x) for x in re.search(r"counts=([\d,]+)",l).group(1).split(",")]
        v=[int(x) for x in re.search(r"vector=\{([^}]*)\}",l).group(1).split(",")]
        # counts: alu,binary,shift,ls,dword -> pairs alu,binary,shift,ls-dword,dword
        yield b,fam,[c[0],c[1],c[2],c[3]-c[4],c[4]],v
rows=lambda v: sum(1<<x for x in v if x)
if __name__=='__main__':
    t=load_rungs(sys.argv[1]); se=len(sys.argv)>3
    for b,fam,cnt,v in segs(sys.argv[2]):
        rs=t[fam] if fam!='cpu_single' else None
        pick=next((i for i,r in enumerate(rs) if fit(v,r,cnt,se)),None)
        pr=rows(rs[pick]) if pick is not None else 0
        print(b,fam,'rung',pick,'sponge',v[36],'rungsponge',rs[pick][36] if pick is not None else '-', 'rows %.1fM -> %.1fM'%(rows(v)/1e6,pr/1e6))
