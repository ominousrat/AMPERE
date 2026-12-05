#!/usr/bin/env python3
"""Minimal dependency-free GGUF metadata + tensor-layout dumper.
Usage: python3 tools/gguf_dump.py <file.gguf> [more split files...]
"""
import struct, sys, collections
T={0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}
def rd(f,fmt): return struct.unpack('<'+fmt,f.read(struct.calcsize('<'+fmt)))[0]
def rs(f): n=rd(f,'Q'); return f.read(n).decode('utf-8','replace')
def rv(f,t):
    if t in T: return rd(f,T[t])
    if t==8: return rs(f)
    if t==9:
        et=rd(f,'I'); n=rd(f,'Q')
        if n>64:
            for _ in range(n): rv(f,et)
            return f'<array type={et} len={n}>'
        return [rv(f,et) for _ in range(n)]
for p in sys.argv[1:]:
    print('=====',p)
    with open(p,'rb') as f:
        assert f.read(4)==b'GGUF'; ver=rd(f,'I'); nt=rd(f,'Q'); nk=rd(f,'Q')
        print('ver',ver,'tensors',nt,'kv',nk)
        for _ in range(nk):
            k=rs(f); t=rd(f,'I'); v=rv(f,t)
            if 'chat_template' in k: v=f'<{len(v)} chars>'
            print(' ',k,'=',v)
        tensors=[]
        for _ in range(nt):
            name=rs(f); nd=rd(f,'I'); dims=[rd(f,'Q') for _ in range(nd)]; tt=rd(f,'I'); off=rd(f,'Q')
            tensors.append((name,dims,tt,off))
        # summarize by name pattern
        import re
        g=collections.OrderedDict()
        for n,d,tt,o in tensors:
            key=re.sub(r'blk\.\d+\.','blk.N.',n)
            g.setdefault(key,[]).append((d,tt,n))
        for k,v in g.items():
            print(f'  {k:50s} x{len(v):3d} dims={v[0][0]} types={sorted(set(x[1] for x in v))} first={v[0][2]}')
