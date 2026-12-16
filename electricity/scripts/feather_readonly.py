"""Limited Apache Arrow IPC/Feather V2 reader for the specific flat primitive
and UTF-8 columns in Nax & Asikis' included Feather caches. No dependency
on pyarrow (not installable in this environment). Not a general Feather reader.
"""
import struct
from pathlib import Path
import lz4.frame
import numpy as np
import pandas as pd

class Buf:
 """Minimal reader of FlatBuffers values inside an Arrow file."""
 def __init__(self, b):
  """Keep the raw bytes."""
  self.b=b
 def u8(self,p):
  """Unsigned 8-bit integer at p."""
  return self.b[p]
 def u16(self,p):
  """Unsigned 16-bit integer at p."""
  return struct.unpack_from('<H',self.b,p)[0]
 def i32(self,p):
  """Signed 32-bit integer at p."""
  return struct.unpack_from('<i',self.b,p)[0]
 def u32(self,p):
  """Unsigned 32-bit integer at p."""
  return struct.unpack_from('<I',self.b,p)[0]
 def i64(self,p):
  """Signed 64-bit integer at p."""
  return struct.unpack_from('<q',self.b,p)[0]
 def tbl(self,p):
  """Follow an offset to a table."""
  return p + self.u32(p)
 def field(self,t,i):
  """Position of field i of table t, or None."""
  v=t-self.i32(t); k=4+2*i
  return t+self.u16(v+k) if k<self.u16(v) and self.u16(v+k) else None
 def get(self,t,i,tpe='u8'):
  """Value of field i of table t, or None."""
  p=self.field(t,i)
  if p is None:return None
  return {'u8':self.u8,'u16':self.u16,'i32':self.i32,'u32':self.u32,'i64':self.i64}[tpe](p)
 def ptr(self,t,i):
  """Table referenced by field i, or None."""
  p=self.field(t,i)
  return self.tbl(p) if p is not None else None
 def vec(self,t,i):
  """Start and length of the vector in field i."""
  p=self.ptr(t,i)
  return (p+4,self.u32(p)) if p is not None else (None,0)
 def string(self,t,i):
  """String in field i, or None."""
  p=self.ptr(t,i)
  return self.b[p+4:p+4+self.u32(p)].decode('utf-8') if p is not None else None

def read_feather(path):
 """Read a Feather V2 file into a DataFrame without pyarrow."""
 b=Path(path).read_bytes(); f=Buf(b)
 assert b[:6]==b'ARROW1' and b[-6:]==b'ARROW1'
 footer=f.tbl(len(b)-10-f.u32(len(b)-10))
 schema=f.ptr(footer,1)
 fields_v,nf=f.vec(schema,1)
 fields=[]
 for j in range(nf):
  fp=f.tbl(fields_v+4*j)
  dtype=f.get(fp,2)
  tp=f.ptr(fp,3)
  if dtype==2:
   detail=('int', f.get(tp,0,'i32'), bool(f.get(tp,1)))
  elif dtype==3:
   detail=('float', f.get(tp,0,'u16'))
  elif dtype==5:
   detail=('str',)
  elif dtype==6:
   detail=('bool',)
  else:raise NotImplementedError((f.string(fp,0),dtype))
  if f.ptr(fp,4) is not None: raise NotImplementedError('dictionary encoded')
  fields.append((f.string(fp,0),detail))
 blocks,nblocks=f.vec(footer,3)
 batches=[]
 for block_num in range(nblocks):
  blk=blocks+block_num*24
  off=f.i64(blk); meta_len=f.i32(blk+8)
  msg=f.tbl(off+8)
  assert f.get(msg,1)==3
  rec=f.ptr(msg,2)
  n=f.get(rec,0,'i64')
  node_p,nodes=f.vec(rec,1)
  buffer_p,buffers=f.vec(rec,2)
  assert nodes==nf,(nodes,nf)
  data_start=off+meta_len
  i=0
  def readbuf():
   """Next data buffer, decompressed if needed."""
   nonlocal i
   p=buffer_p+i*16
   offset=f.i64(p);length=f.i64(p+8)
   i+=1
   if length==0:return b''
   raw=b[data_start+offset:data_start+offset+length]
   unpacked_bytes=struct.unpack_from('<q',raw,0)[0]
   out=raw[8:] if unpacked_bytes<0 else lz4.frame.decompress(raw[8:])
   if unpacked_bytes>=0:assert len(out)==unpacked_bytes,(len(out),unpacked_bytes)
   return out
  cols={}
  for j,(name,detail) in enumerate(fields):
   length=f.i64(node_p+j*16);nnull=f.i64(node_p+j*16+8)
   assert length==n
   valid=readbuf()
   if nnull>0 and not valid:raise RuntimeError('no bitmap but nulls reported')
   if detail[0]=='str':
    offsets=np.frombuffer(readbuf(), dtype='<i4')
    data=readbuf()
    assert len(offsets)==n+1, (name,len(offsets),n)
    ary=[data[int(offsets[k]):int(offsets[k+1])].decode('utf-8') for k in range(n)]
    if nnull:
     bits=np.unpackbits(np.frombuffer(valid,dtype=np.uint8),bitorder='little')[:n].astype(bool)
     ary=np.array(ary,dtype=object)
     ary[~bits]=None
   elif detail[0] in ('int','float'):
    data=readbuf()
    if detail[0]=='int':
     bitwidth,signed=detail[1:]
     dtype=('<'+('i' if signed else 'u')+str(bitwidth//8))
    else:
     dtype={0:'<f2',1:'<f4',2:'<f8'}[detail[1]]
    ary=np.frombuffer(data,dtype=dtype)
    assert len(ary)==n,(name,len(ary),n,detail)
    if nnull:
     bits=np.unpackbits(np.frombuffer(valid,dtype=np.uint8),bitorder='little')[:n].astype(bool)
     ary=ary.astype(float) if detail[0]=='int' else ary.copy()
     ary[~bits]=np.nan
   elif detail[0]=='bool':
    data=readbuf()
    ary=np.unpackbits(np.frombuffer(data,dtype=np.uint8),bitorder='little')[:n].astype(bool)
   cols[name]=ary
  assert i==buffers,(i,buffers)
  batches.append(pd.DataFrame(cols))
 return pd.concat(batches, ignore_index=True) if len(batches)>1 else batches[0]

if __name__=='__main__':
 import sys
 for path in sys.argv[1:]:
  d=read_feather(path)
  print(path,d.shape,d.head(3).to_string(index=False, max_cols=10), d.dtypes.value_counts().to_dict())
