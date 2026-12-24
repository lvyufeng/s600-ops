import ctypes, os, sys, time
L=os.path.expanduser("~/hbdk4-x86/python/lib/python3.11/site-packages/hbdk4/compiler/_mlir_libs/libhbtl.so")
ctypes.CDLL(L, mode=ctypes.RTLD_GLOBAL)
from hbdk4.compiler import compile as hbdk_compile
from hbdk4.compiler import ir as mlir
from hbdk4.compiler import march as march_mod
from hbdk4.compiler.overlay import Module
from hbdk4.compiler.ops import hbir, qnt
from hbdk4.compiler.dialects import func
from hbdk4.compiler.ir import F32Type, RankedTensorType, IntegerType
from hbdk4.compiler.apis import convert
f32=F32Type.get(); si8=IntegerType.get_signed(8)
def tf(s): return RankedTensorType.get(list(s), f32)
def ti8(s): return RankedTensorType.get(list(s), si8)
def build(name, M, N, K, scale, outhbm):
    qa_ty=mlir.Type.parse("tensor<1x%dx%dx!qnt.uniform<si8: f32, %r>>" % (M,K,float(scale)))
    qb_ty=mlir.Type.parse("tensor<1x%dx%dx!qnt.uniform<si8: f32, %r>>" % (K,N,float(scale)))
    m=mlir.Module.parse("module {}")
    with m.context, mlir.InsertionPoint(m.body):
        f=func.FuncOp(name, ([ti8((1,M,K)), ti8((1,K,N))], [tf((1,M,N))]))
        with mlir.InsertionPoint(f.add_entry_block()):
            A,B=list(f.arguments)
            qa=qnt.scast(A, output_type=qa_ty)
            qb=qnt.scast(B, output_type=qb_ty)
            r=hbir.matmul(qa,qb)
            func.ReturnOp([r])
    mc=march_mod.March.get("nash_p")
    c=convert(Module(m), mc)
    try: hbdk_compile(c, outhbm, mc, opt=2)
    except Exception as e: print("post-compile:", str(e)[:160])
    print("RES",name,M,N,K,os.path.getsize(outhbm) if os.path.exists(outhbm) else 0, flush=True)
if __name__=='__main__':
    name=sys.argv[1]; M,N,K=map(int,sys.argv[2:5]); scale=float(sys.argv[5]); out=sys.argv[6]
    t0=time.time(); build(name,M,N,K,scale,out); print("elapsed %.1fs"%(time.time()-t0), flush=True)
