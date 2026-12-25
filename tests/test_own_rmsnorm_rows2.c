/* test_own_rmsnorm_rows2.c -- D=1024 x 2 rows f32 rmsnorm (one task). */
#include "s600own.h"
#include "s600ops.h"
#include "s600vpu.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define IMG_LEN S600_VPU_IMAGE_LEN
#define EPS 1e-6
static uint32_t g_state = 0x1234567u;
static void *xalign(size_t sz){ void *p = aligned_alloc(64, (sz+63u)&~(size_t)63u); if(!p) exit(1); memset(p,0,sz); return p; }
static double urand(void){ g_state^=g_state<<13; g_state^=g_state>>17; g_state^=g_state<<5; return ((double)(g_state&0xFFFFFFu)/(double)0x1000000u)*2.0-1.0; }
static uint16_t f32_to_f16(float f){
    uint32_t u, sign, man, m, rem; int e; memcpy(&u,&f,4);
    sign=(u>>16)&0x8000u; e=(int)((u>>23)&0xFFu)-127+15; man=u&0x7FFFFFu;
    if(e<=0) return (uint16_t)sign; if(e>=31) return (uint16_t)(sign|0x7C00u);
    m=man>>13; rem=man&0x1FFFu;
    if(rem>0x1000u||(rem==0x1000u&&(m&1u))){ m++; if(m==0x400u){ m=0; e++; if(e>=31) return (uint16_t)(sign|0x7C00u);} }
    return (uint16_t)(sign|((uint32_t)e<<10)|m);
}
static double f16_to_f64(uint16_t h){
    int s=(h>>15)&1,e=(h>>10)&0x1F,m=h&0x3FF; double v;
    if(e==0) v=((double)m/1024.0)/16384.0; else if(e==31) v=0.0;
    else { v=1.0+(double)m/1024.0; if(e>=15) v*=(double)(1u<<(unsigned)(e-15)); else v/=(double)(1u<<(unsigned)(15-e)); }
    return s?-v:v;
}
static double ulp16(double v){ double a=v<0?-v:v; int e=0; if(a<6.103515625e-05) return 5.960464477539063e-08;
    while(a>=2.0){a*=0.5;++e;} while(a<1.0){a*=2.0;--e;}
    if(e>=10) return (double)(1u<<(unsigned)(e-10)); return 1.0/(double)(1u<<(unsigned)(10-e)); }
static uint16_t rd16(const uint8_t*p,int i){ return (uint16_t)(p[2*i]|(p[2*i+1]<<8)); }
static void wr16(uint8_t*p,int i,uint16_t v){ p[2*i]=(uint8_t)(v&0xFF); p[2*i+1]=(uint8_t)(v>>8); }
int main(void){
    s600_ctx *ctx; uint8_t *img,*xb,*wb,*out; s600_kernel_t k; const void *ins[2];
    size_t bs=s600_own_rmsnorm_rows_bufsize(1024,2); int rc,i,r,nin=0; double us=0.0, maxulp=0.0, maxerr=0.0;
    xb=xalign(bs); wb=xalign(bs); out=xalign(bs); img=xalign(IMG_LEN);
    ctx=s600_open();
    if(!ctx||bs!=4096||s600_own_rmsnorm_make_rows(1024,2,&k,img)!=0){ fprintf(stderr,"init failed bs=%zu\n",bs); return 1; }
    for(i=0;i<2048;++i){ wr16(xb,i,f32_to_f16((float)urand()*2.0)); wr16(wb,i,f32_to_f16((float)(0.5+0.5*urand()))); }
    memset(out,0,bs);
    for(i=0;i<(int)k.nbufs;++i) if(k.bufs[i].usage==S600_USAGE_IN) ++nin;
    ins[0]=xb; ins[1]=wb;
    rc=s600_run(ctx,&k,ins,(size_t)nin,out,bs,&us);
    s600_reset(ctx); s600_close(ctx);
    if(rc!=0){ printf("FAIL rms r2 rc=%d\n",rc); return 1; }
    for(r=0;r<2;++r){
        double ss=0.0, rstd, h[1024];
        for(i=0;i<1024;++i){ h[i]=f16_to_f64(rd16(xb,r*1024+i)); ss+=h[i]*h[i]; }
        rstd=1.0/__builtin_sqrt(ss/1024.0+EPS);
        for(i=0;i<1024;++i){
            double ref=h[i]*rstd*f16_to_f64(rd16(wb,r*1024+i));
            double got=f16_to_f64(rd16(out,r*1024+i)); double e=got-ref, u;
            if(e<0) e=-e; if(e>maxerr) maxerr=e; u=e/ulp16(ref); if(u>maxulp) maxulp=u;
        }
    }
    printf("%s rmsnorm_f32 d=1024 rows=2 buf=%zu task_us=%.2f maxerr=%.6f maxulp=%.2f\n",
           maxulp<=1.0?"OK  ":"FAIL", bs, us, maxerr, maxulp);
    free(xb); free(wb); free(out); free(img);
    printf("%s\n", maxulp<=1.0?"ALL OK":"SOME FAILED");
    return maxulp<=1.0?0:1;
}
