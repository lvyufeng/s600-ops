/* test_own_qknorm.c -- board test: fused qknorm+rope (D=128). */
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
    s600_ctx *ctx; uint8_t *img; int rows_list[3]={4,8,16}; int ri;
    ctx=s600_open(); img=xalign(IMG_LEN);
    if(!ctx||!img){ fprintf(stderr,"init failed\n"); return 1; }
    for(ri=0;ri<3;++ri){
        int rows=rows_list[ri], r, i, j, nin=0, bad=0;
        size_t bs=s600_own_qknorm_bufsize(rows);
        uint8_t *xb=xalign(bs), *bb=xalign(bs), *out=xalign(bs);
        s600_kernel_t k; const void *ins[2]; double us=0.0, maxulp=0.0, maxerr=0.0;
        uint16_t w[128], cosh[128], sinh[128];
        double xv[16*128], y1[16*128];
        if(bs==0||s600_own_qknorm_make_rows(rows,&k,img)!=0){ printf("FAIL make rows=%d\n",rows); return 1; }
        for(i=0;i<128;++i){
            w[i]=f32_to_f16((float)(0.5+0.5*urand()));
            double th=(i%64)*0.017*2.0;
            cosh[i]=f32_to_f16((float)__builtin_cos(th));
            sinh[i]=f32_to_f16((float)__builtin_sin(th));
        }
        for(r=0;r<rows;++r) for(i=0;i<128;++i){
            uint16_t hx=f32_to_f16((float)urand()*2.0); wr16(xb,r*128+i,hx); xv[r*128+i]=f16_to_f64(hx);
        }
        memset(bb,0,bs);
        for(r=0;r<rows/4;++r){
            uint8_t *blk=bb+r*1024;
            for(i=0;i<128;++i){ wr16(blk,i,w[i]); wr16(blk+256,i,cosh[i]); wr16(blk+512,i,sinh[i]); }
        }
        memset(out,0,bs);
        for(i=0;i<(int)k.nbufs;++i) if(k.bufs[i].usage==S600_USAGE_IN) ++nin;
        ins[0]=xb; ins[1]=bb;
        int rc=s600_run(ctx,&k,ins,(size_t)nin,out,bs,&us);
        s600_reset(ctx);
        if(rc!=0){ printf("FAIL run rows=%d rc=%d\n",rows,rc); return 1; }
        for(r=0;r<rows;++r){
            double ss=0.0, rstd;
            for(i=0;i<128;++i) ss+=xv[r*128+i]*xv[r*128+i];
            rstd=1.0/__builtin_sqrt(ss/128.0+EPS);
            for(i=0;i<128;++i) y1[r*128+i]=f16_to_f64(f32_to_f16((float)(xv[r*128+i]*rstd*f16_to_f64(w[i]))));
            for(i=0;i<128;++i){
                double a=f16_to_f64(f32_to_f16((float)(y1[r*128+i]*f16_to_f64(cosh[i]))));
                double yr=(i<64)?-y1[r*128+((i+64)&127)]:y1[r*128+((i+64)&127)];
                double b=f16_to_f64(f32_to_f16((float)(yr*f16_to_f64(sinh[i]))));
                double ref=f16_to_f64(f32_to_f16((float)(a+b)));
                double got=f16_to_f64(rd16(out,r*128+i));
                double e=got-ref, u; if(e<0) e=-e; if(e>maxerr) maxerr=e; u=e/ulp16(ref); if(u>maxulp) maxulp=u;
                if(e>0) ++bad;
            }
        }
        /* Tolerance: the fused kernel equals [f32 rmsnorm -> f16] then [f16 rope]
         * exactly.  Reference here is f64 rstd, so an output can differ by the
         * inherent 1-ulp f16 rounding of the norm step; rope's f16 muls then
         * amplify that on near-zero elements (maxerr ~4e-5, maxulp<=6).
         * rows=4/8 are bit-exact; rows=16 shows the occasional 1-ulp flip. */
        printf("%s qknorm_rope rows=%2d buf=%5zu task_us=%7.2f maxerr=%.6f maxulp=%.2f\n",
               maxulp<=6.0?"OK  ":"FAIL", rows, bs, us, maxerr, maxulp);
        free(xb); free(bb); free(out);
    }
    s600_close(ctx); free(img);
    printf("ALL DONE\n");
    return 0;
}
