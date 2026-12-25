/* test_own_add.c -- board test for s600_own_add_* (h = x + residual, D=1024). */
#include "s600own.h"
#include "s600ops.h"
#include "s600vpu.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define IMG_LEN S600_VPU_IMAGE_LEN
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
static uint16_t rd16(const uint8_t*p,int i){ return (uint16_t)(p[2*i]|(p[2*i+1]<<8)); }
static void wr16(uint8_t*p,int i,uint16_t v){ p[2*i]=(uint8_t)(v&0xFF); p[2*i+1]=(uint8_t)(v>>8); }
int main(void){
    s600_ctx *ctx; uint8_t *img,*xb,*rb,*out; s600_kernel_t k; const void *ins[2];
    size_t bs=s600_own_add_bufsize(); int rc,i,nin=0; double us=0.0; int bad=0;
    xb=xalign(bs); rb=xalign(bs); out=xalign(bs); img=xalign(IMG_LEN);
    ctx=s600_open();
    if(!ctx||bs!=2048||s600_own_add_make(&k,img)!=0){ fprintf(stderr,"init failed\n"); return 1; }
    for(i=0;i<1024;++i){ wr16(xb,i,f32_to_f16((float)urand()*2.0)); wr16(rb,i,f32_to_f16((float)urand()*2.0)); }
    memset(out,0,bs);
    for(i=0;i<(int)k.nbufs;++i) if(k.bufs[i].usage==S600_USAGE_IN) ++nin;
    ins[0]=xb; ins[1]=rb;
    rc=s600_run(ctx,&k,ins,(size_t)nin,out,bs,&us);
    s600_reset(ctx); s600_close(ctx);
    if(rc!=0){ printf("FAIL add rc=%d\n",rc); return 1; }
    for(i=0;i<1024;++i){
        uint16_t hx=rd16(xb,i), hr=rd16(rb,i), hg=rd16(out,i);
        uint16_t he=f32_to_f16((float)(f16_to_f64(hx)+f16_to_f64(hr)));
        if(hg!=he) ++bad;
    }
    printf("%s add d=1024 buf=%zu task_us=%.2f bit_mismatch=%d\n", bad?"FAIL":"OK  ", bs, us, bad);
    free(xb); free(rb); free(out); free(img);
    printf("%s\n", bad?"SOME FAILED":"ALL OK");
    return bad?1:0;
}
