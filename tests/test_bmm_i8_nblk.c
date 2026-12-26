/* test_bmm_i8_nblk.c -- nblk>1 vs per-block nblk=1 equivalence for
 * s600_tae_bmm_{qk,pv}_i8_2term_dev (regression for float* C stride bug).
 * Build: gcc -O2 -Iinclude -o ~/test_bmm_i8_nblk tests/test_bmm_i8_nblk.c
 *        libs600ops.a -L/usr/hobot/lib -lbpu -Wl,-rpath,/usr/hobot/lib -lm -pthread
 * Run:   ~/bpu_lock.sh timeout 90 ~/test_bmm_i8_nblk */
#include "s600ops.h"
#include "s600tae.h"
#include <hb_bpu_mem.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static void fill(int8_t *p, size_t n, unsigned s) { for (size_t i=0;i<n;i++){ s=s*1664525u+1013904223u; p[i]=(int8_t)((s>>24)%7-3); } }
static void *dalloc(size_t n, const void *src) {
    void *d=(void*)(uintptr_t)hb_bpu_mem_alloc(n, BPU_CACHEABLE);
    if (d && src) { memcpy(d, src, n); hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)d,(uint64_t)n,BPU_MEM_CLEAN); }
    return d;
}
int main(void) {
    const int M=16; int nblk=2; unsigned seed=7; int fail=0;
    s600_ctx *ctx=s600_open(); if(!ctx){printf("ctx fail\n");return 2;}
    /* QK */
    {
        size_t As=65536, Bs=131072, Cs=196608;
        int8_t *a=malloc(As), *b=malloc((size_t)nblk*Bs); fill(a,As,seed); fill(b,(size_t)nblk*Bs,seed+1);
        void *ad=dalloc(As,a), *bd=dalloc((size_t)nblk*Bs,b);
        void *c2=dalloc((size_t)nblk*Cs,NULL), *c1=dalloc(Cs,NULL);
        int rc=s600_tae_bmm_qk_i8_2term_dev(ctx,M,nblk,(const int8_t*)ad,(const int8_t*)bd,(float*)c2);
        printf("QK nblk=2 rc=%d\n",rc);
        if(rc==0){
          for(int blk=0;blk<nblk;blk++){
            memset(c1,0,Cs); hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)c1,Cs,BPU_MEM_CLEAN);
            int r=s600_tae_bmm_qk_i8_2term_dev(ctx,M,1,(const int8_t*)ad,(const int8_t*)((uint8_t*)bd+(size_t)blk*Bs),(float*)c1);
            hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)c1,Cs,BPU_MEM_INVALIDATE);
            hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)c2+(size_t)blk*Cs,Cs,BPU_MEM_INVALIDATE);
            int eq=!memcmp((uint8_t*)c2+(size_t)blk*Cs,c1,Cs);
            printf("  QK blk%d rc=%d block_eq=%d\n",blk,r,eq); if(!eq||r) fail++;
          }
        } else fail++;
        hb_bpu_mem_free((bpu_addr_t)(uintptr_t)c1); hb_bpu_mem_free((bpu_addr_t)(uintptr_t)c2);
        hb_bpu_mem_free((bpu_addr_t)(uintptr_t)ad); hb_bpu_mem_free((bpu_addr_t)(uintptr_t)bd);
        free(a); free(b);
    }
    /* PV */
    {
        size_t As=49152, Bs=131072, Cs=393216;
        int8_t *a=malloc((size_t)nblk*As), *b=malloc((size_t)nblk*Bs); fill(a,(size_t)nblk*As,seed+2); fill(b,(size_t)nblk*Bs,seed+3);
        void *ad=dalloc((size_t)nblk*As,a), *bd=dalloc((size_t)nblk*Bs,b);
        void *c2=dalloc((size_t)nblk*Cs,NULL), *c1=dalloc(Cs,NULL);
        int rc=s600_tae_bmm_pv_i8_2term_dev(ctx,M,nblk,(const int8_t*)ad,(const int8_t*)bd,(float*)c2);
        printf("PV nblk=2 rc=%d\n",rc);
        if(rc==0){
          for(int blk=0;blk<nblk;blk++){
            memset(c1,0,Cs); hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)c1,Cs,BPU_MEM_CLEAN);
            int r=s600_tae_bmm_pv_i8_2term_dev(ctx,M,1,(const int8_t*)((uint8_t*)ad+(size_t)blk*As),(const int8_t*)((uint8_t*)bd+(size_t)blk*Bs),(float*)c1);
            hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)c1,Cs,BPU_MEM_INVALIDATE);
            hb_bpu_mem_cache_flush((bpu_addr_t)(uintptr_t)c2+(size_t)blk*Cs,Cs,BPU_MEM_INVALIDATE);
            int eq=!memcmp((uint8_t*)c2+(size_t)blk*Cs,c1,Cs);
            printf("  PV blk%d rc=%d block_eq=%d\n",blk,r,eq); if(!eq||r) fail++;
          }
        } else fail++;
        hb_bpu_mem_free((bpu_addr_t)(uintptr_t)c1); hb_bpu_mem_free((bpu_addr_t)(uintptr_t)c2);
        hb_bpu_mem_free((bpu_addr_t)(uintptr_t)ad); hb_bpu_mem_free((bpu_addr_t)(uintptr_t)bd);
        free(a); free(b);
    }
    s600_close(ctx);
    printf("RESULT %s\n", fail?"FAIL":"PASS");
    return fail?1:0;
}
