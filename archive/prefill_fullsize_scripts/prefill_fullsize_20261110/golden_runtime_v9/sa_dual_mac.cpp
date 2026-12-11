// Integer translation of gemm_bitexact_probe.dual_mac, no FP reassociation.
#include <cstdint>
#include <intrin.h>
#include <omp.h>

struct Product { int64_t p, e, s; };
static inline Product product(uint16_t a, uint16_t b) {
    int64_t ea=(a>>10)&31, eb=(b>>10)&31;
    bool nz=ea!=0 && eb!=0;
    return {nz ? ((int64_t(a)&1023)|1024)*((int64_t(b)&1023)|1024)*4 : 0,
            nz ? ea+eb+100 : 0, ((a^b)>>15)&1};
}
struct Shift {int64_t h,l;};
static inline Shift shift(int64_t data,int64_t diff,int64_t sub) {
    int64_t value=sub ? -(data<<27)-1 : data<<27;
    int64_t h=diff>=32 ? (sub ? -1 : 0) : (value>>diff)>>23;
    int64_t l=diff>=51 ? (sub ? 0x7ffffe : 1) : (value>>diff)&0x7fffff;
    return {h,l};
}
static inline uint32_t dual(uint16_t a0,uint16_t b0,uint16_t a1,uint16_t b1,uint32_t c) {
    auto p0=product(a0,b0), p1=product(a1,b1);
    int64_t ec=(c>>23)&255, pc=ec ? ((c&0x7fffff)|0x800000) : 0;
    ec=ec ? ec+2 : 0;
    int64_t sc=c>>31;
    bool lc=(ec>=p0.e)&&(p1.e<ec), l1=(!lc)&&(p0.e<p1.e);
    int64_t big=lc ? ec : (l1 ? p1.e : p0.e), sign=lc ? sc : (l1 ? p1.s : p0.s);
    bool s0=(ec>=p0.e)&&(p0.e<p1.e), s1=(!s0)&&(p1.e<ec), smallc=(!s0)&&(!s1);
    Product middle;
    if (!lc&&!l1) middle=s1 ? Product{pc,ec,sc} : p1;
    else if(l1) middle=s0 ? Product{pc,ec,sc} : p0;
    else middle=s0 ? p1 : p0;
    Product least=smallc ? Product{pc,ec,sc} : (s1 ? p1 : p0);
    int64_t subm=middle.s^sign, subl=least.s^sign;
    auto m=shift(middle.p,big-middle.e,subm), l=shift(least.p,big-least.e,subl);
    int64_t greatest=lc ? pc : (l1 ? p1.p : p0.p);
    uint32_t high=uint32_t(m.h+l.h+(greatest<<4));
    uint32_t low=uint32_t(m.l+l.l+subm+subl), negative=(high>>30)&1;
    high+=low>>23;
    // Exact aligned cancellation, before ones-complement magnitude conversion.
    if(high==0 && (low&0x7fffff)==0) return 0;
    high=(negative ? ~high : high)&0x3fffffff;
    low=(negative ? ~low : low)&0x7fffff;
    unsigned long bit=0;
    int64_t lza=high ? (_BitScanReverse(&bit,high),29-int64_t(bit)) : 0;
    uint64_t full=(uint64_t(high)<<23)|low;
    full=(lza&32) ? 0 : (full<<(lza&28))&((uint64_t(1)<<53)-1);
    int64_t fine=(full>>52) ? 0 : ((full>>51) ? 1 : ((full>>50) ? 2 : ((full>>49) ? 3 : 4)));
    int64_t width=25-fine;
    uint32_t normalized=uint32_t(((full>>width)<<1)|((full&((uint64_t(1)<<(width+3))-1))!=0))&((uint32_t(1)<<29)-1);
    uint32_t carry=((normalized>>4)&1)&(((normalized>>5)&1)|((normalized&15)!=0));
    uint32_t mantissa=(normalized>>5)+carry;
    int64_t exponent=big-lza+(mantissa>>24);
    uint32_t frac=((mantissa>>24) ? mantissa>>1 : mantissa)&0x7fffff;
    bool zero=(normalized>>5)==0 && carry==0;
    if(zero||exponent<=0) return 0;
    if(exponent>=255) return uint32_t((sign^negative)<<31)|0x7f800000;
    return uint32_t((sign^negative)<<31)|uint32_t(exponent<<23)|frac;
}

extern "C" __declspec(dllexport) void sa_dot16(const uint16_t* a,const uint16_t* b,uint32_t* out,
                                              int batches,int n,int k,int m,int threads) {
    int64_t count=int64_t(batches)*n*m;
    #pragma omp parallel for num_threads(threads) schedule(static)
    for(int64_t i=0;i<count;++i) {
        int batch=int(i/(int64_t(n)*m)), row=int(i/m)%n, column=int(i%m);
        const uint16_t* aa=a+(int64_t(batch)*n+row)*k;
        const uint16_t* bb=b+int64_t(batch)*k*m+column;
        uint32_t acc=0;
        for(int j=0;j<k;j+=2) acc=dual(aa[j],bb[int64_t(j)*m],aa[j+1],bb[int64_t(j+1)*m],acc);
        out[i]=acc;
    }
}

extern "C" __declspec(dllexport) void sa_dual_probe(const uint16_t* a,const uint16_t* b,const uint32_t* c,uint32_t* out,int count) {
    for(int i=0;i<count;++i) out[i]=dual(a[2*i],b[2*i],a[2*i+1],b[2*i+1],c[i]);
}
