#pragma once
#include <mpfr.h>
#include <stdexcept>
#include <string>
#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif
namespace direct_transport {
class MpfrApi {
#ifdef _WIN32
    HMODULE library=nullptr,gmp=nullptr;
#else
    void* library=nullptr;
#endif
    template<class T>T symbol(const char* name) {
#ifdef _WIN32
        auto p=GetProcAddress(library,name);
#else
        auto p=dlsym(library,name);
#endif
        if(!p)throw std::runtime_error(std::string("Missing MPFR symbol: ")+name);
        return reinterpret_cast<T>(p);
    }
public:
    void (*init)(mpfr_ptr,mpfr_prec_t);
    void (*clear)(mpfr_ptr);
    int (*set_d)(mpfr_ptr,double,mpfr_rnd_t);
    int (*set)(mpfr_ptr,mpfr_srcptr,mpfr_rnd_t);
    int (*add)(mpfr_ptr,mpfr_srcptr,mpfr_srcptr,mpfr_rnd_t);
    int (*sub)(mpfr_ptr,mpfr_srcptr,mpfr_srcptr,mpfr_rnd_t);
    int (*mul)(mpfr_ptr,mpfr_srcptr,mpfr_srcptr,mpfr_rnd_t);
    int (*div)(mpfr_ptr,mpfr_srcptr,mpfr_srcptr,mpfr_rnd_t);
    int (*sqrt)(mpfr_ptr,mpfr_srcptr,mpfr_rnd_t);
    int (*sin)(mpfr_ptr,mpfr_srcptr,mpfr_rnd_t);
    int (*cos)(mpfr_ptr,mpfr_srcptr,mpfr_rnd_t);
    int (*shift)(mpfr_ptr,mpfr_srcptr,long,mpfr_rnd_t);
    double (*get_d)(mpfr_srcptr,mpfr_rnd_t);
    mpfr_exp_t (*get_exp)(mpfr_srcptr);
    int (*zero)(mpfr_srcptr);
    void (*free_cache)(mpfr_free_cache_t);
    explicit MpfrApi(const std::string& path) {
#ifdef _WIN32
        gmp=LoadLibraryExA((path+"/libgmp-10.dll").c_str(),nullptr,LOAD_WITH_ALTERED_SEARCH_PATH);
        library=LoadLibraryExA((path+"/libmpfr-6.dll").c_str(),nullptr,LOAD_WITH_ALTERED_SEARCH_PATH);
#else
        library=dlopen((path+"/libmpfr.so").c_str(),RTLD_NOW|RTLD_LOCAL);
        if(!library)library=dlopen("libmpfr.so.6",RTLD_NOW|RTLD_LOCAL);
#ifdef __APPLE__
        if(!library)library=dlopen("libmpfr.dylib",RTLD_NOW|RTLD_LOCAL);
#endif
#endif
        if(!library)throw std::runtime_error("Cannot load solver-local or system MPFR runtime.");
#define DPT_SYMBOL(member,name) member=symbol<decltype(member)>(name)
        DPT_SYMBOL(init,"mpfr_init2");DPT_SYMBOL(clear,"mpfr_clear");
        DPT_SYMBOL(set_d,"mpfr_set_d");DPT_SYMBOL(set,"mpfr_set");
        DPT_SYMBOL(add,"mpfr_add");DPT_SYMBOL(sub,"mpfr_sub");
        DPT_SYMBOL(mul,"mpfr_mul");DPT_SYMBOL(div,"mpfr_div");
        DPT_SYMBOL(sqrt,"mpfr_sqrt");DPT_SYMBOL(sin,"mpfr_sin");DPT_SYMBOL(cos,"mpfr_cos");
        DPT_SYMBOL(shift,"mpfr_mul_2si");DPT_SYMBOL(get_d,"mpfr_get_d");
        DPT_SYMBOL(get_exp,"mpfr_get_exp");DPT_SYMBOL(zero,"mpfr_zero_p");
        DPT_SYMBOL(free_cache,"mpfr_free_cache2");
#undef DPT_SYMBOL
    }
    ~MpfrApi(){
#ifdef _WIN32
        if(library)FreeLibrary(library);if(gmp)FreeLibrary(gmp);
#else
        if(library)dlclose(library);
#endif
    }
};
static const MpfrApi* mp_api=nullptr;
static mpfr_prec_t mp_bits=256;
class MpReal {
public:
    mpfr_t v;
    MpReal(double x=0){mp_api->init(v,mp_bits);mp_api->set_d(v,x,MPFR_RNDN);}
    MpReal(const MpReal& a){mp_api->init(v,mp_bits);mp_api->set(v,a.v,MPFR_RNDN);}
    MpReal& operator=(const MpReal& a){mp_api->set(v,a.v,MPFR_RNDN);return *this;}
    ~MpReal(){mp_api->clear(v);}
    friend MpReal operator+(const MpReal&a,const MpReal&b){MpReal r;mp_api->add(r.v,a.v,b.v,MPFR_RNDN);return r;}
    friend MpReal operator-(const MpReal&a,const MpReal&b){MpReal r;mp_api->sub(r.v,a.v,b.v,MPFR_RNDN);return r;}
    friend MpReal operator-(const MpReal&a){return MpReal(0)-a;}
    friend MpReal operator*(const MpReal&a,const MpReal&b){MpReal r;mp_api->mul(r.v,a.v,b.v,MPFR_RNDN);return r;}
    friend MpReal operator/(const MpReal&a,const MpReal&b){MpReal r;mp_api->div(r.v,a.v,b.v,MPFR_RNDN);return r;}
    friend bool operator==(const MpReal&a,const MpReal&b){MpReal r=a-b;return mp_api->zero(r.v)!=0;}
};
template<>struct Ops<MpReal>{
    static double value(const MpReal&a){return mp_api->get_d(a.v,MPFR_RNDN);}
    static MpReal shift(const MpReal&a,int e){MpReal r;mp_api->shift(r.v,a.v,e,MPFR_RNDN);return r;}
    static double limb(const MpReal&a,int j){
        MpReal r=a; double d=0;
        for(int k=0;k<=j;++k){d=value(r);r=r-MpReal(d);}return d;
    }
    static int count(){return static_cast<int>((mp_bits+52)/53);}
};
template<>inline int normal_shift(const MpReal&a){return static_cast<int>(mp_api->get_exp(a.v));}
template<>inline Scaled<MpReal> root(Scaled<MpReal> a) {
    if(a.zero())return a;
    long long e=a.e;if(e%2!=0)--e;
    MpReal m=Ops<MpReal>::shift(a.m,static_cast<int>(a.e-e)), r;
    mp_api->sqrt(r.v,m.v,MPFR_RNDN);
    return Scaled<MpReal>(r,e/2);
}
template<>inline Complex<MpReal> cis(Scaled<MpReal> a) {
    MpReal angle=Ops<MpReal>::shift(a.m,static_cast<int>(a.e)),c,s;
    mp_api->cos(c.v,angle.v,MPFR_RNDN);mp_api->sin(s.v,angle.v,MPFR_RNDN);
    return {Scaled<MpReal>(c,0),Scaled<MpReal>(s,0)};
}
// Each MPFR limb gets its own exponent, so arbitrarily long cancellation
// tails remain representable even beyond the FP64 subnormal range.
template<>inline void store_real(const Scaled<MpReal>& a,Output& o,long long index,bool imag) {
    double *c=imag?o.i:o.r,*e=imag?o.ie:o.re;
    MpReal residual=a.m;
    for(int j=0;j<o.limbs;++j) {
        long long k=index+o.n*j;
        if(mp_api->zero(residual.v)){c[k]=0;e[k]=0;continue;}
        int shift=static_cast<int>(mp_api->get_exp(residual.v));
        MpReal scaled=Ops<MpReal>::shift(residual,-shift);
        double limb=Ops<MpReal>::value(scaled);
        long long exponent=a.e+shift;
        double raw=ldexp(limb,static_cast<int>(exponent));
        if(isfinite(raw)&&ldexp(raw,-static_cast<int>(exponent))==limb){c[k]=raw;e[k]=0;}
        else {c[k]=limb;e[k]=double(exponent);}
        residual=residual-Ops<MpReal>::shift(MpReal(limb),shift);
    }
}
}
