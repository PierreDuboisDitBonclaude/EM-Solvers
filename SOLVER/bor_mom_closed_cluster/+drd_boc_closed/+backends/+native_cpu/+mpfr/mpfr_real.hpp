#pragma once
#include <mpfr.h>
#include <stdexcept>
#include <string>
#include <windows.h>
namespace drd_bor_closed_mpfr {
class Api {
public:
 using Init2=void(*)(mpfr_ptr,mpfr_prec_t);using Clear=void(*)(mpfr_ptr);
 using SetD=int(*)(mpfr_ptr,double,mpfr_rnd_t);using Set=int(*)(mpfr_ptr,mpfr_srcptr,mpfr_rnd_t);
 using Binary=int(*)(mpfr_ptr,mpfr_srcptr,mpfr_srcptr,mpfr_rnd_t);
 using GetD=double(*)(mpfr_srcptr,mpfr_rnd_t);using Compare=int(*)(mpfr_srcptr,mpfr_srcptr);
 using BuildOption=int(*)();
 using FreeCache=void(*)();
 explicit Api(const std::string &directory){
  gmp=LoadLibraryExA((directory+"\\libgmp-10.dll").c_str(),nullptr,LOAD_WITH_ALTERED_SEARCH_PATH);
  if(!gmp)throw std::runtime_error("Could not load GMP runtime.");
  mpfr=LoadLibraryExA((directory+"\\libmpfr-6.dll").c_str(),nullptr,LOAD_WITH_ALTERED_SEARCH_PATH);
  if(!mpfr)throw std::runtime_error("Could not load MPFR runtime.");
  init2=symbol<Init2>("mpfr_init2");clear=symbol<Clear>("mpfr_clear");set_d=symbol<SetD>("mpfr_set_d");
  set=symbol<Set>("mpfr_set");add=symbol<Binary>("mpfr_add");sub=symbol<Binary>("mpfr_sub");
  mul=symbol<Binary>("mpfr_mul");div=symbol<Binary>("mpfr_div");get_d=symbol<GetD>("mpfr_get_d");
  compare=symbol<Compare>("mpfr_cmp");buildopt_tls_p=symbol<BuildOption>("mpfr_buildopt_tls_p");
  free_cache=symbol<FreeCache>("mpfr_free_cache");
 }
 ~Api(){if(mpfr)FreeLibrary(mpfr);if(gmp)FreeLibrary(gmp);} Api(const Api&)=delete;
 Init2 init2{};Clear clear{};SetD set_d{};Set set{};Binary add{},sub{},mul{},div{};
 GetD get_d{};Compare compare{};BuildOption buildopt_tls_p{};
 FreeCache free_cache{};
 bool thread_safe()const{return buildopt_tls_p()!=0;}
private:
 template<class T>T symbol(const char *name){auto p=GetProcAddress(mpfr,name);if(!p)throw std::runtime_error(std::string("Missing MPFR symbol ")+name);return reinterpret_cast<T>(p);}
 HMODULE gmp{},mpfr{};
};
static const Api *api=nullptr;static mpfr_prec_t bits=256;
inline void context(const Api &value,mpfr_prec_t precision){api=&value;bits=precision;}
class Real{
public:
 Real(){api->init2(value,bits);api->set_d(value,0,MPFR_RNDN);} Real(double v){api->init2(value,bits);api->set_d(value,v,MPFR_RNDN);} Real(int v):Real(double(v)){}
 Real(const Real&o){api->init2(value,bits);api->set(value,o.value,MPFR_RNDN);}~Real(){api->clear(value);} Real&operator=(const Real&o){if(this!=&o)api->set(value,o.value,MPFR_RNDN);return *this;}
 friend Real operator+(const Real&a,const Real&b){Real r;api->add(r.value,a.value,b.value,MPFR_RNDN);return r;}
 friend Real operator-(const Real&a,const Real&b){Real r;api->sub(r.value,a.value,b.value,MPFR_RNDN);return r;}
 friend Real operator*(const Real&a,const Real&b){Real r;api->mul(r.value,a.value,b.value,MPFR_RNDN);return r;}
 friend Real operator/(const Real&a,const Real&b){Real r;api->div(r.value,a.value,b.value,MPFR_RNDN);return r;}
 friend bool operator==(const Real&a,const Real&b){return api->compare(a.value,b.value)==0;}
 double output()const{return api->get_d(value,MPFR_RNDN);}
private:mpfr_t value;
};
}
