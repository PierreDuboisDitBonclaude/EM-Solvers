#include "../../+core/gaussian_scaled_real.hpp"
#include "+mpfr/gaussian_mpfr_core.hpp"
#include "gaussian_transport_mex.hpp"
#include <vector>
#include <string>

namespace drd_gaussian_analytic {
using SD=drd_gaussian_scaled::Real<double>;
using DD=drd_gaussian_scaled::Real<dd_real>;
using QD=drd_gaussian_scaled::Real<qd_real>;
template<> inline double value(SD a) { return a.value(); }
template<> inline double value(DD a) { return a.value(); }
template<> inline double value(QD a) { return a.value(); }
template<> inline SD pi_value<SD>() { return drd_gaussian_scaled::Traits<double,1>::pi(); }
template<> inline DD pi_value<DD>() { return drd_gaussian_scaled::Traits<dd_real,2>::pi(); }
template<> inline QD pi_value<QD>() { return drd_gaussian_scaled::Traits<qd_real,4>::pi(); }
}
namespace {
struct MpTraits {
  using Real=drd_mpfr::Real;
  static Real load(const double*p,const double*e,std::size_t i,std::size_t stride,
                   int limbs,double fallback,std::size_t exponent_stride=0) {
    return drd_mpfr::load_components(p,e,i,stride,limbs,fallback,exponent_stride);
  }
  static void store(Real a,double*p,double*e,std::size_t i,std::size_t stride,int limbs) {
    drd_mpfr::store_components(a,p,e,i,stride,limbs);
  }
};
std::string text(const mxArray*a) {
  char*p=mxArrayToString(a); std::string s(p?p:""); mxFree(p); return s;
}
template<class Traits>
std::vector<typename Traits::Real> load(const mxArray* p,const char* name,std::size_t n) {
  auto v=drd_gaussian_mex::input(drd_gaussian_mex::field(p,name),n,1);
  if(!v.real) throw std::runtime_error(std::string("Missing parameter: ")+name);
  std::vector<typename Traits::Real> out(n);
  for(std::size_t i=0;i<n;++i) {
    for(int l=0;l<v.limbs;++l)
      if(v.imag[i+n*l]!=0) throw std::runtime_error("Geometry and physical scalars must be real.");
    out[i]=Traits::load(v.real,v.real_exponent,i,n,v.limbs,0,v.real_exponent_stride);
  }
  return out;
}
template<class Traits>
void run(const mxArray* pr[],mxArray* pl[],std::size_t n,int limbs,bool scalar_output) {
  using R=typename Traits::Real;
  auto xyz=load<Traits>(pr[0],"xyz",n*3),position=load<Traits>(pr[0],"position",3);
  auto rotation=load<Traits>(pr[0],"rotation",9),normal=load<Traits>(pr[0],"normal",n*3);
  drd_gaussian_analytic::Inputs<R> input;
  input.xyz=xyz.data(); input.position=position.data();
  input.rotation=rotation.data(); input.normal=normal.data();
  input.taper=load<Traits>(pr[0],"taper",1)[0];
  input.angle=load<Traits>(pr[0],"angle",1)[0];
  input.k=load<Traits>(pr[0],"k",1)[0]; input.eta=load<Traits>(pr[0],"eta",1)[0];
  input.power=load<Traits>(pr[0],"power",1)[0]; input.default_power=mxGetScalar(pr[7])!=0;
  R normalization_value,power_value;
  input.normalization_value=&normalization_value; input.power_value=&power_value;
  double *parts[6],*exponents[6];
  for(int f=0;f<3;++f) {
    auto o=drd_gaussian_mex::output(pl[5+f],n,limbs);
    parts[2*f]=o.real; parts[2*f+1]=o.imag;
    exponents[2*f]=o.real_exponent; exponents[2*f+1]=o.imag_exponent;
  }
  drd_gaussian_analytic::solve<R>(
      nullptr,n,nullptr,nullptr,0,0,static_cast<int>(mxGetScalar(pr[4])),
      mxGetScalar(pr[5])!=0,0,0,0,nullptr,nullptr,0,nullptr,mxGetScalar(pr[6])!=0,
      mxGetPr(pl[0]),mxGetPi(pl[0]),mxGetPr(pl[1]),mxGetPi(pl[1]),mxGetPr(pl[2]),mxGetPi(pl[2]),
      mxGetPr(pl[3]),mxGetPr(pl[4]),nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,
      nullptr,nullptr,0,parts,exponents,limbs,&Traits::store,&input);
  if(scalar_output) {
    const R values[2]={normalization_value,power_value};
    for(int s=0;s<2;++s) {
      auto out=drd_gaussian_mex::output(pl[8+s],1,limbs,1);
      Traits::store(values[s],out.real,out.real_exponent,0,1,limbs);
    }
  }
}
}
void mexFunction(int nl,mxArray* pl[],int nr,const mxArray* pr[]) {
  if(nr!=9 || (nl!=8 && nl!=10))
    mexErrMsgIdAndTxt("gaussian_source:NativeCall","Invalid precise Gaussian call.");
  const std::size_t n=static_cast<std::size_t>(mxGetScalar(pr[8]));
  for(int f=0;f<3;++f) pl[f]=mxCreateDoubleMatrix(n,3,mxCOMPLEX);
  pl[3]=mxCreateDoubleScalar(0); pl[4]=mxCreateDoubleScalar(0);
  const std::string precision=text(pr[1]);
  try {
    drd_gaussian_runtime::keep_openmp();
    if(precision=="mpfr") {
      const int bits=static_cast<int>(mxGetScalar(pr[2]));
      drd_mpfr::Api api(text(pr[3])); drd_mpfr::context(api,bits);
      run<MpTraits>(pr,pl,n,(bits+52)/53+1,nl==10);
    } else if(precision=="double_double")
      run<drd_gaussian_scaled::Traits<dd_real,2>>(pr,pl,n,2,nl==10);
    else if(precision=="quad_double")
      run<drd_gaussian_scaled::Traits<qd_real,4>>(pr,pl,n,4,nl==10);
    else if(precision=="fp64_scaled")
      run<drd_gaussian_scaled::Traits<double,1>>(pr,pl,n,1,nl==10);
    else throw std::runtime_error("Unsupported precise Gaussian precision.");
    for(int f=0;f<3;++f) drd_gaussian_mex::record_runtime(pl[5+f]);
  } catch(const std::exception& e) {
    mexErrMsgIdAndTxt("gaussian_source:NativeRuntime","%s",e.what());
  }
}
