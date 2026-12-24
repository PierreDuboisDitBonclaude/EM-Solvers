// Vector elementwise arithmetic only; all physical formulas live in the four m-files.
#include "mex.h"
#include <mpc.h>
#include <cmath>
#include <algorithm>
#include <cstring>
#include <limits>
struct Real { mpfr_t v; explicit Real(int p){mpfr_init2(v,p);} ~Real(){mpfr_clear(v);} };
struct Cx { mpc_t v; explicit Cx(int p){mpc_init2(v,p);} ~Cx(){mpc_clear(v);} };
static constexpr mpfr_rnd_t R=MPFR_RNDN; static constexpr mpc_rnd_t C=MPC_RNDNN;
static void readpart(mpfr_ptr x,const double *a,size_t n,size_t i,int L,int h,Real &tmp){
  mpfr_set_zero(x,1);
  for(int j=L-1;j>=0;--j){double m=a[i+n*(h*L+j)]; if(m==0)continue;
    mpfr_set_d(tmp.v,m,R);mpfr_mul_2si(tmp.v,tmp.v,(long)a[i+n*((2+h)*L+j)],R);mpfr_add(x,x,tmp.v,R);}
}
static bool writepart(mpfr_srcptr x,double *a,size_t n,size_t i,int L,int h,Real &tmp,Real &rest){
  if(!mpfr_number_p(x))return false;
  mpfr_set(rest.v,x,R);for(int j=0;j<L&&!mpfr_zero_p(rest.v);++j){
    long e=0;double m=mpfr_get_d_2exp(&e,rest.v,R);a[i+n*(h*L+j)]=m;a[i+n*((2+h)*L+j)]=(double)e;
    mpfr_set_d(tmp.v,m,R);mpfr_mul_2si(tmp.v,tmp.v,e,R);mpfr_sub(rest.v,rest.v,tmp.v,R);
  }return true;
}
static void scaled_erfc_ray(mpc_ptr out,mpfr_srcptr x,int p){
  double a=mpfr_get_d(x,R);bool series=a<std::sqrt((p+48)*std::log(2.0));
  int work=p+64+(series?(int)std::ceil(2*a*a):0);Cx z(work),z2(work),term(work),s(work),v(work);Real rt(work),mag(work),tol(work);
  mpfr_set_ui(rt.v,2,R);mpfr_sqrt(rt.v,rt.v,R);mpfr_div(mpc_realref(z.v),x,rt.v,R);mpfr_set(mpc_imagref(z.v),mpc_realref(z.v),R);
  mpc_mul(z2.v,z.v,z.v,C);mpfr_const_pi(rt.v,R);mpfr_sqrt(rt.v,rt.v,R);
  mpfr_set_ui_2exp(tol.v,1,-p-30,R);
  if(series){
    mpc_set(term.v,z.v,C);mpc_set(s.v,term.v,C);
    for(int j=1;j<12*work+128;++j){
      mpc_mul(term.v,term.v,z2.v,C);mpc_div_ui(term.v,term.v,j,C);mpc_neg(term.v,term.v,C);
      mpc_div_ui(v.v,term.v,2*j+1,C);mpc_add(s.v,s.v,v.v,C);mpc_abs(mag.v,v.v,R);
      if(mpfr_cmp(mag.v,tol.v)<0&&j>a*a)break;
    }
    mpc_mul_ui(s.v,s.v,2,C);mpc_div_fr(s.v,s.v,rt.v,C);mpc_ui_sub(s.v,1,s.v,C);
    mpc_exp(v.v,z2.v,C);mpc_mul(out,v.v,s.v,C);
  }else{
    mpc_set_ui(s.v,1,C);mpc_set_ui(term.v,1,C);mpc_mul_ui(z2.v,z2.v,2,C);
    for(int j=1;j<4*p+256;++j){
      mpc_mul_si(term.v,term.v,-(2*j-1),C);mpc_div(term.v,term.v,z2.v,C);mpc_add(s.v,s.v,term.v,C);
      mpc_abs(mag.v,term.v,R);if(mpfr_cmp(mag.v,tol.v)<0)break;
    }
    mpc_mul_fr(z.v,z.v,rt.v,C);mpc_div(out,s.v,z.v,C);
  }
}
void mexFunction(int nl,mxArray **out,int nr,const mxArray **in){
  if(nr!=4||nl!=1||!mxIsChar(in[0]))mexErrMsgTxt("Expected operation, bits and two real wire arrays.");
  char op[20]={0};mxGetString(in[0],op,sizeof(op));int bits=(int)mxGetScalar(in[1]);int L=(bits+52)/53;
  if(bits<53||bits>4096)mexErrMsgTxt("Unsupported precision.");
  size_t n=mxGetM(in[2]),nb=mxGetM(in[3]);
  if(!mxIsDouble(in[2])||!mxIsDouble(in[3])||mxIsComplex(in[2])||mxIsComplex(in[3])||
     mxGetN(in[2])!=(size_t)4*L||mxGetN(in[3])!=(size_t)4*L||(nb!=n&&nb!=1))mexErrMsgTxt("Invalid operand shape.");
  const char* names[]={"add","sub","mul","div","sqrt","exp","log","abs","conj","pi","euler","faddeeva","cos","sin","atan2"};
  int code=-1;for(int j=0;j<15;++j)if(!strcmp(op,names[j]))code=j;if(code<0)mexErrMsgTxt("Unknown arithmetic operation.");
  const double *a=mxGetPr(in[2]),*b=mxGetPr(in[3]);out[0]=mxCreateDoubleMatrix(n,4*L,mxREAL);double *o=mxGetPr(out[0]);
  Cx x(bits),y(bits),z(bits);Real tmp(bits+64),rest(bits+64);
  for(size_t i=0;i<n;++i){
    readpart(mpc_realref(x.v),a,n,i,L,0,tmp);readpart(mpc_imagref(x.v),a,n,i,L,1,tmp);
    if(code<4||code==14){size_t k=nb==1?0:i;readpart(mpc_realref(y.v),b,nb,k,L,0,tmp);readpart(mpc_imagref(y.v),b,nb,k,L,1,tmp);}
    switch(code){
      case 0:mpc_add(z.v,x.v,y.v,C);break;case 1:mpc_sub(z.v,x.v,y.v,C);break;
      case 2:mpc_mul(z.v,x.v,y.v,C);break;case 3:mpc_div(z.v,x.v,y.v,C);break;
      case 4:mpc_sqrt(z.v,x.v,C);break;case 5:mpc_exp(z.v,x.v,C);break;case 6:mpc_log(z.v,x.v,C);break;
      case 7:mpc_abs(tmp.v,x.v,R);mpc_set_fr(z.v,tmp.v,C);break;case 8:mpc_conj(z.v,x.v,C);break;
      case 9:mpfr_const_pi(tmp.v,R);mpc_set_fr(z.v,tmp.v,C);break;case 10:mpfr_const_euler(tmp.v,R);mpc_set_fr(z.v,tmp.v,C);break;
      case 11:scaled_erfc_ray(z.v,mpc_realref(x.v),bits);break;case 12:mpc_cos(z.v,x.v,C);break;case 13:mpc_sin(z.v,x.v,C);break;
      case 14:mpfr_atan2(tmp.v,mpc_realref(x.v),mpc_realref(y.v),R);mpc_set_fr(z.v,tmp.v,C);break;
    }
    if(!writepart(mpc_realref(z.v),o,n,i,L,0,tmp,rest)||!writepart(mpc_imagref(z.v),o,n,i,L,1,tmp,rest))mexErrMsgTxt("Invalid panel arithmetic domain.");
  }
}
