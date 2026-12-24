#include "swe_native_common.hpp"
#include <chrono>
#include <cmath>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

using swe_native::complex;

#ifdef SWE_LOCK_OPENMP_RUNTIME
static bool runtime_locked=false;
static void lock_openmp_runtime() {
    if (!runtime_locked) { mexLock(); runtime_locked=true; }
}
#else
static void lock_openmp_runtime() {}
#endif

static void require_shape(const mxArray* value, mwSize rows, mwSize columns,
                          const char* name) {
    swe_native::require_double(value, name);
    if (mxGetM(value) != rows || mxGetN(value) != columns) {
        mexErrMsgIdAndTxt("swe:currentNativeShape",
            "%s must have size %llu x %llu.", name,
            static_cast<unsigned long long>(rows),
            static_cast<unsigned long long>(columns));
    }
}

static complex read_value(const double* real_value,const double* imag_value,
                          mwIndex index) {
    return complex(real_value[index],imag_value?imag_value[index]:0.0);
}

static void accumulate_degree(int N, int ring_count, int row, int m, int n,
    const std::vector<AngularScalar>& p, const std::vector<AngularScalar>& d,
    const double* theta, const double* kr, const double* radial_j,
    const double* radial_j2,
    const double* jr_real,const double* jr_imag,
    const double* jt_real,const double* jt_imag,
    const double* jp_real,const double* jp_imag,
    double scale, complex& q1, complex& q2) {

    const double parity = (m > 0 && (m & 1)) ? -1.0 : 1.0;
    const double alpha = parity/std::sqrt(
        2.0*3.1415926535897932384626433832795*n*(n+1.0));
    complex sum1(0.0,0.0),sum2(0.0,0.0);
    const size_t modal_base=static_cast<size_t>(ring_count)*row;
    const size_t radial_base=static_cast<size_t>(ring_count)*(n-1);
    for (int ring=0;ring<ring_count;++ring) {
        const double sine=std::sin(theta[ring]);
        const double v=(m==0)?0.0:static_cast<double>(m)*p[ring].value()/sine;
        const complex current_r=read_value(jr_real,jr_imag,modal_base+ring);
        const complex current_t=read_value(jt_real,jt_imag,modal_base+ring);
        const complex current_p=read_value(jp_real,jp_imag,modal_base+ring);
        const double j=radial_j[radial_base+ring];
        const double j2=radial_j2[radial_base+ring];
        const double beta_j=(n*(n+1.0)/kr[ring])*j;
        sum1 += j*(complex(0.0,-v)*current_t-d[ring].value()*current_p);
        sum2 += beta_j*p[ring].value()*current_r
            + j2*(d[ring].value()*current_t+complex(0.0,-v)*current_p);
    }
    q1=scale*alpha*sum1;
    q2=scale*alpha*sum2;
}

void mexFunction(int nlhs, mxArray* plhs[], int nrhs, const mxArray* prhs[]) {
    lock_openmp_runtime();
    if ((nrhs!=10 && nrhs!=11) || nlhs!=3) {
        mexErrMsgIdAndTxt("swe:currentNativeUsage",
            "Inputs N,k,eta,theta,kr,j,j2,Jr,Jtheta,Jphi and optional active m; outputs Q1,Q2,time.");
    }
    for (int index=0;index<nrhs;++index)
        swe_native::require_double(prhs[index],"input");
    const int N=static_cast<int>(mxGetScalar(prhs[0]));
    const double k=mxGetScalar(prhs[1]);
    const double eta=mxGetScalar(prhs[2]);
    const int ring_count=static_cast<int>(mxGetNumberOfElements(prhs[3]));
    const int M=2*N+1;
    std::vector<int> modes;
    if (nrhs==11) {
        const mwSize mode_count=mxGetNumberOfElements(prhs[10]);
        const double* requested=mxGetPr(prhs[10]);
        modes.resize(mode_count);
        for (mwIndex index=0;index<mode_count;++index) {
            modes[index]=static_cast<int>(requested[index]);
            if (requested[index]!=modes[index] || modes[index]<-N || modes[index]>N)
                mexErrMsgIdAndTxt("swe:currentNativeModes",
                    "Active m must be integers in [-N,N].");
        }
    } else {
        modes.resize(M);
        for (int index=0;index<M;++index) modes[index]=index-N;
    }
    const int mode_count=static_cast<int>(modes.size());
    if (N<1 || ring_count<1 || !(k>0.0) || !(eta>0.0)
            || mxGetNumberOfElements(prhs[4])!=static_cast<mwSize>(ring_count))
        mexErrMsgIdAndTxt("swe:currentNativeInput","Invalid scalar/vector input.");
    require_shape(prhs[5],ring_count,N,"j");
    require_shape(prhs[6],ring_count,N,"j2");
    if (mode_count<1)
        mexErrMsgIdAndTxt("swe:currentNativeModes","At least one m is required.");
    require_shape(prhs[7],ring_count,mode_count,"Jr");
    require_shape(prhs[8],ring_count,mode_count,"Jtheta");
    require_shape(prhs[9],ring_count,mode_count,"Jphi");

    const mwSize dims[2]={static_cast<mwSize>(mode_count),static_cast<mwSize>(N)};
    plhs[0]=mxCreateNumericArray(2,dims,mxDOUBLE_CLASS,mxCOMPLEX);
    plhs[1]=mxCreateNumericArray(2,dims,mxDOUBLE_CLASS,mxCOMPLEX);
    const double* theta=mxGetPr(prhs[3]);
    const double* kr=mxGetPr(prhs[4]);
    const double* radial_j=mxGetPr(prhs[5]);
    const double* radial_j2=mxGetPr(prhs[6]);
    const double* jr_real=mxGetPr(prhs[7]); const double* jr_imag=mxGetPi(prhs[7]);
    const double* jt_real=mxGetPr(prhs[8]); const double* jt_imag=mxGetPi(prhs[8]);
    const double* jp_real=mxGetPr(prhs[9]); const double* jp_imag=mxGetPi(prhs[9]);
    double* q1_real=mxGetPr(plhs[0]); double* q1_imag=mxGetPi(plhs[0]);
    double* q2_real=mxGetPr(plhs[1]); double* q2_imag=mxGetPi(plhs[1]);
    const double scale=-k*std::sqrt(eta);
    const auto start=std::chrono::steady_clock::now();

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic,1)
#endif
    for (int row=0;row<mode_count;++row) {
        const int m=modes[row];
        const int ma=std::abs(m);
        std::vector<AngularScalar> p(ring_count,1.0/std::sqrt(2.0));
        std::vector<AngularScalar> d(ring_count,0.0);
        for (int order=1;order<=ma;++order) {
            const double factor=std::sqrt((2.0*order+1.0)/(2.0*order));
            for (int ring=0;ring<ring_count;++ring) {
                const double sine=std::sin(theta[ring]);
                const double cosine=std::cos(theta[ring]);
                const AngularScalar next_p=factor*sine*p[ring];
                const AngularScalar next_d=factor*(cosine*p[ring]+sine*d[ring]);
                p[ring]=next_p; d[ring]=next_d;
            }
        }

        if (ma>=1 && ma<=N) {
            complex q1,q2;
            accumulate_degree(N,ring_count,row,m,ma,p,d,theta,kr,
                radial_j,radial_j2,jr_real,jr_imag,jt_real,jt_imag,
                jp_real,jp_imag,scale,q1,q2);
            const size_t output=row+static_cast<size_t>(mode_count)*(ma-1);
            q1_real[output]=q1.real(); q1_imag[output]=q1.imag();
            q2_real[output]=q2.real(); q2_imag[output]=q2.imag();
        }

        if (ma<N) {
            std::vector<AngularScalar> p_previous=p,d_previous=d;
            const double first_factor=std::sqrt(2.0*ma+3.0);
            std::vector<AngularScalar> p_current(ring_count),d_current(ring_count);
            for (int ring=0;ring<ring_count;++ring) {
                const double sine=std::sin(theta[ring]);
                const double cosine=std::cos(theta[ring]);
                p_current[ring]=first_factor*cosine*p_previous[ring];
                d_current[ring]=first_factor*(-sine*p_previous[ring]
                    + cosine*d_previous[ring]);
            }
            int next_degree=ma+1;
            if (next_degree>=1 && next_degree<=N) {
                complex q1,q2;
                accumulate_degree(N,ring_count,row,m,next_degree,p_current,
                    d_current,theta,kr,radial_j,radial_j2,jr_real,jr_imag,
                    jt_real,jt_imag,jp_real,jp_imag,scale,q1,q2);
                const size_t output=row+static_cast<size_t>(mode_count)*(next_degree-1);
                q1_real[output]=q1.real(); q1_imag[output]=q1.imag();
                q2_real[output]=q2.real(); q2_imag[output]=q2.imag();
            }
            for (int n=ma+2;n<=N;++n) {
                const double nn=static_cast<double>(n);
                const double mm=static_cast<double>(ma);
                const double a=std::sqrt((4.0*nn*nn-1.0)/(nn*nn-mm*mm));
                const double b=std::sqrt(((2.0*nn+1.0)
                    *((nn-1.0)*(nn-1.0)-mm*mm))
                    /((2.0*nn-3.0)*(nn*nn-mm*mm)));
                std::vector<AngularScalar> p_next(ring_count),d_next(ring_count);
                for (int ring=0;ring<ring_count;++ring) {
                    const double sine=std::sin(theta[ring]);
                    const double cosine=std::cos(theta[ring]);
                    p_next[ring]=a*cosine*p_current[ring]-b*p_previous[ring];
                    d_next[ring]=a*(-sine*p_current[ring]
                        + cosine*d_current[ring])-b*d_previous[ring];
                }
                p_previous.swap(p_current); p_current.swap(p_next);
                d_previous.swap(d_current); d_current.swap(d_next);
                complex q1,q2;
                accumulate_degree(N,ring_count,row,m,n,p_current,d_current,
                    theta,kr,radial_j,radial_j2,jr_real,jr_imag,jt_real,
                    jt_imag,jp_real,jp_imag,scale,q1,q2);
                const size_t output=row+static_cast<size_t>(mode_count)*(n-1);
                q1_real[output]=q1.real(); q1_imag[output]=q1.imag();
                q2_real[output]=q2.real(); q2_imag[output]=q2.imag();
            }
        }
    }
    const std::chrono::duration<double> elapsed=
        std::chrono::steady_clock::now()-start;
    plhs[2]=mxCreateDoubleScalar(elapsed.count());
}
