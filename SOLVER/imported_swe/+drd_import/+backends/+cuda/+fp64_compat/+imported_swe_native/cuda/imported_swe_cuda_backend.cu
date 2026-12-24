#include <cuda_runtime.h>
#include "../src/swe_angular_core.hpp"
using AngularScalar = swe_angular::Scalar;
#include <cmath>
#include <cstdio>

#ifdef _WIN32
#define IMPORTED_SWE_EXPORT extern "C" __declspec(dllexport)
#else
#define IMPORTED_SWE_EXPORT extern "C"
#endif

struct scaled_radial {
    double mantissa;
    long long exponent2;
};

__device__ inline scaled_radial sr_normalise(double mantissa,
    long long exponent2) {
    if (mantissa==0.0) return {0.0,0};
    int shift=0;
    const double fraction=frexp(mantissa,&shift);
    return {fraction,exponent2+static_cast<long long>(shift)};
}

__device__ inline scaled_radial sr_from_double(double value) {
    if (value==0.0) return {0.0,0};
    int exponent=0;
    return {frexp(value,&exponent),static_cast<long long>(exponent)};
}

__device__ inline scaled_radial sr_multiply(scaled_radial value,
    double factor) {
    if (value.mantissa==0.0 || factor==0.0) return {0.0,0};
    int exponent=0;
    const double fraction=frexp(factor,&exponent);
    return sr_normalise(value.mantissa*fraction,
        value.exponent2+static_cast<long long>(exponent));
}

__device__ inline scaled_radial sr_product(scaled_radial first,
    scaled_radial second) {
    if (first.mantissa==0.0 || second.mantissa==0.0) return {0.0,0};
    return sr_normalise(first.mantissa*second.mantissa,
        first.exponent2+second.exponent2);
}

__device__ inline scaled_radial sr_add(scaled_radial first,
    scaled_radial second) {
    if (first.mantissa==0.0) return second;
    if (second.mantissa==0.0) return first;
    const long long exponent=max(first.exponent2,second.exponent2);
    const long long da=first.exponent2-exponent;
    const long long db=second.exponent2-exponent;
    const double a=da<-1074?0.0:ldexp(first.mantissa,static_cast<int>(da));
    const double b=db<-1074?0.0:ldexp(second.mantissa,static_cast<int>(db));
    return sr_normalise(a+b,exponent);
}

__device__ inline scaled_radial sr_subtract(scaled_radial first,
    scaled_radial second) {
    second.mantissa=-second.mantissa;
    return sr_add(first,second);
}

__device__ inline scaled_radial sr_divide(scaled_radial numerator,
    scaled_radial denominator) {
    return sr_normalise(numerator.mantissa/denominator.mantissa,
        numerator.exponent2-denominator.exponent2);
}

__device__ inline double sr_to_double(scaled_radial value,
    double* underflow,double* overflow) {
    if (value.mantissa==0.0) return 0.0;
    if (value.exponent2>1024) {
        *overflow+=1.0;
        return copysign(INFINITY,value.mantissa);
    }
    if (value.exponent2<-1073) {
        *underflow+=1.0;
        return 0.0;
    }
    return ldexp(value.mantissa,static_cast<int>(value.exponent2));
}

__device__ inline double sr_relative(scaled_radial numerator,
    scaled_radial denominator) {
    if (numerator.mantissa==0.0) return 0.0;
    if (denominator.mantissa==0.0) return INFINITY;
    const long long delta=numerator.exponent2-denominator.exponent2;
    if (delta>1023) return INFINITY;
    if (delta<-1074) return 0.0;
    return fabs(ldexp(numerator.mantissa/denominator.mantissa,
        static_cast<int>(delta)));
}

__device__ double sr_residual(const scaled_radial* values,int last,double x) {
    double maximum=0.0;
    for (int n=1;n<last;++n) {
        const scaled_radial middle=sr_multiply(values[n],(2.0*n+1.0)/x);
        const scaled_radial predicted=sr_subtract(middle,values[n-1]);
        const scaled_radial difference=sr_subtract(values[n+1],predicted);
        scaled_radial scale=values[n+1];
        if (middle.exponent2>scale.exponent2) scale=middle;
        if (values[n-1].exponent2>scale.exponent2) scale=values[n-1];
        maximum=max(maximum,sr_relative(difference,scale));
    }
    return maximum;
}

__global__ void radial_kernel(int family,int N,double x,
    scaled_radial* j,scaled_radial* y,double* z_real,double* z_imag,
    double* z2_real,double* z2_imag,double* diagnostics) {
    if (blockIdx.x!=0 || threadIdx.x!=0) return;
    const int last=N+1;
    const bool need_j=family!=1;
    const bool need_y=family!=0;
    const bool forward=x>static_cast<double>(last)+20.0;
    const int extra=max(96,static_cast<int>(ceil(8.0*cbrt(max(1.0,x)))));
    if (need_j) {
        if (forward) {
            const double x2=x*x;
            j[0]=sr_from_double(x<1.0e-3?
                1.0-x2/6.0+x2*x2/120.0-x2*x2*x2/5040.0:sin(x)/x);
            j[1]=sr_from_double(x<1.0e-3?
                x*(1.0/3.0-x2/30.0+x2*x2/840.0):
                sin(x)/(x*x)-cos(x)/x);
            for (int n=1;n<last;++n)
                j[n+1]=sr_subtract(sr_multiply(j[n],(2.0*n+1.0)/x),j[n-1]);
        } else {
            const int top=last+extra;
            scaled_radial next{0.0,0};
            scaled_radial current{0.5,1};
            for (int n=top;n>=1;--n) {
                if (n<=last) j[n]=current;
                const scaled_radial previous=sr_subtract(
                    sr_multiply(current,(2.0*n+1.0)/x),next);
                next=current;
                current=previous;
            }
            j[0]=current;
            const double x2=x*x;
            const scaled_radial exact0=sr_from_double(x<1.0e-3?
                1.0-x2/6.0+x2*x2/120.0-x2*x2*x2/5040.0:sin(x)/x);
            const scaled_radial exact1=sr_from_double(x<1.0e-3?
                x*(1.0/3.0-x2/30.0+x2*x2/840.0):
                sin(x)/(x*x)-cos(x)/x);
            const bool use0=exact0.exponent2>exact1.exponent2 ||
                (exact0.exponent2==exact1.exponent2 &&
                 fabs(exact0.mantissa)>=fabs(exact1.mantissa));
            const scaled_radial factor=sr_divide(use0?exact0:exact1,
                j[use0?0:1]);
            for (int n=0;n<=last;++n) j[n]=sr_product(j[n],factor);
        }
    }
    if (need_y) {
        y[0]=sr_from_double(-cos(x)/x);
        y[1]=sr_from_double(-cos(x)/(x*x)-sin(x)/x);
        for (int n=1;n<last;++n)
            y[n+1]=sr_subtract(sr_multiply(y[n],(2.0*n+1.0)/x),y[n-1]);
    }
    double underflow=0.0,overflow=0.0;
    long long minimum_exponent=9223372036854775807LL;
    long long maximum_exponent=(-9223372036854775807LL-1LL);
    const double imaginary_sign=family==3?-1.0:1.0;
    for (int n=1;n<=N;++n) {
        scaled_radial j2{0.0,0},y2{0.0,0};
        if (need_j) j2=sr_multiply(sr_subtract(sr_multiply(j[n-1],n+1.0),
            sr_multiply(j[n+1],n)),1.0/(2.0*n+1.0));
        if (need_y) y2=sr_multiply(sr_subtract(sr_multiply(y[n-1],n+1.0),
            sr_multiply(y[n+1],n)),1.0/(2.0*n+1.0));
        if (need_j) {
            z_real[n-1]=sr_to_double(j[n],&underflow,&overflow);
            z2_real[n-1]=sr_to_double(j2,&underflow,&overflow);
        } else {
            z_real[n-1]=sr_to_double(y[n],&underflow,&overflow);
            z2_real[n-1]=sr_to_double(y2,&underflow,&overflow);
        }
        if (family==2 || family==3) {
            z_imag[n-1]=imaginary_sign*sr_to_double(y[n],&underflow,&overflow);
            z2_imag[n-1]=imaginary_sign*sr_to_double(y2,&underflow,&overflow);
        }
        const scaled_radial main_value=need_y?y[n]:j[n];
        if (main_value.mantissa!=0.0) {
            minimum_exponent=min(minimum_exponent,main_value.exponent2);
            maximum_exponent=max(maximum_exponent,main_value.exponent2);
        }
    }
    diagnostics[0]=need_j?sr_residual(j,last,x):0.0;
    diagnostics[1]=need_y?sr_residual(y,last,x):0.0;
    diagnostics[2]=static_cast<double>(minimum_exponent);
    diagnostics[3]=static_cast<double>(maximum_exponent);
    diagnostics[4]=underflow;
    diagnostics[5]=overflow;
    diagnostics[6]=forward?1.0:2.0;
}

__device__ inline double2 zadd(double2 a,double2 b) {
    return make_double2(a.x+b.x,a.y+b.y);
}
__device__ inline double2 zsub(double2 a,double2 b) {
    return make_double2(a.x-b.x,a.y-b.y);
}
__device__ inline double2 zmul(double2 a,double2 b) {
    return make_double2(a.x*b.x-a.y*b.y,a.x*b.y+a.y*b.x);
}
__device__ inline double2 zscale(double s,double2 a) {
    return make_double2(s*a.x,s*a.y);
}
__device__ inline double2 zdiv(double2 a,double2 b) {
    const double denominator=b.x*b.x+b.y*b.y;
    return make_double2((a.x*b.x+a.y*b.y)/denominator,
        (a.y*b.x-a.x*b.y)/denominator);
}
__device__ inline double2 read_split(const double* real_part,
    const double* imag_part,size_t index) {
    return make_double2(real_part[index],imag_part[index]);
}
__device__ inline double parity(int value) {
    return (abs(value)%2==0) ? 1.0 : -1.0;
}
__device__ inline double polar_v(int m,double sine,double cosine,
    double p,double derivative) {
    if (fabs(sine)>1.4210854715202004e-14)
        return static_cast<double>(m)*p/sine;
    return static_cast<double>(m)*cosine*derivative;
}

__device__ inline void accumulate_mode(int N,int M,int source_row,int n,
    int m,double sine,double cosine,double p,double derivative,
    double2 cr,double2 ct,double2 cp,const double* alpha,
    const double* r1_real,const double* r1_imag,
    const double* r2_real,const double* r2_imag,const double* beta,
    double2* s1,double2* s2) {
    if (n<1 || n>N) return;
    const size_t mode=source_row+static_cast<size_t>(M)*(n-1);
    const double2 r1=read_split(r1_real,r1_imag,n-1);
    const double2 r2=read_split(r2_real,r2_imag,n-1);
    const double a=alpha[mode];
    const double v=polar_v(m,sine,cosine,p,derivative);
    const double2 first=zscale(a,zmul(r1,zsub(zmul(make_double2(0.0,v),ct),
        zscale(derivative,cp))));
    const double2 second=zadd(zscale(a*beta[n-1]*p,zmul(r1,cr)),
        zscale(a,zmul(r2,zadd(zscale(derivative,ct),
            zmul(make_double2(0.0,v),cp)))));
    s1[mode]=zadd(s1[mode],first);
    s2[mode]=zadd(s2[mode],second);
}

__global__ void analyze_kernel(int N,int T,const double* cr_real,
    const double* cr_imag,const double* ct_real,const double* ct_imag,
    const double* cp_real,const double* cp_imag,const double* theta,
    const double* alpha,const double* r1_real,const double* r1_imag,
    const double* r2_real,const double* r2_imag,const double* beta,
    double k,double eta_admit,double radius,double2* s1,double2* s2,
    double* q_real,double* q_imag) {
    const int M=2*N+1;
    const int source_row=blockIdx.x*blockDim.x+threadIdx.x;
    if (source_row>=M) return;
    const int m=source_row-N;
    const int ma=abs(m);
    for (int n=1;n<=N;++n) {
        const size_t mode=source_row+static_cast<size_t>(M)*(n-1);
        s1[mode]=make_double2(0.0,0.0);
        s2[mode]=make_double2(0.0,0.0);
    }
    for (int t=0;t<T;++t) {
        const size_t sample=source_row+static_cast<size_t>(M)*t;
        const double2 cr=read_split(cr_real,cr_imag,sample);
        const double2 ct=read_split(ct_real,ct_imag,sample);
        const double2 cp=read_split(cp_real,cp_imag,sample);
        if (cr.x==0.0 && cr.y==0.0 && ct.x==0.0 && ct.y==0.0
                && cp.x==0.0 && cp.y==0.0) continue;
        const double cosine=cos(theta[t]);
        const double sine=sin(theta[t]);
        AngularScalar p=rsqrt(2.0),derivative=0.0;
        for (int order=1;order<=ma;++order) {
            const double factor=sqrt((2.0*order+1.0)/(2.0*order));
            const AngularScalar next_p=factor*sine*p;
            const AngularScalar next_d=factor*(cosine*p+sine*derivative);
            p=next_p; derivative=next_d;
        }
        accumulate_mode(N,M,source_row,ma,m,sine,cosine,p,derivative,
            cr,ct,cp,alpha,r1_real,r1_imag,r2_real,r2_imag,beta,s1,s2);
        if (ma<N) {
            const double factor=sqrt(2.0*ma+3.0);
            AngularScalar previous_p=p,previous_d=derivative;
            AngularScalar current_p=factor*cosine*previous_p;
            AngularScalar current_d=factor*(-sine*previous_p+cosine*previous_d);
            accumulate_mode(N,M,source_row,ma+1,m,sine,cosine,current_p,
                current_d,cr,ct,cp,alpha,r1_real,r1_imag,r2_real,r2_imag,
                beta,s1,s2);
            for (int n=ma+2;n<=N;++n) {
                const double nn=static_cast<double>(n);
                const double mm=static_cast<double>(ma);
                const double a=sqrt((4.0*nn*nn-1.0)/(nn*nn-mm*mm));
                const double b=sqrt(((2.0*nn+1.0)*
                    ((nn-1.0)*(nn-1.0)-mm*mm))/
                    ((2.0*nn-3.0)*(nn*nn-mm*mm)));
                const AngularScalar next_p=a*cosine*current_p-b*previous_p;
                const AngularScalar next_d=a*(-sine*current_p+cosine*current_d)
                    -b*previous_d;
                previous_p=current_p; previous_d=current_d;
                current_p=next_p; current_d=next_d;
                accumulate_mode(N,M,source_row,n,m,sine,cosine,current_p,
                    current_d,cr,ct,cp,alpha,r1_real,r1_imag,r2_real,r2_imag,
                    beta,s1,s2);
            }
        }
    }
    const int target_row=M-1-source_row;
    const int target_m=target_row-N;
    const double integration_scale=sqrt(eta_admit)/k*parity(target_m);
    const bool farfield=isinf(radius);
    for (int n=max(1,ma);n<=N;++n) {
        const size_t source_mode=source_row+static_cast<size_t>(M)*(n-1);
        const size_t target_mode=target_row+static_cast<size_t>(M)*(n-1);
        const double2 r1=read_split(r1_real,r1_imag,n-1);
        const double2 r2=read_split(r2_real,r2_imag,n-1);
        const double2 denominator1=zmul(r1,r1);
        double2 denominator2=zmul(r2,r2);
        if (!farfield) denominator2=zadd(denominator2,zscale(
            static_cast<double>(n)*(n+1)/(k*radius*k*radius),zmul(r1,r1)));
        const double2 q1=zdiv(zscale(integration_scale,s1[source_mode]),
            denominator1);
        const double2 q2=zdiv(zscale(integration_scale,s2[source_mode]),
            denominator2);
        q_real[2*target_mode]=q1.x; q_imag[2*target_mode]=q1.y;
        q_real[2*target_mode+1]=q2.x; q_imag[2*target_mode+1]=q2.y;
    }
}

static int set_error(char* message,int length,const char* operation,
    cudaError_t status) {
    std::snprintf(message,length,"%s failed: %s",operation,
        cudaGetErrorString(status));
    return static_cast<int>(status)+1;
}

IMPORTED_SWE_EXPORT int imported_swe_cuda_radial(int family,int N,double x,
    double* z_real,double* z_imag,double* z2_real,double* z2_imag,
    double* diagnostics,char* error_message,int error_length) {
    if (family<0 || family>3 || N<1 || !(x>0.0) || !std::isfinite(x)) {
        std::snprintf(error_message,error_length,"Invalid radial input.");
        return -1;
    }
    scaled_radial *d_j=nullptr,*d_y=nullptr;
    double *d_zr=nullptr,*d_zi=nullptr,*d_z2r=nullptr,*d_z2i=nullptr;
    double* d_diagnostics=nullptr;
    const size_t radial_count=static_cast<size_t>(N)+2;
    const size_t output_count=static_cast<size_t>(N);
    cudaError_t status=cudaMalloc(&d_j,radial_count*sizeof(scaled_radial));
    if(status!=cudaSuccess) return set_error(error_message,error_length,
        "cudaMalloc radial j",status);
    status=cudaMalloc(&d_y,radial_count*sizeof(scaled_radial));
    if(status!=cudaSuccess) goto failure;
    status=cudaMalloc(&d_zr,output_count*sizeof(double));
    if(status!=cudaSuccess) goto failure;
    status=cudaMalloc(&d_zi,output_count*sizeof(double));
    if(status!=cudaSuccess) goto failure;
    status=cudaMalloc(&d_z2r,output_count*sizeof(double));
    if(status!=cudaSuccess) goto failure;
    status=cudaMalloc(&d_z2i,output_count*sizeof(double));
    if(status!=cudaSuccess) goto failure;
    status=cudaMalloc(&d_diagnostics,7*sizeof(double));
    if(status!=cudaSuccess) goto failure;
    cudaMemset(d_zr,0,output_count*sizeof(double));
    cudaMemset(d_zi,0,output_count*sizeof(double));
    cudaMemset(d_z2r,0,output_count*sizeof(double));
    cudaMemset(d_z2i,0,output_count*sizeof(double));
    radial_kernel<<<1,1>>>(family,N,x,d_j,d_y,d_zr,d_zi,d_z2r,d_z2i,
        d_diagnostics);
    status=cudaDeviceSynchronize();
    if(status!=cudaSuccess) goto failure;
    status=cudaMemcpy(z_real,d_zr,output_count*sizeof(double),
        cudaMemcpyDeviceToHost);
    if(status!=cudaSuccess) goto failure;
    status=cudaMemcpy(z_imag,d_zi,output_count*sizeof(double),
        cudaMemcpyDeviceToHost);
    if(status!=cudaSuccess) goto failure;
    status=cudaMemcpy(z2_real,d_z2r,output_count*sizeof(double),
        cudaMemcpyDeviceToHost);
    if(status!=cudaSuccess) goto failure;
    status=cudaMemcpy(z2_imag,d_z2i,output_count*sizeof(double),
        cudaMemcpyDeviceToHost);
    if(status!=cudaSuccess) goto failure;
    status=cudaMemcpy(diagnostics,d_diagnostics,7*sizeof(double),
        cudaMemcpyDeviceToHost);
    if(status!=cudaSuccess) goto failure;
    cudaFree(d_j);cudaFree(d_y);cudaFree(d_zr);cudaFree(d_zi);
    cudaFree(d_z2r);cudaFree(d_z2i);cudaFree(d_diagnostics);
    if(diagnostics[5]>0.0) {
        std::snprintf(error_message,error_length,
            "The radial recurrence exceeds the FP64 output range.");
        return -2;
    }
    error_message[0]='\0';
    return 0;
failure:
    cudaFree(d_j);cudaFree(d_y);cudaFree(d_zr);cudaFree(d_zi);
    cudaFree(d_z2r);cudaFree(d_z2i);cudaFree(d_diagnostics);
    return set_error(error_message,error_length,"CUDA radial operation",status);
}

IMPORTED_SWE_EXPORT int imported_swe_cuda_analyze(int N,int T,
    const double* cr_real,const double* cr_imag,
    const double* ct_real,const double* ct_imag,
    const double* cp_real,const double* cp_imag,const double* theta,
    const double* alpha,const double* r1_real,const double* r1_imag,
    const double* r2_real,const double* r2_imag,const double* beta,
    double k,double eta_admit,double radius,double* q_real,double* q_imag,
    char* error_message,int error_length) {
    const int M=2*N+1;
    const size_t spectral_count=static_cast<size_t>(M)*T;
    const size_t modal_count=static_cast<size_t>(M)*N;
    const size_t q_count=2*modal_count;
    double *d_crr=nullptr,*d_cri=nullptr,*d_ctr=nullptr,*d_cti=nullptr;
    double *d_cpr=nullptr,*d_cpi=nullptr,*d_theta=nullptr,*d_alpha=nullptr;
    double *d_r1r=nullptr,*d_r1i=nullptr,*d_r2r=nullptr,*d_r2i=nullptr;
    double *d_beta=nullptr,*d_qr=nullptr,*d_qi=nullptr;
    double2 *d_s1=nullptr,*d_s2=nullptr;
#define ALLOCATE(pointer,count) do { cudaError_t s=cudaMalloc(&pointer,(count)*sizeof(*pointer)); if(s!=cudaSuccess) return set_error(error_message,error_length,"cudaMalloc",s); } while(0)
#define COPY(pointer,source,count) do { cudaError_t s=cudaMemcpy(pointer,source,(count)*sizeof(*pointer),cudaMemcpyHostToDevice); if(s!=cudaSuccess) return set_error(error_message,error_length,"cudaMemcpy H2D",s); } while(0)
    ALLOCATE(d_crr,spectral_count); ALLOCATE(d_cri,spectral_count);
    ALLOCATE(d_ctr,spectral_count); ALLOCATE(d_cti,spectral_count);
    ALLOCATE(d_cpr,spectral_count); ALLOCATE(d_cpi,spectral_count);
    ALLOCATE(d_theta,T); ALLOCATE(d_alpha,modal_count);
    ALLOCATE(d_r1r,N); ALLOCATE(d_r1i,N); ALLOCATE(d_r2r,N);
    ALLOCATE(d_r2i,N); ALLOCATE(d_beta,N); ALLOCATE(d_s1,modal_count);
    ALLOCATE(d_s2,modal_count); ALLOCATE(d_qr,q_count); ALLOCATE(d_qi,q_count);
    COPY(d_crr,cr_real,spectral_count); COPY(d_cri,cr_imag,spectral_count);
    COPY(d_ctr,ct_real,spectral_count); COPY(d_cti,ct_imag,spectral_count);
    COPY(d_cpr,cp_real,spectral_count); COPY(d_cpi,cp_imag,spectral_count);
    COPY(d_theta,theta,T); COPY(d_alpha,alpha,modal_count);
    COPY(d_r1r,r1_real,N); COPY(d_r1i,r1_imag,N);
    COPY(d_r2r,r2_real,N); COPY(d_r2i,r2_imag,N); COPY(d_beta,beta,N);
    cudaMemset(d_qr,0,q_count*sizeof(double)); cudaMemset(d_qi,0,q_count*sizeof(double));
    analyze_kernel<<<(M+127)/128,128>>>(N,T,d_crr,d_cri,d_ctr,d_cti,
        d_cpr,d_cpi,d_theta,d_alpha,d_r1r,d_r1i,d_r2r,d_r2i,d_beta,
        k,eta_admit,radius,d_s1,d_s2,d_qr,d_qi);
    cudaError_t status=cudaDeviceSynchronize();
    if(status!=cudaSuccess) return set_error(error_message,error_length,
        "CUDA analysis kernel",status);
    status=cudaMemcpy(q_real,d_qr,q_count*sizeof(double),cudaMemcpyDeviceToHost);
    if(status!=cudaSuccess) return set_error(error_message,error_length,"cudaMemcpy Q real",status);
    status=cudaMemcpy(q_imag,d_qi,q_count*sizeof(double),cudaMemcpyDeviceToHost);
    if(status!=cudaSuccess) return set_error(error_message,error_length,"cudaMemcpy Q imag",status);
    cudaFree(d_crr);cudaFree(d_cri);cudaFree(d_ctr);cudaFree(d_cti);
    cudaFree(d_cpr);cudaFree(d_cpi);cudaFree(d_theta);cudaFree(d_alpha);
    cudaFree(d_r1r);cudaFree(d_r1i);cudaFree(d_r2r);cudaFree(d_r2i);
    cudaFree(d_beta);cudaFree(d_s1);cudaFree(d_s2);cudaFree(d_qr);cudaFree(d_qi);
    error_message[0]='\0';
    return 0;
#undef ALLOCATE
#undef COPY
}
