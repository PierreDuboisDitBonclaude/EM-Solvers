#define SWE_POINT_FIELD_MODE 1
#include <cuda_runtime.h>
#include "../src/swe_angular_core.hpp"
using AngularScalar = swe_angular::Scalar;
#include <cmath>
#include <cstdio>
#include <vector>

#ifdef _WIN32
#define SWE_EXPORT extern "C" __declspec(dllexport)
#else
#define SWE_EXPORT extern "C"
#endif

__device__ inline double2 zadd(double2 a, double2 b) {
    return make_double2(a.x+b.x, a.y+b.y);
}

__device__ inline double2 zmul(double2 a, double2 b) {
    return make_double2(a.x*b.x-a.y*b.y, a.x*b.y+a.y*b.x);
}

__device__ inline double2 zscale(double value, double2 a) {
    return make_double2(value*a.x, value*a.y);
}

__device__ inline double2 negative_i_power(int exponent) {
    switch (exponent&3) {
        case 0: return make_double2(1.0,0.0);
        case 1: return make_double2(0.0,-1.0);
        case 2: return make_double2(-1.0,0.0);
        default: return make_double2(0.0,1.0);
    }
}

__device__ inline double2 read_split(const double* real_part,
                                     const double* imag_part, int index) {
    return make_double2(real_part[index], imag_part ? imag_part[index] : 0.0);
}

__device__ inline void accumulate_order(
    int n, int mi, int m, int M, double pn, double dn, double sine,
    const double* alpha, const double* beta,
    const double* q_real, const double* q_imag,
    const double* r1_real, const double* r1_imag,
    const double* r2_real, const double* r2_imag,
    double2& er, double2& et, double2& ep,
    double2& hr, double2& ht, double2& hp) {

    const int mode = mi + M*(n-1);
    const int qindex = 2*mode;
    const double2 q1 = read_split(q_real,q_imag,qindex);
    const double2 q2 = read_split(q_real,q_imag,qindex+1);
    const double2 r1 = read_split(r1_real,r1_imag,n-1);
    const double2 r2 = read_split(r2_real,r2_imag,n-1);
    const double a = alpha[mode];
    const double v = static_cast<double>(m)*pn/sine;
    const double2 iv = make_double2(0.0,v);
    const double2 a1 = zscale(a,r1);
    const double2 a2 = zscale(a,r2);
    const double2 abr1 = zscale(beta[n-1],a1);

    er = zadd(er,zscale(pn,zmul(abr1,q2)));
    et = zadd(et,zadd(zmul(iv,zmul(a1,q1)),zscale(dn,zmul(a2,q2))));
    ep = zadd(ep,zadd(zscale(-dn,zmul(a1,q1)),zmul(iv,zmul(a2,q2))));
    hr = zadd(hr,zscale(pn,zmul(abr1,q1)));
    ht = zadd(ht,zadd(zmul(iv,zmul(a1,q2)),zscale(dn,zmul(a2,q1))));
    hp = zadd(hp,zadd(zscale(-dn,zmul(a1,q2)),zmul(iv,zmul(a2,q1))));
}

__global__ void synthesize_kernel(
    int N, int T, const double* theta, const double* alpha,
    const double* beta, const double* q_real, const double* q_imag,
    const double* r1_real, const double* r1_imag,
    const double* r2_real, const double* r2_imag,
    double* output_real, double* output_imag) {

    const int M = 2*N+1;
    const int linear = blockIdx.x*blockDim.x+threadIdx.x;
    if (linear >= M*T) return;
    const int mi = linear % M;
    const int t = linear/M;
    const int m = mi-N;
    const int ma = abs(m);
    const double x = cos(theta[t]);
    const double sine = sin(theta[t]);

    AngularScalar p = rsqrt(2.0);
    AngularScalar d = 0.0;
    for (int mm=1; mm<=ma; ++mm) {
        const double factor = sqrt((2.0*mm+1.0)/(2.0*mm));
        const AngularScalar next_p = factor*sine*p;
        const AngularScalar next_d = factor*(x*p+sine*d);
        p=next_p; d=next_d;
    }

    double2 er=make_double2(0,0), et=er, ep=er, hr=er, ht=er, hp=er;
    if (ma >= 1 && ma <= N) {
        accumulate_order(ma,mi,m,M,p,d,sine,alpha,beta,q_real,q_imag,
            r1_real,r1_imag,r2_real,r2_imag,er,et,ep,hr,ht,hp);
    }

    if (ma < N) {
        const double factor = sqrt(2.0*ma+3.0);
        AngularScalar p_previous = p;
        AngularScalar d_previous = d;
        AngularScalar p_current = factor*x*p_previous;
        AngularScalar d_current = factor*(-sine*p_previous+x*d_previous);
        const int n_current = ma+1;
        if (n_current >= 1) {
            accumulate_order(n_current,mi,m,M,p_current,d_current,sine,
                alpha,beta,q_real,q_imag,r1_real,r1_imag,r2_real,r2_imag,
                er,et,ep,hr,ht,hp);
        }
        for (int n=ma+2; n<=N; ++n) {
            const double nn=static_cast<double>(n);
            const double mm=static_cast<double>(ma);
            const double a=sqrt((4.0*nn*nn-1.0)/(nn*nn-mm*mm));
            const double b=sqrt(((2.0*nn+1.0)*((nn-1.0)*(nn-1.0)-mm*mm))
                /((2.0*nn-3.0)*(nn*nn-mm*mm)));
            const AngularScalar p_next=a*x*p_current-b*p_previous;
            const AngularScalar d_next=a*(-sine*p_current+x*d_current)-b*d_previous;
            p_previous=p_current; d_previous=d_current;
            p_current=p_next; d_current=d_next;
            accumulate_order(n,mi,m,M,p_current,d_current,sine,alpha,beta,
                q_real,q_imag,r1_real,r1_imag,r2_real,r2_imag,
                er,et,ep,hr,ht,hp);
        }
    }

    const double2 values[6]={er,et,ep,hr,ht,hp};
    for (int component=0; component<6; ++component) {
        const int out=linear+component*M*T;
        output_real[out]=values[component].x;
        output_imag[out]=values[component].y;
    }
}

__device__ inline double polar_p_over_sine(
    int ma, double sine, double cosine, double pn, double dn) {
    if (fabs(sine)>1e-12) return pn/sine;
    if (ma==1) return (cosine>=0.0 ? 1.0 : -1.0)*dn;
    return 0.0;
}

__global__ void point_radial_kernel(
    int N, int count, const double* radius, double k, int farfield,
    double* r1_real, double* r1_imag,
    double* r2_real, double* r2_imag, double* status) {

    const int point=blockIdx.x*blockDim.x+threadIdx.x;
    if (point>=count) return;
    const double x=k*radius[point];
    const int highest=N+1;
    const int stride=N+2;
    const size_t base=static_cast<size_t>(point)*stride;
    const size_t r2base=static_cast<size_t>(point)*N;
    status[point]=0.0;
    if (farfield) {
        const double scale=3.5449077018110320546;
        r1_real[base]=0.0; r1_imag[base]=0.0;
        r1_real[base+N+1]=0.0; r1_imag[base+N+1]=0.0;
        for (int n=1;n<=N;++n) {
            const double2 r1=negative_i_power(n+1);
            const double2 r2=negative_i_power(n);
            r1_real[base+n]=scale*r1.x;
            r1_imag[base+n]=scale*r1.y;
            r2_real[r2base+n-1]=scale*r2.x;
            r2_imag[r2base+n-1]=scale*r2.y;
        }
        return;
    }
    if (!(x>0.0) || !isfinite(x)) { status[point]=1.0; return; }

    const double sx=sin(x),cx=cos(x);
    r1_real[base]=sx/x;
    r1_imag[base]=-cx/x;

    if (highest>=1) {
        r1_imag[base+1]=-cx/(x*x)-sx/x;
        if (x>static_cast<double>(N)+20.0) {
            r1_real[base+1]=sx/(x*x)-cx/x;
            for (int n=1;n<highest;++n)
                r1_real[base+n+1]=(2.0*n+1.0)/x*r1_real[base+n]-r1_real[base+n-1];
        } else {
            const int extra=static_cast<int>(1.5*sqrt(static_cast<double>(N)+1.0)+16.0);
            const int L=(highest+32>highest+extra) ? highest+32 : highest+extra;
            double next=0.0,current=1.0;
            for (int n=L;n>=1;--n) {
                const double previous=(2.0*n+1.0)/x*current-next;
                if (!isfinite(previous)) { status[point]=1.0; return; }
                next=current; current=previous;
            }
            if (current==0.0 || !isfinite(current)) { status[point]=1.0; return; }
            const double scale=r1_real[base]/current;
            next=0.0; current=1.0;
            if (L<=highest) r1_real[base+L]=current*scale;
            for (int n=L;n>=1;--n) {
                const double previous=(2.0*n+1.0)/x*current-next;
                if (n-1<=highest) r1_real[base+n-1]=previous*scale;
                next=current; current=previous;
            }
        }
        for (int n=1;n<highest;++n) {
            r1_imag[base+n+1]=(2.0*n+1.0)/x*r1_imag[base+n]-r1_imag[base+n-1];
            if (!isfinite(r1_imag[base+n+1])) { status[point]=1.0; return; }
        }
    }

    for (int n=1;n<=N;++n) {
        const double denominator=2.0*n+1.0;
        r2_real[r2base+n-1]=((n+1.0)*r1_real[base+n-1]
            -static_cast<double>(n)*r1_real[base+n+1])/denominator;
        r2_imag[r2base+n-1]=((n+1.0)*r1_imag[base+n-1]
            -static_cast<double>(n)*r1_imag[base+n+1])/denominator;
        if (!isfinite(r1_real[base+n]) || !isfinite(r2_real[r2base+n-1])
            || !isfinite(r2_imag[r2base+n-1])) status[point]=1.0;
    }
}

__global__ void point_diagonal_kernel(
    int diagonal_order,int count,const double* theta,
    AngularScalar* diagonal_p,AngularScalar* diagonal_d) {

    const int point=blockIdx.x*blockDim.x+threadIdx.x;
    if (point>=count) return;
    const size_t base=static_cast<size_t>(point)*(diagonal_order+1);
    const double sine=sin(theta[point]);
    const double cosine=cos(theta[point]);
    AngularScalar p=rsqrt(2.0),d=0.0;
    diagonal_p[base]=p;
    diagonal_d[base]=d;
    for (int m=1;m<=diagonal_order;++m) {
        const double factor=sqrt((2.0*m+1.0)/(2.0*m));
        const AngularScalar next_p=factor*sine*p;
        const AngularScalar next_d=factor*(cosine*p+sine*d);
        p=next_p; d=next_d;
        diagonal_p[base+m]=p;
        diagonal_d[base+m]=d;
    }
}

__device__ inline void accumulate_point_order(
    int n, int mi, int m, int M, double pn, double dn,
    double sine, double cosine, double kr, int farfield, int point, int radial_stride,
    const double* alpha, const double* q_real, const double* q_imag,
    const double* r1_real, const double* r1_imag,
    const double* r2_real, const double* r2_imag,
    double2& er, double2& et, double2& ep,
    double2& hr, double2& ht, double2& hp) {

    const int mode=mi+M*(n-1);
    const int qindex=2*mode;
    const int ma=abs(m);
    const size_t r1index=static_cast<size_t>(point)*radial_stride+n;
    const size_t r2index=static_cast<size_t>(point)*(radial_stride-2)+(n-1);
    const double2 q1=read_split(q_real,q_imag,qindex);
    const double2 q2=read_split(q_real,q_imag,qindex+1);
    const double2 r1=read_split(r1_real,r1_imag,static_cast<int>(r1index));
    const double2 r2=read_split(r2_real,r2_imag,static_cast<int>(r2index));
    const double a=alpha[mode];
    const double v=static_cast<double>(m)*polar_p_over_sine(ma,sine,cosine,pn,dn);
    const double2 iv=make_double2(0.0,v);
    const double2 a1=zscale(a,r1);
    const double2 a2=zscale(a,r2);
    const double2 abr1=farfield ? make_double2(0.0,0.0) :
        zscale((n*(n+1.0))/kr,a1);

    er=zadd(er,zscale(pn,zmul(abr1,q2)));
    et=zadd(et,zadd(zmul(iv,zmul(a1,q1)),zscale(dn,zmul(a2,q2))));
    ep=zadd(ep,zadd(zscale(-dn,zmul(a1,q1)),zmul(iv,zmul(a2,q2))));
    hr=zadd(hr,zscale(pn,zmul(abr1,q1)));
    ht=zadd(ht,zadd(zmul(iv,zmul(a1,q2)),zscale(dn,zmul(a2,q1))));
    hp=zadd(hp,zadd(zscale(-dn,zmul(a1,q2)),zmul(iv,zmul(a2,q1))));
}

__global__ void evaluate_points_kernel(
    int N, int count, const double* radius, const double* theta,
    const double* phi, double k, int farfield, const double* alpha,
    const double* q_real, const double* q_imag,
    const double* r1_real, const double* r1_imag,
    const double* r2_real, const double* r2_imag,
    const double* status, double* output_real, double* output_imag) {

    const int point=blockIdx.x*blockDim.x+threadIdx.x;
    if (point>=count) return;
    if (status[point]!=0.0) {
        for (int component=0;component<6;++component) {
            const size_t out=static_cast<size_t>(component)*count+point;
            output_real[out]=0.0; output_imag[out]=0.0;
        }
        return;
    }
    const int M=2*N+1;
    const double angle=theta[point];
    const double cosine=cos(angle),sine=sin(angle),kr=k*radius[point];
    const double2 z=make_double2(cos(phi[point]),sin(phi[point]));
    const double2 z_inverse=make_double2(z.x,-z.y);
    double2 phase=make_double2(1.0,0.0);
    for (int step=0;step<N;++step) phase=zmul(phase,z_inverse);

    double2 total[6];
    for (int component=0;component<6;++component) total[component]=make_double2(0.0,0.0);
    for (int mi=0;mi<M;++mi) {
        const int m=mi-N,ma=abs(m);
        AngularScalar p=rsqrt(2.0),d=0.0;
        for (int mm=1;mm<=ma;++mm) {
            const double factor=sqrt((2.0*mm+1.0)/(2.0*mm));
            const AngularScalar next_p=factor*sine*p;
            const AngularScalar next_d=factor*(cosine*p+sine*d);
            p=next_p; d=next_d;
        }
        double2 modal[6];
        for (int component=0;component<6;++component) modal[component]=make_double2(0.0,0.0);
        if (ma>=1 && ma<=N) {
            accumulate_point_order(ma,mi,m,M,p,d,sine,cosine,kr,farfield,point,N+2,
                alpha,q_real,q_imag,r1_real,r1_imag,r2_real,r2_imag,
                modal[0],modal[1],modal[2],modal[3],modal[4],modal[5]);
        }
        if (ma<N) {
            const double factor=sqrt(2.0*ma+3.0);
            AngularScalar p_previous=p,d_previous=d;
            AngularScalar p_current=factor*cosine*p_previous;
            AngularScalar d_current=factor*(-sine*p_previous+cosine*d_previous);
            const int n_current=ma+1;
            if (n_current>=1) {
                accumulate_point_order(n_current,mi,m,M,p_current,d_current,
                    sine,cosine,kr,farfield,point,N+2,alpha,q_real,q_imag,
                    r1_real,r1_imag,r2_real,r2_imag,
                    modal[0],modal[1],modal[2],modal[3],modal[4],modal[5]);
            }
            for (int n=ma+2;n<=N;++n) {
                const double nn=static_cast<double>(n),mm=static_cast<double>(ma);
                const double a=sqrt((4.0*nn*nn-1.0)/(nn*nn-mm*mm));
                const double b=sqrt(((2.0*nn+1.0)*((nn-1.0)*(nn-1.0)-mm*mm))
                    /((2.0*nn-3.0)*(nn*nn-mm*mm)));
                const AngularScalar p_next=a*cosine*p_current-b*p_previous;
                const AngularScalar d_next=a*(-sine*p_current+cosine*d_current)-b*d_previous;
                p_previous=p_current; d_previous=d_current;
                p_current=p_next; d_current=d_next;
                accumulate_point_order(n,mi,m,M,p_current,d_current,sine,
                    cosine,kr,farfield,point,N+2,alpha,q_real,q_imag,
                    r1_real,r1_imag,r2_real,r2_imag,
                    modal[0],modal[1],modal[2],modal[3],modal[4],modal[5]);
            }
        }
        for (int component=0;component<6;++component)
            total[component]=zadd(total[component],zmul(phase,modal[component]));
        phase=zmul(phase,z);
        if ((mi&31)==31) {
            const double magnitude=hypot(phase.x,phase.y);
            if (magnitude>0.0) phase=zscale(1.0/magnitude,phase);
        }
    }
    for (int component=0;component<6;++component) {
        const size_t out=static_cast<size_t>(component)*count+point;
        output_real[out]=total[component].x;
        output_imag[out]=total[component].y;
    }
}

__global__ void evaluate_points_block_kernel(
    int N, int count, const double* radius, const double* theta,
    const double* phi, double k, int farfield, const double* alpha,
    const double* q_real, const double* q_imag,
    const double* r1_real, const double* r1_imag,
    const double* r2_real, const double* r2_imag,
    const AngularScalar* diagonal_p,const AngularScalar* diagonal_d,
    int diagonal_stride,
    const int* mode_nmin,const int* mode_nmax,int mi_first,int mi_last,
    const double* status, double* output_real, double* output_imag) {

    const int point=blockIdx.x;
    const int lane=threadIdx.x;
    if (point>=count) return;
    if (status[point]!=0.0) {
        if (lane==0) {
            for (int component=0;component<6;++component) {
                const size_t out=static_cast<size_t>(component)*count+point;
                output_real[out]=0.0; output_imag[out]=0.0;
            }
        }
        return;
    }

    const int M=2*N+1;
    const double angle=theta[point];
    const double cosine=cos(angle),sine=sin(angle),kr=k*radius[point];
    double step_sine=0.0,step_cosine=0.0;
    sincos(static_cast<double>(blockDim.x)*phi[point],&step_sine,&step_cosine);
    const double2 phase_step=make_double2(step_cosine,step_sine);
    double2 total[6];
    for (int component=0;component<6;++component)
        total[component]=make_double2(0.0,0.0);

    double phase_sine=0.0,phase_cosine=0.0;
    sincos(static_cast<double>(mi_first+lane-N)*phi[point],
        &phase_sine,&phase_cosine);
    double2 phase=make_double2(phase_cosine,phase_sine);
    for (int mi=mi_first+lane;mi<=mi_last;mi+=blockDim.x) {
        const int m=mi-N,ma=abs(m);
        const int first_degree=mode_nmin[mi];
        const int last_degree=mode_nmax[mi];
        if (last_degree<first_degree) {
            phase=zmul(phase,phase_step);
            continue;
        }
        const size_t diagonal_index=static_cast<size_t>(point)*diagonal_stride+ma;
        const AngularScalar p=diagonal_p[diagonal_index];
        const AngularScalar d=diagonal_d[diagonal_index];
        double2 modal[6];
        for (int component=0;component<6;++component)
            modal[component]=make_double2(0.0,0.0);
        if (ma>=1 && ma>=first_degree && ma<=last_degree) {
            accumulate_point_order(ma,mi,m,M,p,d,sine,cosine,kr,farfield,point,N+2,
                alpha,q_real,q_imag,r1_real,r1_imag,r2_real,r2_imag,
                modal[0],modal[1],modal[2],modal[3],modal[4],modal[5]);
        }
        if (ma<N) {
            const double factor=sqrt(2.0*ma+3.0);
            AngularScalar p_previous=p,d_previous=d;
            AngularScalar p_current=factor*cosine*p_previous;
            AngularScalar d_current=factor*(-sine*p_previous+cosine*d_previous);
            const int n_current=ma+1;
            if (n_current>=first_degree && n_current<=last_degree) {
                accumulate_point_order(n_current,mi,m,M,p_current,d_current,
                    sine,cosine,kr,farfield,point,N+2,alpha,q_real,q_imag,
                    r1_real,r1_imag,r2_real,r2_imag,
                    modal[0],modal[1],modal[2],modal[3],modal[4],modal[5]);
            }
            for (int n=ma+2;n<=last_degree;++n) {
                const double nn=static_cast<double>(n),mm=static_cast<double>(ma);
                const double a=sqrt((4.0*nn*nn-1.0)/(nn*nn-mm*mm));
                const double b=sqrt(((2.0*nn+1.0)*((nn-1.0)*(nn-1.0)-mm*mm))
                    /((2.0*nn-3.0)*(nn*nn-mm*mm)));
                const AngularScalar p_next=a*cosine*p_current-b*p_previous;
                const AngularScalar d_next=a*(-sine*p_current+cosine*d_current)-b*d_previous;
                p_previous=p_current; d_previous=d_current;
                p_current=p_next; d_current=d_next;
                if (n>=first_degree) {
                    accumulate_point_order(n,mi,m,M,p_current,d_current,sine,
                        cosine,kr,farfield,point,N+2,alpha,q_real,q_imag,
                        r1_real,r1_imag,r2_real,r2_imag,
                        modal[0],modal[1],modal[2],modal[3],modal[4],modal[5]);
                }
            }
        }
        for (int component=0;component<6;++component)
            total[component]=zadd(total[component],zmul(phase,modal[component]));
        phase=zmul(phase,phase_step);
    }

    extern __shared__ double shared_values[];
    for (int component=0;component<6;++component) {
        shared_values[(2*component)*blockDim.x+lane]=total[component].x;
        shared_values[(2*component+1)*blockDim.x+lane]=total[component].y;
    }
    __syncthreads();
    for (int offset=blockDim.x/2;offset>0;offset/=2) {
        if (lane<offset) {
            for (int value=0;value<12;++value)
                shared_values[value*blockDim.x+lane]+=
                    shared_values[value*blockDim.x+lane+offset];
        }
        __syncthreads();
    }
    if (lane==0) {
        for (int component=0;component<6;++component) {
            const size_t out=static_cast<size_t>(component)*count+point;
            output_real[out]=shared_values[(2*component)*blockDim.x];
            output_imag[out]=shared_values[(2*component+1)*blockDim.x];
        }
    }
}

static void set_error(char* text, int capacity, const char* message) {
    if (text && capacity>0) {
        std::snprintf(text,static_cast<size_t>(capacity),"%s",message);
    }
}

struct DeviceBuffer {
    double* pointer=nullptr;
    size_t capacity=0;
    cudaError_t ensure(size_t requested) {
        if (requested<=capacity) return cudaSuccess;
        if (pointer) cudaFree(pointer);
        pointer=nullptr;
        capacity=0;
        cudaError_t status=cudaMalloc(&pointer,sizeof(double)*requested);
        if (status==cudaSuccess) capacity=requested;
        return status;
    }
    ~DeviceBuffer() = default; // Process-lifetime cache; driver reclaims it at exit.
};

struct IntDeviceBuffer {
    int* pointer=nullptr;
    size_t capacity=0;
    cudaError_t ensure(size_t requested) {
        if (requested<=capacity) return cudaSuccess;
        if (pointer) cudaFree(pointer);
        pointer=nullptr;
        capacity=0;
        cudaError_t status=cudaMalloc(&pointer,sizeof(int)*requested);
        if (status==cudaSuccess) capacity=requested;
        return status;
    }
    ~IntDeviceBuffer() = default;
};

struct DeviceCache {
    DeviceBuffer theta,alpha,beta,qr,qi,r1r,r1i,r2r,r2i,out_real,out_imag;
    DeviceBuffer point_radius,point_theta,point_phi,point_r1r,point_r1i;
    DeviceBuffer point_r2r,point_r2i,point_diagonal_p,point_diagonal_d;
    DeviceBuffer point_status,point_out_real,point_out_imag;
    IntDeviceBuffer mode_nmin,mode_nmax;
};

static DeviceCache device_cache;
static int prepared_point_N=-1;
static int prepared_point_mi_first=0;
static int prepared_point_mi_last=-1;
static int prepared_point_max_abs_m=0;

SWE_EXPORT int swe_cuda_synthesize(
    int N, int T, const double* theta, const double* alpha, const double* beta,
    const double* q_real, const double* q_imag,
    const double* r1_real, const double* r1_imag,
    const double* r2_real, const double* r2_imag,
    double* output_real, double* output_imag, double* timings_ms,
    char* error_text, int error_capacity) {

    const int M=2*N+1;
    const size_t q_count=static_cast<size_t>(2)*M*N;
    const size_t alpha_count=static_cast<size_t>(M)*N;
    const size_t output_count=static_cast<size_t>(6)*M*T;
    cudaEvent_t start,after_copy,after_kernel,after_output;
    double *d_theta=nullptr,*d_alpha=nullptr,*d_beta=nullptr;
    double *d_qr=nullptr,*d_qi=nullptr,*d_r1r=nullptr,*d_r1i=nullptr;
    double *d_r2r=nullptr,*d_r2i=nullptr,*d_or=nullptr,*d_oi=nullptr;
    cudaEventCreate(&start); cudaEventCreate(&after_copy);
    cudaEventCreate(&after_kernel); cudaEventCreate(&after_output);
    cudaEventRecord(start);

#define CUDA_CHECK(call) do { cudaError_t status=(call); if(status!=cudaSuccess) { \
    set_error(error_text,error_capacity,cudaGetErrorString(status)); result=-1; goto cleanup; } } while(0)
    int result=0;
    CUDA_CHECK(device_cache.theta.ensure(T));
    CUDA_CHECK(device_cache.alpha.ensure(alpha_count));
    CUDA_CHECK(device_cache.beta.ensure(N));
    CUDA_CHECK(device_cache.qr.ensure(q_count));
    CUDA_CHECK(device_cache.qi.ensure(q_count));
    CUDA_CHECK(device_cache.r1r.ensure(N));
    CUDA_CHECK(device_cache.r1i.ensure(N));
    CUDA_CHECK(device_cache.r2r.ensure(N));
    CUDA_CHECK(device_cache.r2i.ensure(N));
    CUDA_CHECK(device_cache.out_real.ensure(output_count));
    CUDA_CHECK(device_cache.out_imag.ensure(output_count));
    d_theta=device_cache.theta.pointer;
    d_alpha=device_cache.alpha.pointer;
    d_beta=device_cache.beta.pointer;
    d_qr=device_cache.qr.pointer;
    d_qi=device_cache.qi.pointer;
    d_r1r=device_cache.r1r.pointer;
    d_r1i=device_cache.r1i.pointer;
    d_r2r=device_cache.r2r.pointer;
    d_r2i=device_cache.r2i.pointer;
    d_or=device_cache.out_real.pointer;
    d_oi=device_cache.out_imag.pointer;
    CUDA_CHECK(cudaMemcpy(d_theta,theta,sizeof(double)*T,cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_alpha,alpha,sizeof(double)*alpha_count,cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_beta,beta,sizeof(double)*N,cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_qr,q_real,sizeof(double)*q_count,cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_qi,q_imag,sizeof(double)*q_count,cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_r1r,r1_real,sizeof(double)*N,cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_r1i,r1_imag,sizeof(double)*N,cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_r2r,r2_real,sizeof(double)*N,cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_r2i,r2_imag,sizeof(double)*N,cudaMemcpyHostToDevice));
    cudaEventRecord(after_copy);

    {
        const int threads=256;
        const int blocks=(M*T+threads-1)/threads;
        synthesize_kernel<<<blocks,threads>>>(N,T,d_theta,d_alpha,d_beta,
            d_qr,d_qi,d_r1r,d_r1i,d_r2r,d_r2i,d_or,d_oi);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaEventRecord(after_kernel);
    CUDA_CHECK(cudaMemcpy(output_real,d_or,sizeof(double)*output_count,cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(output_imag,d_oi,sizeof(double)*output_count,cudaMemcpyDeviceToHost));
    cudaEventRecord(after_output);
    cudaEventSynchronize(after_output);
    if (timings_ms) {
        float measured[3]={0,0,0};
        cudaEventElapsedTime(&measured[0],start,after_copy);
        cudaEventElapsedTime(&measured[1],after_copy,after_kernel);
        cudaEventElapsedTime(&measured[2],after_kernel,after_output);
        timings_ms[0]=measured[0];
        timings_ms[1]=measured[1];
        timings_ms[2]=measured[2];
    }

cleanup:
    cudaEventDestroy(start); cudaEventDestroy(after_copy);
    cudaEventDestroy(after_kernel); cudaEventDestroy(after_output);
    return result;
#undef CUDA_CHECK
}

SWE_EXPORT int swe_cuda_prepare_points(
    int N,const double* alpha,const double* q_real,const double* q_imag,
    double* upload_ms,char* error_text,int error_capacity) {

    if (N<1 || !alpha || !q_real || !q_imag) {
        set_error(error_text,error_capacity,"Invalid prepared point data.");
        return -10;
    }
    const int M=2*N+1;
    const size_t q_count=static_cast<size_t>(2)*M*N;
    const size_t alpha_count=static_cast<size_t>(M)*N;
    cudaEvent_t start,finish;
    cudaEventCreate(&start); cudaEventCreate(&finish);
    cudaEventRecord(start);
    std::vector<int> nmin(static_cast<size_t>(M),N+1);
    std::vector<int> nmax(static_cast<size_t>(M),0);
    int mi_first=M,mi_last=-1;
    int max_abs_m=0;
    for (int n=1;n<=N;++n) {
        for (int mi=0;mi<M;++mi) {
            const size_t mode=static_cast<size_t>(mi)+static_cast<size_t>(M)*(n-1);
            const size_t qi=2*mode;
            if (q_real[qi]!=0.0 || q_imag[qi]!=0.0
                || q_real[qi+1]!=0.0 || q_imag[qi+1]!=0.0) {
                if (n<nmin[mi]) nmin[mi]=n;
                if (n>nmax[mi]) nmax[mi]=n;
                if (mi<mi_first) mi_first=mi;
                if (mi>mi_last) mi_last=mi;
                const int ma=std::abs(mi-N);
                if (ma>max_abs_m) max_abs_m=ma;
            }
        }
    }
    cudaError_t status=device_cache.alpha.ensure(alpha_count);
    if (status==cudaSuccess) status=device_cache.qr.ensure(q_count);
    if (status==cudaSuccess) status=device_cache.qi.ensure(q_count);
    if (status==cudaSuccess) status=device_cache.mode_nmin.ensure(M);
    if (status==cudaSuccess) status=device_cache.mode_nmax.ensure(M);
    if (status==cudaSuccess) status=cudaMemcpy(device_cache.alpha.pointer,alpha,
        sizeof(double)*alpha_count,cudaMemcpyHostToDevice);
    if (status==cudaSuccess) status=cudaMemcpy(device_cache.qr.pointer,q_real,
        sizeof(double)*q_count,cudaMemcpyHostToDevice);
    if (status==cudaSuccess) status=cudaMemcpy(device_cache.qi.pointer,q_imag,
        sizeof(double)*q_count,cudaMemcpyHostToDevice);
    if (status==cudaSuccess) status=cudaMemcpy(device_cache.mode_nmin.pointer,nmin.data(),
        sizeof(int)*M,cudaMemcpyHostToDevice);
    if (status==cudaSuccess) status=cudaMemcpy(device_cache.mode_nmax.pointer,nmax.data(),
        sizeof(int)*M,cudaMemcpyHostToDevice);
    cudaEventRecord(finish); cudaEventSynchronize(finish);
    if (status==cudaSuccess) {
        prepared_point_N=N;
        prepared_point_mi_first=(mi_last>=mi_first) ? mi_first : 0;
        prepared_point_mi_last=mi_last;
        prepared_point_max_abs_m=max_abs_m;
        if (upload_ms) {
            float measured=0.0f;
            cudaEventElapsedTime(&measured,start,finish);
            *upload_ms=measured;
        }
    } else {
        prepared_point_N=-1;
        prepared_point_mi_first=0;
        prepared_point_mi_last=-1;
        prepared_point_max_abs_m=0;
        set_error(error_text,error_capacity,cudaGetErrorString(status));
    }
    cudaEventDestroy(start); cudaEventDestroy(finish);
    return status==cudaSuccess ? 0 : -1;
}

SWE_EXPORT int swe_cuda_evaluate_points_prepared(
    int N, int point_count, const double* radius, const double* theta,
    const double* phi, double k, int farfield,
    double* output_real, double* output_imag, double* point_status,
    double* timings_ms, char* error_text, int error_capacity) {

    if (prepared_point_N!=N) {
        set_error(error_text,error_capacity,"CUDA point coefficients are not prepared.");
        return -11;
    }
    const size_t bytes_per_point=sizeof(double)*static_cast<size_t>(
        4*N+2*(prepared_point_max_abs_m+1)+20);
    size_t chunk_capacity=(128ull*1024ull*1024ull)/bytes_per_point;
    if (chunk_capacity<256) chunk_capacity=256;
    if (chunk_capacity>static_cast<size_t>(point_count)) chunk_capacity=point_count;
    const int chunk_limit=static_cast<int>(chunk_capacity);
    cudaEvent_t start,after_copy,after_kernel,after_output;
    cudaEventCreate(&start); cudaEventCreate(&after_copy);
    cudaEventCreate(&after_kernel); cudaEventCreate(&after_output);
    int result=0;
    float copy_in_total=0.0f,kernel_total=0.0f,copy_out_total=0.0f;

#define CUDA_POINT_CHECK(call) do { cudaError_t cuda_status=(call); if(cuda_status!=cudaSuccess) { \
    set_error(error_text,error_capacity,cudaGetErrorString(cuda_status)); result=-1; goto point_cleanup; } } while(0)
    for (int offset=0;offset<point_count;offset+=chunk_limit) {
        const int count=(offset+chunk_limit<point_count) ? chunk_limit : point_count-offset;
        const size_t r1_count=static_cast<size_t>(count)*(N+2);
        const size_t r2_count=static_cast<size_t>(count)*N;
        const size_t output_count=static_cast<size_t>(6)*count;
        CUDA_POINT_CHECK(device_cache.point_radius.ensure(count));
        CUDA_POINT_CHECK(device_cache.point_theta.ensure(count));
        CUDA_POINT_CHECK(device_cache.point_phi.ensure(count));
        CUDA_POINT_CHECK(device_cache.point_r1r.ensure(r1_count));
        CUDA_POINT_CHECK(device_cache.point_r1i.ensure(r1_count));
        CUDA_POINT_CHECK(device_cache.point_r2r.ensure(r2_count));
        CUDA_POINT_CHECK(device_cache.point_r2i.ensure(r2_count));
        if (N>=128) {
            const size_t diagonal_count=static_cast<size_t>(count)*
                (prepared_point_max_abs_m+1);
            CUDA_POINT_CHECK(device_cache.point_diagonal_p.ensure(diagonal_count*(sizeof(AngularScalar)/sizeof(double))));
            CUDA_POINT_CHECK(device_cache.point_diagonal_d.ensure(diagonal_count*(sizeof(AngularScalar)/sizeof(double))));
        }
        CUDA_POINT_CHECK(device_cache.point_status.ensure(count));
        CUDA_POINT_CHECK(device_cache.point_out_real.ensure(output_count));
        CUDA_POINT_CHECK(device_cache.point_out_imag.ensure(output_count));

        cudaEventRecord(start);
        CUDA_POINT_CHECK(cudaMemcpy(device_cache.point_radius.pointer,radius+offset,
            sizeof(double)*count,cudaMemcpyHostToDevice));
        CUDA_POINT_CHECK(cudaMemcpy(device_cache.point_theta.pointer,theta+offset,
            sizeof(double)*count,cudaMemcpyHostToDevice));
        CUDA_POINT_CHECK(cudaMemcpy(device_cache.point_phi.pointer,phi+offset,
            sizeof(double)*count,cudaMemcpyHostToDevice));
        cudaEventRecord(after_copy);
        {
            const int threads=128,blocks=(count+threads-1)/threads;
            point_radial_kernel<<<blocks,threads>>>(N,count,
                device_cache.point_radius.pointer,k,farfield,
                device_cache.point_r1r.pointer,device_cache.point_r1i.pointer,
                device_cache.point_r2r.pointer,device_cache.point_r2i.pointer,
                device_cache.point_status.pointer);
            if (N>=128) {
                point_diagonal_kernel<<<blocks,threads>>>(
                    prepared_point_max_abs_m,count,
                    device_cache.point_theta.pointer,
                    reinterpret_cast<AngularScalar*>(device_cache.point_diagonal_p.pointer),
                    reinterpret_cast<AngularScalar*>(device_cache.point_diagonal_d.pointer));
                const size_t shared_bytes=static_cast<size_t>(12)*threads*sizeof(double);
                evaluate_points_block_kernel<<<count,threads,shared_bytes>>>(N,count,
                    device_cache.point_radius.pointer,device_cache.point_theta.pointer,
                    device_cache.point_phi.pointer,k,farfield,device_cache.alpha.pointer,
                    device_cache.qr.pointer,device_cache.qi.pointer,
                    device_cache.point_r1r.pointer,device_cache.point_r1i.pointer,
                    device_cache.point_r2r.pointer,device_cache.point_r2i.pointer,
                    reinterpret_cast<AngularScalar*>(device_cache.point_diagonal_p.pointer),
                    reinterpret_cast<AngularScalar*>(device_cache.point_diagonal_d.pointer),
                    prepared_point_max_abs_m+1,
                    device_cache.mode_nmin.pointer,device_cache.mode_nmax.pointer,
                    prepared_point_mi_first,prepared_point_mi_last,
                    device_cache.point_status.pointer,
                    device_cache.point_out_real.pointer,device_cache.point_out_imag.pointer);
            } else {
                evaluate_points_kernel<<<blocks,threads>>>(N,count,
                    device_cache.point_radius.pointer,device_cache.point_theta.pointer,
                    device_cache.point_phi.pointer,k,farfield,device_cache.alpha.pointer,
                    device_cache.qr.pointer,device_cache.qi.pointer,
                    device_cache.point_r1r.pointer,device_cache.point_r1i.pointer,
                    device_cache.point_r2r.pointer,device_cache.point_r2i.pointer,
                    device_cache.point_status.pointer,
                    device_cache.point_out_real.pointer,device_cache.point_out_imag.pointer);
            }
        }
        CUDA_POINT_CHECK(cudaGetLastError());
        CUDA_POINT_CHECK(cudaDeviceSynchronize());
        cudaEventRecord(after_kernel);
        for (int component=0;component<6;++component) {
            CUDA_POINT_CHECK(cudaMemcpy(output_real+static_cast<size_t>(component)*point_count+offset,
                device_cache.point_out_real.pointer+static_cast<size_t>(component)*count,
                sizeof(double)*count,cudaMemcpyDeviceToHost));
            CUDA_POINT_CHECK(cudaMemcpy(output_imag+static_cast<size_t>(component)*point_count+offset,
                device_cache.point_out_imag.pointer+static_cast<size_t>(component)*count,
                sizeof(double)*count,cudaMemcpyDeviceToHost));
        }
        CUDA_POINT_CHECK(cudaMemcpy(point_status+offset,device_cache.point_status.pointer,
            sizeof(double)*count,cudaMemcpyDeviceToHost));
        cudaEventRecord(after_output); cudaEventSynchronize(after_output);
        float measured=0.0f;
        cudaEventElapsedTime(&measured,start,after_copy); copy_in_total+=measured;
        cudaEventElapsedTime(&measured,after_copy,after_kernel); kernel_total+=measured;
        cudaEventElapsedTime(&measured,after_kernel,after_output); copy_out_total+=measured;
    }
    if (timings_ms) {
        timings_ms[0]=copy_in_total;
        timings_ms[1]=kernel_total;
        timings_ms[2]=copy_out_total;
    }

point_cleanup:
    cudaEventDestroy(start); cudaEventDestroy(after_copy);
    cudaEventDestroy(after_kernel); cudaEventDestroy(after_output);
    return result;
#undef CUDA_POINT_CHECK
}

SWE_EXPORT int swe_cuda_evaluate_points(
    int N, int point_count, const double* radius, const double* theta,
    const double* phi, double k, int farfield, const double* alpha,
    const double* q_real, const double* q_imag,
    double* output_real, double* output_imag, double* point_status,
    double* timings_ms, char* error_text, int error_capacity) {

    double upload_ms=0.0;
    const int prepared=swe_cuda_prepare_points(N,alpha,q_real,q_imag,
        &upload_ms,error_text,error_capacity);
    if (prepared!=0) return prepared;
    double local_timings[3]={0.0,0.0,0.0};
    const int result=swe_cuda_evaluate_points_prepared(N,point_count,radius,
        theta,phi,k,farfield,output_real,output_imag,point_status,local_timings,
        error_text,error_capacity);
    if (timings_ms) {
        timings_ms[0]=upload_ms+local_timings[0];
        timings_ms[1]=local_timings[1];
        timings_ms[2]=local_timings[2];
    }
    return result;
}
