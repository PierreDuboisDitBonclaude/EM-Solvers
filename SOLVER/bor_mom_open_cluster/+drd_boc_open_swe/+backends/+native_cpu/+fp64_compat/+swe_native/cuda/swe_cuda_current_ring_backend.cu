#include <cuda_runtime.h>
#include "../src/swe_angular_core.hpp"
using AngularScalar = swe_angular::Scalar;
#include <cmath>
#include <cstdio>

#ifdef _WIN32
#define SWE_EXPORT extern "C" __declspec(dllexport)
#else
#define SWE_EXPORT extern "C"
#endif

struct DeviceBuffer {
    double* pointer=nullptr;
    size_t capacity=0;
    cudaError_t ensure(size_t count) {
        if (capacity>=count) return cudaSuccess;
        if (pointer) cudaFree(pointer);
        pointer=nullptr; capacity=0;
        cudaError_t status=cudaMalloc(&pointer,sizeof(double)*count);
        if (status==cudaSuccess) capacity=count;
        return status;
    }
};

struct DeviceIntBuffer {
    int* pointer=nullptr;
    size_t capacity=0;
    cudaError_t ensure(size_t count) {
        if (capacity>=count) return cudaSuccess;
        if (pointer) cudaFree(pointer);
        pointer=nullptr; capacity=0;
        cudaError_t status=cudaMalloc(&pointer,sizeof(int)*count);
        if (status==cudaSuccess) capacity=count;
        return status;
    }
};

static DeviceBuffer d_theta,d_kr,d_j,d_j2;
static DeviceBuffer d_jr_real,d_jr_imag,d_jt_real,d_jt_imag,d_jp_real,d_jp_imag;
static DeviceBuffer d_partial_q1_real,d_partial_q1_imag;
static DeviceBuffer d_partial_q2_real,d_partial_q2_imag;
static DeviceBuffer d_q1_real,d_q1_imag,d_q2_real,d_q2_imag;
static DeviceIntBuffer d_modes;

static void set_error(char* text,int capacity,const char* message) {
    if (text && capacity>0) {
        std::snprintf(text,static_cast<size_t>(capacity),"%s",message);
        text[capacity-1]='\0';
    }
}

__device__ inline void contribution(
    int ring,int ring_count,int row,int n,int m,double p,double d,
    const double* theta,const double* kr,const double* radial_j,
    const double* radial_j2,const double* jr_real,const double* jr_imag,
    const double* jt_real,const double* jt_imag,
    const double* jp_real,const double* jp_imag,double scale,
    double& q1r,double& q1i,double& q2r,double& q2i) {

    if (ring>=ring_count) {
        q1r=0.0; q1i=0.0; q2r=0.0; q2i=0.0;
        return;
    }
    const double sine=sin(theta[ring]);
    const double v=(m==0)?0.0:static_cast<double>(m)*p/sine;
    const size_t modal=static_cast<size_t>(ring_count)*row+ring;
    const size_t radial=static_cast<size_t>(ring_count)*(n-1)+ring;
    const double j=radial_j[radial],j2=radial_j2[radial];
    const double beta_j=(n*(n+1.0)/kr[ring])*j;
    const double parity=(m>0 && (m&1))?-1.0:1.0;
    const double alpha=parity/sqrt(
        2.0*3.1415926535897932384626433832795*n*(n+1.0));
    const double factor=scale*alpha;

    const double jtr=jt_real[modal],jti=jt_imag[modal];
    const double jpr=jp_real[modal],jpi=jp_imag[modal];
    const double jrr=jr_real[modal],jri=jr_imag[modal];
    q1r=factor*j*(v*jti-d*jpr);
    q1i=factor*j*(-v*jtr-d*jpi);
    q2r=factor*(beta_j*p*jrr+j2*(d*jtr+v*jpi));
    q2i=factor*(beta_j*p*jri+j2*(d*jti-v*jpr));
}

__global__ void current_ring_tiled_kernel(
    int N,int ring_count,int mode_count,int tile_count,const int* modes,
    double scale,const double* theta,const double* kr,
    const double* radial_j,const double* radial_j2,
    const double* jr_real,const double* jr_imag,
    const double* jt_real,const double* jt_imag,
    const double* jp_real,const double* jp_imag,
    double* partial_q1_real,double* partial_q1_imag,
    double* partial_q2_real,double* partial_q2_imag) {

    const int mode_index=blockIdx.x;
    const int tile=blockIdx.y;
    const int ring=tile*blockDim.x+threadIdx.x;
    const int m=modes[mode_index],ma=abs(m);
    const bool active=ring<ring_count;
    const double sine=active?sin(theta[ring]):0.0;
    const double cosine=active?cos(theta[ring]):0.0;
    AngularScalar diagonal_p=0.70710678118654752440084436210485;
    AngularScalar diagonal_d=0.0;
    if (active) for (int order=1;order<=ma;++order) {
        const double factor=sqrt((2.0*order+1.0)/(2.0*order));
        const AngularScalar next_p=factor*sine*diagonal_p;
        const AngularScalar next_d=factor*(cosine*diagonal_p+sine*diagonal_d);
        diagonal_p=next_p; diagonal_d=next_d;
    }

    const int first_degree=(ma==0)?1:ma;
    AngularScalar p_previous=diagonal_p,d_previous=diagonal_d;
    AngularScalar p_current=diagonal_p,d_current=diagonal_d;
    if (ma==0 && active) {
        const double factor=sqrt(3.0);
        p_current=factor*cosine*p_previous;
        d_current=factor*(-sine*p_previous+cosine*d_previous);
    }

    extern __shared__ double shared[];
    double* s_q1r=shared;
    double* s_q1i=s_q1r+blockDim.x;
    double* s_q2r=s_q1i+blockDim.x;
    double* s_q2i=s_q2r+blockDim.x;
    const size_t output_count=static_cast<size_t>(mode_count)*N;

    for (int n=first_degree;n<=N;++n) {
        double q1r=0.0,q1i=0.0,q2r=0.0,q2i=0.0;
        if (active)
            contribution(ring,ring_count,mode_index,n,m,p_current,d_current,
                theta,kr,radial_j,radial_j2,jr_real,jr_imag,jt_real,jt_imag,
                jp_real,jp_imag,scale,q1r,q1i,q2r,q2i);
        s_q1r[threadIdx.x]=q1r; s_q1i[threadIdx.x]=q1i;
        s_q2r[threadIdx.x]=q2r; s_q2i[threadIdx.x]=q2i;
        __syncthreads();
        for (int offset=blockDim.x/2;offset>0;offset/=2) {
            if (threadIdx.x<offset) {
                s_q1r[threadIdx.x]+=s_q1r[threadIdx.x+offset];
                s_q1i[threadIdx.x]+=s_q1i[threadIdx.x+offset];
                s_q2r[threadIdx.x]+=s_q2r[threadIdx.x+offset];
                s_q2i[threadIdx.x]+=s_q2i[threadIdx.x+offset];
            }
            __syncthreads();
        }
        if (threadIdx.x==0) {
            const size_t index=static_cast<size_t>(tile)*output_count
                +static_cast<size_t>(n-1)*mode_count+mode_index;
            partial_q1_real[index]=s_q1r[0];
            partial_q1_imag[index]=s_q1i[0];
            partial_q2_real[index]=s_q2r[0];
            partial_q2_imag[index]=s_q2i[0];
        }
        if (active && n<N) {
            AngularScalar p_next,d_next;
            if (ma>0 && n==ma) {
                const double factor=sqrt(2.0*ma+3.0);
                p_next=factor*cosine*p_current;
                d_next=factor*(-sine*p_current+cosine*d_current);
            } else {
                const double nn=static_cast<double>(n+1);
                const double mm=static_cast<double>(ma);
                const double a=sqrt((4.0*nn*nn-1.0)/(nn*nn-mm*mm));
                const double b=sqrt(((2.0*nn+1.0)
                    *((nn-1.0)*(nn-1.0)-mm*mm))
                    /((2.0*nn-3.0)*(nn*nn-mm*mm)));
                p_next=a*cosine*p_current-b*p_previous;
                d_next=a*(-sine*p_current+cosine*d_current)-b*d_previous;
            }
            p_previous=p_current; d_previous=d_current;
            p_current=p_next; d_current=d_next;
        }
    }
}

__device__ inline double compensated_tile_sum(
    const double* values,size_t output_count,size_t index,int tile_count) {
    double sum=0.0,correction=0.0;
    for (int tile=0;tile<tile_count;++tile) {
        const double value=values[static_cast<size_t>(tile)*output_count+index];
        const double adjusted=value-correction;
        const double next=sum+adjusted;
        correction=(next-sum)-adjusted;
        sum=next;
    }
    return sum;
}

__global__ void reduce_ring_tiles_kernel(
    size_t output_count,int tile_count,
    const double* partial_q1_real,const double* partial_q1_imag,
    const double* partial_q2_real,const double* partial_q2_imag,
    double* q1_real,double* q1_imag,double* q2_real,double* q2_imag) {
    const size_t index=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if (index>=output_count) return;
    q1_real[index]=compensated_tile_sum(
        partial_q1_real,output_count,index,tile_count);
    q1_imag[index]=compensated_tile_sum(
        partial_q1_imag,output_count,index,tile_count);
    q2_real[index]=compensated_tile_sum(
        partial_q2_real,output_count,index,tile_count);
    q2_imag[index]=compensated_tile_sum(
        partial_q2_imag,output_count,index,tile_count);
}

SWE_EXPORT int swe_cuda_current_ring_project(
    int N,int ring_count,const int* modes,int mode_count,double k,double eta,
    const double* theta,const double* kr,const double* radial_j,
    const double* radial_j2,const double* jr_real,const double* jr_imag,
    const double* jt_real,const double* jt_imag,
    const double* jp_real,const double* jp_imag,
    double* q1_real,double* q1_imag,double* q2_real,double* q2_imag,
    double* timings_ms,char* error_text,int error_capacity) {

    if (N<1 || ring_count<1 || ring_count>1024 || mode_count<1
            || !(k>0.0) || !(eta>0.0)) {
        set_error(error_text,error_capacity,
            "CUDA ring projection requires N>=1 and 1<=ring_count<=1024.");
        return -1;
    }
    constexpr int threads=128;
    const int tile_count=(ring_count+threads-1)/threads;
    const size_t radial_count=static_cast<size_t>(ring_count)*N;
    const size_t modal_count=static_cast<size_t>(ring_count)*mode_count;
    const size_t output_count=static_cast<size_t>(mode_count)*N;
    const size_t partial_count=static_cast<size_t>(tile_count)*output_count;
    for (int index=0;index<mode_count;++index) {
        if (modes[index]<-N || modes[index]>N) {
            set_error(error_text,error_capacity,
                "Requested current mode lies outside [-N,N].");
            return -1;
        }
    }

    cudaEvent_t start,after_upload,after_kernel,after_download;
    cudaEventCreate(&start); cudaEventCreate(&after_upload);
    cudaEventCreate(&after_kernel); cudaEventCreate(&after_download);
    cudaEventRecord(start);
    cudaError_t status=cudaSuccess;
#define ENSURE(buffer,count) if(status==cudaSuccess) status=(buffer).ensure(count)
    ENSURE(d_theta,ring_count); ENSURE(d_kr,ring_count);
    if(status==cudaSuccess) status=d_modes.ensure(mode_count);
    ENSURE(d_j,radial_count); ENSURE(d_j2,radial_count);
    ENSURE(d_jr_real,modal_count); ENSURE(d_jr_imag,modal_count);
    ENSURE(d_jt_real,modal_count); ENSURE(d_jt_imag,modal_count);
    ENSURE(d_jp_real,modal_count); ENSURE(d_jp_imag,modal_count);
    ENSURE(d_partial_q1_real,partial_count); ENSURE(d_partial_q1_imag,partial_count);
    ENSURE(d_partial_q2_real,partial_count); ENSURE(d_partial_q2_imag,partial_count);
    ENSURE(d_q1_real,output_count); ENSURE(d_q1_imag,output_count);
    ENSURE(d_q2_real,output_count); ENSURE(d_q2_imag,output_count);
#undef ENSURE
    if (status!=cudaSuccess) goto failure;
#define UPLOAD(buffer,source,count) if(status==cudaSuccess) status=cudaMemcpy( \
    (buffer).pointer,source,sizeof(double)*(count),cudaMemcpyHostToDevice)
    UPLOAD(d_theta,theta,ring_count); UPLOAD(d_kr,kr,ring_count);
    if(status==cudaSuccess) status=cudaMemcpy(d_modes.pointer,modes,
        sizeof(int)*mode_count,cudaMemcpyHostToDevice);
    UPLOAD(d_j,radial_j,radial_count); UPLOAD(d_j2,radial_j2,radial_count);
    UPLOAD(d_jr_real,jr_real,modal_count); UPLOAD(d_jr_imag,jr_imag,modal_count);
    UPLOAD(d_jt_real,jt_real,modal_count); UPLOAD(d_jt_imag,jt_imag,modal_count);
    UPLOAD(d_jp_real,jp_real,modal_count); UPLOAD(d_jp_imag,jp_imag,modal_count);
#undef UPLOAD
    if (status!=cudaSuccess) goto failure;
    status=cudaMemset(d_partial_q1_real.pointer,0,sizeof(double)*partial_count);
    if(status==cudaSuccess) status=cudaMemset(d_partial_q1_imag.pointer,0,sizeof(double)*partial_count);
    if(status==cudaSuccess) status=cudaMemset(d_partial_q2_real.pointer,0,sizeof(double)*partial_count);
    if(status==cudaSuccess) status=cudaMemset(d_partial_q2_imag.pointer,0,sizeof(double)*partial_count);
    if(status!=cudaSuccess) goto failure;
    cudaEventRecord(after_upload);

    {
        const dim3 blocks(static_cast<unsigned int>(mode_count),
            static_cast<unsigned int>(tile_count),1);
        const size_t shared_bytes=sizeof(double)*4*threads;
        current_ring_tiled_kernel<<<blocks,threads,shared_bytes>>>(N,ring_count,
            mode_count,tile_count,d_modes.pointer,-k*sqrt(eta),d_theta.pointer,
            d_kr.pointer,d_j.pointer,d_j2.pointer,d_jr_real.pointer,d_jr_imag.pointer,
            d_jt_real.pointer,d_jt_imag.pointer,d_jp_real.pointer,d_jp_imag.pointer,
            d_partial_q1_real.pointer,d_partial_q1_imag.pointer,
            d_partial_q2_real.pointer,d_partial_q2_imag.pointer);
        status=cudaGetLastError();
        if(status==cudaSuccess) {
            const int reduce_threads=256;
            const int reduce_blocks=static_cast<int>(
                (output_count+reduce_threads-1)/reduce_threads);
            reduce_ring_tiles_kernel<<<reduce_blocks,reduce_threads>>>(output_count,
                tile_count,d_partial_q1_real.pointer,d_partial_q1_imag.pointer,
                d_partial_q2_real.pointer,d_partial_q2_imag.pointer,
                d_q1_real.pointer,d_q1_imag.pointer,d_q2_real.pointer,d_q2_imag.pointer);
            status=cudaGetLastError();
        }
        if(status==cudaSuccess) status=cudaDeviceSynchronize();
    }
    if(status!=cudaSuccess) goto failure;
    cudaEventRecord(after_kernel);
#define DOWNLOAD(target,buffer) if(status==cudaSuccess) status=cudaMemcpy( \
    target,(buffer).pointer,sizeof(double)*output_count,cudaMemcpyDeviceToHost)
    DOWNLOAD(q1_real,d_q1_real); DOWNLOAD(q1_imag,d_q1_imag);
    DOWNLOAD(q2_real,d_q2_real); DOWNLOAD(q2_imag,d_q2_imag);
#undef DOWNLOAD
    if(status!=cudaSuccess) goto failure;
    cudaEventRecord(after_download); cudaEventSynchronize(after_download);
    if (timings_ms) {
        float measured=0.0f;
        cudaEventElapsedTime(&measured,start,after_upload); timings_ms[0]=measured;
        cudaEventElapsedTime(&measured,after_upload,after_kernel); timings_ms[1]=measured;
        cudaEventElapsedTime(&measured,after_kernel,after_download); timings_ms[2]=measured;
    }
    cudaEventDestroy(start); cudaEventDestroy(after_upload);
    cudaEventDestroy(after_kernel); cudaEventDestroy(after_download);
    return 0;

failure:
    set_error(error_text,error_capacity,cudaGetErrorString(status));
    cudaEventDestroy(start); cudaEventDestroy(after_upload);
    cudaEventDestroy(after_kernel); cudaEventDestroy(after_download);
    return -2;
}
