// Separate experimental FP64 backend.  The included production backend is
// not modified; this DLL adds a catalog-driven point kernel beside it.
#include "swe_cuda_backend.cu"
#ifndef SWE_PREPARED_NEARFIELD
#ifdef SWE_POINT_FIELD_MODE
#define SWE_PREPARED_NEARFIELD 0,
#else
#define SWE_PREPARED_NEARFIELD
#endif
#endif


static DeviceBuffer catalog_a,catalog_b,catalog_diagonal,catalog_next;
static DeviceBuffer runtime_beta_r1_real,runtime_beta_r1_imag;
static int uploaded_catalog_N=-1;

__device__ inline size_t catalog_index(int catalog_N,int n,int absolute_m) {
    (void)catalog_N;
    return static_cast<size_t>(n-1)*(n+2)/2+absolute_m;
}

__global__ void catalog_diagonal_kernel(
    int diagonal_order,int count,const double* theta,const double* factor,
    AngularScalar* diagonal_p,AngularScalar* diagonal_d) {
    const int point=blockIdx.x*blockDim.x+threadIdx.x;
    if (point>=count) return;
    const size_t base=static_cast<size_t>(point)*(diagonal_order+1);
    const double sine=sin(theta[point]),cosine=cos(theta[point]);
    AngularScalar p=rsqrt(2.0),d=0.0;
    diagonal_p[base]=p; diagonal_d[base]=d;
    for (int m=1;m<=diagonal_order;++m) {
        const AngularScalar next_p=factor[m]*sine*p;
        const AngularScalar next_d=factor[m]*(cosine*p+sine*d);
        p=next_p; d=next_d;
        diagonal_p[base+m]=p; diagonal_d[base+m]=d;
    }
}

__global__ void prepare_beta_r1_kernel(
    int N,int count,const double* radius,double k,const double* r1_real,
    const double* r1_imag,double* beta_r1_real,double* beta_r1_imag) {
    const int point=blockIdx.x*blockDim.x+threadIdx.x;
    if (point>=count) return;
    const double inverse_kr=1.0/(k*radius[point]);
    const size_t r1base=static_cast<size_t>(point)*(N+2);
    const size_t output_base=static_cast<size_t>(point)*N;
    for (int n=1;n<=N;++n) {
        const double factor=(n*(n+1.0))*inverse_kr;
        beta_r1_real[output_base+n-1]=factor*r1_real[r1base+n];
        beta_r1_imag[output_base+n-1]=factor*r1_imag[r1base+n];
    }
}

__global__ void prepare_scaled_q_kernel(
    int mode_count,const double* alpha,double* q_real,double* q_imag) {
    const int mode=blockIdx.x*blockDim.x+threadIdx.x;
    if (mode>=mode_count) return;
    const double factor=alpha[mode];
    const int qindex=2*mode;
    q_real[qindex]*=factor; q_imag[qindex]*=factor;
    q_real[qindex+1]*=factor; q_imag[qindex+1]*=factor;
}

__global__ void evaluate_points_catalog_block_kernel(
    int N,int count,const double* radius,const double* theta,const double* phi,
    double k,const double* alpha,const double* q_real,const double* q_imag,
    const double* r1_real,const double* r1_imag,const double* r2_real,
    const double* r2_imag,const AngularScalar* diagonal_p,const AngularScalar* diagonal_d,
    int diagonal_stride,const int* mode_nmin,const int* mode_nmax,
    int mi_first,int mi_last,int catalog_N,const double* recurrence_a,
    const double* recurrence_b,const double* next_factor,
    const double* status,double* output_real,double* output_imag) {

    const int point=blockIdx.x,lane=threadIdx.x;
    if (point>=count) return;
    if (status[point]!=0.0) {
        if (lane==0) for (int component=0;component<6;++component) {
            const size_t out=static_cast<size_t>(component)*count+point;
            output_real[out]=0.0; output_imag[out]=0.0;
        }
        return;
    }

    const int M=2*N+1;
    const double cosine=cos(theta[point]),sine=sin(theta[point]);
    const double kr=k*radius[point];
    double step_sine=0.0,step_cosine=0.0;
    sincos(static_cast<double>(blockDim.x)*phi[point],&step_sine,&step_cosine);
    const double2 phase_step=make_double2(step_cosine,step_sine);
    double phase_sine=0.0,phase_cosine=0.0;
    sincos(static_cast<double>(mi_first+lane-N)*phi[point],
        &phase_sine,&phase_cosine);
    double2 phase=make_double2(phase_cosine,phase_sine);
    double2 total[6];
    for (int component=0;component<6;++component)
        total[component]=make_double2(0.0,0.0);

    for (int mi=mi_first+lane;mi<=mi_last;mi+=blockDim.x) {
        const int m=mi-N,ma=abs(m);
        const int first_degree=mode_nmin[mi],last_degree=mode_nmax[mi];
        if (last_degree<first_degree) {
            phase=zmul(phase,phase_step);
            continue;
        }
        const size_t diagonal_index=static_cast<size_t>(point)*diagonal_stride+ma;
        const AngularScalar p=diagonal_p[diagonal_index],d=diagonal_d[diagonal_index];
        double2 modal[6];
        for (int component=0;component<6;++component)
            modal[component]=make_double2(0.0,0.0);
        if (ma>=1 && ma>=first_degree && ma<=last_degree)
            accumulate_point_order(ma,mi,m,M,p,d,sine,cosine,kr,SWE_PREPARED_NEARFIELD point,N+2,
                alpha,q_real,q_imag,r1_real,r1_imag,r2_real,r2_imag,
                modal[0],modal[1],modal[2],modal[3],modal[4],modal[5]);
        if (ma<N) {
            AngularScalar p_previous=p,d_previous=d;
            AngularScalar p_current=next_factor[ma]*cosine*p_previous;
            AngularScalar d_current=next_factor[ma]*(-sine*p_previous+cosine*d_previous);
            const int n_current=ma+1;
            if (n_current>=first_degree && n_current<=last_degree)
                accumulate_point_order(n_current,mi,m,M,p_current,d_current,
                    sine,cosine,kr,SWE_PREPARED_NEARFIELD point,N+2,alpha,q_real,q_imag,
                    r1_real,r1_imag,r2_real,r2_imag,
                    modal[0],modal[1],modal[2],modal[3],modal[4],modal[5]);
            for (int n=ma+2;n<=last_degree;++n) {
                const size_t index=catalog_index(catalog_N,n,ma);
                const double a=recurrence_a[index],b=recurrence_b[index];
                const AngularScalar p_next=a*cosine*p_current-b*p_previous;
                const AngularScalar d_next=a*(-sine*p_current+cosine*d_current)-b*d_previous;
                p_previous=p_current; d_previous=d_current;
                p_current=p_next; d_current=d_next;
                if (n>=first_degree)
                    accumulate_point_order(n,mi,m,M,p_current,d_current,sine,
                        cosine,kr,SWE_PREPARED_NEARFIELD point,N+2,alpha,q_real,q_imag,
                        r1_real,r1_imag,r2_real,r2_imag,
                        modal[0],modal[1],modal[2],modal[3],modal[4],modal[5]);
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
        if (lane<offset) for (int value=0;value<12;++value)
            shared_values[value*blockDim.x+lane]+=
                shared_values[value*blockDim.x+lane+offset];
        __syncthreads();
    }
    if (lane==0) for (int component=0;component<6;++component) {
        const size_t out=static_cast<size_t>(component)*count+point;
        output_real[out]=shared_values[(2*component)*blockDim.x];
        output_imag[out]=shared_values[(2*component+1)*blockDim.x];
    }
}

template<int points_per_mode,int runtime_variant>
__device__ inline void accumulate_catalog_group(
    int n,int mi,int m,int M,double pn,double dn,double sine,double cosine,
    double kr,double inverse_kr,double m_over_sine,int point,int point_lane,
    int radial_stride,const double* alpha,
    const double* q_real,const double* q_imag,const double* r1_real,
    const double* r1_imag,const double* r2_real,const double* r2_imag,
    const double* beta_r1_real,const double* beta_r1_imag,
    double2& er,double2& et,double2& ep,double2& hr,double2& ht,double2& hp) {

    const int mode=mi+M*(n-1),qindex=2*mode;
    const int warp_lane=threadIdx.x&31;
    const unsigned group_mask=((1u<<points_per_mode)-1u)
        <<((warp_lane/points_per_mode)*points_per_mode);
    double norm=1.0;
    if (runtime_variant<3)
        norm=(point_lane==0)?alpha[mode]:0.0;
    double q1r=(point_lane==0)?q_real[qindex]:0.0;
    double q1i=(point_lane==0)?q_imag[qindex]:0.0;
    double q2r=(point_lane==0)?q_real[qindex+1]:0.0;
    double q2i=(point_lane==0)?q_imag[qindex+1]:0.0;
    if (runtime_variant<3)
        norm=__shfl_sync(group_mask,norm,0,points_per_mode);
    q1r=__shfl_sync(group_mask,q1r,0,points_per_mode);
    q1i=__shfl_sync(group_mask,q1i,0,points_per_mode);
    q2r=__shfl_sync(group_mask,q2r,0,points_per_mode);
    q2i=__shfl_sync(group_mask,q2i,0,points_per_mode);
    const size_t r1index=static_cast<size_t>(point)*radial_stride+n;
    const size_t r2index=static_cast<size_t>(point)*(radial_stride-2)+(n-1);
    const double2 r1=make_double2(r1_real[r1index],r1_imag[r1index]);
    const double2 r2=make_double2(r2_real[r2index],r2_imag[r2index]);
    const double2 q1=make_double2(q1r,q1i),q2=make_double2(q2r,q2i);
    const double v=(runtime_variant>0 && fabs(sine)>1e-12)
        ? m_over_sine*pn
        : static_cast<double>(m)*polar_p_over_sine(abs(m),sine,cosine,pn,dn);
    const double2 iv=make_double2(0.0,v);
    const double2 a1=(runtime_variant>=3)?r1:zscale(norm,r1);
    const double2 a2=(runtime_variant>=3)?r2:zscale(norm,r2);
    double2 abr1;
    if (runtime_variant>=2) {
        const size_t beta_index=static_cast<size_t>(point)*(radial_stride-2)+(n-1);
        const double2 beta_r1=make_double2(
            beta_r1_real[beta_index],beta_r1_imag[beta_index]);
        abr1=(runtime_variant>=3)?beta_r1:zscale(norm,beta_r1);
    } else {
        const double beta=(runtime_variant==1)
            ? (n*(n+1.0))*inverse_kr : (n*(n+1.0))/kr;
        abr1=zscale(beta,a1);
    }
    if (runtime_variant==4) {
        const double2 r1q1=zmul(a1,q1),r1q2=zmul(a1,q2);
        const double2 r2q1=zmul(a2,q1),r2q2=zmul(a2,q2);
        const double2 br1q1=zmul(abr1,q1),br1q2=zmul(abr1,q2);
        er=zadd(er,zscale(pn,br1q2));
        et=zadd(et,zadd(zmul(iv,r1q1),zscale(dn,r2q2)));
        ep=zadd(ep,zadd(zscale(-dn,r1q1),zmul(iv,r2q2)));
        hr=zadd(hr,zscale(pn,br1q1));
        ht=zadd(ht,zadd(zmul(iv,r1q2),zscale(dn,r2q1)));
        hp=zadd(hp,zadd(zscale(-dn,r1q2),zmul(iv,r2q1)));
    } else {
        er=zadd(er,zscale(pn,zmul(abr1,q2)));
        et=zadd(et,zadd(zmul(iv,zmul(a1,q1)),zscale(dn,zmul(a2,q2))));
        ep=zadd(ep,zadd(zscale(-dn,zmul(a1,q1)),zmul(iv,zmul(a2,q2))));
        hr=zadd(hr,zscale(pn,zmul(abr1,q1)));
        ht=zadd(ht,zadd(zmul(iv,zmul(a1,q2)),zscale(dn,zmul(a2,q1))));
        hp=zadd(hp,zadd(zscale(-dn,zmul(a1,q2)),zmul(iv,zmul(a2,q1))));
    }
}

// Two neighboring target points share every catalog and modal coefficient
// load.  Each point retains independent FP64 angular/radial recurrences.
template<int points_per_mode,int runtime_variant>
__global__ void evaluate_catalog_multipoint_kernel(
    int N,int count,const double* radius,const double* theta,const double* phi,
    double k,const double* alpha,const double* q_real,const double* q_imag,
    const double* r1_real,const double* r1_imag,const double* r2_real,
    const double* r2_imag,const AngularScalar* diagonal_p,const AngularScalar* diagonal_d,
    int diagonal_stride,const int* mode_nmin,const int* mode_nmax,
    int mi_first,int mi_last,int catalog_N,const double* recurrence_a,
    const double* recurrence_b,const double* next_factor,
    const double* beta_r1_real,const double* beta_r1_imag,
    const double* status,double* output_real,double* output_imag) {

    const int lane=threadIdx.x;
    const int point_lane=lane%points_per_mode;
    const int mode_lane=lane/points_per_mode;
    const int modes_per_point=blockDim.x/points_per_mode;
    const int warp_lane=lane&31;
    const unsigned group_mask=((1u<<points_per_mode)-1u)
        <<((warp_lane/points_per_mode)*points_per_mode);
    const int requested_point=blockIdx.x*points_per_mode+point_lane;
    const bool point_exists=requested_point<count;
    const int point=point_exists?requested_point:(count-1);
    const bool point_valid=point_exists && status[point]==0.0;
    const int M=2*N+1;
    const double cosine=cos(theta[point]),sine=sin(theta[point]);
    const double kr=k*radius[point];
    const double inverse_kr=1.0/kr;
    double step_sine=0.0,step_cosine=0.0;
    sincos(static_cast<double>(modes_per_point)*phi[point],
        &step_sine,&step_cosine);
    const double2 phase_step=make_double2(step_cosine,step_sine);
    double phase_sine=0.0,phase_cosine=0.0;
    sincos(static_cast<double>(mi_first+mode_lane-N)*phi[point],
        &phase_sine,&phase_cosine);
    double2 phase=make_double2(phase_cosine,phase_sine);
    double2 total[6];
    for (int component=0;component<6;++component)
        total[component]=make_double2(0.0,0.0);

    for (int mi=mi_first+mode_lane;mi<=mi_last;mi+=modes_per_point) {
        const int m=mi-N,ma=abs(m);
        const double m_over_sine=(fabs(sine)>1e-12)
            ? static_cast<double>(m)/sine : 0.0;
        int first_degree=(point_lane==0)?mode_nmin[mi]:0;
        int last_degree=(point_lane==0)?mode_nmax[mi]:-1;
        first_degree=__shfl_sync(group_mask,first_degree,0,points_per_mode);
        last_degree=__shfl_sync(group_mask,last_degree,0,points_per_mode);
        if (last_degree>=first_degree) {
            const size_t diagonal_index=static_cast<size_t>(point)*diagonal_stride+ma;
            const AngularScalar p=diagonal_p[diagonal_index],d=diagonal_d[diagonal_index];
            double2 modal[6];
            for (int component=0;component<6;++component)
                modal[component]=make_double2(0.0,0.0);
            if (ma>=1 && ma>=first_degree && ma<=last_degree)
                accumulate_catalog_group<points_per_mode,runtime_variant>(
                    ma,mi,m,M,p,d,sine,cosine,kr,inverse_kr,m_over_sine,
                    point,point_lane,N+2,alpha,q_real,q_imag,
                    r1_real,r1_imag,r2_real,r2_imag,beta_r1_real,beta_r1_imag,
                    modal[0],modal[1],modal[2],modal[3],modal[4],modal[5]);
            if (ma<N) {
                double first=(point_lane==0)?next_factor[ma]:0.0;
                first=__shfl_sync(group_mask,first,0,points_per_mode);
                AngularScalar p_previous=p,d_previous=d;
                AngularScalar p_current=first*cosine*p_previous;
                AngularScalar d_current=first*(-sine*p_previous+cosine*d_previous);
                const int n_current=ma+1;
                if (n_current>=first_degree && n_current<=last_degree)
                    accumulate_catalog_group<points_per_mode,runtime_variant>(
                        n_current,mi,m,M,p_current,d_current,sine,cosine,kr,
                        inverse_kr,m_over_sine,point,point_lane,N+2,
                        alpha,q_real,q_imag,r1_real,r1_imag,r2_real,r2_imag,
                        beta_r1_real,beta_r1_imag,
                        modal[0],modal[1],modal[2],modal[3],modal[4],modal[5]);
                for (int n=ma+2;n<=last_degree;++n) {
                    const size_t index=catalog_index(catalog_N,n,ma);
                    double a=(point_lane==0)?recurrence_a[index]:0.0;
                    double b=(point_lane==0)?recurrence_b[index]:0.0;
                    a=__shfl_sync(group_mask,a,0,points_per_mode);
                    b=__shfl_sync(group_mask,b,0,points_per_mode);
                    const AngularScalar p_next=a*cosine*p_current-b*p_previous;
                    const AngularScalar d_next=a*(-sine*p_current+cosine*d_current)
                        -b*d_previous;
                    p_previous=p_current; d_previous=d_current;
                    p_current=p_next; d_current=d_next;
                    if (n>=first_degree)
                        accumulate_catalog_group<points_per_mode,runtime_variant>(
                            n,mi,m,M,p_current,d_current,sine,cosine,kr,
                            inverse_kr,m_over_sine,point,point_lane,N+2,
                            alpha,q_real,q_imag,r1_real,r1_imag,r2_real,r2_imag,
                            beta_r1_real,beta_r1_imag,
                            modal[0],modal[1],modal[2],modal[3],modal[4],modal[5]);
                }
            }
            for (int component=0;component<6;++component)
                total[component]=zadd(total[component],zmul(phase,modal[component]));
        }
        phase=zmul(phase,phase_step);
    }

    extern __shared__ double shared_values[];
    for (int component=0;component<6;++component) {
        shared_values[(2*component)*blockDim.x+lane]=total[component].x;
        shared_values[(2*component+1)*blockDim.x+lane]=total[component].y;
    }
    __syncthreads();
    for (int offset=modes_per_point/2;offset>0;offset/=2) {
        if (mode_lane<offset) for (int value=0;value<12;++value)
            shared_values[value*blockDim.x+lane]+=
                shared_values[value*blockDim.x+lane+offset*points_per_mode];
        __syncthreads();
    }
    if (mode_lane==0 && point_exists) for (int component=0;component<6;++component) {
        const size_t out=static_cast<size_t>(component)*count+requested_point;
        output_real[out]=point_valid?shared_values[(2*component)*blockDim.x+lane]:0.0;
        output_imag[out]=point_valid?shared_values[(2*component+1)*blockDim.x+lane]:0.0;
    }
}

SWE_EXPORT int swe_cuda_catalog_prepare_points(
    int N,const double* alpha,const double* q_real,const double* q_imag,
    int catalog_N,const double* recurrence_a,const double* recurrence_b,
    const double* diagonal_factor,const double* next_factor,
    int runtime_variant,double* timings_ms,char* error_text,int error_capacity) {

    if (catalog_N<N || !recurrence_a || !recurrence_b || !diagonal_factor
            || !next_factor || runtime_variant<0 || runtime_variant>4) {
        set_error(error_text,error_capacity,"Invalid universal Hansen catalog.");
        return -20;
    }
    double coefficient_ms=0.0;
    const int prepared=swe_cuda_prepare_points(N,alpha,q_real,q_imag,
        &coefficient_ms,error_text,error_capacity);
    if (prepared!=0) return prepared;

    if (runtime_variant>=3) {
        const int mode_count=(2*N+1)*N;
        const int threads=256,blocks=(mode_count+threads-1)/threads;
        cudaEvent_t start,finish;
        cudaEventCreate(&start); cudaEventCreate(&finish); cudaEventRecord(start);
        prepare_scaled_q_kernel<<<blocks,threads>>>(mode_count,
            device_cache.alpha.pointer,device_cache.qr.pointer,device_cache.qi.pointer);
        cudaError_t status=cudaGetLastError();
        if (status==cudaSuccess) status=cudaDeviceSynchronize();
        cudaEventRecord(finish); cudaEventSynchronize(finish);
        if (status!=cudaSuccess) {
            set_error(error_text,error_capacity,cudaGetErrorString(status));
            cudaEventDestroy(start); cudaEventDestroy(finish);
            return -1;
        }
        float measured=0.0f;
        cudaEventElapsedTime(&measured,start,finish);
        coefficient_ms+=measured;
        cudaEventDestroy(start); cudaEventDestroy(finish);
    }

    double catalog_ms=0.0;
    if (uploaded_catalog_N!=catalog_N) {
        const size_t value_count=static_cast<size_t>(catalog_N)*(catalog_N+3)/2;
        cudaEvent_t start,finish;
        cudaEventCreate(&start); cudaEventCreate(&finish); cudaEventRecord(start);
        cudaError_t status=catalog_a.ensure(value_count);
        if (status==cudaSuccess) status=catalog_b.ensure(value_count);
        if (status==cudaSuccess) status=catalog_diagonal.ensure(catalog_N+1);
        if (status==cudaSuccess) status=catalog_next.ensure(catalog_N+1);
        if (status==cudaSuccess) status=cudaMemcpy(catalog_a.pointer,recurrence_a,
            sizeof(double)*value_count,cudaMemcpyHostToDevice);
        if (status==cudaSuccess) status=cudaMemcpy(catalog_b.pointer,recurrence_b,
            sizeof(double)*value_count,cudaMemcpyHostToDevice);
        if (status==cudaSuccess) status=cudaMemcpy(catalog_diagonal.pointer,diagonal_factor,
            sizeof(double)*(catalog_N+1),cudaMemcpyHostToDevice);
        if (status==cudaSuccess) status=cudaMemcpy(catalog_next.pointer,next_factor,
            sizeof(double)*(catalog_N+1),cudaMemcpyHostToDevice);
        cudaEventRecord(finish); cudaEventSynchronize(finish);
        if (status!=cudaSuccess) {
            uploaded_catalog_N=-1;
            set_error(error_text,error_capacity,cudaGetErrorString(status));
            cudaEventDestroy(start); cudaEventDestroy(finish);
            return -1;
        }
        float measured=0.0f;
        cudaEventElapsedTime(&measured,start,finish); catalog_ms=measured;
        cudaEventDestroy(start); cudaEventDestroy(finish);
        uploaded_catalog_N=catalog_N;
    }
    if (timings_ms) { timings_ms[0]=coefficient_ms; timings_ms[1]=catalog_ms; }
    return 0;
}

SWE_EXPORT int swe_cuda_catalog_evaluate_points_prepared(
    int N,int point_count,const double* radius,const double* theta,
    const double* phi,double k,double* output_real,double* output_imag,
    double* point_status,int runtime_variant,double* timings_ms,
    char* error_text,int error_capacity) {

    if (prepared_point_N!=N || uploaded_catalog_N<N) {
        set_error(error_text,error_capacity,"Catalog point data are not prepared.");
        return -21;
    }
    if (runtime_variant<0 || runtime_variant>4) {
        set_error(error_text,error_capacity,"Unknown runtime preparation variant.");
        return -22;
    }
    const size_t bytes_per_point=sizeof(double)*static_cast<size_t>(
        4*N+2*(prepared_point_max_abs_m+1)+20+(runtime_variant>=2?2*N:0));
    size_t chunk_capacity=(128ull*1024ull*1024ull)/bytes_per_point;
    if (chunk_capacity<256) chunk_capacity=256;
    if (chunk_capacity>static_cast<size_t>(point_count)) chunk_capacity=point_count;
    const int chunk_limit=static_cast<int>(chunk_capacity);
    cudaEvent_t start,after_copy,after_kernel,after_output;
    cudaEventCreate(&start); cudaEventCreate(&after_copy);
    cudaEventCreate(&after_kernel); cudaEventCreate(&after_output);
    int result=0;
    float copy_in_total=0.0f,kernel_total=0.0f,copy_out_total=0.0f;
#define CATALOG_CHECK(call) do { cudaError_t s=(call); if(s!=cudaSuccess) { \
    set_error(error_text,error_capacity,cudaGetErrorString(s)); result=-1; goto cleanup; } } while(0)
    for (int offset=0;offset<point_count;offset+=chunk_limit) {
        const int count=(offset+chunk_limit<point_count)?chunk_limit:point_count-offset;
        const size_t r1_count=static_cast<size_t>(count)*(N+2);
        const size_t r2_count=static_cast<size_t>(count)*N;
        const size_t diagonal_count=static_cast<size_t>(count)*(prepared_point_max_abs_m+1);
        const size_t output_count=static_cast<size_t>(6)*count;
        CATALOG_CHECK(device_cache.point_radius.ensure(count));
        CATALOG_CHECK(device_cache.point_theta.ensure(count));
        CATALOG_CHECK(device_cache.point_phi.ensure(count));
        CATALOG_CHECK(device_cache.point_r1r.ensure(r1_count));
        CATALOG_CHECK(device_cache.point_r1i.ensure(r1_count));
        CATALOG_CHECK(device_cache.point_r2r.ensure(r2_count));
        CATALOG_CHECK(device_cache.point_r2i.ensure(r2_count));
        CATALOG_CHECK(device_cache.point_diagonal_p.ensure(diagonal_count*(sizeof(AngularScalar)/sizeof(double))));
        CATALOG_CHECK(device_cache.point_diagonal_d.ensure(diagonal_count*(sizeof(AngularScalar)/sizeof(double))));
        if (runtime_variant>=2) {
            CATALOG_CHECK(runtime_beta_r1_real.ensure(r2_count));
            CATALOG_CHECK(runtime_beta_r1_imag.ensure(r2_count));
        }
        CATALOG_CHECK(device_cache.point_status.ensure(count));
        CATALOG_CHECK(device_cache.point_out_real.ensure(output_count));
        CATALOG_CHECK(device_cache.point_out_imag.ensure(output_count));
        cudaEventRecord(start);
        CATALOG_CHECK(cudaMemcpy(device_cache.point_radius.pointer,radius+offset,
            sizeof(double)*count,cudaMemcpyHostToDevice));
        CATALOG_CHECK(cudaMemcpy(device_cache.point_theta.pointer,theta+offset,
            sizeof(double)*count,cudaMemcpyHostToDevice));
        CATALOG_CHECK(cudaMemcpy(device_cache.point_phi.pointer,phi+offset,
            sizeof(double)*count,cudaMemcpyHostToDevice));
        cudaEventRecord(after_copy);
        const int threads=128,blocks=(count+threads-1)/threads;
        point_radial_kernel<<<blocks,threads>>>(N,count,device_cache.point_radius.pointer,k,SWE_PREPARED_NEARFIELD
            device_cache.point_r1r.pointer,device_cache.point_r1i.pointer,
            device_cache.point_r2r.pointer,device_cache.point_r2i.pointer,
            device_cache.point_status.pointer);
        if (runtime_variant>=2)
            prepare_beta_r1_kernel<<<blocks,threads>>>(N,count,
                device_cache.point_radius.pointer,k,device_cache.point_r1r.pointer,
                device_cache.point_r1i.pointer,runtime_beta_r1_real.pointer,
                runtime_beta_r1_imag.pointer);
        catalog_diagonal_kernel<<<blocks,threads>>>(prepared_point_max_abs_m,count,
            device_cache.point_theta.pointer,catalog_diagonal.pointer,
            reinterpret_cast<AngularScalar*>(device_cache.point_diagonal_p.pointer),reinterpret_cast<AngularScalar*>(device_cache.point_diagonal_d.pointer));
        const size_t shared_bytes=static_cast<size_t>(12)*threads*sizeof(double);
        const int catalog_blocks=(count+1)/2;
#define LAUNCH_RUNTIME_VARIANT(V) evaluate_catalog_multipoint_kernel<2,V><<<catalog_blocks,threads,shared_bytes>>>(N,count,device_cache.point_radius.pointer,device_cache.point_theta.pointer,device_cache.point_phi.pointer,k,device_cache.alpha.pointer,device_cache.qr.pointer,device_cache.qi.pointer,device_cache.point_r1r.pointer,device_cache.point_r1i.pointer,device_cache.point_r2r.pointer,device_cache.point_r2i.pointer,reinterpret_cast<AngularScalar*>(device_cache.point_diagonal_p.pointer),reinterpret_cast<AngularScalar*>(device_cache.point_diagonal_d.pointer),prepared_point_max_abs_m+1,device_cache.mode_nmin.pointer,device_cache.mode_nmax.pointer,prepared_point_mi_first,prepared_point_mi_last,uploaded_catalog_N,catalog_a.pointer,catalog_b.pointer,catalog_next.pointer,runtime_beta_r1_real.pointer,runtime_beta_r1_imag.pointer,device_cache.point_status.pointer,device_cache.point_out_real.pointer,device_cache.point_out_imag.pointer)
        if (runtime_variant==0) { LAUNCH_RUNTIME_VARIANT(0); }
        else if (runtime_variant==1) { LAUNCH_RUNTIME_VARIANT(1); }
        else if (runtime_variant==2) { LAUNCH_RUNTIME_VARIANT(2); }
        else if (runtime_variant==3) { LAUNCH_RUNTIME_VARIANT(3); }
        else { LAUNCH_RUNTIME_VARIANT(4); }
#undef LAUNCH_RUNTIME_VARIANT
        CATALOG_CHECK(cudaGetLastError()); CATALOG_CHECK(cudaDeviceSynchronize());
        cudaEventRecord(after_kernel);
        for (int component=0;component<6;++component) {
            CATALOG_CHECK(cudaMemcpy(output_real+static_cast<size_t>(component)*point_count+offset,
                device_cache.point_out_real.pointer+static_cast<size_t>(component)*count,
                sizeof(double)*count,cudaMemcpyDeviceToHost));
            CATALOG_CHECK(cudaMemcpy(output_imag+static_cast<size_t>(component)*point_count+offset,
                device_cache.point_out_imag.pointer+static_cast<size_t>(component)*count,
                sizeof(double)*count,cudaMemcpyDeviceToHost));
        }
        CATALOG_CHECK(cudaMemcpy(point_status+offset,device_cache.point_status.pointer,
            sizeof(double)*count,cudaMemcpyDeviceToHost));
        cudaEventRecord(after_output); cudaEventSynchronize(after_output);
        float measured=0.0f;
        cudaEventElapsedTime(&measured,start,after_copy); copy_in_total+=measured;
        cudaEventElapsedTime(&measured,after_copy,after_kernel); kernel_total+=measured;
        cudaEventElapsedTime(&measured,after_kernel,after_output); copy_out_total+=measured;
    }
    if (timings_ms) {
        timings_ms[0]=copy_in_total; timings_ms[1]=kernel_total;
        timings_ms[2]=copy_out_total;
    }
cleanup:
    cudaEventDestroy(start); cudaEventDestroy(after_copy);
    cudaEventDestroy(after_kernel); cudaEventDestroy(after_output);
    return result;
#undef CATALOG_CHECK
}
