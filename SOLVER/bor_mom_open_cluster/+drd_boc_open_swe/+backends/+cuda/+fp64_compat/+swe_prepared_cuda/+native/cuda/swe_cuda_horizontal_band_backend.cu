// Experimental exact-FP64 Hansen backend for a contiguous |m|<=M band.
// Two fixed-order degree recurrences generate the angular boundary columns
// P_n^M and P_n^(M+1).  Each degree then advances only from M down to zero.
// This remains a separate DLL; established production kernels are untouched.
#include "swe_cuda_backend.cu"
#ifndef SWE_PREPARED_NEARFIELD
#ifdef SWE_POINT_FIELD_MODE
#define SWE_PREPARED_NEARFIELD 0,
#else
#define SWE_PREPARED_NEARFIELD
#endif
#endif


static DeviceBuffer band_q1_positive_real,band_q1_positive_imag;
static DeviceBuffer band_q2_positive_real,band_q2_positive_imag;
static DeviceBuffer band_q1_negative_real,band_q1_negative_imag;
static DeviceBuffer band_q2_negative_real,band_q2_negative_imag;
static DeviceBuffer band_log2_diagonal;
static DeviceBuffer band_recurrence_c,band_recurrence_d,band_derivative_b;
static DeviceBuffer band_vertical_a_m,band_vertical_b_m;
static DeviceBuffer band_vertical_a_upper,band_vertical_b_upper;
static DeviceBuffer band_boundary_m,band_boundary_upper;
static IntDeviceBuffer band_boundary_m_exponent,band_boundary_upper_exponent;
static int band_prepared_N=-1;
static int band_maximum_m=-1;

__device__ inline void normalize_band_pair(
    double& first,double& second,int& exponent) {
    const double largest=fmax(fabs(first),fabs(second));
    const double upper=0x1p400,lower=0x1p-400;
    if (largest==0.0 || !isfinite(largest) || (largest<=upper && largest>=lower))
        return;
    int shift=0;
    frexp(largest,&shift);
    first=scalbn(first,-shift);
    second=scalbn(second,-shift);
    exponent+=shift;
}

__device__ inline double2 band_read(
    const double* real_part,const double* imaginary_part,size_t index) {
    return make_double2(real_part[index],imaginary_part[index]);
}

__device__ inline void generate_fixed_order_column(
    int N,int order,int point,int point_count,double sine,double cosine,
    const double* log2_diagonal,const double* vertical_a,
    const double* vertical_b,double* values,int* exponents) {
    if (order>N) return;
    const int stride=N+1;
    const size_t base=static_cast<size_t>(point)*stride;
    const double diagonal_power=log2_diagonal[order]
        +static_cast<double>(order)*log2(fabs(sine));
    int exponent=static_cast<int>(floor(diagonal_power));
    double previous=exp2(diagonal_power-exponent);
    values[base+order]=previous;
    exponents[base+order]=exponent;
    if (order==N) return;

    double current=sqrt(2.0*order+3.0)*cosine*previous;
    normalize_band_pair(previous,current,exponent);
    values[base+order+1]=current;
    exponents[base+order+1]=exponent;
    for (int n=order+2;n<=N;++n) {
        const double next=vertical_a[n]*cosine*current-vertical_b[n]*previous;
        previous=current;
        current=next;
        normalize_band_pair(previous,current,exponent);
        values[base+n]=current;
        exponents[base+n]=exponent;
    }
    (void)point_count;
}

__global__ void prepare_band_boundaries_kernel(
    int N,int maximum_m,int count,const double* theta,
    const double* log2_diagonal,const double* vertical_a_m,
    const double* vertical_b_m,const double* vertical_a_upper,
    const double* vertical_b_upper,double* boundary_m,int* exponent_m,
    double* boundary_upper,int* exponent_upper) {
    const int point=blockIdx.x*blockDim.x+threadIdx.x;
    if (point>=count || maximum_m>=N) return;
    const double sine=sin(theta[point]),cosine=cos(theta[point]);
    generate_fixed_order_column(N,maximum_m,point,count,sine,cosine,
        log2_diagonal,vertical_a_m,vertical_b_m,boundary_m,exponent_m);
    generate_fixed_order_column(N,maximum_m+1,point,count,sine,cosine,
        log2_diagonal,vertical_a_upper,vertical_b_upper,
        boundary_upper,exponent_upper);
}

__device__ inline void accumulate_band_pair(
    int n,int absolute_m,double pn,double dn,double inverse_sine,
    double inverse_kr,int point,int radial_stride,size_t coefficient_index,
    double2 positive_phase,
    const double* q1_positive_real,const double* q1_positive_imag,
    const double* q2_positive_real,const double* q2_positive_imag,
    const double* q1_negative_real,const double* q1_negative_imag,
    const double* q2_negative_real,const double* q2_negative_imag,
    const double* r1_real,const double* r1_imag,
    const double* r2_real,const double* r2_imag,
    double2& er,double2& et,double2& ep,
    double2& hr,double2& ht,double2& hp) {

    const double2 negative_phase=make_double2(positive_phase.x,-positive_phase.y);
    const double2 q1_positive=zmul(positive_phase,band_read(
        q1_positive_real,q1_positive_imag,coefficient_index));
    const double2 q2_positive=zmul(positive_phase,band_read(
        q2_positive_real,q2_positive_imag,coefficient_index));
    double2 q1_sum=q1_positive,q2_sum=q2_positive;
    double2 q1_difference=q1_positive,q2_difference=q2_positive;
    if (absolute_m>0) {
        const double2 q1_negative=zmul(negative_phase,band_read(
            q1_negative_real,q1_negative_imag,coefficient_index));
        const double2 q2_negative=zmul(negative_phase,band_read(
            q2_negative_real,q2_negative_imag,coefficient_index));
        q1_sum=zadd(q1_positive,q1_negative);
        q2_sum=zadd(q2_positive,q2_negative);
        q1_difference=make_double2(q1_positive.x-q1_negative.x,
            q1_positive.y-q1_negative.y);
        q2_difference=make_double2(q2_positive.x-q2_negative.x,
            q2_positive.y-q2_negative.y);
    }

    const size_t r1index=static_cast<size_t>(point)*radial_stride+n;
    const size_t r2index=static_cast<size_t>(point)*(radial_stride-2)+(n-1);
    const double2 r1=make_double2(r1_real[r1index],r1_imag[r1index]);
    const double2 r2=make_double2(r2_real[r2index],r2_imag[r2index]);
    const double2 iv=make_double2(0.0,absolute_m*pn*inverse_sine);
    const double2 beta_r1=zscale((n*(n+1.0))*inverse_kr,r1);

    const double2 r1q1sum=zmul(r1,q1_sum),r1q2sum=zmul(r1,q2_sum);
    const double2 r2q1sum=zmul(r2,q1_sum),r2q2sum=zmul(r2,q2_sum);
    const double2 r1q1diff=zmul(r1,q1_difference);
    const double2 r1q2diff=zmul(r1,q2_difference);
    const double2 r2q1diff=zmul(r2,q1_difference);
    const double2 r2q2diff=zmul(r2,q2_difference);
    const double2 br1q1sum=zmul(beta_r1,q1_sum);
    const double2 br1q2sum=zmul(beta_r1,q2_sum);

    er=zadd(er,zscale(pn,br1q2sum));
    et=zadd(et,zadd(zmul(iv,r1q1diff),zscale(dn,r2q2sum)));
    ep=zadd(ep,zadd(zscale(-dn,r1q1sum),zmul(iv,r2q2diff)));
    hr=zadd(hr,zscale(pn,br1q1sum));
    ht=zadd(ht,zadd(zmul(iv,r1q2diff),zscale(dn,r2q1sum)));
    hp=zadd(hp,zadd(zscale(-dn,r1q2sum),zmul(iv,r2q1diff)));
}

__global__ void evaluate_horizontal_band_kernel(
    int N,int maximum_m,int count,
    const double* q1_positive_real,const double* q1_positive_imag,
    const double* q2_positive_real,const double* q2_positive_imag,
    const double* q1_negative_real,const double* q1_negative_imag,
    const double* q2_negative_real,const double* q2_negative_imag,
    const double* log2_diagonal,const double* recurrence_c,
    const double* recurrence_d,const double* derivative_b,
    const double* boundary_m,const int* boundary_m_exponent,
    const double* boundary_upper,const int* boundary_upper_exponent,
    const double* radius,const double* theta,const double* phi,double k,
    const double* r1_real,const double* r1_imag,
    const double* r2_real,const double* r2_imag,const double* status,
    double* output_real,double* output_imag) {

    const int point=blockIdx.x,lane=threadIdx.x;
    if (point>=count) return;
    if (status[point]!=0.0) {
        if (lane==0) for (int component=0;component<6;++component) {
            const size_t output=static_cast<size_t>(component)*count+point;
            output_real[output]=0.0; output_imag[output]=0.0;
        }
        return;
    }

    const double sine=sin(theta[point]),cosine=cos(theta[point]);
    const double inverse_sine=1.0/sine,cotangent=cosine*inverse_sine;
    const double log2_sine=log2(fabs(sine));
    const double inverse_kr=1.0/(k*radius[point]);
    const double2 phase_step_down=make_double2(cos(phi[point]),-sin(phi[point]));
    const int coefficient_stride=maximum_m+1;
    const int boundary_stride=N+1;
    double2 total[6];
    for (int component=0;component<6;++component)
        total[component]=make_double2(0.0,0.0);

    for (int n=lane+1;n<=N;n+=blockDim.x) {
        const size_t degree_base=static_cast<size_t>(n-1)*coefficient_stride;
        int first_m=(n<maximum_m)?n:maximum_m;
        int exponent=0;
        double p_at_m=0.0,p_below=0.0;

        if (n<=maximum_m) {
            const double diagonal_power=log2_diagonal[n]+n*log2_sine;
            exponent=static_cast<int>(floor(diagonal_power));
            p_at_m=exp2(diagonal_power-exponent);
            p_below=derivative_b[degree_base+n]*cotangent*p_at_m;
            normalize_band_pair(p_at_m,p_below,exponent);
        } else if (maximum_m==0) {
            const size_t boundary_index=static_cast<size_t>(point)*boundary_stride+n;
            const int exponent0=boundary_m_exponent[boundary_index];
            const int exponent1=boundary_upper_exponent[boundary_index];
            exponent=(exponent0>exponent1)?exponent0:exponent1;
            const double p0=scalbn(boundary_m[boundary_index],exponent0-exponent);
            const double p1=scalbn(boundary_upper[boundary_index],exponent1-exponent);
            const double pn=scalbn(p0,exponent);
            const double dn=scalbn(-derivative_b[degree_base]*p1,exponent);
            accumulate_band_pair(n,0,pn,dn,inverse_sine,inverse_kr,point,N+2,
                degree_base,make_double2(1.0,0.0),
                q1_positive_real,q1_positive_imag,q2_positive_real,q2_positive_imag,
                q1_negative_real,q1_negative_imag,q2_negative_real,q2_negative_imag,
                r1_real,r1_imag,r2_real,r2_imag,
                total[0],total[1],total[2],total[3],total[4],total[5]);
            continue;
        } else {
            const size_t boundary_index=static_cast<size_t>(point)*boundary_stride+n;
            const int exponent_m=boundary_m_exponent[boundary_index];
            const int exponent_upper=boundary_upper_exponent[boundary_index];
            exponent=(exponent_m>exponent_upper)?exponent_m:exponent_upper;
            p_at_m=scalbn(boundary_m[boundary_index],exponent_m-exponent);
            const double p_above=scalbn(boundary_upper[boundary_index],
                exponent_upper-exponent);
            p_below=recurrence_c[degree_base+maximum_m]*cotangent*p_at_m
                -recurrence_d[degree_base+maximum_m]*p_above;
            normalize_band_pair(p_at_m,p_below,exponent);
        }

        double phase_sine=0.0,phase_cosine=1.0;
        if (first_m>0)
            sincos(static_cast<double>(first_m)*phi[point],
                &phase_sine,&phase_cosine);
        double2 phase=make_double2(phase_cosine,phase_sine);

        for (int m=first_m;m>=1;--m) {
            const double pn=scalbn(p_at_m,exponent);
            const double dn=scalbn(derivative_b[degree_base+m]*p_below
                -m*cotangent*p_at_m,exponent);
            const size_t coefficient_index=degree_base+m;
            accumulate_band_pair(n,m,pn,dn,inverse_sine,inverse_kr,point,N+2,
                coefficient_index,phase,
                q1_positive_real,q1_positive_imag,q2_positive_real,q2_positive_imag,
                q1_negative_real,q1_negative_imag,q2_negative_real,q2_negative_imag,
                r1_real,r1_imag,r2_real,r2_imag,
                total[0],total[1],total[2],total[3],total[4],total[5]);
            phase=zmul(phase,phase_step_down);
            if ((m&31)==1) {
                const double magnitude=hypot(phase.x,phase.y);
                if (magnitude>0.0) phase=zscale(1.0/magnitude,phase);
            }
            if (m==1) break;
            const int next_m=m-1;
            const double p_next=recurrence_c[degree_base+next_m]*cotangent*p_below
                -recurrence_d[degree_base+next_m]*p_at_m;
            p_at_m=p_below; p_below=p_next;
            normalize_band_pair(p_at_m,p_below,exponent);
        }

        const double p0=scalbn(p_below,exponent);
        const double d0=-derivative_b[degree_base]*scalbn(p_at_m,exponent);
        accumulate_band_pair(n,0,p0,d0,inverse_sine,inverse_kr,point,N+2,
            degree_base,make_double2(1.0,0.0),
            q1_positive_real,q1_positive_imag,q2_positive_real,q2_positive_imag,
            q1_negative_real,q1_negative_imag,q2_negative_real,q2_negative_imag,
            r1_real,r1_imag,r2_real,r2_imag,
            total[0],total[1],total[2],total[3],total[4],total[5]);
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
        const size_t output=static_cast<size_t>(component)*count+point;
        output_real[output]=shared_values[(2*component)*blockDim.x];
        output_imag[output]=shared_values[(2*component+1)*blockDim.x];
    }
}

SWE_EXPORT int swe_cuda_horizontal_band_prepare(
    int N,int maximum_m,
    const double* q1_positive_real,const double* q1_positive_imag,
    const double* q2_positive_real,const double* q2_positive_imag,
    const double* q1_negative_real,const double* q1_negative_imag,
    const double* q2_negative_real,const double* q2_negative_imag,
    const double* log2_diagonal,const double* recurrence_c,
    const double* recurrence_d,const double* derivative_b,
    const double* vertical_a_m,const double* vertical_b_m,
    const double* vertical_a_upper,const double* vertical_b_upper,
    double* upload_ms,char* error_text,int error_capacity) {

    if (N<1 || maximum_m<0 || maximum_m>N || !q1_positive_real
            || !q1_positive_imag || !q2_positive_real || !q2_positive_imag
            || !q1_negative_real || !q1_negative_imag || !q2_negative_real
            || !q2_negative_imag || !log2_diagonal || !recurrence_c
            || !recurrence_d || !derivative_b || !vertical_a_m
            || !vertical_b_m || !vertical_a_upper || !vertical_b_upper) {
        set_error(error_text,error_capacity,"Invalid horizontal-band data.");
        return -50;
    }
    const size_t coefficient_count=static_cast<size_t>(N)*(maximum_m+1);
    const size_t diagonal_count=static_cast<size_t>(
        (maximum_m<N)?maximum_m+2:N+1);
    const size_t vertical_count=static_cast<size_t>(N)+1;
    cudaEvent_t start,finish;
    cudaEventCreate(&start); cudaEventCreate(&finish); cudaEventRecord(start);
    cudaError_t status=band_q1_positive_real.ensure(coefficient_count);
#define BAND_ENSURE_Q(buffer) if(status==cudaSuccess) status=buffer.ensure(coefficient_count)
    BAND_ENSURE_Q(band_q1_positive_imag); BAND_ENSURE_Q(band_q2_positive_real);
    BAND_ENSURE_Q(band_q2_positive_imag); BAND_ENSURE_Q(band_q1_negative_real);
    BAND_ENSURE_Q(band_q1_negative_imag); BAND_ENSURE_Q(band_q2_negative_real);
    BAND_ENSURE_Q(band_q2_negative_imag); BAND_ENSURE_Q(band_recurrence_c);
    BAND_ENSURE_Q(band_recurrence_d); BAND_ENSURE_Q(band_derivative_b);
#undef BAND_ENSURE_Q
    if (status==cudaSuccess) status=band_log2_diagonal.ensure(diagonal_count);
#define BAND_ENSURE_V(buffer) if(status==cudaSuccess) status=buffer.ensure(vertical_count)
    BAND_ENSURE_V(band_vertical_a_m); BAND_ENSURE_V(band_vertical_b_m);
    BAND_ENSURE_V(band_vertical_a_upper); BAND_ENSURE_V(band_vertical_b_upper);
#undef BAND_ENSURE_V
#define BAND_COPY_Q(buffer,source) if(status==cudaSuccess) status=cudaMemcpy( \
    buffer.pointer,source,sizeof(double)*coefficient_count,cudaMemcpyHostToDevice)
    BAND_COPY_Q(band_q1_positive_real,q1_positive_real);
    BAND_COPY_Q(band_q1_positive_imag,q1_positive_imag);
    BAND_COPY_Q(band_q2_positive_real,q2_positive_real);
    BAND_COPY_Q(band_q2_positive_imag,q2_positive_imag);
    BAND_COPY_Q(band_q1_negative_real,q1_negative_real);
    BAND_COPY_Q(band_q1_negative_imag,q1_negative_imag);
    BAND_COPY_Q(band_q2_negative_real,q2_negative_real);
    BAND_COPY_Q(band_q2_negative_imag,q2_negative_imag);
    BAND_COPY_Q(band_recurrence_c,recurrence_c);
    BAND_COPY_Q(band_recurrence_d,recurrence_d);
    BAND_COPY_Q(band_derivative_b,derivative_b);
#undef BAND_COPY_Q
    if (status==cudaSuccess) status=cudaMemcpy(band_log2_diagonal.pointer,
        log2_diagonal,sizeof(double)*diagonal_count,cudaMemcpyHostToDevice);
#define BAND_COPY_V(buffer,source) if(status==cudaSuccess) status=cudaMemcpy( \
    buffer.pointer,source,sizeof(double)*vertical_count,cudaMemcpyHostToDevice)
    BAND_COPY_V(band_vertical_a_m,vertical_a_m);
    BAND_COPY_V(band_vertical_b_m,vertical_b_m);
    BAND_COPY_V(band_vertical_a_upper,vertical_a_upper);
    BAND_COPY_V(band_vertical_b_upper,vertical_b_upper);
#undef BAND_COPY_V
    cudaEventRecord(finish); cudaEventSynchronize(finish);
    if (status!=cudaSuccess) {
        band_prepared_N=-1;
        set_error(error_text,error_capacity,cudaGetErrorString(status));
        cudaEventDestroy(start); cudaEventDestroy(finish);
        return -1;
    }
    band_prepared_N=N; band_maximum_m=maximum_m;
    if (upload_ms) {
        float measured=0.0f; cudaEventElapsedTime(&measured,start,finish);
        *upload_ms=measured;
    }
    cudaEventDestroy(start); cudaEventDestroy(finish);
    return 0;
}

SWE_EXPORT int swe_cuda_horizontal_band_evaluate_prepared(
    int N,int point_count,const double* radius,const double* theta,
    const double* phi,double k,double* output_real,double* output_imag,
    double* point_status,double* timings_ms,char* error_text,int error_capacity) {

    if (band_prepared_N!=N || band_maximum_m<0) {
        set_error(error_text,error_capacity,"Horizontal-band data are not prepared.");
        return -51;
    }
    size_t free_bytes=0,total_bytes=0;
    cudaError_t memory_status=cudaMemGetInfo(&free_bytes,&total_bytes);
    if (memory_status!=cudaSuccess) {
        set_error(error_text,error_capacity,cudaGetErrorString(memory_status));
        return -1;
    }
    const size_t bytes_per_point=sizeof(double)*static_cast<size_t>(7*N+28);
    size_t budget=free_bytes/2;
    const size_t maximum_budget=2ull*1024ull*1024ull*1024ull;
    const size_t minimum_budget=128ull*1024ull*1024ull;
    if (budget>maximum_budget) budget=maximum_budget;
    if (budget<minimum_budget) budget=minimum_budget;
    size_t chunk_capacity=budget/bytes_per_point;
    if (chunk_capacity<128) chunk_capacity=128;
    if (chunk_capacity>20000) chunk_capacity=20000;
    if (chunk_capacity>static_cast<size_t>(point_count)) chunk_capacity=point_count;
    const int chunk_limit=static_cast<int>(chunk_capacity);

    cudaEvent_t start,after_copy,after_radial,after_boundary,after_field,after_output;
    cudaEventCreate(&start); cudaEventCreate(&after_copy);
    cudaEventCreate(&after_radial); cudaEventCreate(&after_boundary);
    cudaEventCreate(&after_field); cudaEventCreate(&after_output);
    int result=0;
    float copy_in_total=0.0f,radial_total=0.0f,boundary_total=0.0f;
    float field_total=0.0f,copy_out_total=0.0f;
#define BAND_CHECK(call) do { cudaError_t s=(call); if(s!=cudaSuccess) { \
    set_error(error_text,error_capacity,cudaGetErrorString(s)); result=-1; goto cleanup; } } while(0)
    for (int offset=0;offset<point_count;offset+=chunk_limit) {
        const int count=(offset+chunk_limit<point_count)?chunk_limit:point_count-offset;
        const size_t r1_count=static_cast<size_t>(count)*(N+2);
        const size_t r2_count=static_cast<size_t>(count)*N;
        const size_t boundary_count=static_cast<size_t>(count)*(N+1);
        const size_t output_count=static_cast<size_t>(6)*count;
        BAND_CHECK(device_cache.point_radius.ensure(count));
        BAND_CHECK(device_cache.point_theta.ensure(count));
        BAND_CHECK(device_cache.point_phi.ensure(count));
        BAND_CHECK(device_cache.point_r1r.ensure(r1_count));
        BAND_CHECK(device_cache.point_r1i.ensure(r1_count));
        BAND_CHECK(device_cache.point_r2r.ensure(r2_count));
        BAND_CHECK(device_cache.point_r2i.ensure(r2_count));
        BAND_CHECK(device_cache.point_status.ensure(count));
        BAND_CHECK(device_cache.point_out_real.ensure(output_count));
        BAND_CHECK(device_cache.point_out_imag.ensure(output_count));
        if (band_maximum_m<N) {
            BAND_CHECK(band_boundary_m.ensure(boundary_count));
            BAND_CHECK(band_boundary_upper.ensure(boundary_count));
            BAND_CHECK(band_boundary_m_exponent.ensure(boundary_count));
            BAND_CHECK(band_boundary_upper_exponent.ensure(boundary_count));
        }
        cudaEventRecord(start);
        BAND_CHECK(cudaMemcpy(device_cache.point_radius.pointer,radius+offset,
            sizeof(double)*count,cudaMemcpyHostToDevice));
        BAND_CHECK(cudaMemcpy(device_cache.point_theta.pointer,theta+offset,
            sizeof(double)*count,cudaMemcpyHostToDevice));
        BAND_CHECK(cudaMemcpy(device_cache.point_phi.pointer,phi+offset,
            sizeof(double)*count,cudaMemcpyHostToDevice));
        cudaEventRecord(after_copy);
        const int point_threads=128,point_blocks=(count+point_threads-1)/point_threads;
        point_radial_kernel<<<point_blocks,point_threads>>>(N,count,
            device_cache.point_radius.pointer,k,SWE_PREPARED_NEARFIELD device_cache.point_r1r.pointer,
            device_cache.point_r1i.pointer,device_cache.point_r2r.pointer,
            device_cache.point_r2i.pointer,device_cache.point_status.pointer);
        BAND_CHECK(cudaGetLastError());
        cudaEventRecord(after_radial);
        if (band_maximum_m<N) {
            prepare_band_boundaries_kernel<<<point_blocks,point_threads>>>(
                N,band_maximum_m,count,device_cache.point_theta.pointer,
                band_log2_diagonal.pointer,band_vertical_a_m.pointer,
                band_vertical_b_m.pointer,band_vertical_a_upper.pointer,
                band_vertical_b_upper.pointer,band_boundary_m.pointer,
                band_boundary_m_exponent.pointer,band_boundary_upper.pointer,
                band_boundary_upper_exponent.pointer);
            BAND_CHECK(cudaGetLastError());
        }
        cudaEventRecord(after_boundary);
        const bool wide_band=band_maximum_m>N/4;
        const bool many_points=point_count>=2000 && band_maximum_m>N/8;
        const int threads=(N>512 && (wide_band || many_points))?256:128;
        evaluate_horizontal_band_kernel<<<count,threads,sizeof(double)*12*threads>>>(
            N,band_maximum_m,count,
            band_q1_positive_real.pointer,band_q1_positive_imag.pointer,
            band_q2_positive_real.pointer,band_q2_positive_imag.pointer,
            band_q1_negative_real.pointer,band_q1_negative_imag.pointer,
            band_q2_negative_real.pointer,band_q2_negative_imag.pointer,
            band_log2_diagonal.pointer,band_recurrence_c.pointer,
            band_recurrence_d.pointer,band_derivative_b.pointer,
            band_boundary_m.pointer,band_boundary_m_exponent.pointer,
            band_boundary_upper.pointer,band_boundary_upper_exponent.pointer,
            device_cache.point_radius.pointer,device_cache.point_theta.pointer,
            device_cache.point_phi.pointer,k,device_cache.point_r1r.pointer,
            device_cache.point_r1i.pointer,device_cache.point_r2r.pointer,
            device_cache.point_r2i.pointer,device_cache.point_status.pointer,
            device_cache.point_out_real.pointer,device_cache.point_out_imag.pointer);
        BAND_CHECK(cudaGetLastError());
        cudaEventRecord(after_field);
        for (int component=0;component<6;++component) {
            BAND_CHECK(cudaMemcpy(
                output_real+static_cast<size_t>(component)*point_count+offset,
                device_cache.point_out_real.pointer+static_cast<size_t>(component)*count,
                sizeof(double)*count,cudaMemcpyDeviceToHost));
            BAND_CHECK(cudaMemcpy(
                output_imag+static_cast<size_t>(component)*point_count+offset,
                device_cache.point_out_imag.pointer+static_cast<size_t>(component)*count,
                sizeof(double)*count,cudaMemcpyDeviceToHost));
        }
        BAND_CHECK(cudaMemcpy(point_status+offset,device_cache.point_status.pointer,
            sizeof(double)*count,cudaMemcpyDeviceToHost));
        cudaEventRecord(after_output); cudaEventSynchronize(after_output);
        float measured=0.0f;
        cudaEventElapsedTime(&measured,start,after_copy); copy_in_total+=measured;
        cudaEventElapsedTime(&measured,after_copy,after_radial); radial_total+=measured;
        cudaEventElapsedTime(&measured,after_radial,after_boundary); boundary_total+=measured;
        cudaEventElapsedTime(&measured,after_boundary,after_field); field_total+=measured;
        cudaEventElapsedTime(&measured,after_field,after_output); copy_out_total+=measured;
    }
    if (timings_ms) {
        timings_ms[0]=copy_in_total; timings_ms[1]=radial_total;
        timings_ms[2]=boundary_total; timings_ms[3]=field_total;
        timings_ms[4]=copy_out_total; timings_ms[5]=static_cast<double>(chunk_limit);
    }
cleanup:
    cudaEventDestroy(start); cudaEventDestroy(after_copy);
    cudaEventDestroy(after_radial); cudaEventDestroy(after_boundary);
    cudaEventDestroy(after_field); cudaEventDestroy(after_output);
    return result;
#undef BAND_CHECK
}
