// Exact FP64 backend for a small set of active azimuthal Hansen orders.
// The established dense/catalog backends remain separate DLLs.
#include "swe_cuda_backend.cu"
#ifndef SWE_PREPARED_NEARFIELD
#ifdef SWE_POINT_FIELD_MODE
#define SWE_PREPARED_NEARFIELD 0,
#else
#define SWE_PREPARED_NEARFIELD
#endif
#endif


static IntDeviceBuffer sparse_m_values,sparse_offsets;
static DeviceBuffer sparse_q1_real,sparse_q1_imag,sparse_q2_real,sparse_q2_imag;
static DeviceBuffer sparse_recurrence_a,sparse_recurrence_b;
static int sparse_prepared_N=-1;
static int sparse_active_m_count=0;
static int sparse_value_count=0;

__device__ inline double2 minus_i_power(int exponent) {
    switch (exponent&3) {
        case 0: return make_double2(1.0,0.0);
        case 1: return make_double2(0.0,-1.0);
        case 2: return make_double2(-1.0,0.0);
        default: return make_double2(0.0,1.0);
    }
}

__device__ inline void accumulate_sparse_farfield_order(
    int n,int m,double pn,double dn,double sine,double cosine,
    int coefficient_index,const double* q1_real,const double* q1_imag,
    const double* q2_real,const double* q2_imag,double2& et,double2& ep) {

    const double2 q1=make_double2(q1_real[coefficient_index],q1_imag[coefficient_index]);
    const double2 q2=make_double2(q2_real[coefficient_index],q2_imag[coefficient_index]);
    const double root_four_pi=3.54490770181103205459633496668;
    const double2 r2=zscale(root_four_pi,minus_i_power(n));
    const double2 r1=zmul(make_double2(0.0,-1.0),r2);
    const double v=static_cast<double>(m)*polar_p_over_sine(
        abs(m),sine,cosine,pn,dn);
    const double2 iv=make_double2(0.0,v);
    const double2 r1q1=zmul(r1,q1),r2q2=zmul(r2,q2);
    et=zadd(et,zadd(zmul(iv,r1q1),zscale(dn,r2q2)));
    ep=zadd(ep,zadd(zscale(-dn,r1q1),zmul(iv,r2q2)));
}

__global__ void evaluate_sparse_m_farfield_kernel(
    int N,int count,int active_m_count,const int* m_values,const int* offsets,
    const double* q1_real,const double* q1_imag,
    const double* q2_real,const double* q2_imag,
    const double* recurrence_a,const double* recurrence_b,
    const double* theta,const double* phi,double* output_real,double* output_imag) {

    const int point=blockIdx.x*blockDim.x+threadIdx.x;
    if (point>=count) return;
    const double sine=sin(theta[point]),cosine=cos(theta[point]);
    double2 total_et=make_double2(0.0,0.0);
    double2 total_ep=make_double2(0.0,0.0);

    for (int active=0;active<active_m_count;++active) {
        const int m=m_values[active],ma=abs(m);
        const int first=offsets[active],last=offsets[active+1];
        if (last<=first) continue;
        const int start_degree=(ma>0)?ma:1;
        const int end_degree=start_degree+(last-first)-1;
        AngularScalar p=rsqrt(2.0),d=0.0;
        for (int mm=1;mm<=ma;++mm) {
            const double factor=sqrt((2.0*mm+1.0)/(2.0*mm));
            const AngularScalar next_p=factor*sine*p;
            const AngularScalar next_d=factor*(cosine*p+sine*d);
            p=next_p; d=next_d;
        }
        double2 modal_et=make_double2(0.0,0.0);
        double2 modal_ep=make_double2(0.0,0.0);
        if (ma>0) {
            accumulate_sparse_farfield_order(ma,m,p,d,sine,cosine,first,
                q1_real,q1_imag,q2_real,q2_imag,modal_et,modal_ep);
        }
        if (end_degree>=ma+1) {
            const double factor=sqrt(2.0*ma+3.0);
            AngularScalar p_previous=p,d_previous=d;
            AngularScalar p_current=factor*cosine*p_previous;
            AngularScalar d_current=factor*(-sine*p_previous+cosine*d_previous);
            const int n_current=ma+1;
            if (n_current>=start_degree) {
                const int index=first+n_current-start_degree;
                accumulate_sparse_farfield_order(n_current,m,p_current,d_current,
                    sine,cosine,index,q1_real,q1_imag,q2_real,q2_imag,
                    modal_et,modal_ep);
            }
            for (int n=ma+2;n<=end_degree;++n) {
                const int index=first+n-start_degree;
                const double a=recurrence_a[index],b=recurrence_b[index];
                const AngularScalar p_next=a*cosine*p_current-b*p_previous;
                const AngularScalar d_next=a*(-sine*p_current+cosine*d_current)
                    -b*d_previous;
                p_previous=p_current; d_previous=d_current;
                p_current=p_next; d_current=d_next;
                accumulate_sparse_farfield_order(n,m,p_current,d_current,
                    sine,cosine,index,q1_real,q1_imag,q2_real,q2_imag,
                    modal_et,modal_ep);
            }
        }
        double phase_sine=0.0,phase_cosine=0.0;
        sincos(static_cast<double>(m)*phi[point],&phase_sine,&phase_cosine);
        const double2 phase=make_double2(phase_cosine,phase_sine);
        total_et=zadd(total_et,zmul(phase,modal_et));
        total_ep=zadd(total_ep,zmul(phase,modal_ep));
    }
    output_real[point]=total_et.x;
    output_imag[point]=total_et.y;
    output_real[count+point]=total_ep.x;
    output_imag[count+point]=total_ep.y;
}

__device__ inline void accumulate_sparse_order(
    int n,int m,double pn,double dn,double sine,double cosine,double kr,
    int point,int radial_stride,int coefficient_index,
    const double* q1_real,const double* q1_imag,
    const double* q2_real,const double* q2_imag,
    const double* r1_real,const double* r1_imag,
    const double* r2_real,const double* r2_imag,
    double2& er,double2& et,double2& ep,
    double2& hr,double2& ht,double2& hp) {

    const size_t r1index=static_cast<size_t>(point)*radial_stride+n;
    const size_t r2index=static_cast<size_t>(point)*(radial_stride-2)+(n-1);
    const double2 q1=make_double2(q1_real[coefficient_index],q1_imag[coefficient_index]);
    const double2 q2=make_double2(q2_real[coefficient_index],q2_imag[coefficient_index]);
    const double2 r1=make_double2(r1_real[r1index],r1_imag[r1index]);
    const double2 r2=make_double2(r2_real[r2index],r2_imag[r2index]);
    const double v=static_cast<double>(m)*polar_p_over_sine(
        abs(m),sine,cosine,pn,dn);
    const double2 iv=make_double2(0.0,v);
    const double2 beta_r1=zscale((n*(n+1.0))/kr,r1);

    // q1/q2 already contain the Hansen power-normalization alpha_nm.
    const double2 r1q1=zmul(r1,q1),r1q2=zmul(r1,q2);
    const double2 r2q1=zmul(r2,q1),r2q2=zmul(r2,q2);
    const double2 br1q1=zmul(beta_r1,q1),br1q2=zmul(beta_r1,q2);
    er=zadd(er,zscale(pn,br1q2));
    et=zadd(et,zadd(zmul(iv,r1q1),zscale(dn,r2q2)));
    ep=zadd(ep,zadd(zscale(-dn,r1q1),zmul(iv,r2q2)));
    hr=zadd(hr,zscale(pn,br1q1));
    ht=zadd(ht,zadd(zmul(iv,r1q2),zscale(dn,r2q1)));
    hp=zadd(hp,zadd(zscale(-dn,r1q2),zmul(iv,r2q1)));
}

__global__ void evaluate_sparse_m_kernel(
    int N,int count,int active_m_count,const int* m_values,const int* offsets,
    const double* q1_real,const double* q1_imag,
    const double* q2_real,const double* q2_imag,
    const double* recurrence_a,const double* recurrence_b,
    const double* radius,const double* theta,const double* phi,double k,
    const double* r1_real,const double* r1_imag,
    const double* r2_real,const double* r2_imag,const double* status,
    double* output_real,double* output_imag) {

    const int point=blockIdx.x*blockDim.x+threadIdx.x;
    if (point>=count) return;
    if (status[point]!=0.0) {
        for (int component=0;component<6;++component) {
            const size_t output=static_cast<size_t>(component)*count+point;
            output_real[output]=0.0;
            output_imag[output]=0.0;
        }
        return;
    }

    const double sine=sin(theta[point]),cosine=cos(theta[point]);
    const double kr=k*radius[point];
    double2 total[6];
    for (int component=0;component<6;++component)
        total[component]=make_double2(0.0,0.0);

    for (int active=0;active<active_m_count;++active) {
        const int m=m_values[active],ma=abs(m);
        const int first=offsets[active],last=offsets[active+1];
        if (last<=first) continue;
        const int start_degree=(ma>0)?ma:1;
        const int end_degree=start_degree+(last-first)-1;

        AngularScalar p=rsqrt(2.0),d=0.0;
        for (int mm=1;mm<=ma;++mm) {
            const double factor=sqrt((2.0*mm+1.0)/(2.0*mm));
            const AngularScalar next_p=factor*sine*p;
            const AngularScalar next_d=factor*(cosine*p+sine*d);
            p=next_p; d=next_d;
        }

        double2 modal[6];
        for (int component=0;component<6;++component)
            modal[component]=make_double2(0.0,0.0);

        if (ma>0) {
            accumulate_sparse_order(ma,m,p,d,sine,cosine,kr,point,N+2,first,
                q1_real,q1_imag,q2_real,q2_imag,r1_real,r1_imag,r2_real,r2_imag,
                modal[0],modal[1],modal[2],modal[3],modal[4],modal[5]);
        }

        if (end_degree>=ma+1) {
            const double factor=sqrt(2.0*ma+3.0);
            AngularScalar p_previous=p,d_previous=d;
            AngularScalar p_current=factor*cosine*p_previous;
            AngularScalar d_current=factor*(-sine*p_previous+cosine*d_previous);
            const int n_current=ma+1;
            if (n_current>=start_degree) {
                const int index=first+n_current-start_degree;
                accumulate_sparse_order(n_current,m,p_current,d_current,sine,
                    cosine,kr,point,N+2,index,q1_real,q1_imag,q2_real,q2_imag,
                    r1_real,r1_imag,r2_real,r2_imag,
                    modal[0],modal[1],modal[2],modal[3],modal[4],modal[5]);
            }
            for (int n=ma+2;n<=end_degree;++n) {
                const int index=first+n-start_degree;
                const double a=recurrence_a[index],b=recurrence_b[index];
                const AngularScalar p_next=a*cosine*p_current-b*p_previous;
                const AngularScalar d_next=a*(-sine*p_current+cosine*d_current)
                    -b*d_previous;
                p_previous=p_current; d_previous=d_current;
                p_current=p_next; d_current=d_next;
                if (n>=start_degree)
                    accumulate_sparse_order(n,m,p_current,d_current,sine,
                        cosine,kr,point,N+2,index,q1_real,q1_imag,q2_real,q2_imag,
                        r1_real,r1_imag,r2_real,r2_imag,
                        modal[0],modal[1],modal[2],modal[3],modal[4],modal[5]);
            }
        }

        double phase_sine=0.0,phase_cosine=0.0;
        sincos(static_cast<double>(m)*phi[point],&phase_sine,&phase_cosine);
        const double2 phase=make_double2(phase_cosine,phase_sine);
        for (int component=0;component<6;++component)
            total[component]=zadd(total[component],zmul(phase,modal[component]));
    }

    for (int component=0;component<6;++component) {
        const size_t output=static_cast<size_t>(component)*count+point;
        output_real[output]=total[component].x;
        output_imag[output]=total[component].y;
    }
}

SWE_EXPORT int swe_cuda_sparse_m_prepare(
    int N,int active_m_count,const int* m_values,const int* offsets,
    const double* q1_real,const double* q1_imag,
    const double* q2_real,const double* q2_imag,
    const double* recurrence_a,const double* recurrence_b,
    double* upload_ms,char* error_text,int error_capacity) {

    if (N<1 || active_m_count<1 || !m_values || !offsets || offsets[0]!=0) {
        set_error(error_text,error_capacity,"Invalid sparse-m coefficient data.");
        return -30;
    }
    const int value_count=offsets[active_m_count];
    if (value_count<1 || !q1_real || !q1_imag || !q2_real || !q2_imag
            || !recurrence_a || !recurrence_b) {
        set_error(error_text,error_capacity,"Sparse-m coefficient arrays are empty.");
        return -31;
    }
    cudaEvent_t start,finish;
    cudaEventCreate(&start); cudaEventCreate(&finish); cudaEventRecord(start);
    cudaError_t status=sparse_m_values.ensure(active_m_count);
    if (status==cudaSuccess) status=sparse_offsets.ensure(active_m_count+1);
    if (status==cudaSuccess) status=sparse_q1_real.ensure(value_count);
    if (status==cudaSuccess) status=sparse_q1_imag.ensure(value_count);
    if (status==cudaSuccess) status=sparse_q2_real.ensure(value_count);
    if (status==cudaSuccess) status=sparse_q2_imag.ensure(value_count);
    if (status==cudaSuccess) status=sparse_recurrence_a.ensure(value_count);
    if (status==cudaSuccess) status=sparse_recurrence_b.ensure(value_count);
    if (status==cudaSuccess) status=cudaMemcpy(sparse_m_values.pointer,m_values,
        sizeof(int)*active_m_count,cudaMemcpyHostToDevice);
    if (status==cudaSuccess) status=cudaMemcpy(sparse_offsets.pointer,offsets,
        sizeof(int)*(active_m_count+1),cudaMemcpyHostToDevice);
    if (status==cudaSuccess) status=cudaMemcpy(sparse_q1_real.pointer,q1_real,
        sizeof(double)*value_count,cudaMemcpyHostToDevice);
    if (status==cudaSuccess) status=cudaMemcpy(sparse_q1_imag.pointer,q1_imag,
        sizeof(double)*value_count,cudaMemcpyHostToDevice);
    if (status==cudaSuccess) status=cudaMemcpy(sparse_q2_real.pointer,q2_real,
        sizeof(double)*value_count,cudaMemcpyHostToDevice);
    if (status==cudaSuccess) status=cudaMemcpy(sparse_q2_imag.pointer,q2_imag,
        sizeof(double)*value_count,cudaMemcpyHostToDevice);
    if (status==cudaSuccess) status=cudaMemcpy(sparse_recurrence_a.pointer,recurrence_a,
        sizeof(double)*value_count,cudaMemcpyHostToDevice);
    if (status==cudaSuccess) status=cudaMemcpy(sparse_recurrence_b.pointer,recurrence_b,
        sizeof(double)*value_count,cudaMemcpyHostToDevice);
    cudaEventRecord(finish); cudaEventSynchronize(finish);
    if (status!=cudaSuccess) {
        sparse_prepared_N=-1;
        set_error(error_text,error_capacity,cudaGetErrorString(status));
        cudaEventDestroy(start); cudaEventDestroy(finish);
        return -1;
    }
    sparse_prepared_N=N;
    sparse_active_m_count=active_m_count;
    sparse_value_count=value_count;
    if (upload_ms) {
        float measured=0.0f;
        cudaEventElapsedTime(&measured,start,finish);
        *upload_ms=measured;
    }
    cudaEventDestroy(start); cudaEventDestroy(finish);
    return 0;
}

SWE_EXPORT int swe_cuda_sparse_m_evaluate_prepared(
    int N,int point_count,const double* radius,const double* theta,
    const double* phi,double k,double* output_real,double* output_imag,
    double* point_status,double* timings_ms,char* error_text,int error_capacity) {

    if (sparse_prepared_N!=N || sparse_active_m_count<1 || sparse_value_count<1) {
        set_error(error_text,error_capacity,"Sparse-m data are not prepared.");
        return -32;
    }
    size_t free_bytes=0,total_bytes=0;
    cudaError_t memory_status=cudaMemGetInfo(&free_bytes,&total_bytes);
    if (memory_status!=cudaSuccess) {
        set_error(error_text,error_capacity,cudaGetErrorString(memory_status));
        return -1;
    }
    const size_t bytes_per_point=sizeof(double)*static_cast<size_t>(4*N+20);
    size_t budget=free_bytes/2;
    const size_t maximum_budget=2ull*1024ull*1024ull*1024ull;
    const size_t minimum_budget=128ull*1024ull*1024ull;
    if (budget>maximum_budget) budget=maximum_budget;
    if (budget<minimum_budget) budget=minimum_budget;
    size_t chunk_capacity=budget/bytes_per_point;
    if (chunk_capacity<256) chunk_capacity=256;
    if (chunk_capacity>50000) chunk_capacity=50000;
    if (chunk_capacity>static_cast<size_t>(point_count)) chunk_capacity=point_count;
    const int chunk_limit=static_cast<int>(chunk_capacity);

    cudaEvent_t start,after_copy,after_kernel,after_output;
    cudaEventCreate(&start); cudaEventCreate(&after_copy);
    cudaEventCreate(&after_kernel); cudaEventCreate(&after_output);
    int result=0;
    float copy_in_total=0.0f,kernel_total=0.0f,copy_out_total=0.0f;
#define SPARSE_CHECK(call) do { cudaError_t s=(call); if(s!=cudaSuccess) { \
    set_error(error_text,error_capacity,cudaGetErrorString(s)); result=-1; goto cleanup; } } while(0)
    for (int offset=0;offset<point_count;offset+=chunk_limit) {
        const int count=(offset+chunk_limit<point_count)?chunk_limit:point_count-offset;
        const size_t r1_count=static_cast<size_t>(count)*(N+2);
        const size_t r2_count=static_cast<size_t>(count)*N;
        const size_t output_count=static_cast<size_t>(6)*count;
        SPARSE_CHECK(device_cache.point_radius.ensure(count));
        SPARSE_CHECK(device_cache.point_theta.ensure(count));
        SPARSE_CHECK(device_cache.point_phi.ensure(count));
        SPARSE_CHECK(device_cache.point_r1r.ensure(r1_count));
        SPARSE_CHECK(device_cache.point_r1i.ensure(r1_count));
        SPARSE_CHECK(device_cache.point_r2r.ensure(r2_count));
        SPARSE_CHECK(device_cache.point_r2i.ensure(r2_count));
        SPARSE_CHECK(device_cache.point_status.ensure(count));
        SPARSE_CHECK(device_cache.point_out_real.ensure(output_count));
        SPARSE_CHECK(device_cache.point_out_imag.ensure(output_count));
        cudaEventRecord(start);
        SPARSE_CHECK(cudaMemcpy(device_cache.point_radius.pointer,radius+offset,
            sizeof(double)*count,cudaMemcpyHostToDevice));
        SPARSE_CHECK(cudaMemcpy(device_cache.point_theta.pointer,theta+offset,
            sizeof(double)*count,cudaMemcpyHostToDevice));
        SPARSE_CHECK(cudaMemcpy(device_cache.point_phi.pointer,phi+offset,
            sizeof(double)*count,cudaMemcpyHostToDevice));
        cudaEventRecord(after_copy);
        const int threads=128,blocks=(count+threads-1)/threads;
        point_radial_kernel<<<blocks,threads>>>(N,count,device_cache.point_radius.pointer,k,SWE_PREPARED_NEARFIELD
            device_cache.point_r1r.pointer,device_cache.point_r1i.pointer,
            device_cache.point_r2r.pointer,device_cache.point_r2i.pointer,
            device_cache.point_status.pointer);
        evaluate_sparse_m_kernel<<<blocks,threads>>>(N,count,sparse_active_m_count,
            sparse_m_values.pointer,sparse_offsets.pointer,
            sparse_q1_real.pointer,sparse_q1_imag.pointer,
            sparse_q2_real.pointer,sparse_q2_imag.pointer,
            sparse_recurrence_a.pointer,sparse_recurrence_b.pointer,
            device_cache.point_radius.pointer,device_cache.point_theta.pointer,
            device_cache.point_phi.pointer,k,device_cache.point_r1r.pointer,
            device_cache.point_r1i.pointer,device_cache.point_r2r.pointer,
            device_cache.point_r2i.pointer,device_cache.point_status.pointer,
            device_cache.point_out_real.pointer,device_cache.point_out_imag.pointer);
        SPARSE_CHECK(cudaGetLastError());
        SPARSE_CHECK(cudaDeviceSynchronize());
        cudaEventRecord(after_kernel);
        for (int component=0;component<6;++component) {
            SPARSE_CHECK(cudaMemcpy(
                output_real+static_cast<size_t>(component)*point_count+offset,
                device_cache.point_out_real.pointer+static_cast<size_t>(component)*count,
                sizeof(double)*count,cudaMemcpyDeviceToHost));
            SPARSE_CHECK(cudaMemcpy(
                output_imag+static_cast<size_t>(component)*point_count+offset,
                device_cache.point_out_imag.pointer+static_cast<size_t>(component)*count,
                sizeof(double)*count,cudaMemcpyDeviceToHost));
        }
        SPARSE_CHECK(cudaMemcpy(point_status+offset,device_cache.point_status.pointer,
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
        timings_ms[3]=static_cast<double>(chunk_limit);
    }
cleanup:
    cudaEventDestroy(start); cudaEventDestroy(after_copy);
    cudaEventDestroy(after_kernel); cudaEventDestroy(after_output);
    return result;
#undef SPARSE_CHECK
}

SWE_EXPORT int swe_cuda_sparse_m_farfield_prepared(
    int N,int point_count,const double* theta,const double* phi,
    double* output_real,double* output_imag,double* timings_ms,
    char* error_text,int error_capacity) {

    if (sparse_prepared_N!=N || sparse_active_m_count<1 || sparse_value_count<1) {
        set_error(error_text,error_capacity,"Sparse-m data are not prepared.");
        return -32;
    }
    size_t free_bytes=0,total_bytes=0;
    cudaError_t memory_status=cudaMemGetInfo(&free_bytes,&total_bytes);
    if (memory_status!=cudaSuccess) {
        set_error(error_text,error_capacity,cudaGetErrorString(memory_status));
        return -1;
    }
    const size_t bytes_per_point=6*sizeof(double);
    size_t chunk_capacity=(free_bytes/3)/bytes_per_point;
    if (chunk_capacity<1024) chunk_capacity=1024;
    if (chunk_capacity>2000000) chunk_capacity=2000000;
    if (chunk_capacity>static_cast<size_t>(point_count)) chunk_capacity=point_count;
    const int chunk_limit=static_cast<int>(chunk_capacity);

    cudaEvent_t start,after_copy,after_kernel,after_output;
    cudaEventCreate(&start); cudaEventCreate(&after_copy);
    cudaEventCreate(&after_kernel); cudaEventCreate(&after_output);
    int result=0;
    float copy_in_total=0.0f,kernel_total=0.0f,copy_out_total=0.0f;
#define SPARSE_FF_CHECK(call) do { cudaError_t s=(call); if(s!=cudaSuccess) { \
    set_error(error_text,error_capacity,cudaGetErrorString(s)); result=-1; goto cleanup_ff; } } while(0)
    for (int offset=0;offset<point_count;offset+=chunk_limit) {
        const int count=(offset+chunk_limit<point_count)?chunk_limit:point_count-offset;
        const size_t output_count=static_cast<size_t>(2)*count;
        SPARSE_FF_CHECK(device_cache.point_theta.ensure(count));
        SPARSE_FF_CHECK(device_cache.point_phi.ensure(count));
        SPARSE_FF_CHECK(device_cache.point_out_real.ensure(output_count));
        SPARSE_FF_CHECK(device_cache.point_out_imag.ensure(output_count));
        cudaEventRecord(start);
        SPARSE_FF_CHECK(cudaMemcpy(device_cache.point_theta.pointer,theta+offset,
            sizeof(double)*count,cudaMemcpyHostToDevice));
        SPARSE_FF_CHECK(cudaMemcpy(device_cache.point_phi.pointer,phi+offset,
            sizeof(double)*count,cudaMemcpyHostToDevice));
        cudaEventRecord(after_copy);
        const int threads=128,blocks=(count+threads-1)/threads;
        evaluate_sparse_m_farfield_kernel<<<blocks,threads>>>(N,count,
            sparse_active_m_count,sparse_m_values.pointer,sparse_offsets.pointer,
            sparse_q1_real.pointer,sparse_q1_imag.pointer,
            sparse_q2_real.pointer,sparse_q2_imag.pointer,
            sparse_recurrence_a.pointer,sparse_recurrence_b.pointer,
            device_cache.point_theta.pointer,device_cache.point_phi.pointer,
            device_cache.point_out_real.pointer,device_cache.point_out_imag.pointer);
        SPARSE_FF_CHECK(cudaGetLastError());
        SPARSE_FF_CHECK(cudaDeviceSynchronize());
        cudaEventRecord(after_kernel);
        for (int component=0;component<2;++component) {
            SPARSE_FF_CHECK(cudaMemcpy(
                output_real+static_cast<size_t>(component)*point_count+offset,
                device_cache.point_out_real.pointer+static_cast<size_t>(component)*count,
                sizeof(double)*count,cudaMemcpyDeviceToHost));
            SPARSE_FF_CHECK(cudaMemcpy(
                output_imag+static_cast<size_t>(component)*point_count+offset,
                device_cache.point_out_imag.pointer+static_cast<size_t>(component)*count,
                sizeof(double)*count,cudaMemcpyDeviceToHost));
        }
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
        timings_ms[3]=static_cast<double>(chunk_limit);
    }
cleanup_ff:
    cudaEventDestroy(start); cudaEventDestroy(after_copy);
    cudaEventDestroy(after_kernel); cudaEventDestroy(after_output);
    return result;
#undef SPARSE_FF_CHECK
}
