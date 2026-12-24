// Optimized exact-FP64 boundary-seeded Hansen backend.
// The included V1 implementation supplies the validated scaled boundary
// recurrence and independent storage.  V2 changes the GPU data flow:
// n is fastest for coalesced warp loads, phases are cached once per point,
// radial values are held across the complete m loop, and an optional
// two-point block shares all modal/factor loads.
#include "swe_cuda_horizontal_band_backend.cu"

static DeviceBuffer optimized_phase_real,optimized_phase_imag;

__device__ inline bool optimized_leave_scaled_representation(
    double& first,double& second,int& exponent) {
    int first_power=0,second_power=0;
    const double first_abs=fabs(first),second_abs=fabs(second);
    if (first_abs>0.0) frexp(first_abs,&first_power);
    if (second_abs>0.0) frexp(second_abs,&second_power);
    int minimum_power=0,maximum_power=0;
    if (first_abs==0.0) minimum_power=maximum_power=second_power;
    else if (second_abs==0.0) minimum_power=maximum_power=first_power;
    else {
        minimum_power=(first_power<second_power)?first_power:second_power;
        maximum_power=(first_power>second_power)?first_power:second_power;
    }
    if (exponent+minimum_power<=-800 || exponent+maximum_power>=800)
        return false;
    first=scalbn(first,exponent);
    second=scalbn(second,exponent);
    exponent=0;
    return true;
}

__global__ void prepare_optimized_phase_kernel(
    int maximum_m,int count,const double* phi,double* phase_real,
    double* phase_imag) {
    const int point=blockIdx.x*blockDim.x+threadIdx.x;
    if (point>=count) return;
    const int stride=maximum_m+1;
    const size_t base=static_cast<size_t>(point)*stride;
    double step_sine=0.0,step_cosine=1.0;
    sincos(phi[point],&step_sine,&step_cosine);
    double2 phase=make_double2(1.0,0.0);
    const double2 step=make_double2(step_cosine,step_sine);
    phase_real[base]=1.0; phase_imag[base]=0.0;
    for (int m=1;m<=maximum_m;++m) {
        phase=zmul(phase,step);
        if ((m&31)==0) {
            const double magnitude=hypot(phase.x,phase.y);
            if (magnitude>0.0) phase=zscale(1.0/magnitude,phase);
        }
        phase_real[base+m]=phase.x;
        phase_imag[base+m]=phase.y;
    }
}

template<int points_per_block>
__device__ inline double optimized_group_load(
    const double* values,size_t index,int point_lane,int lane) {
    double value=(points_per_block==1 || point_lane==0)?values[index]:0.0;
    if (points_per_block==2) {
        const int warp_lane=lane&31;
        const unsigned mask=3u<<((warp_lane/2)*2);
        value=__shfl_sync(mask,value,0,2);
    }
    return value;
}

template<int points_per_block>
__device__ inline void accumulate_optimized_pair(
    int absolute_m,double pn,double dn,double inverse_sine,double beta,
    double2 r1,double2 r2,size_t coefficient_index,double2 positive_phase,
    int point_lane,int lane,
    const double* q1_positive_real,const double* q1_positive_imag,
    const double* q2_positive_real,const double* q2_positive_imag,
    const double* q1_negative_real,const double* q1_negative_imag,
    const double* q2_negative_real,const double* q2_negative_imag,
    double2& er,double2& et,double2& ep,
    double2& hr,double2& ht,double2& hp) {

    const double2 negative_phase=make_double2(positive_phase.x,-positive_phase.y);
    const double2 q1p=make_double2(
        optimized_group_load<points_per_block>(q1_positive_real,
            coefficient_index,point_lane,lane),
        optimized_group_load<points_per_block>(q1_positive_imag,
            coefficient_index,point_lane,lane));
    const double2 q2p=make_double2(
        optimized_group_load<points_per_block>(q2_positive_real,
            coefficient_index,point_lane,lane),
        optimized_group_load<points_per_block>(q2_positive_imag,
            coefficient_index,point_lane,lane));
    const double2 q1_positive=zmul(positive_phase,q1p);
    const double2 q2_positive=zmul(positive_phase,q2p);
    double2 q1_sum=q1_positive,q2_sum=q2_positive;
    double2 q1_difference=q1_positive,q2_difference=q2_positive;
    if (absolute_m>0) {
        const double2 q1n=make_double2(
            optimized_group_load<points_per_block>(q1_negative_real,
                coefficient_index,point_lane,lane),
            optimized_group_load<points_per_block>(q1_negative_imag,
                coefficient_index,point_lane,lane));
        const double2 q2n=make_double2(
            optimized_group_load<points_per_block>(q2_negative_real,
                coefficient_index,point_lane,lane),
            optimized_group_load<points_per_block>(q2_negative_imag,
                coefficient_index,point_lane,lane));
        const double2 q1_negative=zmul(negative_phase,q1n);
        const double2 q2_negative=zmul(negative_phase,q2n);
        q1_sum=zadd(q1_positive,q1_negative);
        q2_sum=zadd(q2_positive,q2_negative);
        q1_difference=make_double2(q1_positive.x-q1_negative.x,
            q1_positive.y-q1_negative.y);
        q2_difference=make_double2(q2_positive.x-q2_negative.x,
            q2_positive.y-q2_negative.y);
    }

    const double2 iv=make_double2(0.0,absolute_m*pn*inverse_sine);
    const double2 r1q1sum=zmul(r1,q1_sum),r1q2sum=zmul(r1,q2_sum);
    const double2 r2q1sum=zmul(r2,q1_sum),r2q2sum=zmul(r2,q2_sum);
    const double2 r1q1diff=zmul(r1,q1_difference);
    const double2 r1q2diff=zmul(r1,q2_difference);
    const double2 r2q1diff=zmul(r2,q1_difference);
    const double2 r2q2diff=zmul(r2,q2_difference);
    const double2 br1q1sum=zscale(beta,r1q1sum);
    const double2 br1q2sum=zscale(beta,r1q2sum);

    er=zadd(er,zscale(pn,br1q2sum));
    et=zadd(et,zadd(zmul(iv,r1q1diff),zscale(dn,r2q2sum)));
    ep=zadd(ep,zadd(zscale(-dn,r1q1sum),zmul(iv,r2q2diff)));
    hr=zadd(hr,zscale(pn,br1q1sum));
    ht=zadd(ht,zadd(zmul(iv,r1q2diff),zscale(dn,r2q1sum)));
    hp=zadd(hp,zadd(zscale(-dn,r1q2sum),zmul(iv,r2q1diff)));
}

template<int points_per_block>
__global__ void evaluate_horizontal_band_optimized_kernel(
    int N,int maximum_m,int count,
    const double* q1_positive_real,const double* q1_positive_imag,
    const double* q2_positive_real,const double* q2_positive_imag,
    const double* q1_negative_real,const double* q1_negative_imag,
    const double* q2_negative_real,const double* q2_negative_imag,
    const double* log2_diagonal,const double* recurrence_c,
    const double* recurrence_d,const double* derivative_b,
    const double* boundary_m,const int* boundary_m_exponent,
    const double* boundary_upper,const int* boundary_upper_exponent,
    const double* phase_real,const double* phase_imag,
    const double* radius,const double* theta,double k,
    const double* r1_real,const double* r1_imag,
    const double* r2_real,const double* r2_imag,const double* status,
    double* output_real,double* output_imag) {

    const int lane=threadIdx.x;
    const int point_lane=lane%points_per_block;
    const int degree_lane=lane/points_per_block;
    const int degrees_per_point=blockDim.x/points_per_block;
    const int requested_point=blockIdx.x*points_per_block+point_lane;
    const bool point_exists=requested_point<count;
    const int point=point_exists?requested_point:(count-1);
    const bool point_valid=point_exists && status[point]==0.0;
    const double sine=sin(theta[point]),cosine=cos(theta[point]);
    const double inverse_sine=1.0/sine,cotangent=cosine*inverse_sine;
    const double log2_sine=log2(fabs(sine));
    const double inverse_kr=1.0/(k*radius[point]);
    const int boundary_stride=N+1,phase_stride=maximum_m+1;
    double2 total[6];
    for (int component=0;component<6;++component)
        total[component]=make_double2(0.0,0.0);

    for (int n=degree_lane+1;n<=N;n+=degrees_per_point) {
        const size_t degree_index=static_cast<size_t>(n-1);
        const size_t r1index=static_cast<size_t>(point)*(N+2)+n;
        const size_t r2index=static_cast<size_t>(point)*N+(n-1);
        const double2 r1=make_double2(r1_real[r1index],r1_imag[r1index]);
        const double2 r2=make_double2(r2_real[r2index],r2_imag[r2index]);
        const double beta=(n*(n+1.0))*inverse_kr;
        const int first_m=(n<maximum_m)?n:maximum_m;
        int exponent=0;
        double p_at_m=0.0,p_below=0.0;

        if (n<=maximum_m) {
            const double diagonal_power=log2_diagonal[n]+n*log2_sine;
            exponent=static_cast<int>(floor(diagonal_power));
            p_at_m=exp2(diagonal_power-exponent);
            const size_t index=static_cast<size_t>(n)*N+degree_index;
            const double lower=optimized_group_load<points_per_block>(
                derivative_b,index,point_lane,lane);
            p_below=lower*cotangent*p_at_m;
            normalize_band_pair(p_at_m,p_below,exponent);
        } else if (maximum_m==0) {
            const size_t boundary_index=static_cast<size_t>(point)*boundary_stride+n;
            const int exponent0=boundary_m_exponent[boundary_index];
            const int exponent1=boundary_upper_exponent[boundary_index];
            exponent=(exponent0>exponent1)?exponent0:exponent1;
            const double p0=scalbn(boundary_m[boundary_index],exponent0-exponent);
            const double p1=scalbn(boundary_upper[boundary_index],exponent1-exponent);
            const double pn=scalbn(p0,exponent);
            const double lower=optimized_group_load<points_per_block>(
                derivative_b,degree_index,point_lane,lane);
            const double dn=scalbn(-lower*p1,exponent);
            accumulate_optimized_pair<points_per_block>(0,pn,dn,inverse_sine,
                beta,r1,r2,degree_index,make_double2(1.0,0.0),point_lane,lane,
                q1_positive_real,q1_positive_imag,q2_positive_real,q2_positive_imag,
                q1_negative_real,q1_negative_imag,q2_negative_real,q2_negative_imag,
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
            const size_t index=static_cast<size_t>(maximum_m)*N+degree_index;
            const double c=optimized_group_load<points_per_block>(
                recurrence_c,index,point_lane,lane);
            const double d=optimized_group_load<points_per_block>(
                recurrence_d,index,point_lane,lane);
            p_below=c*cotangent*p_at_m-d*p_above;
            normalize_band_pair(p_at_m,p_below,exponent);
        }

        bool scaled_representation=true;
        if (optimized_leave_scaled_representation(p_at_m,p_below,exponent))
            scaled_representation=false;

        for (int m=first_m;m>=1;--m) {
            const size_t factor_index=static_cast<size_t>(m)*N+degree_index;
            const double lower=optimized_group_load<points_per_block>(
                derivative_b,factor_index,point_lane,lane);
            const double derivative=lower*p_below-m*cotangent*p_at_m;
            const double pn=scaled_representation
                ? scalbn(p_at_m,exponent) : p_at_m;
            const double dn=scaled_representation
                ? scalbn(derivative,exponent) : derivative;
            const size_t phase_index=static_cast<size_t>(point)*phase_stride+m;
            const double2 phase=make_double2(
                phase_real[phase_index],phase_imag[phase_index]);
            accumulate_optimized_pair<points_per_block>(m,pn,dn,inverse_sine,
                beta,r1,r2,factor_index,phase,point_lane,lane,
                q1_positive_real,q1_positive_imag,q2_positive_real,q2_positive_imag,
                q1_negative_real,q1_negative_imag,q2_negative_real,q2_negative_imag,
                total[0],total[1],total[2],total[3],total[4],total[5]);
            if (m==1) break;
            const int next_m=m-1;
            const size_t next_index=static_cast<size_t>(next_m)*N+degree_index;
            const double c=optimized_group_load<points_per_block>(
                recurrence_c,next_index,point_lane,lane);
            const double d=optimized_group_load<points_per_block>(
                recurrence_d,next_index,point_lane,lane);
            const double p_next=c*cotangent*p_below-d*p_at_m;
            p_at_m=p_below; p_below=p_next;
            if (scaled_representation) {
                normalize_band_pair(p_at_m,p_below,exponent);
                if (optimized_leave_scaled_representation(
                        p_at_m,p_below,exponent))
                    scaled_representation=false;
            }
        }

        const double p0=scaled_representation?scalbn(p_below,exponent):p_below;
        const double lower0=optimized_group_load<points_per_block>(
            derivative_b,degree_index,point_lane,lane);
        const double d0=-lower0*(scaled_representation
            ? scalbn(p_at_m,exponent) : p_at_m);
        accumulate_optimized_pair<points_per_block>(0,p0,d0,inverse_sine,beta,
            r1,r2,degree_index,make_double2(1.0,0.0),point_lane,lane,
            q1_positive_real,q1_positive_imag,q2_positive_real,q2_positive_imag,
            q1_negative_real,q1_negative_imag,q2_negative_real,q2_negative_imag,
            total[0],total[1],total[2],total[3],total[4],total[5]);
    }

    extern __shared__ double shared_values[];
    for (int component=0;component<6;++component) {
        shared_values[(2*component)*blockDim.x+lane]=total[component].x;
        shared_values[(2*component+1)*blockDim.x+lane]=total[component].y;
    }
    __syncthreads();
    for (int offset=degrees_per_point/2;offset>0;offset/=2) {
        if (degree_lane<offset) for (int value=0;value<12;++value)
            shared_values[value*blockDim.x+lane]+=
                shared_values[value*blockDim.x+lane+offset*points_per_block];
        __syncthreads();
    }
    if (degree_lane==0 && point_exists) for (int component=0;component<6;++component) {
        const size_t output=static_cast<size_t>(component)*count+requested_point;
        output_real[output]=point_valid?shared_values[(2*component)*blockDim.x+lane]:0.0;
        output_imag[output]=point_valid?shared_values[(2*component+1)*blockDim.x+lane]:0.0;
    }
}

SWE_EXPORT int swe_cuda_horizontal_band_optimized_prepare(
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
    return swe_cuda_horizontal_band_prepare(N,maximum_m,
        q1_positive_real,q1_positive_imag,q2_positive_real,q2_positive_imag,
        q1_negative_real,q1_negative_imag,q2_negative_real,q2_negative_imag,
        log2_diagonal,recurrence_c,recurrence_d,derivative_b,
        vertical_a_m,vertical_b_m,vertical_a_upper,vertical_b_upper,
        upload_ms,error_text,error_capacity);
}

SWE_EXPORT int swe_cuda_horizontal_band_optimized_evaluate_prepared(
    int N,int point_count,const double* radius,const double* theta,
    const double* phi,double k,int points_per_block,
    double* output_real,double* output_imag,double* point_status,
    double* timings_ms,char* error_text,int error_capacity) {

    if (band_prepared_N!=N || band_maximum_m<0) {
        set_error(error_text,error_capacity,"Optimized horizontal-band data are not prepared.");
        return -61;
    }
    if (points_per_block!=1 && points_per_block!=2) {
        set_error(error_text,error_capacity,"points_per_block must be one or two.");
        return -62;
    }
    size_t free_bytes=0,total_bytes=0;
    cudaError_t memory_status=cudaMemGetInfo(&free_bytes,&total_bytes);
    if (memory_status!=cudaSuccess) {
        set_error(error_text,error_capacity,cudaGetErrorString(memory_status));
        return -1;
    }
    const size_t bytes_per_point=sizeof(double)*static_cast<size_t>(
        7*N+2*(band_maximum_m+1)+28);
    size_t budget=free_bytes/2;
    const size_t maximum_budget=2ull*1024ull*1024ull*1024ull;
    const size_t minimum_budget=128ull*1024ull*1024ull;
    if (budget>maximum_budget) budget=maximum_budget;
    if (budget<minimum_budget) budget=minimum_budget;
    size_t chunk_capacity=budget/bytes_per_point;
    if (chunk_capacity<128) chunk_capacity=128;
    if (chunk_capacity>20000) chunk_capacity=20000;
    if (chunk_capacity>static_cast<size_t>(point_count)) chunk_capacity=point_count;
    if (points_per_block==2 && chunk_capacity>1 && (chunk_capacity&1)) --chunk_capacity;
    const int chunk_limit=static_cast<int>(chunk_capacity);

    cudaEvent_t start,after_copy,after_radial,after_prepare,after_field,after_output;
    cudaEventCreate(&start); cudaEventCreate(&after_copy);
    cudaEventCreate(&after_radial); cudaEventCreate(&after_prepare);
    cudaEventCreate(&after_field); cudaEventCreate(&after_output);
    int result=0;
    float copy_in_total=0.0f,radial_total=0.0f,prepare_total=0.0f;
    float field_total=0.0f,copy_out_total=0.0f;
#define OPTIMIZED_CHECK(call) do { cudaError_t s=(call); if(s!=cudaSuccess) { \
    set_error(error_text,error_capacity,cudaGetErrorString(s)); result=-1; goto cleanup; } } while(0)
    for (int offset=0;offset<point_count;offset+=chunk_limit) {
        const int count=(offset+chunk_limit<point_count)?chunk_limit:point_count-offset;
        const size_t r1_count=static_cast<size_t>(count)*(N+2);
        const size_t r2_count=static_cast<size_t>(count)*N;
        const size_t boundary_count=static_cast<size_t>(count)*(N+1);
        const size_t phase_count=static_cast<size_t>(count)*(band_maximum_m+1);
        const size_t output_count=static_cast<size_t>(6)*count;
        OPTIMIZED_CHECK(device_cache.point_radius.ensure(count));
        OPTIMIZED_CHECK(device_cache.point_theta.ensure(count));
        OPTIMIZED_CHECK(device_cache.point_phi.ensure(count));
        OPTIMIZED_CHECK(device_cache.point_r1r.ensure(r1_count));
        OPTIMIZED_CHECK(device_cache.point_r1i.ensure(r1_count));
        OPTIMIZED_CHECK(device_cache.point_r2r.ensure(r2_count));
        OPTIMIZED_CHECK(device_cache.point_r2i.ensure(r2_count));
        OPTIMIZED_CHECK(device_cache.point_status.ensure(count));
        OPTIMIZED_CHECK(device_cache.point_out_real.ensure(output_count));
        OPTIMIZED_CHECK(device_cache.point_out_imag.ensure(output_count));
        OPTIMIZED_CHECK(optimized_phase_real.ensure(phase_count));
        OPTIMIZED_CHECK(optimized_phase_imag.ensure(phase_count));
        if (band_maximum_m<N) {
            OPTIMIZED_CHECK(band_boundary_m.ensure(boundary_count));
            OPTIMIZED_CHECK(band_boundary_upper.ensure(boundary_count));
            OPTIMIZED_CHECK(band_boundary_m_exponent.ensure(boundary_count));
            OPTIMIZED_CHECK(band_boundary_upper_exponent.ensure(boundary_count));
        }
        cudaEventRecord(start);
        OPTIMIZED_CHECK(cudaMemcpy(device_cache.point_radius.pointer,radius+offset,
            sizeof(double)*count,cudaMemcpyHostToDevice));
        OPTIMIZED_CHECK(cudaMemcpy(device_cache.point_theta.pointer,theta+offset,
            sizeof(double)*count,cudaMemcpyHostToDevice));
        OPTIMIZED_CHECK(cudaMemcpy(device_cache.point_phi.pointer,phi+offset,
            sizeof(double)*count,cudaMemcpyHostToDevice));
        cudaEventRecord(after_copy);
        const int point_threads=128,point_blocks=(count+point_threads-1)/point_threads;
        point_radial_kernel<<<point_blocks,point_threads>>>(N,count,
            device_cache.point_radius.pointer,k,SWE_PREPARED_NEARFIELD device_cache.point_r1r.pointer,
            device_cache.point_r1i.pointer,device_cache.point_r2r.pointer,
            device_cache.point_r2i.pointer,device_cache.point_status.pointer);
        OPTIMIZED_CHECK(cudaGetLastError());
        cudaEventRecord(after_radial);
        if (band_maximum_m<N) {
            prepare_band_boundaries_kernel<<<point_blocks,point_threads>>>(
                N,band_maximum_m,count,device_cache.point_theta.pointer,
                band_log2_diagonal.pointer,band_vertical_a_m.pointer,
                band_vertical_b_m.pointer,band_vertical_a_upper.pointer,
                band_vertical_b_upper.pointer,band_boundary_m.pointer,
                band_boundary_m_exponent.pointer,band_boundary_upper.pointer,
                band_boundary_upper_exponent.pointer);
            OPTIMIZED_CHECK(cudaGetLastError());
        }
        prepare_optimized_phase_kernel<<<point_blocks,point_threads>>>(
            band_maximum_m,count,device_cache.point_phi.pointer,
            optimized_phase_real.pointer,optimized_phase_imag.pointer);
        OPTIMIZED_CHECK(cudaGetLastError());
        cudaEventRecord(after_prepare);

        if (points_per_block==2) {
            const int threads=256,blocks=(count+1)/2;
            evaluate_horizontal_band_optimized_kernel<2><<<blocks,threads,
                sizeof(double)*12*threads>>>(N,band_maximum_m,count,
                band_q1_positive_real.pointer,band_q1_positive_imag.pointer,
                band_q2_positive_real.pointer,band_q2_positive_imag.pointer,
                band_q1_negative_real.pointer,band_q1_negative_imag.pointer,
                band_q2_negative_real.pointer,band_q2_negative_imag.pointer,
                band_log2_diagonal.pointer,band_recurrence_c.pointer,
                band_recurrence_d.pointer,band_derivative_b.pointer,
                band_boundary_m.pointer,band_boundary_m_exponent.pointer,
                band_boundary_upper.pointer,band_boundary_upper_exponent.pointer,
                optimized_phase_real.pointer,optimized_phase_imag.pointer,
                device_cache.point_radius.pointer,device_cache.point_theta.pointer,k,
                device_cache.point_r1r.pointer,device_cache.point_r1i.pointer,
                device_cache.point_r2r.pointer,device_cache.point_r2i.pointer,
                device_cache.point_status.pointer,device_cache.point_out_real.pointer,
                device_cache.point_out_imag.pointer);
        } else {
            const bool many_points=point_count>=2000 && band_maximum_m>N/8;
            const int threads=(N>512 && many_points)?256:128;
            evaluate_horizontal_band_optimized_kernel<1><<<count,threads,
                sizeof(double)*12*threads>>>(N,band_maximum_m,count,
                band_q1_positive_real.pointer,band_q1_positive_imag.pointer,
                band_q2_positive_real.pointer,band_q2_positive_imag.pointer,
                band_q1_negative_real.pointer,band_q1_negative_imag.pointer,
                band_q2_negative_real.pointer,band_q2_negative_imag.pointer,
                band_log2_diagonal.pointer,band_recurrence_c.pointer,
                band_recurrence_d.pointer,band_derivative_b.pointer,
                band_boundary_m.pointer,band_boundary_m_exponent.pointer,
                band_boundary_upper.pointer,band_boundary_upper_exponent.pointer,
                optimized_phase_real.pointer,optimized_phase_imag.pointer,
                device_cache.point_radius.pointer,device_cache.point_theta.pointer,k,
                device_cache.point_r1r.pointer,device_cache.point_r1i.pointer,
                device_cache.point_r2r.pointer,device_cache.point_r2i.pointer,
                device_cache.point_status.pointer,device_cache.point_out_real.pointer,
                device_cache.point_out_imag.pointer);
        }
        OPTIMIZED_CHECK(cudaGetLastError());
        cudaEventRecord(after_field);
        for (int component=0;component<6;++component) {
            OPTIMIZED_CHECK(cudaMemcpy(
                output_real+static_cast<size_t>(component)*point_count+offset,
                device_cache.point_out_real.pointer+static_cast<size_t>(component)*count,
                sizeof(double)*count,cudaMemcpyDeviceToHost));
            OPTIMIZED_CHECK(cudaMemcpy(
                output_imag+static_cast<size_t>(component)*point_count+offset,
                device_cache.point_out_imag.pointer+static_cast<size_t>(component)*count,
                sizeof(double)*count,cudaMemcpyDeviceToHost));
        }
        OPTIMIZED_CHECK(cudaMemcpy(point_status+offset,device_cache.point_status.pointer,
            sizeof(double)*count,cudaMemcpyDeviceToHost));
        cudaEventRecord(after_output); cudaEventSynchronize(after_output);
        float measured=0.0f;
        cudaEventElapsedTime(&measured,start,after_copy); copy_in_total+=measured;
        cudaEventElapsedTime(&measured,after_copy,after_radial); radial_total+=measured;
        cudaEventElapsedTime(&measured,after_radial,after_prepare); prepare_total+=measured;
        cudaEventElapsedTime(&measured,after_prepare,after_field); field_total+=measured;
        cudaEventElapsedTime(&measured,after_field,after_output); copy_out_total+=measured;
    }
    if (timings_ms) {
        timings_ms[0]=copy_in_total; timings_ms[1]=radial_total;
        timings_ms[2]=prepare_total; timings_ms[3]=field_total;
        timings_ms[4]=copy_out_total; timings_ms[5]=static_cast<double>(chunk_limit);
    }
cleanup:
    cudaEventDestroy(start); cudaEventDestroy(after_copy);
    cudaEventDestroy(after_radial); cudaEventDestroy(after_prepare);
    cudaEventDestroy(after_field); cudaEventDestroy(after_output);
    return result;
#undef OPTIMIZED_CHECK
}
