#include <cuda_runtime.h>
#include "../../+core/direct_transport_core.hpp"
#include <cstdio>
#ifdef _WIN32
#define DPT_EXPORT extern "C" __declspec(dllexport)
#else
#define DPT_EXPORT extern "C"
#endif
namespace {
#ifdef DPT_FARFIELD
constexpr int NP=9,NO=3;
#else
constexpr int NP=2,NO=1;
#endif
struct Problem {
    direct_transport::Input p[NP];
    direct_transport::Output o[NO];
    long long first,second;bool pattern;
};
template<class R>__global__ void solve_kernel(Problem problem) {
    long long index=static_cast<long long>(blockIdx.x)*blockDim.x+threadIdx.x;
#ifdef DPT_FARFIELD
    if(index<problem.second)direct_transport::farfield_row<R>(
        problem.p,problem.o,index,problem.first,problem.second,problem.pattern);
#else
    if(index<problem.first)direct_transport::combine_row<R>(
        problem.p,problem.o,index,problem.first,problem.second);
#endif
}
struct Buffer {
    double* p=nullptr;
    ~Buffer(){if(p)cudaFree(p);}
    cudaError_t allocate(std::size_t n){return cudaMalloc(reinterpret_cast<void**>(&p),n*sizeof(double));}
};
}
DPT_EXPORT int direct_transport_cuda_run(int code,const double* data,long long data_count,
    const double* meta,const double* sizes,double* r,double* i,double* re,double* ie,char* error,int capacity) {
    Buffer input,output;
    cudaError_t status=cudaSetDevice(0);
    Problem problem{};problem.first=static_cast<long long>(sizes[0]);problem.second=static_cast<long long>(sizes[1]);
#ifdef DPT_FARFIELD
    problem.pattern=sizes[2]!=0;long long rows=3*problem.second,targets=problem.second;
#else
    long long rows=problem.first,targets=problem.first;
#endif
    const long long one=rows*code*NO;
    if(status==cudaSuccess)status=input.allocate(static_cast<std::size_t>(data_count));
    if(status==cudaSuccess)status=output.allocate(static_cast<std::size_t>(4*one));
    if(status==cudaSuccess)status=cudaMemcpy(input.p,data,data_count*sizeof(double),cudaMemcpyHostToDevice);
    if(status!=cudaSuccess){std::snprintf(error,capacity,"CUDA allocation/upload: %s",cudaGetErrorString(status));return 1;}
    for(int j=0;j<NP;++j){
        long long n=static_cast<long long>(meta[3*j]),c=static_cast<long long>(meta[3*j+1]);
        double* base=input.p+static_cast<long long>(meta[3*j+2]);
        problem.p[j]={base,base+n*c,base+2*n*c,base+3*n*c,n,static_cast<int>(c)};
    }
    for(int j=0;j<NO;++j){
        long long offset=j*rows*code;
        problem.o[j]={output.p+offset,output.p+one+offset,output.p+2*one+offset,output.p+3*one+offset,rows,code};
    }
    int blocks=static_cast<int>((targets+127)/128);
    if(code==1)solve_kernel<double><<<blocks,128>>>(problem);
    else if(code==2)solve_kernel<direct_transport::Expansion<2>><<<blocks,128>>>(problem);
    else if(code==4)solve_kernel<direct_transport::Expansion<4>><<<blocks,128>>>(problem);
    else {std::snprintf(error,capacity,"Unsupported CUDA precision.");return 2;}
    status=cudaGetLastError();
    if(status==cudaSuccess)status=cudaDeviceSynchronize();
    if(status==cudaSuccess)status=cudaMemcpy(r,output.p,one*sizeof(double),cudaMemcpyDeviceToHost);
    if(status==cudaSuccess)status=cudaMemcpy(i,output.p+one,one*sizeof(double),cudaMemcpyDeviceToHost);
    if(status==cudaSuccess)status=cudaMemcpy(re,output.p+2*one,one*sizeof(double),cudaMemcpyDeviceToHost);
    if(status==cudaSuccess)status=cudaMemcpy(ie,output.p+3*one,one*sizeof(double),cudaMemcpyDeviceToHost);
    if(status!=cudaSuccess){std::snprintf(error,capacity,"CUDA kernel/download: %s",cudaGetErrorString(status));return 3;}
    return 0;
}
