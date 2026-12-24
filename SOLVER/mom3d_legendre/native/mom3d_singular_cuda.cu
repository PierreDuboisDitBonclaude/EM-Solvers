#include <cuda_runtime.h>
#include "mom3d_singular_math.h"
#include <algorithm>
namespace {
using namespace m3s;
template<class T> struct Device{
    T* p=nullptr;
    cudaError_t alloc(size_t n){return n?cudaMalloc(reinterpret_cast<void**>(&p),sizeof(T)*n):cudaSuccess;}
    ~Device(){if(p)cudaFree(p);}
};
struct Stream{cudaStream_t s=nullptr;~Stream(){if(s)cudaStreamDestroy(s);}};
// Each block owns a sample tile of one pair. Both bases and all four tangent
// products are shared; no atomics are used to sum complex block entries.
template<bool Project>
__global__ void tile_kernel(const Patch* patches,const V3* ctrl,const Basis* bs,const Job* jobs,
                            const GP* rule,int tile,U64 first,int pitch,double k,double sig,Z* partial,int* fail){
    const Job j=jobs[blockIdx.y];const Patch a=patches[j.a],b=patches[j.b];
    U64 begin=(first+blockIdx.x)*tile,ns=samples(j);
    if(begin>=ns||!a.nb||!b.nb)return;
    int count=int(ns-begin<U64(tile)?ns-begin:U64(tile));
    extern __shared__ double sm[];
    double *av=sm+(Project?2:6)*tile,*ad=av+(Project?2:1)*a.nb*tile,*bv=ad+a.nb*tile,*bd=bv+b.nb*tile;
    int t=threadIdx.x;
    double inv=1/(k*k);
    if(t<count){
        Params p=parameters(j,rule,begin+t);Frame f,h;Z G{};
        bool ok=local(a,ctrl,bs,p.u,p.v,f,av+t,ad+t,tile);
        ok=local(b,ctrl,bs,p.U,p.V,h,bv+t,bd+t,tile)&&ok;
        if(!ok||!green(f,h,p.w,k,sig,G))atomicExch(fail,1);
        sm[t]=G.re;sm[tile+t]=G.im;
        double uu=dot(f.u,h.u),uv=dot(f.u,h.v),vu=dot(f.v,h.u),vv=dot(f.v,h.v);
        if(Project){
            // Same left-to-right products as the scalar expression. Each
            // testing function is reused for every trial on the same axis.
            for(int i=0;i<a.nb;++i){
                int idx=i*tile+t;double value=av[idx];bool second=bs[a.bp+i].ax!=0;
                av[idx]=(second?vu:uu)*value;av[idx+a.nb*tile]=(second?vv:uv)*value;
                ad[idx]=inv*ad[idx];
            }
        }else{
            sm[2*tile+t]=uu;sm[3*tile+t]=uv;sm[4*tile+t]=vu;sm[5*tile+t]=vv;
        }
    }
    __syncthreads();
    Z* dst=partial+(size_t(blockIdx.y)*gridDim.x+blockIdx.x)*pitch;
    for(int h=t;h<a.nb*b.nb;h+=blockDim.x){
        int i=h%a.nb,l=h/a.nb,axis=bs[b.bp+l].ax;
        const double* left=Project?av+(i+a.nb*axis)*tile:sm+(2+2*bs[a.bp+i].ax+axis)*tile;
        Z z{};
        for(int s=0;s<count;++s){
            double v=Project?left[s]*bv[l*tile+s]-ad[i*tile+s]*bd[l*tile+s]:
                             left[s]*av[i*tile+s]*bv[l*tile+s]-inv*ad[i*tile+s]*bd[l*tile+s];
            z.re+=sm[s]*v;z.im+=sm[tile+s]*v;
        }
        dst[h]=z;
    }
}
__global__ void reduce_tiles(const Patch* p,const Job* jobs,int tile,U64 first,int tiles,int pitch,const Z* partial,Z* out){
    Job j=jobs[blockIdx.y];int id=blockDim.x*blockIdx.x+threadIdx.x;
    if(id>=p[j.a].nb*p[j.b].nb)return;
    U64 end=(samples(j)+tile-1)/tile;if(first>=end)return;
    int cnt=int(end-first<U64(tiles)?end-first:U64(tiles));Z z=out[j.out+id];
    const Z* src=partial+size_t(blockIdx.y)*tiles*pitch+id;
    for(int s=0;s<cnt;++s){Z v=src[size_t(s)*pitch];z.re+=v.re;z.im+=v.im;}
    out[j.out+id]=z;
}
}
#define MS_TRY(call) do{cudaError_t err=(call);if(err!=cudaSuccess)return int(err);}while(0)
extern "C" __declspec(dllexport) int mom3d_singular_cuda_v1(const Patch* p,int np,const V3* c,int nc,
        const Basis* b,int nb,const Job* j,int nj,const GP* g,int ng,Z* out,U64 no,double k,double sig,double mb){
    int devices=0;cudaError_t rc=cudaGetDeviceCount(&devices);
    if(rc==cudaErrorNoDevice||rc==cudaErrorInsufficientDriver||(rc==cudaSuccess&&!devices))return -1;
    if(rc!=cudaSuccess)return int(rc);if(!no)return 0;
    size_t freeB,totalB;MS_TRY(cudaMemGetInfo(&freeB,&totalB));
    size_t cap=size_t(std::min(mb*1048576.,.80*double(freeB)));
    size_t base=sizeof(Patch)*np+sizeof(V3)*nc+sizeof(Basis)*nb+sizeof(Job)*nj+sizeof(GP)*ng+sizeof(Z)*no+sizeof(int);
    int pitch=0,maxsum=0,projected=0;for(int l=0;l<nj;++l){
        int a=p[j[l].a].nb,bb=p[j[l].b].nb;pitch=std::max(pitch,a*bb);maxsum=std::max(maxsum,a+bb);
        projected=std::max(projected,2+3*a+2*bb);
    }
    if(cap<=base||cap-base<sizeof(Z)*pitch)return int(cudaErrorMemoryAllocation);
    size_t slots=std::min(cap-base,size_t(64)*1024*1024)/(sizeof(Z)*pitch);
    int group=int(std::min<size_t>(std::min(nj,32),slots));
    int wave=int(std::min<size_t>(512,slots/group));int tile=32;
    while(size_t(6+2*maxsum)*tile*sizeof(double)>48*1024)tile/=2;
    const size_t extra=size_t(projected)*tile*sizeof(double);
    Stream stream;MS_TRY(cudaStreamCreateWithFlags(&stream.s,cudaStreamNonBlocking));
    Device<Patch> dp;Device<V3> dc;Device<Basis> db;Device<Job> dj;Device<GP> dg;Device<Z>dout,tmp;Device<int> flag;
#define MS_UPLOAD(dev,host,n) do{MS_TRY(dev.alloc(n));MS_TRY(cudaMemcpyAsync(dev.p,host,sizeof(*host)*size_t(n),cudaMemcpyHostToDevice,stream.s));}while(0)
    MS_UPLOAD(dp,p,np);MS_UPLOAD(dc,c,nc);MS_UPLOAD(db,b,nb);MS_UPLOAD(dj,j,nj);MS_UPLOAD(dg,g,ng);
    MS_TRY(dout.alloc(no));MS_TRY(tmp.alloc(size_t(group)*wave*pitch));MS_TRY(flag.alloc(1));
    MS_TRY(cudaMemsetAsync(dout.p,0,sizeof(Z)*no,stream.s));MS_TRY(cudaMemsetAsync(flag.p,0,sizeof(int),stream.s));
    for(int start=0;start<nj;start+=group){
        int n=std::min(group,nj-start);U64 last=0;
        for(int v=0;v<n;++v)last=std::max(last,(samples(j[start+v])+tile-1)/tile);
        for(U64 t=0;t<last;t+=wave){
            int now=int(std::min<U64>(wave,last-t));
            if(extra<=48*1024)
                tile_kernel<true><<<dim3(now,n),128,extra,stream.s>>>
                    (dp.p,dc.p,db.p,dj.p+start,dg.p,tile,t,pitch,k,sig,tmp.p,flag.p);
            else
                tile_kernel<false><<<dim3(now,n),128,size_t(6+2*maxsum)*tile*sizeof(double),stream.s>>>
                    (dp.p,dc.p,db.p,dj.p+start,dg.p,tile,t,pitch,k,sig,tmp.p,flag.p);
            MS_TRY(cudaGetLastError());
            reduce_tiles<<<dim3((pitch+127)/128,n),128,0,stream.s>>>(dp.p,dj.p+start,tile,t,now,pitch,tmp.p,dout.p);
            MS_TRY(cudaGetLastError());
        }
    }
    int bad=0;MS_TRY(cudaMemcpyAsync(&bad,flag.p,sizeof(int),cudaMemcpyDeviceToHost,stream.s));
    MS_TRY(cudaMemcpyAsync(out,dout.p,sizeof(Z)*no,cudaMemcpyDeviceToHost,stream.s));
    MS_TRY(cudaStreamSynchronize(stream.s));return bad?10001:0;
}
