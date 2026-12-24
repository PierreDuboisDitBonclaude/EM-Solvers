#include <cuda_runtime.h>
#include <vector>
#include <algorithm>
#include <cmath>
#include "wave_gpu.h"
struct V {double *r,*i;};
struct Plan {
    std::vector<WLevel> lev;std::vector<void*> owned;std::vector<V> src;
    V d[2]{},tmp{};int batch=0;size_t lim=0,bytes=0,peak=0,mid=0;
};
extern "C" __declspec(dllexport) void wave_drop(void *h){Plan *p=(Plan*)h;if(!p)return;for(void *a:p->owned)cudaFree(a);delete p;}
template<class T> static T* allocate(Plan &p,size_t n){
    if(!n)return nullptr;size_t bytes=n*sizeof(T);if(bytes>p.lim-p.bytes)throw (int)cudaErrorMemoryAllocation;
    T*a=nullptr;cudaError_t e=cudaMalloc(&a,bytes);if(e)throw (int)e;
    p.owned.push_back(a);p.bytes+=bytes;return a;
}
template<class T> static void upload(Plan &p,const T*&v,size_t n){
    T*x=allocate<T>(p,n);if(n){cudaError_t e=cudaMemcpy(x,v,n*sizeof(T),cudaMemcpyHostToDevice);if(e)throw (int)e;}v=x;
}
static void upload(Plan&p,WStencil&s){upload(p,s.row,s.rows+1);upload(p,s.col,s.nz);upload(p,s.val,s.nz);}
static V vec(Plan&p,size_t n){double*v=allocate<double>(p,2*n);return {v,v+n};}
extern "C" __declspec(dllexport) int wave_new(void **out,const WLevel *list,int levels,double mb,size_t *bytes,int *batch){
    Plan*p=nullptr;try{
        p=new Plan();size_t freeB=0,total=0;cudaError_t e=cudaMemGetInfo(&freeB,&total);if(e)throw(int)e;
        p->lim=std::min((size_t)(mb*1048576.),(size_t)(freeB*.78));size_t sum=0;
        for(int l=0;l<levels;l++){
            WLevel a=list[l];size_t nd=2ull*a.n*a.n,sz=nd*a.b;
            upload(*p,a.row,a.b+1);upload(*p,a.src,a.e);upload(*p,a.tr,a.e);
            upload(*p,a.ar,nd*a.t);upload(*p,a.ai,nd*a.t);
            if(l){
                int N=list[l-1].n;size_t ndp=2ull*N*N;
                upload(*p,a.par,a.b);upload(*p,a.oct,a.b);upload(*p,a.kids,8ull*list[l-1].b);
                upload(*p,a.sr,8ull*ndp);upload(*p,a.si,8ull*ndp);
                upload(*p,a.ph);upload(*p,a.th);upload(*p,a.pt);upload(*p,a.tt);
                p->mid=std::max(p->mid,2ull*(size_t)N*a.n*a.b);
            }p->lev.push_back(a);sum+=sz;p->peak=std::max(sz,p->peak);
        }
        size_t per=16ull*(sum+2*p->peak+p->mid);p->batch=(int)std::min((size_t)4,(p->lim-p->bytes)/per);
        if(!p->batch)throw (int)cudaErrorMemoryAllocation;
        for(auto&a:p->lev)p->src.push_back(vec(*p,2ull*a.n*a.n*a.b*p->batch));
        p->d[0]=vec(*p,p->peak*p->batch);p->d[1]=vec(*p,p->peak*p->batch);
        if(p->mid)p->tmp=vec(*p,p->mid*p->batch);
        *out=p;*bytes=p->bytes;*batch=p->batch;return 0;
    }catch(int e){wave_drop(p);return e;}catch(...){wave_drop(p);return (int)cudaErrorMemoryAllocation;}
}
__device__ static inline size_t index3(int q,int c,int b,int nd,int nc){return q+(size_t)nd*(c+nc*b);}
__device__ static inline int bind(int d,int n){return d<n?d:d-n;}
__global__ void phi_up(WLevel a,int N,int nc,V src,V tmp){
    int M=2*N,K=2*a.n,nd=M*a.n;size_t work=(size_t)nd*nc*a.b;
    for(size_t h=(size_t)blockIdx.x*blockDim.x+threadIdx.x;h<work;h+=(size_t)blockDim.x*gridDim.x){
        int q=h%nd,f=q%M,t=q/M;size_t base=(h/nd)*K*a.n+t*K;double r=0,i=0;
        for(int e=a.ph.row[f];e<a.ph.row[f+1];e++){size_t j=base+a.ph.col[e];double w=a.ph.val[e];r+=w*src.r[j];i+=w*src.i[j];}
        tmp.r[h]=r;tmp.i[h]=i;
    }
}
__global__ void theta_up(WLevel a,WLevel p,int nc,V tmp,V dst){
    int M=2*p.n,nd=M*p.n,middle=M*a.n;size_t work=(size_t)nd*nc*p.b;
    for(size_t h=(size_t)blockIdx.x*blockDim.x+threadIdx.x;h<work;h+=(size_t)blockDim.x*gridDim.x){
        int q=h%nd,f=q%M,t=q/M,bc=h/nd,c=bc%nc,b=bc/nc;double R=0,I=0;
        for(int oc=0;oc<8;oc++){int ch=a.kids[oc+8*b];if(ch<0)continue;double r=0,i=0;
            for(int e=a.th.row[t];e<a.th.row[t+1];e++){int col=a.th.col[e],ff=col<a.n?f:bind(f+p.n,M);
                size_t j=index3(M*bind(col,a.n)+ff,c,ch,middle,nc);double w=a.th.val[e];r+=w*tmp.r[j];i+=w*tmp.i[j];}
            size_t j=q+(size_t)oc*nd;double s=a.sr[j],v=a.si[j];R+=s*r-v*i;I+=s*i+v*r;
        }dst.r[h]=R;dst.i[h]=I;
    }
}
__global__ void m2l(WLevel a,int nc,V src,V dst){
    int nd=2*a.n*a.n;size_t work=(size_t)nd*nc*a.b;
    for(size_t h=(size_t)blockIdx.x*blockDim.x+threadIdx.x;h<work;h+=(size_t)blockDim.x*gridDim.x){
        int q=h%nd,bc=h/nd,c=bc%nc,b=bc/nc;double r=0,i=0;
        for(int e=a.row[b];e<a.row[b+1];e++){size_t j=index3(q,c,a.src[e],nd,nc),k=q+(size_t)a.tr[e]*nd;
            double R=a.ar[k],I=a.ai[k],u=src.r[j],v=src.i[j];r+=R*u-I*v;i+=R*v+I*u;}
        dst.r[h]=r;dst.i[h]=i;
    }
}
__global__ void theta_down(WLevel a,WLevel p,int nc,V src,V tmp){
    int M=2*p.n,nd=M*p.n,middle=M*a.n;size_t work=(size_t)middle*nc*a.b;
    for(size_t h=(size_t)blockIdx.x*blockDim.x+threadIdx.x;h<work;h+=(size_t)blockDim.x*gridDim.x){
        int q=h%middle,f=q%M,t=q/M,bc=h/middle,c=bc%nc,b=bc/nc;double R=0,I=0;
        for(int e=a.tt.row[t];e<a.tt.row[t+1];e++){int col=a.tt.col[e],ff=col<p.n?f:bind(f+p.n,M);
            int qp=M*bind(col,p.n)+ff;size_t j=index3(qp,c,a.par[b],nd,nc),k=qp+(size_t)a.oct[b]*nd;
            double r=src.r[j],i=src.i[j],s=a.sr[k],v=a.si[k],w=a.tt.val[e];
            R+=w*(s*r+v*i);I+=w*(s*i-v*r);}
        tmp.r[h]=R;tmp.i[h]=I;
    }
}
__global__ void phi_down(WLevel a,int N,int nc,V tmp,V dst){
    int K=2*a.n,M=2*N,nd=K*a.n,middle=M*a.n;size_t work=(size_t)nd*nc*a.b;
    for(size_t h=(size_t)blockIdx.x*blockDim.x+threadIdx.x;h<work;h+=(size_t)blockDim.x*gridDim.x){
        int q=h%nd,f=q%K,t=q/K;size_t base=(h/nd)*middle+t*M;double r=0,i=0;
        for(int e=a.pt.row[f];e<a.pt.row[f+1];e++){size_t j=base+a.pt.col[e];double w=a.pt.val[e];r+=w*tmp.r[j];i+=w*tmp.i[j];}
        dst.r[h]+=r;dst.i[h]+=i;
    }
}
static int grid(size_t n){return (int)std::min((size_t)65535,(n+127)/128);}
extern "C" __declspec(dllexport) int wave_eval(void*h,int all,const double*r,const double*i,double*y,double*z){
    Plan&p=*(Plan*)h;int last=(int)p.lev.size()-1;auto &leaf=p.lev[last];size_t nd=2ull*leaf.n*leaf.n;
    for(int skip=0;skip<all;skip+=p.batch){
        int nc=std::min(p.batch,all-skip);size_t pitch=8ull*nd*all,w=8ull*nd*nc,off=skip*nd;
        V v=p.src[last];cudaError_t rc=cudaMemcpy2D(v.r,w,r+off,pitch,w,leaf.b,cudaMemcpyHostToDevice);if(rc)return rc;
        if(i)rc=cudaMemcpy2D(v.i,w,i+off,pitch,w,leaf.b,cudaMemcpyHostToDevice);else rc=cudaMemset(v.i,0,w*leaf.b);if(rc)return rc;
        for(int l=last;l>0;l--){WLevel a=p.lev[l],b=p.lev[l-1];
            phi_up<<<grid(2ull*b.n*a.n*nc*a.b),128>>>(a,b.n,nc,p.src[l],p.tmp);
            theta_up<<<grid(2ull*b.n*b.n*nc*b.b),128>>>(a,b,nc,p.tmp,p.src[l-1]);
        }
        for(int l=0;l<=last;l++){WLevel a=p.lev[l];V dst=p.d[l%2];
            m2l<<<grid(2ull*a.n*a.n*nc*a.b),128>>>(a,nc,p.src[l],dst);
            if(l){WLevel b=p.lev[l-1];
                theta_down<<<grid(2ull*b.n*a.n*nc*a.b),128>>>(a,b,nc,p.d[(l-1)%2],p.tmp);
                phi_down<<<grid(2ull*a.n*a.n*nc*a.b),128>>>(a,b.n,nc,p.tmp,dst);}
        }
        rc=cudaGetLastError();if(rc)return rc;v=p.d[last%2];
        rc=cudaMemcpy2D(y+off,pitch,v.r,w,w,leaf.b,cudaMemcpyDeviceToHost);if(rc)return rc;
        rc=cudaMemcpy2D(z+off,pitch,v.i,w,w,leaf.b,cudaMemcpyDeviceToHost);if(rc)return rc;
    }return 0;
}
