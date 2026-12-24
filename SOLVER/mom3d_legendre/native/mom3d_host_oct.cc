// Octave exposes its sparse buffers by reference. Do all Octave API work
// before entering OpenMP, then assign independent output rows to workers.
#include <octave/oct.h>
#include <octave/lo-blas-proto.h>
#include <octave/lo-lapack-proto.h>
#include <omp.h>
#include <algorithm>
#include <array>
#include <limits>
#include <vector>
#include "kernel.h"

namespace {
int worker_count(const octave_value& value)
{
    const int n = value.int_value();
    if (n < 0) error("MoM3D: negative thread count");
    const int limit = std::max(1, omp_get_num_procs());
    return std::min(n == 0 ? omp_get_max_threads() : n, limit);
}

// Walk each column in order, simultaneously visiting the transposed
// entries via one cursor per column. Complex symmetric, NOT Hermitian.
bool symmetric(const octave_value_list& args)
{
    if (args.length()!=2 || !args(1).issparse() || !args(1).iscomplex())
        error("MoM3D: expected a complex sparse matrix");
    const SparseComplexMatrix a=args(1).sparse_complex_matrix_value();
    const auto n=a.cols();
    if (a.rows()!=n) return false;
    const auto *p=a.cidx(), *row=a.ridx();
    const auto *val=a.data();
    std::vector<octave_idx_type> next(p,p+n);
    for (octave_idx_type i=0;i<n;++i) {
        for (auto k=p[i];k<p[i+1];++k) {
            const auto j=row[k], reverse=next[j]++;
            if (reverse>=p[j+1] || row[reverse]!=i || val[reverse]!=val[k]) return false;
        }
    }
    return true;
}

ComplexMatrix spmv(const octave_value_list& args)
{
    if (args.length()!=4 || !args(1).issparse() || !args(1).iscomplex()
        || !args(2).is_double_type() || args(2).issparse() || args(2).ndims()!=2
        || args(1).rows()!=args(2).rows())
        error("MoM3D: expected a transposed complex sparse matrix and compatible full loads");
    const SparseComplexMatrix at = args(1).sparse_complex_matrix_value();
    const ComplexMatrix x = args(2).complex_matrix_value();
    const octave_idx_type n = at.cols(), m = at.rows(), loads = x.cols();
    ComplexMatrix y(n, loads);
    const auto *ptr=at.cidx(), *index=at.ridx();
    const Complex *data=at.data(), *in=x.data();
    Complex *out=y.fortran_vec();
    const int workers=worker_count(args(3));
    #pragma omp parallel for schedule(static) num_threads(workers)
    for (octave_idx_type i=0; i<n; ++i) {
        for (octave_idx_type col=0; col<loads; ++col) {
            Complex sum(0,0);
            for (octave_idx_type j=ptr[i]; j<ptr[i+1]; ++j)
                sum += data[j]*in[index[j]+col*m];
            out[i+col*n]=sum;
        }
    }
    return y;
}

// One testing patch, several source patches. Keep Octave's reference-counted
// arrays alive on the caller thread; workers only use their const buffers.
struct Patch
{
    Matrix xyz;
    std::array<Matrix,4> basis;
    F77_INT points, cols;
    explicit Patch(const octave_value& arg)
    {
        const auto patch=arg.scalar_map_value();
        xyz=patch.getfield("x").matrix_value();
        const Cell B=patch.getfield("B").cell_value();
        if (xyz.cols()!=3 || xyz.rows()<1 || xyz.rows()>512 || B.numel()!=4)
            error("MoM3D: invalid patch dimensions");
        points=xyz.rows();
        for (int d=0;d<4;++d) {
            basis[d]=B(d).matrix_value();
            if (basis[d].rows()!=points || basis[d].cols()>512 || (d && basis[d].cols()!=cols))
                error("MoM3D: invalid basis dimensions");
            cols=basis[d].cols();
        }
    }
};

void regular_pair(const Patch& a,const Patch& b,double k,double sig,Complex *out,double *buf)
{
    const F77_INT m=a.points,n=b.points,p=a.cols,q=b.cols;
    if (p==0 || q==0) return;
    const double *x=a.xyz.data(), *y=b.xyz.data();
    double *gr=buf,*gi=gr+m*n,*tmp=gi+m*n,*v=tmp+m*q;
    for (F77_INT j=0;j<n;++j)
        for (F77_INT i=0;i<m;++i)
            helmholtz(x[i]-y[j],x[i+m]-y[j+n],x[i+2*m]-y[j+2*n],k,sig,gr[i+m*j],gi[i+m*j]);
    // Same four contractions and accumulation order as block() in mom3d_core.
    const F77_DBLE one=1.0,zero=0.0;
    for (int d : {3,0,1,2}) {
        for (int part=0;part<2;++part) {
            F77_FUNC(dgemm,DGEMM)(F77_CONST_CHAR_ARG2("N",1),F77_CONST_CHAR_ARG2("N",1),
                m,q,n,one,part ? gi : gr,m,b.basis[d].data(),n,zero,tmp,m
                F77_CHAR_ARG_LEN(1) F77_CHAR_ARG_LEN(1));
            F77_FUNC(dgemm,DGEMM)(F77_CONST_CHAR_ARG2("T",1),F77_CONST_CHAR_ARG2("N",1),
                p,q,m,one,a.basis[d].data(),m,tmp,m,zero,v,p
                F77_CHAR_ARG_LEN(1) F77_CHAR_ARG_LEN(1));
            for (F77_INT i=0;i<p*q;++i) {
                if (part) out[i].imag(d==3 ? -v[i]/(k*k) : out[i].imag()+v[i]);
                else out[i].real(d==3 ? -v[i]/(k*k) : out[i].real()+v[i]);
            }
        }
    }
}

Cell regular_blocks(const octave_value_list& args)
{
    if (args.length()!=6) print_usage();
    const Patch left(args(1));
    const Cell rhs=args(2).cell_value();
    const double k=args(3).double_value(),sig=args(4).double_value();
    if (!(k>0 && std::isfinite(k) && std::abs(sig)==1)) error("MoM3D: invalid propagation parameters");
    const auto count=rhs.numel();
    const int workers=std::min<octave_idx_type>(worker_count(args(5)),std::max<octave_idx_type>(1,count));
    std::vector<Patch> right;
    std::vector<ComplexMatrix> matrices;
    std::vector<Complex*> output;
    right.reserve(count);matrices.reserve(count);output.reserve(count);
    F77_INT len=1;
    for (octave_idx_type i=0;i<count;++i) {
        right.emplace_back(rhs(i));
        const auto& b=right.back();
        matrices.emplace_back(left.cols,b.cols);
        output.push_back(matrices.back().fortran_vec());
        len=std::max<F77_INT>(len,2*left.points*b.points+(left.points+left.cols)*b.cols);
    }
    std::vector<double> scratch(static_cast<size_t>(workers)*len);
    double *base=scratch.data();
    #pragma omp parallel for schedule(dynamic,1) num_threads(workers)
    for (octave_idx_type i=0;i<count;++i)
        regular_pair(left,right[i],k,sig,output[i],base+omp_get_thread_num()*len);
    Cell out(dim_vector(count,1));
    for (octave_idx_type i=0;i<count;++i) out(i)=matrices[i];
    return out;
}

// Form C'*C and C(group,:)' for independent SPAI supports. Keep the
// rank test, triangular solves and SVD fallback in mom3d_patch_spai.
Cell gram_batch(const octave_value_list& args)
{
    if (args.length()!=7 || !args(1).issparse() || !args(1).iscomplex())
        error("MoM3D: expected a complex sparse near matrix");
    const SparseComplexMatrix A=args(1).sparse_complex_matrix_value();
    const ColumnVector scale=args(2).column_vector_value();
    const Cell supports=args(3).cell_value(),groups=args(4).cell_value();
    const auto n=A.rows(),count=supports.numel();
    const int workers=worker_count(args(5));
    const double limit=args(6).double_value();
    if (n<1 || n>std::numeric_limits<F77_INT>::max() || n!=A.cols() || scale.numel()!=n
        || count<1 || count>128 || groups.numel()!=count || !(limit>0 && std::isfinite(limit)))
        error("MoM3D: invalid SPAI batch dimensions");
    const auto indices=[&](const octave_value& v) {
        const ColumnVector ix=v.column_vector_value();
        std::vector<octave_idx_type> values;
        for (auto i=0;i<ix.numel();++i) {
            double x=ix(i);
            if (!(x>=1 && x<=n && x==std::floor(x))) error("MoM3D: invalid SPAI index");
            values.push_back(static_cast<octave_idx_type>(x)-1);
        }
        return values;
    };
    const auto *ptr=A.cidx(), *row=A.ridx();
    const auto *val=A.data();const auto *w=scale.data();
    Cell out(dim_vector(count,3));
    std::vector<std::vector<octave_idx_type>> cols(count),rhs(count);
    double fixed=double(n)*(count+workers)*sizeof(F77_INT);
    for (octave_idx_type j=0;j<count;++j) {
        cols[j]=indices(supports(j));rhs[j]=indices(groups(j));
        fixed+=16.*cols[j].size()*(cols[j].size()+rhs[j].size());
    }
    if (fixed>=limit) return out;
    // A compact row index for each local problem, computed in global row
    // order, exactly like find(any(A(:,s),2)). Zero means absent.
    std::vector<F77_INT> maps(n*count,0),length(count);
    #pragma omp parallel for schedule(dynamic,1) num_threads(workers)
    for (octave_idx_type j=0;j<count;++j) {
        F77_INT *pos=maps.data()+j*n;
        for (auto c:cols[j]) for (auto k=ptr[c];k<ptr[c+1];++k) pos[row[k]]=1;
        F77_INT nr=0;
        for (octave_idx_type i=0;i<n;++i) if (pos[i]) pos[i]=++nr;
        length[j]=nr;
    }
    octave_idx_type stride=1;
    std::vector<ComplexMatrix> G(count),B(count);
    std::vector<Complex*> gp(count),bp(count);
    for (octave_idx_type j=0;j<count;++j) {
        const auto nc=cols[j].size(),ng=rhs[j].size();
        if (!nc || !ng || !length[j]) continue;
        const auto size=length[j]*static_cast<octave_idx_type>(nc);
        if (fixed+16.*size*workers>limit) continue;
        stride=std::max(stride,size);
        G[j]=ComplexMatrix(nc,nc);B[j]=ComplexMatrix(nc,ng);
        gp[j]=G[j].fortran_vec();bp[j]=B[j].fortran_vec();
    }
    std::vector<Complex> scratch(stride*workers);
    const F77_DBLE zero=0,one=1;
    #pragma omp parallel for schedule(dynamic,1) num_threads(workers)
    for (octave_idx_type j=0;j<count;++j) {
        if (!gp[j]) continue;
        const F77_INT nr=length[j],nc=cols[j].size();
        auto *C=scratch.data()+stride*omp_get_thread_num();
        const auto *pos=maps.data()+j*n;
        std::fill_n(C,static_cast<octave_idx_type>(nr)*nc,Complex(0));
        for (octave_idx_type q=0;q<nc;++q) {
            const auto c=cols[j][q];
            for (auto k=ptr[c];k<ptr[c+1];++k)
                C[q*nr+pos[row[k]]-1]=(val[k]*w[row[k]])*w[c];
            for (size_t r=0;r<rhs[j].size();++r) {
                const auto idx=pos[rhs[j][r]];
                if (!idx) length[j]=0;
                else bp[j][q+r*nc]=std::conj(C[q*nr+idx-1]);
            }
        }
        F77_FUNC(zherk,ZHERK)(F77_CONST_CHAR_ARG2("U",1),F77_CONST_CHAR_ARG2("C",1),
            nc,nr,one,F77_CONST_DBLE_CMPLX_ARG(C),nr,zero,F77_DBLE_CMPLX_ARG(gp[j]),nc
            F77_CHAR_ARG_LEN(1) F77_CHAR_ARG_LEN(1));
        for (octave_idx_type c=0;c<nc;++c)
            for (octave_idx_type r=c+1;r<nc;++r) gp[j][r+nc*c]=std::conj(gp[j][c+nc*r]);
    }
    for (octave_idx_type j=0;j<count;++j) if (gp[j] && length[j]) {
        out(j,0)=G[j];out(j,1)=B[j];out(j,2)=static_cast<double>(length[j]);
    }
    return out;
}

// The spherical Hankel recurrence and quadrature remain in the M-file.
// Sum the Legendre series independently for each box shift and direction.
ComplexMatrix translations(const octave_value_list& args)
{
    if (args.length()!=7) print_usage();
    const Matrix dir=args(1).matrix_value(),unit=args(2).matrix_value();
    const ComplexMatrix coeff=args(3).complex_matrix_value();
    const ComplexColumnVector weight=args(4).complex_column_vector_value();
    const double sig=args(5).double_value();
    const auto nd=dir.rows(),nt=unit.rows(),nc=coeff.rows();
    if (dir.cols()!=3 || unit.cols()!=3 || coeff.cols()!=nt || nc<2 || weight.numel()!=nd
        || std::abs(sig)!=1) error("MoM3D: invalid translation table");
    const int workers=worker_count(args(6));
    const auto *v=dir.data(), *d=unit.data();
    const auto *c=coeff.data(), *w=weight.data();
    ComplexMatrix table(nd,nt);auto *out=table.fortran_vec();
    #pragma omp parallel for schedule(static) num_threads(workers)
    for (octave_idx_type t=0;t<nt;++t) {
        const auto *a=c+t*nc;
        for (octave_idx_type i=0;i<nd;++i) {
            double mu=v[i]*d[t]+v[i+nd]*d[t+nt]+v[i+2*nd]*d[t+2*nt];
            double p0=1,p1=mu;
            Complex sum=a[0]+a[1]*p1;
            for (octave_idx_type j=2;j<nc;++j) {
                double p2=((2*j-1)*mu*p1-(j-1)*p0)/j;
                sum+=a[j]*p2;p0=p1;p1=p2;
            }
            const auto value=w[i]*sum;
            out[i+nd*t]=sig<0 ? std::conj(value) : value;
        }
    }
    return table;
}

// Each leaf owns columns [offset[b],offset[b+1]) of the phase table.
// Validate all ranges before the workers obtain raw pointers.
std::vector<octave_idx_type> offsets(const octave_value& arg, octave_idx_type n)
{
    const ColumnVector v=arg.column_vector_value();
    if (v.numel()<2 || v(0)!=0 || v(v.numel()-1)!=n)
        error("MoM3D: invalid leaf offsets");
    std::vector<octave_idx_type> off(v.numel());
    for (octave_idx_type i=1;i<v.numel();++i) {
        if (!(v(i)>v(i-1) && v(i)<=n && v(i)==std::floor(v(i))))
            error("MoM3D: leaf offsets must increase");
        off[i]=static_cast<octave_idx_type>(v(i));
    }
    return off;
}

ComplexMatrix leaf_phases(const octave_value_list& args)
{
    if (args.length()!=7) print_usage();
    const Matrix dirs=args(1).matrix_value(), xyz=args(2).matrix_value(), centers=args(3).matrix_value();
    const auto off=offsets(args(4),xyz.rows());
    const octave_idx_type m=dirs.rows(), n=xyz.rows(), nb=centers.rows();
    const double sk=args(5).double_value();
    if (m<1 || dirs.cols()!=3 || xyz.cols()!=3 || centers.cols()!=3 || nb+1!=static_cast<octave_idx_type>(off.size())
        || !std::isfinite(sk)) error("MoM3D: invalid phase table dimensions");
    const int workers=worker_count(args(6));
    ComplexMatrix phase(m,n);
    Complex *out=phase.fortran_vec();
    const double *d=dirs.data(), *x=xyz.data(), *c=centers.data();
    #pragma omp parallel for schedule(static) num_threads(workers)
    for (octave_idx_type b=0;b<nb;++b) {
        for (octave_idx_type i=off[b];i<off[b+1];++i) {
            double dx=x[i]-c[b], dy=x[i+n]-c[b+nb], dz=x[i+2*n]-c[b+2*nb];
            for (octave_idx_type a=0;a<m;++a) {
                double theta=sk*(d[a]*dx+d[a+m]*dy+d[a+2*m]*dz);
                out[a+i*m]=Complex(std::cos(theta),std::sin(theta));
            }
        }
    }
    return phase;
}

ComplexNDArray leaf_product(const octave_value_list& args,bool adjoint)
{
    if (args.length()!=5) print_usage();
    const ComplexMatrix phase=args(1).complex_matrix_value();
    const auto off=offsets(args(2),phase.cols());
    const ComplexNDArray loads=args(3).complex_array_value();
    const octave_idx_type nb=off.size()-1,n=phase.cols(),m=phase.rows(),nrhs=loads.dims()(1);
    if (m<1 || n>std::numeric_limits<F77_INT>::max() || m>std::numeric_limits<F77_INT>::max()
        || nrhs<1 || nrhs>4 || loads.dims()(0)!=(adjoint ? m : n)
        || loads.numel()!=(adjoint ? m*nb : n)*nrhs)
        error("MoM3D: leaf loads do not match phase table");
    const int workers=worker_count(args(4));
    ComplexNDArray result(adjoint ? dim_vector(n,nrhs) : dim_vector(m,nrhs,nb));
    const Complex *t=phase.data(), *x=loads.data();Complex *y=result.fortran_vec();
    const F77_DBLE_CMPLX one=1.0,zero=0.0;
    const F77_INT rows=m,cols=nrhs,points=n;
    #pragma omp parallel for schedule(static) num_threads(workers)
    for (octave_idx_type b=0;b<nb;++b) {
        const F77_INT width=off[b+1]-off[b];
        const auto start=off[b],block=b*m*nrhs;
        // Same T_b * q_b and T_b' * S_b as the interpreted loop.
        F77_FUNC(zgemm,ZGEMM)(F77_CONST_CHAR_ARG2(adjoint ? "C" : "N",1),F77_CONST_CHAR_ARG2("N",1),
            adjoint ? width : rows,cols,adjoint ? rows : width,one,
            F77_CONST_DBLE_CMPLX_ARG(t+m*start),rows,
            F77_CONST_DBLE_CMPLX_ARG(x+(adjoint ? block : start)),adjoint ? rows : points,
            zero,F77_DBLE_CMPLX_ARG(y+(adjoint ? start : block)),adjoint ? points : rows
            F77_CHAR_ARG_LEN(1) F77_CHAR_ARG_LEN(1));
    }
    return result;
}
}

DEFUN_DLD(mom3d_host_oct,args,nargout,"Octave host kernels for 3D Galerkin solves")
{
    if (args.length()<1 || nargout>1) print_usage();
    const std::string op=args(0).string_value();
    if (op=="symmetric") return ovl(symmetric(args));
    if (op=="blocks") return ovl(regular_blocks(args));
    if (op=="translations") return ovl(translations(args));
    if (op=="gram") return ovl(gram_batch(args));
    if (op=="spmv") return ovl(spmv(args));
    if (op=="phases") return ovl(leaf_phases(args));
    if (op=="aggregate" || op=="distribute") return ovl(leaf_product(args,op=="distribute"));
    error("MoM3D: unknown Octave host operation");
    return {};
}
