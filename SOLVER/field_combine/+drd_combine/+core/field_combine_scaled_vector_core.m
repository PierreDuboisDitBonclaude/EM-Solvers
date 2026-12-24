function out=field_combine_scaled_vector_core(p,w,rows,count,n)
%FIELD_COMBINE_SCALED_VECTOR_CORE Coherent sum, vectorized across output samples.
sr=make(zeros(rows,n),zeros(rows,1));si=sr;
for item=1:count
    indices=(1:rows)+rows*(item-1);
    ar=load_value(p,indices,n,'real');ai=load_value(p,indices,n,'imag');
    br=load_value(w,item,n,'real');bi=load_value(w,item,n,'imag');
    sr=add(sr,subtract(multiply(ar,br),multiply(ai,bi)));
    si=add(si,add(multiply(ar,bi),multiply(ai,br)));
end
[r,re]=store(sr);[i,ie]=store(si);
out=struct('real_components',r,'imag_components',i,'real_exponent2',re,'imag_exponent2',ie);
end

function a=load_value(p,index,n,part)
components=p.([part '_components'])(index,:);
exponents=p.([part '_exponent2'])(index,:);
a=make(zeros(numel(index),n),zeros(numel(index),1));
for limb=1:size(components,2)
    c=zeros(numel(index),n);c(:,1)=components(:,limb);
    a=add(a,make(c,exponents(:,limb)));
end
end

function a=make(c,e)
c=distill(c,size(c,2));
[~,shift]=log2(abs(c(:,1)));
c=bsxfun(@pow2,c,-shift);e=e+shift;e(c(:,1)==0)=0;
a=struct('c',c,'e',e);
end

function c=add(a,b)
ae=a.e;be=b.e;ae(a.c(:,1)==0)=-Inf;be(b.c(:,1)==0)=-Inf;
e=max(ae,be);e(~isfinite(e))=0;
terms=[bsxfun(@pow2,a.c,a.e-e),bsxfun(@pow2,b.c,b.e-e)];
c=make(distill(terms,size(a.c,2)),e);
end

function c=subtract(a,b)
b.c=-b.c;c=add(a,b);
end

function c=multiply(a,b)
n=size(a.c,2);rows=max(size(a.c,1),size(b.c,1));
terms=zeros(rows,2*n*n);index=0;
for j=1:n
    for k=1:n
        x=a.c(:,j);y=b.c(:,k);
        product=bsxfun(@times,x,y);
        sx=134217729*x;xh=sx-(sx-x);xl=x-xh;
        sy=134217729*y;yh=sy-(sy-y);yl=y-yh;
        error=((bsxfun(@times,xh,yh)-product)+bsxfun(@times,xh,yl)+ ...
            bsxfun(@times,xl,yh))+bsxfun(@times,xl,yl);
        index=index+1;terms(:,index)=product;index=index+1;terms(:,index)=error;
    end
end
c=make(distill(terms,n),a.e+b.e);
end

function c=distill(terms,n)
c=zeros(size(terms,1),n);
for t=1:size(terms,2)
    residual=terms(:,t);
    for j=1:n
        s=c(:,j)+residual;bv=s-c(:,j);
        residual=(c(:,j)-(s-bv))+(residual-bv);c(:,j)=s;
    end
end
for pass=1:n
    for j=1:n-1
        a=c(:,j);b=c(:,j+1);s=a+b;bv=s-a;
        c(:,j)=s;c(:,j+1)=(a-(s-bv))+(b-bv);
    end
end
end

function [c,e]=store(a)
raw=bsxfun(@pow2,a.c,a.e);
exact=all(isfinite(raw)&bsxfun(@pow2,raw,-a.e)==a.c,2);
c=a.c;e=repmat(a.e,1,size(c,2));
c(exact,:)=raw(exact,:);e(exact,:)=0;
end
