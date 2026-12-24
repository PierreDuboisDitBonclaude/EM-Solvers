function G=mom3d_green(x,y,k,sig,o)
% The diagonal placeholder is subtracted and replaced by transformed integrals.
if ~strcmp(o.backend,'mcode_serial')
    assert(exist('mom3d_green_mex','file')==3,'Build the requested native 3D Green backend first.');
    dll='';if strcmp(o.backend,'cuda')&&size(x,1)*size(y,1)>=o.gpu_min_tile_pairs,dll=fullfile(fileparts(mfilename('fullpath')),'mom3d_cuda.dll');end
    G=mom3d_green_mex(x,y,k,sig,dll,o.native_threads,o.gpu_limit_mb);return;
end
r2=zeros(size(x,1),size(y,1));for d=1:3,r2=r2+(x(:,d)-y(:,d).').^2;end
r=sqrt(r2);zero=r==0;r(zero)=1;G=exp((-sig*1i*k)*r)./(4*pi*r);G(zero)=0;
end
