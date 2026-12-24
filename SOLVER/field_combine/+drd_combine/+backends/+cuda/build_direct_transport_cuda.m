function build_direct_transport_cuda()
%BUILD_DIRECT_TRANSPORT_CUDA Build the local CUDA kernel and host adapter.
base=fileparts(mfilename('fullpath'));solver=fileparts(fileparts(base));name='field_combine';
if ispc
    [status,message]=system(['"' drd_combine.resource_path(base,'build_direct_transport_cuda_windows.bat') '"']);
else
    out=drd_combine.resource_path(base,'bin');if ~exist(out,'dir'),mkdir(out);end
    definition='';if strcmp(name,'farfield_from_currents'),definition=' -DDPT_FARFIELD';end
    command=['nvcc -std=c++17 -O3 --fmad=false --shared -Xcompiler -fPIC' definition ...
        ' "' drd_combine.resource_path(base,'direct_transport_cuda.cu') '" -o "' drd_combine.resource_path(out,[name '_transport_cuda.so']) '"'];
    [status,message]=system(command);
end
assert(status==0,'direct_precision:CUDABuild','%s',message);
source=drd_combine.resource_path(base,'direct_transport_cuda_mex.cpp');
if exist('OCTAVE_VERSION','builtin')
    out=drd_combine.resource_path(base,'bin','octave');if ~exist(out,'dir'),mkdir(out);end
    mkoctfile('--mex','-O3',source,'-o',drd_combine.resource_path(out,[name '_transport_cuda_mex']));
else
    out=drd_combine.resource_path(base,'bin','matlab');if ~exist(out,'dir'),mkdir(out);end
    mex('-R2017b','-O',source,'-outdir',out,'-output',[name '_transport_cuda_mex']);
end
end
