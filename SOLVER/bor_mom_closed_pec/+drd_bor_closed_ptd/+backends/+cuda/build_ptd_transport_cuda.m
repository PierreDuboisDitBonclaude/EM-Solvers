function report=build_ptd_transport_cuda(build_library)
%BUILD_PTD_TRANSPORT_CUDA Build the raw-input CUDA PTD backend and host adapter.
if nargin<1,build_library=true;end
root=fileparts(mfilename('fullpath'));
if build_library
    [status,output]=system(['"' drd_bor_closed_ptd.resource_path(root,'build_ptd_transport_cuda_windows.bat') '"']);
    if status~=0,error('ptd_shore_yaghjian:CUDABuild','%s',output);end
end
if exist('OCTAVE_VERSION','builtin')~=0
    env='octave';out=drd_bor_closed_ptd.resource_path(root,'bin',env);if ~exist(out,'dir'),mkdir(out);end
    old=getenv('PATH');clean=onCleanup(@()setenv('PATH',old));
    setenv('PATH',[mkoctfile('-p','BINDIR'),pathsep,old]);
    mkoctfile('--mex','-O3',drd_bor_closed_ptd.resource_path(root,'ptd_transport_cuda_mex.cpp'), ...
        '-o',drd_bor_closed_ptd.resource_path(out,'ptd_transport_cuda_mex.mex'));
else
    env='matlab';out=drd_bor_closed_ptd.resource_path(root,'bin',env);if ~exist(out,'dir'),mkdir(out);end
    mex('-R2017b','-O',drd_bor_closed_ptd.resource_path(root,'ptd_transport_cuda_mex.cpp'), ...
        '-outdir',out,'-output','ptd_transport_cuda_mex');
end
report=struct('environment',env,'output',out,'self_contained_sources',true);
end
