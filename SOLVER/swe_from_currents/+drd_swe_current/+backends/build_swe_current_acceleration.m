function build_swe_current_acceleration(build_cuda)
% Build additive ring-blocked CPU/CUDA backends and host-specific bindings.
if nargin<1,build_cuda=true;end
backends=fileparts(mfilename('fullpath'));root=fileparts(backends);core=fullfile(root,'+core');
vendor=fullfile(backends,'+native_cpu','vendor','QD');
sources=cellfun(@(s)fullfile(vendor,'src',s), ...
    {'dd_real.cpp','dd_const.cpp','qd_real.cpp','qd_const.cpp','fpu.cpp','bits.cpp','util.cpp'},'UniformOutput',false);
includes={['-I' core],['-I' vendor],['-I' fullfile(vendor,'include')]};
octave=exist('OCTAVE_VERSION','builtin')~=0;host='matlab';if octave,host='octave';end
cpu=fullfile(backends,'+native_cpu','+accelerated','+bin',['+' host]);if ~exist(cpu,'dir'),mkdir(cpu);end
gateway=fullfile(core,'swe_current_accelerated_mex.cpp');
if octave
    mkoctfile('--mex','-O3','-std=c++17','-ffp-contract=off','-fopenmp',includes{:},gateway,sources{:},'-o',fullfile(cpu,'swe_current_accelerated_mex.mex'));
else
    mex('-R2017b','COMPFLAGS=$COMPFLAGS /O2 /openmp /fp:strict /std:c++17',includes{:},gateway,sources{:},'-outdir',cpu,'-output','swe_current_accelerated_mex');
end
cuda=fullfile(backends,'+cuda');
if build_cuda
    command=['"' fullfile(cuda,'build_swe_current_accelerated_windows.bat') '"'];
    [status,output]=system(command);disp(output);assert(status==0,'Accelerated CUDA build failed.');
end
binding=fullfile(cuda,'+bin',['+' host]);if ~exist(binding,'dir'),mkdir(binding);end
if octave
    mkoctfile('--mex','-O3','-std=c++17','-DDRD_CURRENT_CUDA',includes{:},gateway,'-o',fullfile(binding,'swe_current_accelerated_mex.mex'));
else
    mex('-R2017b','COMPFLAGS=$COMPFLAGS /O2 /std:c++17','-DDRD_CURRENT_CUDA',includes{:},gateway,'-outdir',binding,'-output','swe_current_accelerated_mex');
end
end
