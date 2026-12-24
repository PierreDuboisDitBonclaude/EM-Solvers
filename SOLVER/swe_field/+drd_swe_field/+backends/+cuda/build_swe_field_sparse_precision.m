function report=build_swe_field_sparse_precision()
%BUILD_SWE_FIELD_SPARSE_PRECISION Build only the additive prepared backend.
if ~ispc,error('swe_field:BuildPlatform','This build helper targets Windows.');end
root=fileparts(mfilename('fullpath'));
core=drd_swe_field.resource_path(fileparts(fileparts(root)),'core');
[status,output]=system(['"' fullfile(root,'build_swe_field_sparse_precision_windows.bat') '"']);
if status~=0,error('swe_field:BuildFailed','%s',output);end
name='swe_field_sparse_precision_mex';
if exist('OCTAVE_VERSION','builtin')
    destination=drd_swe_field.resource_path(root,'bin','octave');
    if exist(destination,'dir')~=7,mkdir(destination);end
    previous_path=getenv('PATH');restore_path=onCleanup(@()setenv('PATH',previous_path));
    setenv('PATH',[mkoctfile('-p','BINDIR') pathsep previous_path]);
    mkoctfile('--mex','-O3',fullfile(core,[name '.cpp']),'-o',fullfile(destination,name));
else
    destination=drd_swe_field.resource_path(root,'bin','matlab');
    if exist(destination,'dir')~=7,mkdir(destination);end
    mex('-R2017b','-O',fullfile(core,[name '.cpp']),'-outdir',destination,'-output',name);
end
report=struct('success',true,'build_output',output,'binary_directory',destination);
disp(report);
end
