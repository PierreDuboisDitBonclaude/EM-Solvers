function report = build_swe_prepared_cuda()
%BUILD_SWE_PREPARED_CUDA Rebuild the solver-local prepared CUDA implementations.
root = fileparts(mfilename('fullpath'));
if ~ispc, error('swe_prepared_cuda:platform','This build helper targets Windows.'); end
[status, output] = system(['"' drd_boc_closed_swe.resource_path(root,'build_swe_prepared_cuda_windows.bat') '"']);
if status ~= 0, error('swe_prepared_cuda:build','%s',output); end
if exist('OCTAVE_VERSION','builtin')
    environment='octave';
else
    environment='matlab';
end
out=drd_boc_closed_swe.resource_path(root,'native','bin',environment);
if ~exist(out,'dir'), mkdir(out); end
names={'swe_cuda_catalog_points_mex','swe_cuda_horizontal_band_optimized_points_mex', ...
    'swe_cuda_sparse_m_points_mex','swe_cuda_sparse_m_farfield_mex'};
for i=1:numel(names)
    source=drd_boc_closed_swe.resource_path(root,'native','src',[names{i} '.cpp']);
    if strcmp(environment,'octave')
        old_path=getenv('PATH');
        cleanup=onCleanup(@()setenv('PATH',old_path));
        setenv('PATH',[drd_boc_closed_swe.native('call', 'backends/cuda/fp64_compat/swe_prepared_cuda/build_swe_prepared_cuda.m', '__octave_config_info__','bindir') pathsep old_path]);
        mkoctfile('--mex','-O3',source,'-o',drd_boc_closed_swe.resource_path(out,names{i}));
        clear cleanup;
    else
        mex('-R2017b','-O',source,'-outdir',out,'-output',names{i});
    end
end
report=struct('success',true,'environment',environment,'output_directory',out);
disp(report);
end
