function library_file = build_cuda()
%BUILD_CUDA Build the shared CUDA matrix assembler on Windows.
    if ~ispc
        error('DRD:BoRMomCudaBuild', ...
            'The current CUDA build helper supports Windows only.');
    end
    folder = fileparts(mfilename('fullpath'));
    output = drd_boc_closed.resource_path(folder, 'build', 'cuda');
    if exist(output, 'dir') == 0, mkdir(output); end
    library_file = drd_boc_closed.resource_path(output, 'drd_bor_mom_closed_cuda.dll');
    nvcc = locate_nvcc();
    vcvars = locate_vcvars();
    source = drd_boc_closed.resource_path(folder, 'bor_mom_modal_cuda.cu');
    batch_file = [tempname, '.bat'];
    file = fopen(batch_file, 'wt');
    if file < 0, error('DRD:BoRMomCudaBuild', 'Cannot create build script.'); end
    fprintf(file, '@echo off\r\n');
    fprintf(file, 'call "%s" >nul\r\n', vcvars);
    fprintf(file, ['"%s" --use-local-env --shared -O3 --std=c++17 ', ...
        '--fmad=false --prec-div=true --prec-sqrt=true ', ...
        '--expt-extended-lambda -o "%s" "%s"\r\n'], ...
        nvcc, library_file, source);
    fprintf(file, 'exit /b %%errorlevel%%\r\n');
    fclose(file);
    [status, output_text] = system(['"', batch_file, '"']);
    delete_if_present(batch_file);
    if status ~= 0 || drd_boc_closed.native('exists', 'backends/native_cpu/fp64_compat/bor_mom_modal_native/native/source_closed/build_cuda.m', library_file, 'file') == 0
        error('DRD:BoRMomCudaBuild', ...
            'CUDA build failed (status %d):\n%s', status, output_text);
    end
    fprintf('Built closed BoR-MoM CUDA backend: %s\n', library_file);
end

function value = locate_nvcc()
    candidates = {drd_boc_closed.resource_path(getenv('CUDA_PATH_V12_6'), 'bin', 'nvcc.exe'), ...
        drd_boc_closed.resource_path(getenv('CUDA_PATH'), 'bin', 'nvcc.exe')};
    value = first_existing(candidates);
    if isempty(value)
        [status, text] = system('where nvcc');
        if status == 0
            lines = strsplit(strtrim(text), {'\r', '\n'});
            value = strtrim(lines{1});
        end
    end
    if isempty(value) || drd_boc_closed.native('exists', 'backends/native_cpu/fp64_compat/bor_mom_modal_native/native/source_closed/build_cuda.m', value, 'file') == 0
        error('DRD:BoRMomCudaBuild', 'nvcc.exe was not found.');
    end
end

function value = locate_vcvars()
    candidates = { ...
        'C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat', ...
        'C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat'};
    value = first_existing(candidates);
    if isempty(value)
        error('DRD:BoRMomCudaBuild', ...
            'A Visual Studio x64 C++ build environment was not found.');
    end
end

function value = first_existing(candidates)
    value = '';
    for index = 1:numel(candidates)
        if ~isempty(candidates{index}) && drd_boc_closed.native('exists', 'backends/native_cpu/fp64_compat/bor_mom_modal_native/native/source_closed/build_cuda.m', candidates{index}, 'file') ~= 0
            value = candidates{index};
            return;
        end
    end
end

function delete_if_present(filename)
    if drd_boc_closed.native('exists', 'backends/native_cpu/fp64_compat/bor_mom_modal_native/native/source_closed/build_cuda.m', filename, 'file') ~= 0, delete(filename); end
end
