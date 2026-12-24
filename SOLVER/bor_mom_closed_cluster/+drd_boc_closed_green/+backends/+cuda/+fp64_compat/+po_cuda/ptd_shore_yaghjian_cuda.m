function [E, H, detail] = ptd_shore_yaghjian_cuda( ...
        prepared, targets, phys, settings, mode, radius, ...
        calculate_E, calculate_H, options)
%PTD_SHORE_YAGHJIAN_CUDA Double-Precision direct CUDA PTD backend.

if exist('OCTAVE_VERSION', 'builtin') ~= 0
    [E, H, timing] = drd_boc_closed_green.backends.cuda.fp64_compat.po_cuda.PTDShoreYaghjianCUDAOctave( ...
        targets, prepared, phys, settings, mode, radius, ...
        calculate_E, calculate_H);
else
    threads = round(double(backend_value( ...
        options, 'cuda_thread_count', 64)));
    [E, H, timing] = drd_boc_closed_green.backends.cuda.fp64_compat.po_cuda.PTDShoreYaghjianCUDAMATLAB( ...
        targets, prepared, phys, settings, mode, radius, ...
        calculate_E, calculate_H, threads);
end
detail = timing;
detail.implementation = 'cuda_direct';
end

function value = backend_value(options, name, fallback)
value = fallback;
if isstruct(options) && isfield(options, name) && ~isempty(options.(name))
    value = options.(name);
end
end
