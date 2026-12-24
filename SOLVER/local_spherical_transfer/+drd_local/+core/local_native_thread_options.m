function count = local_native_thread_options(options)
%LOCAL_NATIVE_THREAD_OPTIONS Explicit aliases; zero retains the runtime default.
count = 0;
selected = false;
for name = {'worker_count', 'threads'}
    key = name{1};
    if ~isfield(options, key), continue; end
    value = options.(key);
    if ~isnumeric(value) || ~isreal(value) || ~isscalar(value) || ...
            ~isfinite(value) || value < 0 || value ~= fix(value) || ...
            value > double(intmax('int32'))
        error('local_spherical_transfer:Threads', ...
            '%s must be a nonnegative integer <= intmax(''int32'').', key);
    end
    value = double(value);
    if selected && count ~= value
        error('local_spherical_transfer:Threads', ...
            'worker_count and threads must agree when both are supplied.');
    end
    count = value;
    selected = true;
end
end
