function [result, info] = field_combine_fp64_compat(field_stack, coefficients, phys, options)
%FIELD_COMBINE Coherently combine complex fields without external state.
%   [RESULT,INFO] = FIELD_COMBINE(FIELD_STACK,COEFFICIENTS,PHYS,OPTIONS)
%   sums FIELD_STACK along its last dimension. PHYS is accepted for the
%   common solver API but is not used by this algebraic operation.

    if nargin < 3, phys = struct(); end %#ok<NASGU>
    if nargin < 4 || isempty(options), options = struct(); end
    if isfield(options, 'backend_function') && ...
            ~isempty(options.backend_function)
        [result, info] = options.backend_function( ...
            field_stack, coefficients, phys, options);
        return;
    end
    started = tic;
    values = complex(double(field_stack));
    coefficients = complex(double(coefficients(:)));
    if isempty(values) || isempty(coefficients)
        error('field_combine:EmptyInput', 'Fields and coefficients must be nonempty.');
    end
    if ismatrix(values) && numel(coefficients) == 1
        combined = coefficients(1) .* values;
    else
        count = size(values, ndims(values));
        if count ~= numel(coefficients)
            error('field_combine:SizeMismatch', ...
                'The last field dimension must equal the coefficient count.');
        end
        output_size = size(values);
        output_size(end) = [];
        if isscalar(output_size), output_size = [output_size, 1]; end
        combined = complex(zeros(output_size));
        index = repmat({':'}, 1, ndims(values));
        for item = 1:count
            index{end} = item;
            combined = combined + coefficients(item) .* values(index{:});
        end
    end
    result = struct('payload', combined, 'kind', option(options, 'kind', 'field'));
    info = struct('algorithm', 'coherent_sum', 'backend', 'mcode_serial', ...
        'precision', 'fp64', 'elapsed_seconds', toc(started));
end

function value = option(options, name, fallback)
    value = fallback;
    if isstruct(options) && isfield(options, name) && ~isempty(options.(name))
        value = options.(name);
    end
end
