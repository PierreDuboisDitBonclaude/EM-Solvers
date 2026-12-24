function varargout = native_cpu_call(command, varargin)
%NATIVE_CPU_CALL Invoke the isolated CPU/OpenMP backend.

% This adapter owns binary discovery only. Physical normalization remains
% in the solver-specific backend functions beside this file.

root = fileparts(mfilename('fullpath'));
if exist('OCTAVE_VERSION', 'builtin') ~= 0
    binary_dir = fullfile(root, 'build', ['octave-', OCTAVE_VERSION]);
    binary_file = fullfile(binary_dir, 'drd_native_cpu_oct.oct');
    if exist(binary_file, 'file') == 0
        error('native_cpu_call:Binary', ...
            'Octave backend is not built for version %s.', OCTAVE_VERSION);
    end
    addpath(binary_dir);
    [varargout{1:nargout}] = drd_native_cpu_oct(command, varargin{:});
else
    binary_dir = fullfile(root, 'build', 'matlab');
    binary_file = fullfile(binary_dir, ['drd_native_cpu_mex.', mexext]);
    if exist(binary_file, 'file') == 0
        error('native_cpu_call:Binary', ...
            'MATLAB backend is not built for this platform.');
    end
    addpath(binary_dir);
    [varargout{1:nargout}] = drd_native_cpu_mex(command, varargin{:});
end
end
