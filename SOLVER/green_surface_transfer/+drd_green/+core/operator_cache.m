function value=operator_cache(action,key,value)
% Save only MATLAB-owned arrays, never pointers into a MEX or MPFR runtime.
persistent cached
switch action
    case 'get'
        value=[];
        if ~isempty(cached)&&isequaln(cached.key,key)
            value=cached.value;
        else
            cached=[];
        end
    case 'store'
        cached=struct('key',{key},'value',value);
    case 'clear'
        cached=[];value=[];
    otherwise,error('Green:Cache','Unknown cache operation.');
end
end
