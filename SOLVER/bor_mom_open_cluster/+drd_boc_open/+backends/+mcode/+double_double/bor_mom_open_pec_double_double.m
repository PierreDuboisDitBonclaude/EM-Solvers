function [result, info] = bor_mom_open_pec_double_double(source,target,phys,options)
%BOR_MOM_OPEN_PEC_DOUBLE_DOUBLE DD modal RWG linear solve.
if nargin<4||isempty(options),options=struct();end
[result,info]=drd_boc_open.core.bor_mom_open_pec_multiprecision(source,target,phys,options,'double_double');
end
