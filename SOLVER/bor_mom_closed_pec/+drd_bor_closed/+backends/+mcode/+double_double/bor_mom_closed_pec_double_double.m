function [result, info] = bor_mom_closed_pec_double_double(source,target,phys,options)
%BOR_MOM_CLOSED_PEC_DOUBLE_DOUBLE DD modal RWG linear solve.
if nargin<4||isempty(options),options=struct();end
[result,info]=drd_bor_closed.core.bor_mom_closed_pec_multiprecision(source,target,phys,options,'double_double');
end
