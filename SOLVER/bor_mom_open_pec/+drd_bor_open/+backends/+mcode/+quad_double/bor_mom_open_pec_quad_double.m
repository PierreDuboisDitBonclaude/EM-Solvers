function [result, info] = bor_mom_open_pec_quad_double(source,target,phys,options)
%BOR_MOM_OPEN_PEC_QUAD_DOUBLE QD modal RWG linear solve.
if nargin<4||isempty(options),options=struct();end
[result,info]=drd_bor_open.core.bor_mom_open_pec_multiprecision(source,target,phys,options,'quad_double');
end
