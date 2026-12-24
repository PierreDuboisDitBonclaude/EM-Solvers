#pragma once
#include "green_transport_mex.hpp"

namespace drd_green_mex {
inline drd_green_modal::RingOperator ring_operator(const mxArray* spec,mxArray* result,int limbs) {
  drd_green_modal::RingOperator op;
  if(!spec)return op;
  auto n=field(spec,"rows");
  if(!n||mxGetNumberOfElements(n)!=1||!std::isfinite(mxGetScalar(n))||
     mxGetScalar(n)<1||mxGetScalar(n)>2147483647.||mxGetScalar(n)!=std::floor(mxGetScalar(n)))
    mexErrMsgIdAndTxt("green:Operator","Invalid operator size.");
  const mwSize rows=static_cast<mwSize>(mxGetScalar(n));op.count=3*rows;
  op.read=input(field(spec,"stored"),rows);
  if(op.read.real && op.read.limbs!=limbs)mexErrMsgIdAndTxt("green:Operator","Wrong operator precision.");
  mxAddField(result,"ring_operator");
  if(!op.read.real) {
    mxArray* matrix=nullptr;
    op.write=output(matrix,rows,limbs);
    mxSetField(result,0,"ring_operator",matrix);
  } else mxSetField(result,0,"ring_operator",mxCreateDoubleMatrix(0,0,mxREAL));
  return op;
}
}
