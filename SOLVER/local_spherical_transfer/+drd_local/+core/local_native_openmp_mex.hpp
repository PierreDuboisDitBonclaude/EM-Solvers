#pragma once
#include "mex.h"
#include <cmath>
#include <limits>

inline int local_native_thread_request(const mxArray *value) {
  if (!value) return 0;
  if (!mxIsDouble(value) || mxIsComplex(value) || mxIsSparse(value) ||
      mxGetNumberOfElements(value)!=1)
    mexErrMsgIdAndTxt("local_spherical_transfer:Threads", "Invalid thread count type or size.");
  const double count=mxGetScalar(value);
  if (!std::isfinite(count) || count<0 || count!=std::floor(count) ||
      count>std::numeric_limits<int>::max())
    mexErrMsgIdAndTxt("local_spherical_transfer:Threads", "Thread count must be a nonnegative int32 integer.");
#ifndef _OPENMP
  if (count>1)
    mexErrMsgIdAndTxt("local_spherical_transfer:OpenMPUnavailable", "This native binary was built without OpenMP.");
#endif
  return static_cast<int>(count);
}

inline int local_native_max_threads() {
#ifdef _OPENMP
  return omp_get_max_threads();
#else
  return 1;
#endif
}

inline mxArray *local_native_worker_ids(const std::vector<unsigned char> &used) {
  std::size_t count=0;
  for (auto active:used) count+=active!=0;
  mxArray *result=mxCreateDoubleMatrix(1,count,mxREAL);
  double *ids=mxGetPr(result);
  for (std::size_t id=0,index=0; id<used.size(); ++id)
    if (used[id]) ids[index++]=static_cast<double>(id);
  return result;
}

inline mxArray *local_native_worker_report(int maximum_before) {
  using namespace drd_local_spherical_scaled;
  const char *names[]={"projection_worker_ids","target_worker_ids",
                       "worker_ids","max_threads_before","max_threads_after"};
  mxArray *result=mxCreateStructMatrix(1,1,5,names);
  auto used=last_projection_workers;
  for (std::size_t id=0; id<used.size(); ++id) used[id]|=last_target_workers[id];
  mxSetField(result,0,names[0],local_native_worker_ids(last_projection_workers));
  mxSetField(result,0,names[1],local_native_worker_ids(last_target_workers));
  mxSetField(result,0,names[2],local_native_worker_ids(used));
  mxSetField(result,0,names[3],mxCreateDoubleScalar(maximum_before));
  mxSetField(result,0,names[4],mxCreateDoubleScalar(local_native_max_threads()));
  return result;
}
