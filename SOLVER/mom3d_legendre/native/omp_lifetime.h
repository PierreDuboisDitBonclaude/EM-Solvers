#pragma once
// MSVC's process-wide OpenMP worker pool can outlive a cleared MEX. Keep
// the runtime (not the solver MEX or any GPU allocations) until process exit.
inline void mom3d_omp_lifetime() {
#if defined(_WIN32) && defined(_MSC_VER) && defined(_OPENMP)
    static const bool available = []() {
        HMODULE module=nullptr;
        return GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_PIN,"vcomp140.dll",&module)!=0;
    }();
    if(!available)mexErrMsgTxt("Cannot retain the Microsoft OpenMP runtime.");
#endif
}
