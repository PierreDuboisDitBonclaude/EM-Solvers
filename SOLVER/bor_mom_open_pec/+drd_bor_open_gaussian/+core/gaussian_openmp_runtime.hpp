#pragma once
#include <stdexcept>
#include <atomic>
#ifdef _OPENMP
#include <omp.h>
#endif
#if defined(_WIN32) && defined(_OPENMP)
#include <windows.h>
#include <omp.h>
// Import the actual DLL function address, not a MEX-local import thunk.
extern "C" __declspec(dllimport) decltype(omp_get_max_threads) omp_get_max_threads;
#endif
#ifdef max
#undef max
#endif
#ifdef min
#undef min
#endif
namespace drd_gaussian_runtime {
inline std::atomic<int>& observed_threads() { static std::atomic<int> n(1); return n; }
inline void observe_loop() {
#ifdef _OPENMP
  const int n=omp_get_num_threads();
  int old=observed_threads().load(std::memory_order_relaxed);
  while(old<n && !observed_threads().compare_exchange_weak(old,n,std::memory_order_relaxed)) {}
#endif
}
inline void keep_openmp() {
#if defined(_WIN32) && defined(_OPENMP)
  static const bool retained=[]() {
    HMODULE runtime=nullptr;
    if(!GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS|GET_MODULE_HANDLE_EX_FLAG_PIN,
        reinterpret_cast<LPCSTR>(&omp_get_max_threads),&runtime))
      throw std::runtime_error("Cannot retain the actual OpenMP runtime.");
    return true;
  }();
  (void)retained;
#endif
}
inline void begin_call() { keep_openmp(); observed_threads().store(1,std::memory_order_relaxed); }
}
