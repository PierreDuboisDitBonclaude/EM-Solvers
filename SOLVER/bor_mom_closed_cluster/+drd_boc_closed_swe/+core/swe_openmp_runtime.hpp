#pragma once
#if defined(_WIN32) && defined(_OPENMP)
#include <windows.h>
#include <omp.h>
#include <stdexcept>
extern "C" __declspec(dllimport) decltype(omp_get_max_threads) omp_get_max_threads;
#endif

namespace drd_swe_runtime {
inline void retain_openmp() {
#if defined(_WIN32) && defined(_OPENMP)
  // OpenMP pool threads can outlive a MEX that first loaded their runtime.
  static const bool retained = []() {
    HMODULE runtime = nullptr;
    if (!GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
        GET_MODULE_HANDLE_EX_FLAG_PIN,
        reinterpret_cast<LPCSTR>(&omp_get_max_threads), &runtime))
      throw std::runtime_error("Cannot retain the OpenMP runtime.");
    return true;
  }();
  (void)retained;
#endif
}
}
