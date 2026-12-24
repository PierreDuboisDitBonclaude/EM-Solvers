#pragma once
#include "../../../+core/green_modal_native_core.hpp"
#include "green_mpfr_transport.hpp"

// Compatibility include; the readable modal physics lives in core.
namespace drd_green_modal_mpfr {
using Core = drd_green_modal::Core<drd_green_mpfr::Traits>;
}
