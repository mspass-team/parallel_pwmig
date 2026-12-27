#ifndef PWMIG_GCLGRID_REMAP_WEIGHTS_PRIVATE_H
#define PWMIG_GCLGRID_REMAP_WEIGHTS_PRIVATE_H

#include <array>
#include "pwmig/gclgrid/gclgrid.h"

// Internal exact containing-cell interpolation shared by scalar migration
// and vector-field accumulation.

namespace pwmig::gclgrid {
bool find_remap_weights(const GCLgrid3d&, const Cartesian_point&,
                        int&, int&, int&, std::array<double, 8>&);
}

#endif
