#pragma once

#include <cmath>
#include <utility>
#include "mspass/utility/Metadata.h"
#include "mspass/utility/MsPASSError.h"

namespace pwmig::pwmigcore {
inline std::pair<double, double> beam_residual(const mspass::utility::Metadata& beam)
{
  bool has_dux=beam.is_defined("dux");
  bool has_duy=beam.is_defined("duy");
  if(!has_dux && !has_duy)
    return {0.,0.};
  if(has_dux && has_duy)
  {
    double dux=beam.get_double("dux");
    double duy=beam.get_double("duy");
    if(std::isfinite(dux) && std::isfinite(duy))
      return {dux,duy};
  }
  throw mspass::utility::MsPASSError("A migration beam requires a finite dux/duy pair",
                                     mspass::utility::ErrorSeverity::Invalid);
}
}  // namespace pwmig::pwmigcore
