#include "beam_geometry.h"
#include <cmath>
#include <memory>
#include <utility>
#include <type_traits>
//#include <omp.h>
// used only for debug - remove when finished
//#include <iostream>
//using namespace std;
#include "mspass/utility/Metadata.h"
#include "mspass/seismic/Seismogram.h"
#include "mspass/seismic/Ensemble.h"
#include "pwmig/gclgrid/gclgrid.h"
#include "pwmig/seispp/VelocityModel_1d.h"
#include "pwmig/pwmigcore/PWMIGmigrated_seismogram.h"
#include "pwmig/pwmigcore/pwmig.h"
#include "pwmig/pwmigcore/SlownessVectorMatrix.h"

namespace pwmig::pwmigcore
{
using namespace std;
using namespace pwmig::gclgrid;
using namespace pwmig::seispp;
using namespace pwmig::pwmigcore;
using namespace mspass::seismic;
using namespace mspass::utility;

template <class Incident>
PWMIGfielddata migrate_component_impl(ThreeComponentEnsemble& d,
  GCLgrid& parent,
    Incident& TPgrid,
      SlownessVectorMatrix& VPsvm,
         GCLscalarfield3d& Us3d,
           VelocityModel_1d& Vp1d,
             VelocityModel_1d& Vs1d,
               Metadata& control, const GCLvectorfield3d* traced=nullptr)
{

  int nmembers;
  nmembers = d.member.size();
  /* Perhaps should throw an exception here, but an empty ensemble should
  be allowed and handled seamlessly*/
  if(nmembers==0)
      return PWMIGfielddata();
  double tmax,zmax,dt;
  const bool psf = control.is_defined("use_residual_psf_weighting") &&
    control.get_bool("use_residual_psf_weighting");
  const bool station_plane = control.is_defined("use_station_plane_decomposition") &&
    control.get_bool("use_station_plane_decomposition");
  if (psf && station_plane)
    throw MsPASSError("Station-plane decomposition and scalar PSF weighting are mutually exclusive",
                      ErrorSeverity::Invalid);
  const bool matched = station_plane || psf ||
    (control.is_defined("use_matched_stack_normalization") &&
      control.get_bool("use_matched_stack_normalization"));
  const double VPVSmax(2.0);
  zmax=control.get_double("maximum_depth");
  tmax=control.get_double("maximum_time_lag");
  dt=control.get_double("data_sample_interval");
  // One component has one residual slowness across pseudostations.
  // VPsvm is the independently computed incident P slowness.  A beam
  // traced with that matrix alone incorrectly backprojects every residual
  // component on the zero-residual S paths.
  std::pair<double,double> residual{0.,0.};
  bool found_live=false;
  for(const auto& beam : d.member)
  {
    if(beam.dead()) continue;
    const bool decomposed = beam.is_defined("station_plane_damping");
    if (station_plane != decomposed)
      throw MsPASSError("Station-plane migration mode must match the preprocessing of all live beams",
                        ErrorSeverity::Invalid);
    if (decomposed)
    {
      const double damping=beam.get_double("station_plane_damping");
      if (!std::isfinite(damping) || damping<=0.0 || beam.is_defined("residual_psf_weight"))
        throw MsPASSError("Invalid or conflicting station-plane preprocessing metadata",
                          ErrorSeverity::Invalid);
    }
    const auto value=beam_residual(beam);
    if(found_live && value!=residual)
      throw MsPASSError(
        "migrate_component: all live members must have the same dux/duy",
        ErrorSeverity::Invalid);
    residual=value;
    found_live=true;
  }
  if(VPsvm.rows()!=parent.n1 || VPsvm.columns()!=parent.n2)
    throw MsPASSError("migrate_component: incident slowness grid shape mismatch",
                      ErrorSeverity::Invalid);
  std::unique_ptr<GCLscalarfield3d> raygrid;
  if(traced)
  {
    if((traced->nv!=9 && traced->nv!=17) || !traced->val ||
       traced->n1!=parent.n1 ||
       traced->n2!=parent.n2 || traced->n3<2 || !(parent==*traced))
      throw MsPASSError("migrate_component_traced: invalid traced receiver grid",
                        ErrorSeverity::Invalid);
    raygrid=std::make_unique<GCLscalarfield3d>(
        static_cast<const GCLgrid3d&>(*traced));
    raygrid->compute_extents();
  }
  else
  {
    SlownessVectorMatrix scattered(VPsvm);
    for(int i=0; i<scattered.rows(); ++i)
      for(int j=0; j<scattered.columns(); ++j)
      {
        auto p=VPsvm(i,j);
        scattered.set_slowness(SlownessVector(p.ux+residual.first,
          p.uy+residual.second,p.azimuth()),i,j);
      }
    raygrid.reset(Build_GCLraygrid(parent,scattered,Vs1d,zmax,VPVSmax*tmax,dt*VPVSmax));
  }
  PWMIGfielddata pwdgrid(*raygrid, matched);
  //omp_set_num_threads(8);
  //#pragma omp parallel for
  for(int m=0;m<nmembers;++m)
  {
    // Keep the legacy base-phase correction tied to incident slowness.
    // The S beam follows the displaced ray grid above.
    auto beam=d.member[m];
    double beam_weight = 1.0;
    if(beam.live())
    {
      if (psf)
      {
        beam_weight = beam.get_double("residual_psf_weight");
        if (!(beam_weight > 0.0 && beam_weight <= 1.0))
          throw MsPASSError("residual_psf_weight must be in (0, 1]", ErrorSeverity::Invalid);
      }
      const auto i=beam.get_int("ix1"), j=beam.get_int("ix2");
      if(i<0 || i>=parent.n1 || j<0 || j>=parent.n2)
        throw MsPASSError("migrate_component: beam pseudostation index is outside the parent grid",
                          ErrorSeverity::Invalid);
      const auto p=VPsvm(i,j);
      beam.put("ux0",p.ux);
      beam.put("uy0",p.uy);
    }
    PWMIGmigrated_seismogram dout;
    if constexpr (std::is_same_v<Incident, ReceiverTimedPGrid>) {
      if(traced)
        dout = TPgrid.migrate_traced(beam, parent, *raygrid, Us3d,
                                    Vp1d, Vs1d, control, *traced);
      else
        dout = TPgrid.migrate(beam, parent, *raygrid, Us3d,
                              Vp1d, Vs1d, control);
    } else {
      dout = migrate_one_seismogram(beam, parent, *raygrid, TPgrid,
                                     Us3d, Vp1d, Vs1d, control);
    }
    pwdgrid.accumulate(dout, beam_weight);
  }
  return pwdgrid;
}
PWMIGfielddata migrate_component(ThreeComponentEnsemble& d,
  GCLgrid& parent,
    GCLscalarfield3d& TPgrid,
      SlownessVectorMatrix& VPsvm,
         GCLscalarfield3d& Us3d,
           VelocityModel_1d& Vp1d,
             VelocityModel_1d& Vs1d,
               Metadata& control)
{
  return migrate_component_impl(d, parent, TPgrid, VPsvm, Us3d, Vp1d, Vs1d, control);
}
PWMIGfielddata migrate_component(ThreeComponentEnsemble& d,
  GCLgrid& parent,
    ReceiverTimedPGrid& TPgrid,
      SlownessVectorMatrix& VPsvm,
         GCLscalarfield3d& Us3d,
           VelocityModel_1d& Vp1d,
             VelocityModel_1d& Vs1d,
               Metadata& control)
{
  return migrate_component_impl(d, parent, TPgrid, VPsvm, Us3d, Vp1d, Vs1d, control);
}
PWMIGfielddata migrate_component_traced(
    ThreeComponentEnsemble& d, GCLgrid& parent, ReceiverTimedPGrid& TPgrid,
    SlownessVectorMatrix& VPsvm, GCLscalarfield3d& Us3d,
    VelocityModel_1d& Vp1d, VelocityModel_1d& Vs1d, Metadata& control,
    const GCLvectorfield3d& traced)
{
  return migrate_component_impl(d,parent,TPgrid,VPsvm,Us3d,Vp1d,Vs1d,
                                control,&traced);
}
}  //end namespace
