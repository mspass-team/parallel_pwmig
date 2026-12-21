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
#include "pwmig/pwmigcore/PWMIGmigrated_seismogram.h"
#include "pwmig/pwmigcore/SlownessVectorMatrix.h"

namespace pwmig::pwmigcore
{
using namespace std;
using namespace pwmig::gclgrid;
using namespace pwmig::seispp;
using namespace pwmig::pwmigcore;
using namespace mspass::seismic;
using namespace mspass::utility;

namespace {
std::pair<double, double> beam_residual(const Metadata& beam)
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
  throw MsPASSError("migrate_component: beam requires a finite dux/duy pair",
                    ErrorSeverity::Invalid);
}
}  // namespace

template <class Incident>
PWMIGfielddata migrate_component_impl(ThreeComponentEnsemble& d,
  GCLgrid& parent,
    Incident& TPgrid,
      SlownessVectorMatrix& VPsvm,
         GCLscalarfield3d& Us3d,
           VelocityModel_1d& Vp1d,
             VelocityModel_1d& Vs1d,
               Metadata& control)
{

  int nmembers;
  nmembers = d.member.size();
  /* Perhaps should throw an exception here, but an empty ensemble should
  be allowed and handled seamlessly*/
  if(nmembers==0)
      return PWMIGfielddata();
  double tmax,zmax,dt;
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
  SlownessVectorMatrix scattered(VPsvm);
  for(int i=0; i<scattered.rows(); ++i)
    for(int j=0; j<scattered.columns(); ++j)
    {
      auto p=VPsvm(i,j);
      scattered.set_slowness(SlownessVector(p.ux+residual.first,
        p.uy+residual.second,p.azimuth()),i,j);
    }
  std::unique_ptr<GCLscalarfield3d> raygrid(
      Build_GCLraygrid(parent,scattered,Vs1d,zmax,VPVSmax*tmax,dt*VPVSmax));
  PWMIGfielddata pwdgrid(*raygrid);
  //omp_set_num_threads(8);
  //#pragma omp parallel for
  for(int m=0;m<nmembers;++m)
  {
    // Keep the legacy base-phase correction tied to incident slowness.
    // The S beam follows the displaced ray grid above.
    auto beam=d.member[m];
    if(beam.live())
    {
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
      dout = TPgrid.migrate(beam, parent, *raygrid, Us3d,
                            Vp1d, Vs1d, control);
    } else {
      dout = migrate_one_seismogram(beam, parent, *raygrid, TPgrid,
                                     Us3d, Vp1d, Vs1d, control);
    }
    pwdgrid.accumulate(dout);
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
}  //end namespace
