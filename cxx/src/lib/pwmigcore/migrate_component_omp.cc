#include "beam_geometry.h"
#include <algorithm>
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

// Estimate interference on the migrated scattering plane before the ray
// grid is interpolated. Never estimate precision from the candidate pulse.
static void transverse_precision(PWMIGfielddata& field, double guard_km, bool polarized)
{
  struct Power { double t=0., r=0., tr=0.; int count=0; };
  struct Ray { int i,j; vector<Power> bins; Power total; vector<double> weight; };
  const auto depth_bin = [&](int i, int j, int k) {
    const double depth=field.depth(i,j,k);
    if (!std::isfinite(depth) || depth>6500.)
      throw MsPASSError("Invalid Earth depth for transverse precision",ErrorSeverity::Invalid);
    return static_cast<int>(std::max(0.,depth)/guard_km);
  };
  vector<Ray> rays;
  int nbins=0;
  for(int i=0;i<field.n1;++i)
    for(int j=0;j<field.n2;++j)
    {
      Ray ray{i,j,{},{},{}};
      for(int k=0;k<field.n3;++k)
      {
        const auto v=field.val[i][j][k];
        if (!(v[5]>0.)) continue;
        const int b=depth_bin(i,j,k);
        if (b>=static_cast<int>(ray.bins.size())) ray.bins.resize(b+1);
        const double t=v[0]/v[5], r=v[1]/v[5];
        if (!std::isfinite(t*t) || !std::isfinite(r*r))
          throw MsPASSError("Nonfinite transverse precision input",ErrorSeverity::Invalid);
        for (auto a : {&ray.bins[b], &ray.total})
        {
          a->t+=t*t;
          a->r+=r*r;
          a->tr+=t*r;
          ++a->count;
        }
      }
      if (ray.total.count)
      {
        nbins=std::max(nbins,static_cast<int>(ray.bins.size()));
        ray.weight.assign(ray.bins.size(),1.);
        rays.push_back(std::move(ray));
      }
    }
  // Hold out this block and its neighbours on every ray. The median
  // principal power stabilizes the inverse for polarized arrivals.
  vector<double> principal;
  vector<pair<double*,double>> estimates;
  for(int b=0;b<nbins;++b)
  {
    principal.clear();
    estimates.clear();
    for(auto& ray : rays)
    {
      const int n=static_cast<int>(ray.bins.size());
      if (b>=n || !ray.bins[b].count) continue;
      Power p=ray.total;
      for(int h=std::max(0,b-1);h<=b+1 && h<n;++h)
      {
        const auto& a=ray.bins[h];
        p.t-=a.t; p.r-=a.r; p.tr-=a.tr; p.count-=a.count;
      }
      if (p.count>0)
      {
        // Eigenpowers of the uncentred shear second moment. A polarized
        // arrival at any angle (including pure SH) has zero minor power.
        if (!polarized)
        {
          principal.push_back(std::max(0.,p.r)/p.count);
          estimates.emplace_back(&ray.weight[b],std::max(0.,p.t)/p.count);
          continue;
        }
        const double mean=0.5*(p.t+p.r)/p.count;
        const double split=std::hypot(0.5*(p.t-p.r),p.tr)/p.count;
        principal.push_back(std::max(0.,mean+split));
        estimates.emplace_back(&ray.weight[b],std::max(0.,mean-split));
      }
    }
    if (principal.empty()) continue;
    auto mid=principal.begin()+principal.size()/2;
    std::nth_element(principal.begin(),mid,principal.end());
    const double floor=*mid;
    if (floor>0.)
      for(const auto& entry : estimates)
        *entry.first=floor/(floor+entry.second);
  }
  for(const auto& ray : rays)
    for(int k=0;k<field.n3;++k)
    {
      auto v=field.val[ray.i][ray.j][k];
      if (!(v[5]>0.)) continue;
      const int b=depth_bin(ray.i,ray.j,k);
      for(int c : {0,1,2,5}) v[c]*=ray.weight[b];
    }
}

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
  const double guard = control.is_defined("transverse_guard_km")
    ? control.get_double("transverse_guard_km") : 0.;
  if (!std::isfinite(guard) || guard<0. || (guard>0. && guard<1.))
    throw MsPASSError("transverse_guard_km must be zero or at least 1 km",
                      ErrorSeverity::Invalid);
  const bool matched = guard>0. || station_plane || psf ||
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
  if (guard>0.)
    transverse_precision(pwdgrid,guard,control.is_defined("preserve_polarized_shear")
      && control.get_bool("preserve_polarized_shear"));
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
