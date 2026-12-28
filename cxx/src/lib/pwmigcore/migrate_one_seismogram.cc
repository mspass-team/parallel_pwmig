#include "pwmig/gclgrid/remap_weights_private.h"
#include "beam_geometry.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <locale>
#include <sstream>
#include <utility>
#include <memory>
#include <stdexcept>
#include "mspass/seismic/Seismogram.h"
#include "mspass/utility/dmatrix.h"
#include "pwmig/gclgrid/gclgrid.h"
#include "pwmig/seispp/VelocityModel_1d.h"
#include "pwmig/pwmigcore/PWMIGmigrated_seismogram.h"
#include "pwmig/pwmigcore/pwmig.h"
#include "pwmig/seispp/interpolator1d.h"
#include "pwmig/pwmigcore/Ray_Transformation_Operator.h"
namespace pwmig::pwmigcore {
using namespace mspass::utility;
using namespace mspass::seismic;
using namespace pwmig::pwmigcore;
using namespace pwmig::gclgrid;
using namespace pwmig::seispp;
using INTERPOLATOR1D::linear_vector;
using INTERPOLATOR1D::regular_lookup;

namespace {
struct BeamRayKernel
{
  size_t nt=0;
  bool shared=false;
  long double shared_power=0.0;
  std::vector<double> depth, delay, gain, taps;

  bool read(const std::string& text, double beam_dt)
  {
    std::istringstream stream(text);
    stream.imbue(std::locale::classic());
    size_t version, nz;
    double dt;
    if (!(stream >> version >> dt >> nz >> nt) || (version<1 || version>3)
        || dt!=beam_dt || nz==0 || nt==0 || nt%2==0 || nt>text.size()
        || (version==1 ? nz>text.size()/nt : nz>text.size()/version))
      return false;
    shared = version>=2 || nz==1;
    if (version==3)
      gain.resize(nz);
    depth.resize(nz);
    delay.resize(nz);
    taps.resize(shared ? nt : nz*nt);
    const auto read_taps = [&](size_t start) {
      for (size_t tap=0; tap<nt; ++tap)
        if (!(stream >> taps[start+tap]) || !std::isfinite(taps[start+tap]))
          return false;
      return true;
    };
    // Versions 2 and 3 store a shared response before the depth table.
    // Version 3 also gives a signed multiplier at each depth knot.
    if (version>=2 && !read_taps(0))
      return false;
    for (size_t row=0; row<nz; ++row)
    {
      if (!(stream >> depth[row] >> delay[row]) || !std::isfinite(depth[row])
          || !std::isfinite(delay[row]) || (row>0 &&
          (depth[row]<=depth[row-1] || !std::isfinite(depth[row]-depth[row-1]))))
        return false;
      if (version==3 && (!(stream >> gain[row]) || !std::isfinite(gain[row])))
        return false;
      if (version==1 && !read_taps(row*nt))
        return false;
    }
    if (shared)
      for (long double coefficient : taps)
        shared_power+=coefficient*coefficient;
    return (stream >> std::ws).eof();
  }

  bool identity() const
  {
    return depth.size()==1 && nt==1 && delay[0]==0.0 && taps[0]==1.0
      && (gain.empty() || gain[0]==1.0);
  }

  bool bracket(double z, size_t& lower, size_t& upper, double& fraction) const
  {
    lower=upper=0;
    fraction=0.0;
    if (depth.size()==1)
      return true;
    if (!std::isfinite(z) || z<depth.front() || z>depth.back())
      return false;
    upper=std::lower_bound(depth.begin(), depth.end(), z)-depth.begin();
    if (depth[upper]==z)
      lower=upper;
    else
    {
      lower=upper-1;
      fraction=(z-depth[lower])/(depth[upper]-depth[lower]);
    }
    return true;
  }
};

using Direction = std::array<double,3>;

Direction difference(const Cartesian_point& a, const Cartesian_point& b)
{
  return {a.x1-b.x1, a.x2-b.x2, a.x3-b.x3};
}

double dot(const Direction& a, const Direction& b)
{
  return a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
}

Direction cross(const Direction& a, const Direction& b)
{
  return {a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]};
}

Direction unit(Direction a)
{
  const double length = std::hypot(a[0],a[1],a[2]);
  if (length==0.0 || !std::isfinite(length))
    throw MsPASSError("Invalid direction in S polarization transport",
                      ErrorSeverity::Invalid);
  for (double& x : a)
    x /= length;
  return a;
}

void parallel_transport_s(dmatrix& data, GCLgrid& parent,
                          const GCLvectorfield3d& ray, int i, int j,
                          const dmatrix& p, const dmatrix& s)
{
  const int top=ray.n3-1;
  const auto origin=parent.gtoc(0.0,0.0,0.0);
  const auto station=parent.geo_coordinates(i,j);
  const auto east=unit(difference(parent.gtoc(0.0,station.lon+M_PI/2.0,1.0),origin));
  const auto vertical=unit(difference(parent.get_coordinates(i,j),origin));
  std::array<Direction,3> axes{east,cross(vertical,east),vertical};
  const auto outgoing = [&s](int k) {
    return unit({s(0,k),s(1,k),s(2,k)});
  };
  auto previous=ray.val[i][j][top][8]==1.0 ? outgoing(0)
    : unit(difference(ray.get_coordinates(i,j,top),ray.get_coordinates(i,j,top-1)));
  for (int k=0; k<=top; ++k)
  {
    const int index=top-k;
    if (ray.val[i][j][index][8]==0.0)
      continue;

    const auto current=outgoing(k);
    const auto rotation=cross(previous,current);
    const double denominator=1.0+dot(previous,current);
    if (denominator<=1.0e-12)
      throw MsPASSError("Antiparallel adjacent S directions cannot be transported",
                        ErrorSeverity::Invalid);
    // Rodrigues rotation written using the unnormalized rotation axis.
    for (auto& axis : axes)
    {
      const auto first=cross(rotation,axis);
      const auto second=cross(rotation,first);
      for (int n=0; n<3; ++n)
        axis[n] += first[n]+second[n]/denominator;
    }
    previous=current;

    const auto incident=unit({p(0,k),p(1,k),p(2,k)});
    auto transverse=cross(incident,current);
    if (dot(transverse,transverse)<1.0e-14)
    {
      const auto up=unit(difference(ray.get_coordinates(i,j,index),origin));
      transverse=cross(current,up);
      if (dot(transverse,transverse)<1.0e-14)
        transverse=cross(current,axes[1]);
    }
    transverse=unit(transverse);
    const auto radial=cross(current,transverse);
    Direction signal{};
    for (int n=0; n<3; ++n)
      for (int component=0; component<3; ++component)
        signal[n] += axes[component][n]*data(component,k);
    data(0,k)=dot(transverse,signal);
    data(1,k)=dot(radial,signal);
    data(2,k)=dot(current,signal);
  }
}
}

/* The GCL interfaces include legacy non-const point queries. */
static PWMIGmigrated_seismogram migrate_ray(Seismogram& pwdata,
    GCLgrid& parent,
      GCLscalarfield3d& raygrid,
        GCLscalarfield3d& TPgrid,
           GCLscalarfield3d& Us3d,
             VelocityModel_1d& Vp1d,
               VelocityModel_1d& Vs1d,
                 Metadata& control, bool receiver_timed,
                 const GCLvectorfield3d* traced=nullptr)
{
  int k;  // primary depth index in loops.  Defined outside loops for error logging
  int kk;   // used repeatedly as an index in z running the reverse of index k
  string algname("migrate_one_seismogram");  // used in elog messages as algorithm name
  /* This gets a bit messy to mesh with special class we return that isn't
  quite a Seismogram. */
  if(pwdata.dead())
  {
    PWMIGmigrated_seismogram deadguy;
    if(pwdata.is_defined("ix1"))
    {
      deadguy.ix1=pwdata.get_int("ix1");
    }
    if(pwdata.is_defined("ix2"))
    {
      deadguy.ix2=pwdata.get_int("ix2");
    }
    deadguy.elog=pwdata.elog;
    /* Make sure he is dead*/
    deadguy.live=false;
    return deadguy;
  }
  /*
  std::cout << "Debug migrate_one_seismogram:  "
  << " pwdata.live="<<pwdata.live()<<std::endl;
  */
  /* These two metadata gets are closely linked to a map function used
  in the python functoin that calls this one.   The names here must match
  that functions usage or we will surely abort.*/
  double ux,uy;
  ux=pwdata.get_double("ux0");
  uy=pwdata.get_double("uy0");
  const SlownessVector incident(ux, uy);
  /* The contents of this function in the original pwmig C++ program were
  the innermost of 3 loops used to compute the GRT migration.   The following
  set of parameters are here extracted from the Metadata container passed
  through the arg with the symbol control.   The contents are not tested for
  validity here for efficiency.  Callers should guarantee that the control
  container has data linked to the keys used here.  That means the input
  should be validated with a python verify function that is planned for
  inclusion in this package.

  I expect to also many of the parameters here also fetching in the top level
  control function for the python script function that drives pwmig and replaces
  the c++ main.   That should further guarantee the following set of gets
  to not throw exceptions */
  bool use_3d_vmodel=control.get_bool("use_3d_velocity_model");
  bool use_grt_weights=control.get_bool("use_grt_weights");
  bool stack_only=control.get_bool("stack_only");
  const bool ps_phase_gradient = use_grt_weights && !stack_only &&
    control.is_defined("ps_phase_gradient") &&
    control.get_bool("ps_phase_gradient");
  if (ps_phase_gradient && !receiver_timed)
    throw MsPASSError("ps_phase_gradient requires receiver-timed Ps migration",
                      ErrorSeverity::Invalid);
  const bool transport_s_polarization = control.is_defined("transport_s_polarization") &&
    control.get_bool("transport_s_polarization");
  if (transport_s_polarization && !traced)
    throw MsPASSError("transport_s_polarization requires a traced S path",
                      ErrorSeverity::Invalid);
  int border_pad = control.get_int("border_padding");
	double zpad = control.get_double("depth_padding_multiplier");
  //bool rcomp_wt=control.get_bool("recompute_weight_functions");
	int nwtsmooth=control.get_int("weighting_function_smoother_length");
	bool smooth_wt;
	if(nwtsmooth<=0)
		smooth_wt=false;
	else
		smooth_wt=true;
  double dux=control.get_double("slowness_grid_deltau");
  double duy=dux;   // For this implementation slowness increments are the same in x and y
  double dz=control.get_double("ray_trace_depth_increment");
  /* End get calls on control container */

  int n3=raygrid.n3;
  double zmaxray=0.0;
  vector<double> Stime(n3), SPtime(n3);
  double t0,dt;
  t0=pwdata.t0();
  dt=pwdata.dt();
  /* first decide in which grid cell to place this seismogram
  WARNING:  don't use i, and j as loop indices as is common in the rest of
  this function */
  int i,j,gridid;
  i = pwdata.get_int("ix1");
  j = pwdata.get_int("ix2");
  gridid=pwdata.get_int("gridid");
  /* Original pwmig had a static option here.  As a module in mspass it
  would be far better to apply statics as a mspass operator */
  if( (i<0) || (i>=raygrid.n1) || (j<0) || (j>=raygrid.n2) )
  {
    /* We have this condition throw an exception because it only happens if
    something is corrupted in the data or there is a fatal mismatch of parameters.
    The planned parameter checker should test for this condition*/
    stringstream ss;
    ss << "migrate_one_seismogram:  grid index of data = ("
      << i << ","<< j
      << "is outside range of grid." <<endl
      << "Check grid definitions in database and pf"<<endl;
    throw MsPASSError(ss.str(),ErrorSeverity::Fatal);
  }
  /* We create the output now so we can post error messages to the
  elog of this object that is what we return*/
  PWMIGmigrated_seismogram result(i,j,n3);
  const int samples = pwdata.u.columns();
  const double endtime = t0 + dt * (samples > 0 ? samples - 1 : 0);
  if (samples < 1 || pwdata.npts() != static_cast<size_t>(samples) ||
      pwdata.u.rows() != 3 ||
      !std::isfinite(t0) || !std::isfinite(dt) || dt <= 0.0 ||
      !std::isfinite(endtime) || (samples > 1 && endtime <= t0))
  {
    result.elog.log_error(algname, "Invalid live beam sampling or data dimensions",
                          ErrorSeverity::Invalid);
    return result;
  }
  std::vector<std::pair<double,double>> beam_support;
  if (pwdata.is_defined("pwstack_support"))
  {
    bool valid = true;
    try
    {
      std::istringstream runs(pwdata.get_string("pwstack_support"));
      runs.imbue(std::locale::classic());
      while (!(runs >> std::ws).eof())
      {
        double first, last;
        if (!(runs >> first >> last) || !std::isfinite(first) || !std::isfinite(last)
            || first>last || (!beam_support.empty() && first<=beam_support.back().second))
        {
          valid = false;
          break;
        }
        beam_support.emplace_back(first,last);
      }
    }
    catch (const MsPASSError&)
    {
      valid = false;
    }
    if (!valid || beam_support.empty())
    {
      result.elog.log_error(algname, "Invalid pwstack_support intervals",
                            ErrorSeverity::Invalid);
      return result;
    }
  }
  BeamRayKernel kernel;
  bool apply_kernel = false;
  if (pwdata.is_defined("pwmig_ray_kernel"))
  {
    bool valid=false;
    try
    {
      valid=kernel.read(pwdata.get_string("pwmig_ray_kernel"),dt);
    }
    catch (const MsPASSError&) {}
    if (!valid)
    {
      result.elog.log_error(algname, "Invalid pwmig_ray_kernel table or sample interval",
                            ErrorSeverity::Invalid);
      return result;
    }
    if (traced && std::any_of(kernel.delay.begin(), kernel.delay.end(),
                             [](double delay){return delay!=0.0;}))
      throw MsPASSError("Traced total lags require zero ray kernel delay",
                        ErrorSeverity::Invalid);
    apply_kernel=!kernel.identity();
  }
  if (!traced && (border_pad < 0 || raygrid.n3 < 2 ||
      TPgrid.n1 < 2 || TPgrid.n2 < 2 || TPgrid.n3 < 2 ||
      i >= TPgrid.n1 || j >= TPgrid.n2 ||
      border_pad >= TPgrid.n1 - i || border_pad >= TPgrid.n2 - j ||
      (receiver_timed &&
       (TPgrid.n1 - raygrid.n1 != 2LL * border_pad ||
        TPgrid.n2 - raygrid.n2 != 2LL * border_pad))))
  {
    result.elog.log_error(algname,
      "S-ray index and border padding do not identify a valid P travel-time grid path",
      ErrorSeverity::Invalid);
    return result;
  }
  dmatrix gradTs(3,n3), gradTp(3,n3), nup(3,n3);
  vector<double> zP(n3);
  const bool split_shear = traced && traced->nv==17;
  if(traced)
  {
    const auto station=parent.get_coordinates(i,j);
    const int top=n3-1;
    if(std::hypot(raygrid.x1[i][j][top]-station.x1,
                  raygrid.x2[i][j][top]-station.x2,
                  raygrid.x3[i][j][top]-station.x3)>1.e-7)
      throw MsPASSError("migrate_component_traced: displaced receiver endpoint",
                        ErrorSeverity::Invalid);
    for(int k=0;k<n3;++k)
    {
      const int kk=n3-1-k;
      const double* v=traced->val[i][j][kk];
      const double pn=std::hypot(v[1],v[2],v[3]);
      const double sn=std::hypot(v[4],v[5],v[6]);
      zP[k]=raygrid.depth(i,j,kk);
      if(!std::all_of(v,v+9,[](double x){return std::isfinite(x);}) ||
         !std::isfinite(zP[k]) || (k>0 && zP[k]<=zP[k-1]) ||
         !(pn>0.0 && sn>0.0) || v[7]<0.0 ||
         !(v[8]==0.0 || v[8]==1.0))
        throw MsPASSError("migrate_component_traced: invalid path sample",
                          ErrorSeverity::Invalid);
      if (split_shear && v[8]==1.0)
      {
        const Direction fast{v[11],v[12],v[13]};
        const Direction slow{v[14],v[15],v[16]};
        constexpr double axis_tolerance=1.e-7;
        if (!std::all_of(v+9,v+17,[](double x){return std::isfinite(x);}) ||
            v[9]>v[10] ||
            std::abs(dot(fast,fast)-1.0)>axis_tolerance ||
            std::abs(dot(slow,slow)-1.0)>axis_tolerance ||
            std::abs(dot(fast,slow))>axis_tolerance)
          throw MsPASSError("migrate_component_traced: invalid split shear shifts or axes",
                            ErrorSeverity::Invalid);
      }
      SPtime[k]=v[8]==1.0 ? v[0] : std::numeric_limits<double>::quiet_NaN();
      for(int l=0;l<3;++l)
      {
        gradTp(l,k)=v[1+l];
        gradTs(l,k)=v[4+l];
        nup(l,k)=gradTp(l,k)/pn;
      }
    }
  }
  else
  {
    /*
    std::cout << "Debug migrate_one_seismogram:  "
    << "result created with n3="<<n3<<std::endl;
    */
    // We need a reference ray for the incident wavefield.
    // This ray is chopped up and transformed to GCLgrid coordinates
    // in the integration loop below.  We compute it here to
    // avoid constantly recomputing it
    zmaxray = raygrid.depth(i,j,0);
    zmaxray *= zpad;                      // Small upward adjustment to avoid rubber banding
    // problems in 3d media

    // Now compute a series of vectorish quantities that
    // are parallel with the ray path associated with the
    // current seismogram (i,j).  First we compute the S wave
    // travel time down this ray path (i.e. ordered from surface down)
    Stime = compute_Stime(Us3d,i,j,raygrid,use_3d_vmodel);
    /*
    std::cout << "Debug migrate_one_seismogram:  "
    << "compute_Stime return vector of length="<<Stime.size()<<endl;
    */
    // Now we compute the gradient in the S ray travel time
    // for each point on the ray.  Could have been done with
    // less memory use in the loop below, but the simplification
    // it provides seems useful to me.  Note this is a 3xn3 matrix
    // like gradTp that is filled inside the loop
    gradTs=compute_gradS(raygrid,i,j,Vs1d);
    /*
    std::cout << "Debug migrate_one_seismogram:  "
    << "Number of columns in matrix returned by compute_gradS="<<gradTs.columns()<<std::endl;
    */



    // Now loop over each point on this ray computing the
    // p wave path and using it to compute the P time and
    // fill the vector gradP matrix
    // Note the double index, one running forward (k) and
    // a second (kk) running backward.  This complication is
    // caused by raygrid having upward oriented curves while
    // the S ray path (pathptr) is oriented downward.
    // Only need to compute P time to surface once for
    // each ray so we compute it before the loop below
    double Tpr=TPgrid.val[i+border_pad][j+border_pad][TPgrid.n3-1];
    /* This is the position of the incident ray at the base of the model.
     * Common for all in next loop and needed for travel time calculation.
     * Note the ugly border pad construct necessary to account for padding
     * efficiently - avoids a lookup */
    Geographic_point rTP_gp=fetch_TP_point_at_base(TPgrid,i+border_pad,j+border_pad);
    // Keep all lookup state local to the ray.
    std::vector<int> lookup_origin;
    lookup_origin = TPgrid.get_lookup_origin();
    int ix1_0, ix2_0, ix3_0;
    ix1_0 = lookup_origin[0];
    ix2_0 = lookup_origin[1];
    ix3_0 = lookup_origin[2];
    std::array<int, 3> previous_cell{};
    bool have_previous_cell=false;
    for(k=0,kk=raygrid.n3-1;k<raygrid.n3;++k,--kk)
    {
      // Use the same origin as an independent point query. In a curved
      // grid the fast cell search can otherwise depend on the previous
      // S sample (and hence the step size and direction of traversal).
      if (receiver_timed) {
        ix1_0 = lookup_origin[0];
        ix2_0 = lookup_origin[1];
        ix3_0 = lookup_origin[2];
      }
      const Cartesian_point point(
        raygrid.x1[i][j][kk], raygrid.x2[i][j][kk], raygrid.x3[i][j][kk]);
      // The lookup indices can depend on the previous bottom-clock sample.
      // A retry from the independent origin can provide a better candidate,
      // but both attempts must verify the same physical point in a true cell.
      int error_lookup=0, pi=0, pj=0, pk=0;
      std::array<double, 8> weights;
      const auto locate = [&]()
      {
        error_lookup=TPgrid.parallel_lookup(
          point.x1, point.x2, point.x3, ix1_0, ix2_0, ix3_0);
        pi=ix1_0;
        pj=ix2_0;
        pk=ix3_0;
        return error_lookup==0 && find_remap_weights(TPgrid, point, pi,pj,pk,weights);
      };
      bool contained=locate();
      if (!contained && have_previous_cell)
      {
        // Adjacent S samples are normally close in the P ray lattice.
        // Retry only with a previously verified cell on this same S ray.
        pi=previous_cell[0];
        pj=previous_cell[1];
        pk=previous_cell[2];
        contained=find_remap_weights(TPgrid, point, pi,pj,pk,weights);
        if (contained && !receiver_timed)
        {
          ix1_0=pi;
          ix2_0=pj;
          ix3_0=pk;
        }
      }
      if (!contained && !receiver_timed)
      {
        ix1_0=lookup_origin[0];
        ix2_0=lookup_origin[1];
        ix3_0=lookup_origin[2];
        contained=locate();
      }
      if (!contained)
      {
        stringstream ss;
        ss << "P travel-time grid lookup failed at ray index " << k
           << " (lookup status " << error_lookup << ", no containing cell) for slowness grid "
           << gridid << ", grid position (" << i << ", " << j << ")";
        result.elog.log_error(algname, ss.str(), ErrorSeverity::Invalid);
        return result;
      }
      previous_cell={pi,pj,pk};
      have_previous_cell=true;
      double Tpx=0.0;
      for (int c=0; c<8; ++c)
        Tpx += weights[c]*TPgrid.val[pi+(c&1)][pj+((c>>1)&1)][pk+(c>>2)];
      // The ray-tube coordinates of the scalar sample also interpolate its
      // four upward tangents and identify its crossing of the base surface.
      std::array<double, 3> tangent{}, base{};
      for (int c=0; c<4; ++c)
      {
        const int a=pi+(c&1), b=pj+(c>>1);
        const double w=weights[c]+weights[c+4];
        tangent[0] += w*(TPgrid.x1[a][b][pk+1]-TPgrid.x1[a][b][pk]);
        tangent[1] += w*(TPgrid.x2[a][b][pk+1]-TPgrid.x2[a][b][pk]);
        tangent[2] += w*(TPgrid.x3[a][b][pk+1]-TPgrid.x3[a][b][pk]);
        if (!receiver_timed)
        {
          base[0] += w*TPgrid.x1[a][b][0];
          base[1] += w*TPgrid.x2[a][b][0];
          base[2] += w*TPgrid.x3[a][b][0];
        }
      }
      const double norm=std::hypot(tangent[0],tangent[1],tangent[2]);
      if (!std::isfinite(Tpx) || !std::isfinite(norm) || norm<=0.0)
      {
        result.elog.log_error(algname, "Invalid local P time or ray tangent",
                              ErrorSeverity::Invalid);
        return result;
      }
      zP[k]=raygrid.depth(i,j,kk);
      const double vp=Vp1d.getv(zP[k]);
      for (int l=0; l<3; ++l)
      {
        nup(l,k)=tangent[l]/norm;
        gradTp(l,k)=nup(l,k)/vp;
      }
      const double tdelta=receiver_timed ? 0.0 : compute_delta_p_term(
        TPgrid.ctog(base[0],base[1],base[2]),rTP_gp,incident);
      SPtime[k] = Tpx + Stime[k] + tdelta - Tpr;
    }

  }

  // We now interpolate the data with tlag values to map
  // the data from time to an absolute location in space
  // Note carefully SPtime and result.migrated_data sense are inverted from
  // the raygrid.  i.e. they are oriented for a ray from the surface
  // to the bottom.  Below we have to reverse this

  // The generic interpolator clamps to an endpoint. For migration an
  // extrapolated beam contributes neither amplitude nor illumination.
  const double endpoint_slop = 8.0 * std::numeric_limits<double>::epsilon()
    * std::max({std::abs(t0), std::abs(endtime), dt});
  const auto sample = [&](double lag, double* out)
  {
    if (!std::isfinite(lag) || lag<t0-endpoint_slop || lag>endtime+endpoint_slop)
      return false;
    const double time = std::clamp(lag, t0, endtime);
    if (!beam_support.empty())
    {
      const auto run = std::lower_bound(beam_support.begin(), beam_support.end(),
          time-endpoint_slop, [](const auto& interval, double first) {
            return interval.second<first;
          });
      const int nearest = static_cast<int>(std::round((time-t0)/dt));
      const double nearest_time = t0+dt*nearest;
      const bool on_sample = std::abs(time-nearest_time)<=endpoint_slop;
      const int left = regular_lookup(time,t0,dt);
      const double first = on_sample ? nearest_time : t0+dt*left;
      const double last = on_sample ? first : first+dt;
      if (run==beam_support.end() || time<run->first-endpoint_slop
          || first<run->first-endpoint_slop || last>run->second+endpoint_slop)
        return false;
      if (on_sample)
      {
        std::copy_n(pwdata.u.get_address(0,nearest),3,out);
        return true;
      }
    }
    const int left = regular_lookup(time, t0, dt);
    if (left < 0)
      std::copy_n(pwdata.u.get_address(0,0), 3, out);
    else if (left >= samples - 1)
      std::copy_n(pwdata.u.get_address(0,samples-1), 3, out);
    else
    {
      const double lower_time = t0 + static_cast<double>(left) * dt;
      linear_vector(time, lower_time, pwdata.u.get_address(0,left),
                    lower_time + dt, pwdata.u.get_address(0,left+1), 3, out);
    }
    return true;
  };
  const auto sample_node = [&](int depth_index, double lag, double* out)
  {
    if (!sample(lag,out))
      return false;
    if (!split_shear)
      return true;
    const double* v=traced->val[i][j][n3-1-depth_index];
    if (v[9]==0.0 && v[10]==0.0)
      return true;

    Direction fast_sample, slow_sample;
    if (!sample(lag+v[9],fast_sample.data()) ||
        !sample(lag+v[10],slow_sample.data()))
      return false;

    // Shift each projected shear component, retaining the unshifted
    // component perpendicular to both receiver ENU axes.
    const Direction fast{v[11],v[12],v[13]};
    const Direction slow{v[14],v[15],v[16]};
    for (int component=0; component<3; ++component)
    {
      fast_sample[component]-=out[component];
      slow_sample[component]-=out[component];
    }
    const double fast_delta=dot(fast,fast_sample);
    const double slow_delta=dot(slow,slow_sample);
    for (int component=0; component<3; ++component)
      out[component]+=fast[component]*fast_delta+slow[component]*slow_delta;
    return true;
  };
  std::vector<bool> supported(n3, false);
  std::vector<double> kernel_energy(apply_kernel ? n3 : 0);
  for (k=0; k<n3; ++k)
  {
    auto* out = result.migrated_data.get_address(0,k);
    if (!apply_kernel)
    {
      supported[k]=sample_node(k,SPtime[k],out);
      if (!supported[k])
        std::fill_n(out,3,0.0);
      continue;
    }
    std::fill_n(out,3,0.0);
    size_t lower, upper;
    double fraction;
    if (!kernel.bracket(zP[k],lower,upper,fraction))
      continue;
    const auto interpolate = [fraction](double a, double b) {
      return (1.0-fraction)*a + fraction*b;
    };
    const long double gain=kernel.gain.empty() ? 1.0
      : interpolate(kernel.gain[lower],kernel.gain[upper]);
    if (gain==0.0)
      continue;
    const double center=SPtime[k]+interpolate(kernel.delay[lower],kernel.delay[upper]);
    long double power=kernel.shared_power;
    if (kernel.shared && power==0.0)
      continue;
    std::array<long double,3> numerator{};
    bool recorded=true;
    // Kernel offsets are relative to the physical Ps lag plus delay,
    // with no reversal of the stored signed scattering response.
    for (size_t tap=0; tap<kernel.nt; ++tap)
    {
      const long double coefficient=kernel.shared ? kernel.taps[tap]
        : interpolate(kernel.taps[lower*kernel.nt+tap], kernel.taps[upper*kernel.nt+tap]);
      if (coefficient==0.0)
        continue;
      const double lag=center+(static_cast<double>(tap)-kernel.nt/2)*dt;
      double value[3];
      if (!sample_node(k,lag,value))
      {
        recorded=false;
        break;
      }
      if (!kernel.shared)
        power+=coefficient*coefficient;
      for (int component=0; component<3; ++component)
        numerator[component]+=coefficient*value[component];
    }
    if (!recorded || power==0.0)
      continue;
    // For a shared pulse K=gain*taps, apply gain once per depth to
    // the normalization and illumination, rather than scaling each tap.
    kernel_energy[k]=static_cast<double>(power*gain*gain);
    bool valid=std::isfinite(kernel_energy[k]) && kernel_energy[k]>0.0;
    for (int component=0; component<3; ++component)
    {
      out[component]=static_cast<double>(numerator[component]/(power*gain));
      valid=valid && std::isfinite(out[component]);
    }
    if (!valid)
    {
      result.elog.log_error(algname,"Unrepresentable pwmig_ray_kernel projection",
                            ErrorSeverity::Invalid);
      return result;
    }
    supported[k]=true;
  }

  //
  // Compute the transformation vector for each
  // ray point in space.
  //
  //cout << "Calling extract gridline with i,j,n3="<<i<<", "<<j<<", "<<n3<<endl;
  if (transport_s_polarization)
    parallel_transport_s(result.migrated_data,parent,*traced,i,j,gradTp,gradTs);
  else
  {
    const std::unique_ptr<dmatrix> path(
      extract_gridline(raygrid,i,j,raygrid.n3-1,3,true));
    /* Old version used ustack here.  This is more correct as that is an
    approximation.  that was an error in the old version that could create
    a small difference for a test data set comparison */
    Ray_Transformation_Operator trans_operator(parent,*path,incident.azimuth(),nup);
    result.migrated_data=trans_operator.apply(result.migrated_data);
  }
  /*
  std::cout << "Debug migrate_one_seismogram:  "
  << "Entered weight computation block with stack_only="<<stack_only<<endl;
  */
  /* This is a gross inefficiency in stack_only but since I only expect it to be
  used for CCP stacking equivalent, this should not be a big deal.  Probably should
  do it right some day */
  if(stack_only)
  {
    result.domega.clear();
    for(k=0;k<n3;++k) result.domega.push_back(1.0);
    for(k=0;k<n3;++k) result.dweight.push_back(1.0);
  }
  else
  {
    // The solid-angle bundle follows the outgoing S beam.
    const auto residual = beam_residual(pwdata);
    SlownessVector outgoing(ux + residual.first, uy + residual.second, incident.azimuth());
    if(traced)
    {
      result.domega.resize(n3);
      for(int k=0;k<n3;++k)
        result.domega[k]=traced->val[i][j][n3-1-k][7];
    }
    else
      result.domega=compute_domega_for_path(outgoing,dux,duy,
        Vs1d, zmaxray,dz,raygrid,i,j,gradTp,zP);
    if(use_grt_weights)
    {
/*
std::cout << "Debug migrate_one_seismogram:  "
<< "Calling compute_weight_for_path gradTP and gradTs sizes"
<< gradTp.columns()<<" "<<gradTs.columns()<<std::endl;
*/
      if (ps_phase_gradient)
      {
        // gradTs points to the receiver. The derivative with respect to
        // the conversion point has the opposite sign.
        for (size_t k=0; k<gradTs.columns(); ++k)
          for (int component=0; component<3; ++component)
            gradTs(component,k) = -gradTs(component,k);
      }
      result.dweight=compute_weight_for_path(gradTp,gradTs);
    }
    else
    {
      result.dweight.assign(n3,1.0);
    }
    if(smooth_wt)
    {
      result.domega=running_average(result.domega,nwtsmooth);
      // Unnecessary when not using grt weighting
      if(use_grt_weights)
        result.dweight=running_average(result.dweight,nwtsmooth);
    }
  }
  // Apply the support mask last so weight smoothing cannot restore coverage
  // beyond the beam. Keep the existing weights inside the recorded window.
  for (k = 0; k < n3; ++k)
    if (!supported[k])
    {
      result.domega[k] = 0.0;
      result.dweight[k] = 0.0;
    }
    else if (apply_kernel)
    {
      // The GCL weighted numerator becomes GRT*Omega*sum(K*d);
      // its illumination becomes Omega*sum(K*K).
      result.domega[k]*=kernel_energy[k];
      if (!std::isfinite(result.domega[k]))
      {
        result.elog.log_error(algname,"Unrepresentable pwmig_ray_kernel illumination",
                              ErrorSeverity::Invalid);
        return result;
      }
    }
  result.live=true;
/*
std::cout << "Debug migrate_one_seismogram:  "
<< "Returned domega and weight vector sizes="<<result.domega.size()
<< " " << result.dweight.size() << std::endl;
*/
  return result;
}

PWMIGmigrated_seismogram migrate_one_seismogram(Seismogram& pwdata,
    GCLgrid& parent,
      GCLscalarfield3d& raygrid,
        GCLscalarfield3d& TPgrid,
           GCLscalarfield3d& Us3d,
             VelocityModel_1d& Vp1d,
               VelocityModel_1d& Vs1d,
                 Metadata& control)
{
  return migrate_ray(pwdata, parent, raygrid, TPgrid, Us3d, Vp1d, Vs1d,
                     control, false);
}

static const GCLscalarfield3d& checked_incident(const GCLscalarfield3d& g) {
  // Reject empty grids before entering the GCL deep-copy constructor.
  if (g.n1 < 2 || g.n2 < 2 || g.n3 < 2 || !g.val)
    throw std::invalid_argument("Expected a nonempty incident P grid");
  return g;
}

ReceiverTimedPGrid::ReceiverTimedPGrid(
    const GCLscalarfield3d& incident,
    const std::vector<std::vector<double>>& arrival_seconds)
    : field(checked_incident(incident)) {
  if (arrival_seconds.size() != static_cast<size_t>(field.n1))
    throw std::invalid_argument("Expected a nonempty padded P grid and one time row per i");
  for (int i = 0; i < field.n1; ++i) {
    if (arrival_seconds[i].size() != static_cast<size_t>(field.n2))
      throw std::invalid_argument("Expected one direct P arrival per padded grid node");
    for (int j = 0; j < field.n2; ++j) {
      const double shift = arrival_seconds[i][j] - field.val[i][j][field.n3 - 1];
      for (int k = 0; k < field.n3; ++k) {
        field.val[i][j][k] += shift;
        if (!std::isfinite(field.val[i][j][k]))
          throw std::invalid_argument("Nonfinite direct P or traced time");
      }
    }
  }
}

PWMIGmigrated_seismogram ReceiverTimedPGrid::migrate(
    Seismogram& pwdata, GCLgrid& parent, GCLscalarfield3d& raygrid,
    GCLscalarfield3d& Us3d, VelocityModel_1d& Vp1d, VelocityModel_1d& Vs1d,
    Metadata& control) {
  return migrate_ray(pwdata, parent, raygrid, field, Us3d, Vp1d, Vs1d,
                     control, true);
}

PWMIGmigrated_seismogram ReceiverTimedPGrid::migrate_traced(
    Seismogram& pwdata, GCLgrid& parent, GCLscalarfield3d& raygrid,
    GCLscalarfield3d& Us3d, VelocityModel_1d& Vp1d, VelocityModel_1d& Vs1d,
    Metadata& control, const GCLvectorfield3d& traced)
{
  return migrate_ray(pwdata,parent,raygrid,field,Us3d,Vp1d,Vs1d,
                     control,true,&traced);
}

} // End namespace
