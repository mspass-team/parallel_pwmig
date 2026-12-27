#include "pwmig/gclgrid/remap_weights_private.h"
#include <algorithm>
#include <array>
#include <limits>
#include <stdio.h>
#include <float.h>
#include <sstream>
#include <math.h>
#include "mspass/utility/SphericalCoordinate.h"
#include "pwmig/gclgrid/gclgrid.h"
using namespace pwmig::gclgrid;
using mspass::utility::deg;
namespace pwmig::gclgrid
{
/* modified Nov. 2003.  Original assumed cartesian frames for g and the current object were
identical.  We have no reason to believe this should always be so.  Now all these operators
are paranoid and use the geographhic points and convert them to the cartesian components.

Modified Nov 2004:  added == and != operators
Modified April 2004:
1.  modified += operators for 3d objects to improve efficiency by
	dropping unnecessary geographic conversions.  (algorithm change)
2.  Moved = operators from create_destroy to this file.  Found I had
	missed the fact that operator = was not defined before for
	field objects.  These were added.
*/

// First the assignment operators.
// This code is very repetitious as I don't see how to avoid the
// duplication of code necessitated by inheritance mechanism.
// That is, I am not aware of the equivalent of what can be done
// for a copy constructor

GCLgrid& GCLgrid::operator=(const GCLgrid& g)
{
	if(this != &g)  // avoid self assignment
	{
		// This has serious problems if the x1, x2, and x3 pointers
		// aren't initialized to NULL
		if(x1!=NULL) free_2dgrid_contiguous(x1,n1);
		if(x2!=NULL) free_2dgrid_contiguous(x2,n1);
		if(x3!=NULL) free_2dgrid_contiguous(x3,n1);

		int i,j;
		name=g.name;
		lat0=g.lat0;
		lon0=g.lon0;
		r0=g.r0;
		azimuth_y=g.azimuth_y;
		dx1_nom=g.dx1_nom;
		dx2_nom=g.dx2_nom;
		n1=g.n1;
		n2=g.n2;
		i0=g.i0;
		j0=g.j0;
		x1low=g.x1low;
		x1high=g.x1high;
		x2low=g.x2low;
		x2high=g.x2high;
		x3low=g.x3low;
		x3high=g.x3high;
		for(i=0;i<3;++i)
		{
			translation_vector[i]=g.translation_vector[i];
			for(j=0;j<3;++j) gtoc_rmatrix[i][j]=g.gtoc_rmatrix[i][j];
		}
		ix1=g.ix1;
		ix2=g.ix2;
		x1=create_2dgrid_contiguous(n1,n2);
		x2=create_2dgrid_contiguous(n1,n2);
		x3=create_2dgrid_contiguous(n1,n2);
		//
		//I use separate loops for each array here as this is highly
		//optimized on most compilers
		//
		for(i=0;i<n1;++i)
			for(j=0;j<n2;++j) x1[i][j]=g.x1[i][j];
		for(i=0;i<n1;++i)
			for(j=0;j<n2;++j) x2[i][j]=g.x2[i][j];
		for(i=0;i<n1;++i)
			for(j=0;j<n2;++j) x3[i][j]=g.x3[i][j];
	}
	return *this;
}
//
//Same for 3D grid
//
GCLgrid3d& GCLgrid3d::operator=(const GCLgrid3d& g)
{
	if(this != &g)  // avoid self assignment
	{
		int i,j,k;
		// This has serious problems if the x1, x2, and x3 pointers
		// aren't initialized to NULL
		if(x1!=NULL) free_3dgrid_contiguous(x1,n1,n2);
		if(x2!=NULL) free_3dgrid_contiguous(x2,n1,n2);
		if(x3!=NULL) free_3dgrid_contiguous(x3,n1,n2);

		name=g.name;
		lat0=g.lat0;
		lon0=g.lon0;
		r0=g.r0;
		azimuth_y=g.azimuth_y;
		dx1_nom=g.dx1_nom;
		dx2_nom=g.dx2_nom;
		dx3_nom=g.dx3_nom;
		n1=g.n1;
		n2=g.n2;
		n3=g.n3;
		i0=g.i0;
		j0=g.j0;
		k0=g.k0;
		x1low=g.x1low;
		x1high=g.x1high;
		x2low=g.x2low;
		x2high=g.x2high;
		x3low=g.x3low;
		x3high=g.x3high;
    fast_lookup=g.fast_lookup;
		x1=create_3dgrid_contiguous(n1,n2,n3);
		x2=create_3dgrid_contiguous(n1,n2,n3);
		x3=create_3dgrid_contiguous(n1,n2,n3);
		for(i=0;i<3;++i)
		{
			translation_vector[i]=g.translation_vector[i];
			for(j=0;j<3;++j) gtoc_rmatrix[i][j]=g.gtoc_rmatrix[i][j];
		}
		ix1=g.ix1; ix2=g.ix2; ix3=g.ix3;
		for(i=0;i<n1;++i)
			for(j=0;j<n2;++j)
				for(k=0;k<n3;++k) x1[i][j][k]=g.x1[i][j][k];
		for(i=0;i<n1;++i)
			for(j=0;j<n2;++j)
				for(k=0;k<n3;++k) x2[i][j][k]=g.x2[i][j][k];
		for(i=0;i<n1;++i)
			for(j=0;j<n2;++j)
				for(k=0;k<n3;++k) x3[i][j][k]=g.x3[i][j][k];
	}
	return *this;
}
// Now assignment for field objects.  Repetitious, but don't know how
// to avoid this.
// First the 2d field objects.
GCLscalarfield& GCLscalarfield::operator=(const GCLscalarfield& g)
{
	if(this != &g)  // avoid self assignment
	{
		// This has serious problems if the x1, x2, and x3 pointers
		// aren't initialized to NULL
		if(x1!=NULL) free_2dgrid_contiguous(x1,n1);
		if(x2!=NULL) free_2dgrid_contiguous(x2,n1);
		if(x3!=NULL) free_2dgrid_contiguous(x3,n1);
		if(val!=NULL) free_2dgrid_contiguous(val,n1);

		int i,j;
		name=g.name;
		lat0=g.lat0;
		lon0=g.lon0;
		r0=g.r0;
		azimuth_y=g.azimuth_y;
		dx1_nom=g.dx1_nom;
		dx2_nom=g.dx2_nom;
		n1=g.n1;
		n2=g.n2;
		i0=g.i0;
		j0=g.j0;
		x1low=g.x1low;
		x1high=g.x1high;
		x2low=g.x2low;
		x2high=g.x2high;
		x3low=g.x3low;
		x3high=g.x3high;
		for(i=0;i<3;++i)
		{
			translation_vector[i]=g.translation_vector[i];
			for(j=0;j<3;++j) gtoc_rmatrix[i][j]=g.gtoc_rmatrix[i][j];
		}
		ix1=g.ix1;
		ix2=g.ix2;
		x1=create_2dgrid_contiguous(n1,n2);
		x2=create_2dgrid_contiguous(n1,n2);
		x3=create_2dgrid_contiguous(n1,n2);
		val=create_2dgrid_contiguous(n1,n2);
		//
		//I use separate loops for each array here as this is highly
		//optimized on most compilers
		//
		for(i=0;i<n1;++i)
			for(j=0;j<n2;++j) x1[i][j]=g.x1[i][j];
		for(i=0;i<n1;++i)
			for(j=0;j<n2;++j) x2[i][j]=g.x2[i][j];
		for(i=0;i<n1;++i)
			for(j=0;j<n2;++j) x3[i][j]=g.x3[i][j];
		for(i=0;i<n1;++i)
			for(j=0;j<n2;++j) val[i][j]=g.val[i][j];
	}
	return *this;
}
GCLvectorfield& GCLvectorfield::operator=(const GCLvectorfield& g)
{
	if(this != &g)  // avoid self assignment
	{
		// This has serious problems if the x1, x2, and x3 pointers
		// aren't initialized to NULL
		if(x1!=NULL) free_2dgrid_contiguous(x1,n1);
		if(x2!=NULL) free_2dgrid_contiguous(x2,n1);
		if(x3!=NULL) free_2dgrid_contiguous(x3,n1);
		if(val!=NULL) free_3dgrid_contiguous(val,n1,n2);

		int i,j,k;
		name=g.name;
		lat0=g.lat0;
		lon0=g.lon0;
		r0=g.r0;
		azimuth_y=g.azimuth_y;
		dx1_nom=g.dx1_nom;
		dx2_nom=g.dx2_nom;
		n1=g.n1;
		n2=g.n2;
		nv=g.nv;
		i0=g.i0;
		j0=g.j0;
		x1low=g.x1low;
		x1high=g.x1high;
		x2low=g.x2low;
		x2high=g.x2high;
		x3low=g.x3low;
		x3high=g.x3high;
		for(i=0;i<3;++i)
		{
			translation_vector[i]=g.translation_vector[i];
			for(j=0;j<3;++j) gtoc_rmatrix[i][j]=g.gtoc_rmatrix[i][j];
		}
		ix1=g.ix1;
		ix2=g.ix2;
		x1=create_2dgrid_contiguous(n1,n2);
		x2=create_2dgrid_contiguous(n1,n2);
		x3=create_2dgrid_contiguous(n1,n2);
		val=create_3dgrid_contiguous(n1,n2,nv);
		//
		//I use separate loops for each array here as this is highly
		//optimized on most compilers
		//
		for(i=0;i<n1;++i)
			for(j=0;j<n2;++j) x1[i][j]=g.x1[i][j];
		for(i=0;i<n1;++i)
			for(j=0;j<n2;++j) x2[i][j]=g.x2[i][j];
		for(i=0;i<n1;++i)
			for(j=0;j<n2;++j) x3[i][j]=g.x3[i][j];
		for(i=0;i<n1;++i)
			for(j=0;j<n2;++j)
				for(k=0;k<nv;++nv) val[i][j][k]=g.val[i][j][k];
	}
	return *this;
}
// Finally operator = for 3d field objects
GCLscalarfield3d& GCLscalarfield3d::operator=(const GCLscalarfield3d& g)
{
	if(this != &g)  // avoid self assignment
	{
		int i,j,k;
		// This has serious problems if the x1, x2, and x3 pointers
		// aren't initialized to NULL
		if(x1!=NULL) free_3dgrid_contiguous(x1,n1,n2);
		if(x2!=NULL) free_3dgrid_contiguous(x2,n1,n2);
		if(x3!=NULL) free_3dgrid_contiguous(x3,n1,n2);
		if(val!=NULL) free_3dgrid_contiguous(val,n1,n2);

		name=g.name;
		lat0=g.lat0;
		lon0=g.lon0;
		r0=g.r0;
		azimuth_y=g.azimuth_y;
		dx1_nom=g.dx1_nom;
		dx2_nom=g.dx2_nom;
		dx3_nom=g.dx3_nom;
		n1=g.n1;
		n2=g.n2;
		n3=g.n3;
		i0=g.i0;
		j0=g.j0;
		k0=g.k0;
		x1low=g.x1low;
		x1high=g.x1high;
		x2low=g.x2low;
		x2high=g.x2high;
		x3low=g.x3low;
		x3high=g.x3high;
		x1=create_3dgrid_contiguous(n1,n2,n3);
		x2=create_3dgrid_contiguous(n1,n2,n3);
		x3=create_3dgrid_contiguous(n1,n2,n3);
		val=create_3dgrid_contiguous(n1,n2,n3);
		for(i=0;i<3;++i)
		{
			translation_vector[i]=g.translation_vector[i];
			for(j=0;j<3;++j) gtoc_rmatrix[i][j]=g.gtoc_rmatrix[i][j];
		}
		for(i=0;i<n1;++i)
			for(j=0;j<n2;++j)
				for(k=0;k<n3;++k) x1[i][j][k]=g.x1[i][j][k];
		for(i=0;i<n1;++i)
			for(j=0;j<n2;++j)
				for(k=0;k<n3;++k) x2[i][j][k]=g.x2[i][j][k];
		for(i=0;i<n1;++i)
			for(j=0;j<n2;++j)
				for(k=0;k<n3;++k) x3[i][j][k]=g.x3[i][j][k];
		for(i=0;i<n1;++i)
			for(j=0;j<n2;++j)
				for(k=0;k<n3;++k) val[i][j][k]=g.val[i][j][k];
	}
	return *this;
}
GCLvectorfield3d& GCLvectorfield3d::operator=(const GCLvectorfield3d& g)
{
	if(this != &g)  // avoid self assignment
	{
		int i,j,k,l;
		// This has serious problems if the x1, x2, and x3 pointers
		// aren't initialized to NULL
		if(x1!=NULL) free_3dgrid_contiguous(x1,n1,n2);
		if(x2!=NULL) free_3dgrid_contiguous(x2,n1,n2);
		if(x3!=NULL) free_3dgrid_contiguous(x3,n1,n2);
		if(val!=NULL) free_4dgrid_contiguous(val,n1,n2,n3);

		name=g.name;
		lat0=g.lat0;
		lon0=g.lon0;
		r0=g.r0;
		azimuth_y=g.azimuth_y;
		dx1_nom=g.dx1_nom;
		dx2_nom=g.dx2_nom;
		dx3_nom=g.dx3_nom;
		n1=g.n1;
		n2=g.n2;
		n3=g.n3;
		nv=g.nv;
		i0=g.i0;
		j0=g.j0;
		k0=g.k0;
		x1low=g.x1low;
		x1high=g.x1high;
		x2low=g.x2low;
		x2high=g.x2high;
		x3low=g.x3low;
		x3high=g.x3high;
		x1=create_3dgrid_contiguous(n1,n2,n3);
		x2=create_3dgrid_contiguous(n1,n2,n3);
		x3=create_3dgrid_contiguous(n1,n2,n3);
		val=create_4dgrid_contiguous(n1,n2,n3,nv);
		for(i=0;i<3;++i)
		{
			translation_vector[i]=g.translation_vector[i];
			for(j=0;j<3;++j) gtoc_rmatrix[i][j]=g.gtoc_rmatrix[i][j];
		}
		for(i=0;i<n1;++i)
			for(j=0;j<n2;++j)
				for(k=0;k<n3;++k) x1[i][j][k]=g.x1[i][j][k];
		for(i=0;i<n1;++i)
			for(j=0;j<n2;++j)
				for(k=0;k<n3;++k) x2[i][j][k]=g.x2[i][j][k];
		for(i=0;i<n1;++i)
			for(j=0;j<n2;++j)
				for(k=0;k<n3;++k) x3[i][j][k]=g.x3[i][j][k];
		for(i=0;i<n1;++i)
			for(j=0;j<n2;++j)
				for(k=0;k<n3;++k)
					for(l=0;l<nv;++l)
						val[i][j][k][l]=g.val[i][j][k][l];
	}
	return *this;
}


/*  The == and != operators do NOT test every element of the object.
Equality is defined if the two grids use the same Cartesian coordinate
system.  In this library this is totally defined by the origin of
the coordinate system and the azimuth_y parameter of the grid.
The routine then simply tests these for equality.

Note a previous version tested the transformation matrix and the
translation vector, but that required far more work and was more
subject to roundoff error mistakes.

delta_cutoff defines the distance in cartesian units between
the origin of the two grids.  Note assumption that these
are stored in units of km.
*/
const double delta_cutoff(0.1);
// A relatively safe equality test
bool values_differ(double a, double b)
{
	if(fabs(a-b)==0.0)
		return false;
	else if(fabs((a-b)/b)<(10.0*DBL_EPSILON))
		return false;
	else
		return true;
}
// This is a common routine for == and != that computes distance
double delta_origin(const BasicGCLgrid& a, const BasicGCLgrid& b)
{
	Cartesian_point pa=b.gtoc(b.lat0,b.lon0,b.r0);
	Cartesian_point pb=b.gtoc(a.lat0,a.lon0,a.r0);
	double dp=(pa.x1-pb.x1)*(pa.x1-pb.x1)
			+ (pa.x2-pb.x2)*(pa.x2-pb.x2)
			+ (pa.x3-pb.x3)*(pa.x3-pb.x3);
	return(sqrt(dp));
}
bool BasicGCLgrid::operator==(const BasicGCLgrid& b)
{
	double dp;
	if(values_differ(azimuth_y,b.azimuth_y) )return(false);
	dp=delta_origin(*this,const_cast<BasicGCLgrid&>(b));
	if(dp<=delta_cutoff)
		return(true);
	else
		return(false);
}
bool BasicGCLgrid::operator!=(const BasicGCLgrid& b)
{
	double dp;
	dp=delta_origin(*this,const_cast<BasicGCLgrid&>(b));
	if(dp>delta_cutoff)
		return(true);
	else if(values_differ(azimuth_y,b.azimuth_y))
		return(true);
	else
		return(false);
}
GCLscalarfield3d& GCLscalarfield3d::operator+=(const GCLscalarfield3d& g)
{
	int i,j,k;
	double valnew;
	int err;
	Cartesian_point cx;
	Geographic_point gp;
	bool remap;

	if(*this==g)
		remap=false;
	else
		remap=true;
  /* this used to be here, but caused const collision problem.  I don't
	think it does anything so I'm going to just comment it out for now until
	I'm sure */
	//g.reset_index();
  // Used only if there are errors but needs to be defined here
	stringstream ss;
	std::vector<int> origin_index;  //needed below for parallel_lookup revision
	/* These are needed for parallel_lookup.  Previously they were cached in
	the object, but we define them and they are updated by the parallel_lookup
	algoriithm in this loop */
	int ix1,ix2,ix3;
        origin_index = g.get_lookup_origin();
        ix1=origin_index[0];
        ix2=origin_index[1];
        ix3=origin_index[2];

	for(i=0;i<n1;++i)
	{
		for(j=0;j<n2;++j)
		{
			for(k=0;k<n3;++k)
			{
				if(remap)
				{
					gp = geo_coordinates(i,j,k);
					cx = g.gtoc(gp.lat,gp.lon,gp.r);
				}
				else
				{
					cx.x1=x1[i][j][k];
					cx.x2=x2[i][j][k];
					cx.x3=x3[i][j][k];
				}
				err=g.parallel_lookup(cx.x1,cx.x2,cx.x3,ix1,ix2,ix3);
				switch(err)
				{
				case 1:
				  /* 1 always means the point is outside the extents or
					was found be a search to be outside the grid.  In that case we
					just do nothing and keep going */
					break;
				case -1:
					/* this means the search failed.  To assure it isn't a nonconvergence
					problem from an inappropriate starting point we try again
					iterating from the lookup origin   */
					origin_index=this->get_lookup_origin();
					ix1=origin_index[0];
					ix2=origin_index[1];
					ix3=origin_index[2];
					err=g.parallel_lookup(cx.x1,cx.x2,cx.x3,ix1,ix2,ix3);
					/* Subtle detail of switch is exploited here.  If err is zero
					this falls to the case 0 and the result is set with interpolate.
					When nonzero we skip and do nothing to this point. We do, however,
					reset the origin in case lookup left it in a weird place. */
					if(err!=0)
					{
						ix1=origin_index[0];
						ix2=origin_index[1];
						ix3=origin_index[2];
					  break;
				  }
				case 0:
					valnew = g.parallel_interpolate(cx.x1,cx.x2,cx.x3,ix1,ix2,ix3);
					val[i][j][k]+=valnew;

					break;
				default:
				  ss << "Illegal return code "<<err<<" from GCLgrid3d::lookup function"<<endl;
					throw GCLgridError(ss.str());
				};
			}
		}
	}
	return *this;
}
// Modified April 14, 2005:  now tests for grid consistency and
// bypasses geographic conversion when grids have same coordinate
// system.  This was found important as early versions spent a lot
// of cpu time doing geographic conversions.

namespace
{
using Point3 = std::array<double, 3>;
using RemapWeights = std::array<double, 8>;

Point3 cross(const Point3& a, const Point3& b)
{
  return {a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2],
          a[0]*b[1] - a[1]*b[0]};
}

double dot(const Point3& a, const Point3& b)
{
  return a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
}

double max_abs(const Point3& p)
{
  return std::max({std::abs(p[0]), std::abs(p[1]), std::abs(p[2])});
}

bool remap_weights(const GCLgrid3d& grid, const Cartesian_point& point,
                   int i, int j, int k, RemapWeights& weights)
{
  const Point3 origin{grid.x1[i][j][k], grid.x2[i][j][k], grid.x3[i][j][k]};
  const Point3 target{point.x1-origin[0], point.x2-origin[1], point.x3-origin[2]};
  std::array<Point3, 8> corners;
  Point3 low{}, high{};
  double scale = std::max({1.0, max_abs(origin), max_abs(target)});
  for (int corner=0; corner<8; ++corner)
  {
    const int a=i+(corner&1), b=j+((corner>>1)&1), c=k+(corner>>2);
    const Point3 x{grid.x1[a][b][c]-origin[0], grid.x2[a][b][c]-origin[1],
                   grid.x3[a][b][c]-origin[2]};
    for (int axis=0; axis<3; ++axis)
    {
      if (!std::isfinite(x[axis]))
        return false;
      low[axis] = std::min(low[axis], x[axis]);
      high[axis] = std::max(high[axis], x[axis]);
    }
    scale = std::max(scale, max_abs(x));
    corners[corner] = x;
  }
  constexpr double eps = std::numeric_limits<double>::epsilon();
  const double tolerance = 64.0*eps*scale;
  for (int axis=0; axis<3; ++axis)
    if (target[axis]<low[axis]-tolerance || target[axis]>high[axis]+tolerance)
      return false;

  // Solve the actual eight-corner isoparametric map. A tolerant lookup
  // identifies a candidate, and only this inverse establishes its support.
  Point3 q{0.5, 0.5, 0.5};
  double initial_det = 0.0;
  for (int iteration=0; iteration<14; ++iteration)
  {
    Point3 residual{-target[0], -target[1], -target[2]};
    std::array<Point3, 3> jacobian{};
    for (int corner=0; corner<8; ++corner)
    {
      const int a=corner&1, b=(corner>>1)&1, c=corner>>2;
      const double u=a ? q[0] : 1.0-q[0];
      const double v=b ? q[1] : 1.0-q[1];
      const double w=c ? q[2] : 1.0-q[2];
      const Point3 derivative{(a ? 1.0 : -1.0)*v*w,
                              (b ? 1.0 : -1.0)*u*w,
                              (c ? 1.0 : -1.0)*u*v};
      for (int axis=0; axis<3; ++axis)
      {
        residual[axis] += u*v*w*corners[corner][axis];
        for (int column=0; column<3; ++column)
          jacobian[column][axis] += derivative[column]*corners[corner][axis];
      }
    }
    const std::array<Point3, 3> cofactors{
      cross(jacobian[1], jacobian[2]), cross(jacobian[2], jacobian[0]),
      cross(jacobian[0], jacobian[1])};
    const double det = dot(jacobian[0], cofactors[0]);
    const double norm_product = max_abs(jacobian[0])*max_abs(jacobian[1])
                                  *max_abs(jacobian[2]);
    if (!std::isfinite(det) || !std::isfinite(norm_product)
        || std::abs(det)<=64.0*eps*norm_product)
      return false;
    if (iteration==0)
      initial_det = det;
    else if (std::signbit(det)!=std::signbit(initial_det))
      return false;

    if (max_abs(residual)<=tolerance)
    {
      for (int axis=0; axis<3; ++axis)
      {
        const double local_tol = 3.0*tolerance*max_abs(cofactors[axis])/std::abs(det);
        if (!std::isfinite(local_tol) || local_tol>1.0e-8
            || q[axis]<-local_tol || q[axis]>1.0+local_tol)
          return false;
        // Snap roundoff at faces before constructing convex weights.
        q[axis] = std::clamp(q[axis], 0.0, 1.0);
      }
      for (int corner=0; corner<8; ++corner)
        weights[corner] = (corner&1 ? q[0] : 1.0-q[0])
                         *(corner&2 ? q[1] : 1.0-q[1])
                         *(corner&4 ? q[2] : 1.0-q[2]);
      return true;
    }
    for (int axis=0; axis<3; ++axis)
    {
      q[axis] -= dot(cofactors[axis], residual)/det;
      if (!std::isfinite(q[axis]) || q[axis]<-2.0 || q[axis]>3.0)
        return false;
    }
  }
  return false;
}

}

bool find_remap_weights(const GCLgrid3d& grid, const Cartesian_point& point,
                        int& i, int& j, int& k, RemapWeights& weights)
{
  if (remap_weights(grid, point, i, j, k, weights))
    return true;
  // Search each bounded shell only after the closer cells fail.
  // Fast lookup can leave the true cell two indices away near a face.
  for (int radius : {1,2})
    for (int a=std::max(0,i-radius); a<=std::min(grid.n1-2,i+radius); ++a)
      for (int b=std::max(0,j-radius); b<=std::min(grid.n2-2,j+radius); ++b)
        for (int c=std::max(0,k-radius); c<=std::min(grid.n3-2,k+radius); ++c)
          if (std::max({std::abs(a-i),std::abs(b-j),std::abs(c-k)})==radius
              && remap_weights(grid, point, a,b,c,weights))
          {
            i=a;
            j=b;
            k=c;
            return true;
          }
  return false;
}

GCLvectorfield3d& GCLvectorfield3d::operator+=(const GCLvectorfield3d& g)
{
  if(val==nullptr || g.val==nullptr)
    return *this;
  if(nv!=g.nv)
    throw GCLgridError("Cannot sum vector fields with different component counts");
  const bool remap = !(*this==g);
  // Frame equality only compares origin and orientation.  Beams with
  // different S azimuths can have the same shape but different node locations.
  bool same_nodes=false;
  if(!remap && n1==g.n1 && n2==g.n2 && n3==g.n3
       && n1>0 && n2>0 && n3>0)
  {
    const auto count=static_cast<size_t>(n1)*n2*n3;
    same_nodes=std::equal(x1[0][0],x1[0][0]+count,g.x1[0][0])
      && std::equal(x2[0][0],x2[0][0]+count,g.x2[0][0])
      && std::equal(x3[0][0],x3[0][0]+count,g.x3[0][0]);
  }
  if(same_nodes)
  {
    double *lhsptr,*rhsptr;
    lhsptr = ***this->val;
    rhsptr = ***g.val;
    /* WARNING:  this can work only because this implementation creates the 
     * val array as a contiguous memory block*/
    for(int i=0;i<(this->n1*this->n2*this->n3*this->nv);++i,++lhsptr,++rhsptr)
      *lhsptr += (*rhsptr);
  }
  else if (g.n1>=2 && g.n2>=2 && g.n3>=2)
  {
    const auto origin = g.get_lookup_origin();
    int ix1=origin[0], ix2=origin[1], ix3=origin[2];
    for (int i=0; i<n1; ++i)
      for (int j=0; j<n2; ++j)
        for (int k=0; k<n3; ++k)
        {
          Cartesian_point point;
          if (remap)
          {
            const auto geo = geo_coordinates(i,j,k);
            point = g.gtoc(geo.lat,geo.lon,geo.r);
          }
          else
          {
            point.x1=x1[i][j][k];
            point.x2=x2[i][j][k];
            point.x3=x3[i][j][k];
          }
          if (!std::isfinite(point.x1) || !std::isfinite(point.x2) || !std::isfinite(point.x3)
              || point.x1<g.x1low || point.x1>g.x1high
              || point.x2<g.x2low || point.x2>g.x2high
              || point.x3<g.x3low || point.x3>g.x3high)
            continue;
          int result = g.parallel_lookup(point.x1,point.x2,point.x3,ix1,ix2,ix3);
          if (result==-1)
          {
            ix1=origin[0];
            ix2=origin[1];
            ix3=origin[2];
            result = g.parallel_lookup(point.x1,point.x2,point.x3,ix1,ix2,ix3);
          }
          if (result==-1)
            continue;
          RemapWeights weights;
          if (!find_remap_weights(g,point,ix1,ix2,ix3,weights))
            continue;
          for (int component=0; component<nv; ++component)
          {
            double value=0.0;
            for (int corner=0; corner<8; ++corner)
              value += weights[corner] * g.val[ix1+(corner&1)]
                                  [ix2+((corner>>1)&1)][ix3+(corner>>2)][component];
            val[i][j][k][component] += value;
          }
        }
  }
  return *this;
}
GCLvectorfield3d GCLvectorfield3d::operator+(const GCLvectorfield3d& g) const
{
    GCLvectorfield3d result(*this);
    result += g;
    return result;
}
GCLscalarfield& GCLscalarfield::operator+=(GCLscalarfield& g)
{
	int i,j;
	double valnew;
	int err;

	g.reset_index();

	for(i=0;i<n1;++i)
	{
		for(j=0;j<n2;++j)
		{
			Cartesian_point cx;

			err=g.lookup(lat(i,j),lon(i,j));
			switch(err)
			{
			case 1:
			case 2:
				g.reset_index();
				break;
			case -2:
			  throw GCLgridError("Coding error:  incomplete GCLgrid object cannot be mapped\n");
			case -1:
				g.reset_index();
				// Try again after a reset index
				// if nonconvergence (this case)
				// If found, fall into interpolation block
				if(g.lookup(lat(i,j),lon(i,j))!=0) break;
			case 0:
				cx = g.gtoc(lat(i,j),lon(i,j),r(i,j));
				valnew = g.interpolate(cx.x1,cx.x2,cx.x3);
				val[i][j]+=valnew;

				break;
			default:
			  stringstream ss;
		    ss << "Illegal return code "<<err<<" from GCLgrid3d::lookup function"<<endl;
			  throw GCLgridError(ss.str());
			};
		}
	}
	return *this;
}

void GCLvectorfield::operator+=(GCLvectorfield& g)
{
	int i,j,l;
	double *valnew;
	int err;

	g.reset_index();
  stringstream ss;
	for(i=0;i<n1;++i)
	{
		for(j=0;j<n2;++j)
		{
      Cartesian_point cx;

			err=g.lookup(lat(i,j),lon(i,j));
			switch(err)
			{
			case 1:
			case 2:
				g.reset_index();
				break;
			case -2:
			  throw GCLgridError("Coding error:  incomplete GCLgrid object cannot be mapped\n");
			case -1:
				g.reset_index();
				// Try again after a reset index
				// if nonconvergence (this case)
				// If found, fall into interpolation block
				if(g.lookup(lat(i,j),lon(i,j))!=0) break;
			case 0:
				cx = g.gtoc(lat(i,j),lon(i,j),r(i,j));
				valnew = g.interpolate(cx.x1,cx.x2,cx.x3);
				for(l=0;l<nv;++l) val[i][j][l]+=valnew[l];
				delete [] valnew;

				break;
			default:
			  ss << "Illegal return code "<<err<<" from GCLgrid3d::lookup function"<<endl;
			  throw GCLgridError(ss.str());
			};
		}
	}
}
// Multiplication by scalar operators
GCLscalarfield3d& GCLscalarfield3d::operator*= (const double c1)
{
	int i,j,k;
	for(i=0;i<n1;++i)
		for(j=0;j<n2;++j)
			for(k=0;k<n3;++k)
				val[i][j][k]*=c1;
	return *this;
}
GCLvectorfield3d& GCLvectorfield3d::operator*= (const double c1)
{
	int i,j,k,l;
	for(i=0;i<n1;++i)
		for(j=0;j<n2;++j)
			for(k=0;k<n3;++k)
				for(l=0;l<nv;++l)
					val[i][j][k][l]*=c1;
	return *this;
}
GCLscalarfield& GCLscalarfield::operator*= (const double c1)
{
	int i,j;
	for(i=0;i<n1;++i)
		for(j=0;j<n2;++j)
			val[i][j]*=c1;
	return *this;
}
GCLvectorfield& GCLvectorfield::operator*= (const double c1)
{
	int i,j,l;
	for(i=0;i<n1;++i)
		for(j=0;j<n2;++j)
			for(l=0;l<nv;++l)
				val[i][j][l]*=c1;
	return *this;
}

ostream& operator << (ostream& fout, GCLscalarfield& g)
{
	int i,j;

	fout << g.n1 << " " << g.n2 << endl;
	for(i=0;i<g.n1;++i)
	{
		for(j=0;j<g.n2;++j)
		{
			fout << g.x1[i][j]
				<< " "
				<< g.x2[i][j]
				<< " "
				<< g.x3[i][j]
				<< " "
				<< deg(g.lat(i,j))
				<< " "
				<< deg(g.lon(i,j))
				<< " "
				<< g.r(i,j)
				<< " "
				<< g.depth(i,j)
				<< " "
				<< g.val[i][j]
				<< endl;
		}
	}
	return fout;
}
ostream& operator << (ostream& fout, GCLscalarfield3d& g)
{
	int i,j,k;

	fout << g.n1 << " " << g.n2 << " " << g.n3 << endl;
	for(i=0;i<g.n1;++i)
	{
		for(j=0;j<g.n2;++j)
		{
			for(k=0;k<g.n3;++k)
			{
				fout << g.x1[i][j][k]
				<< " "
					<< g.x2[i][j][k]
				<< " "
					<< g.x3[i][j][k]
				<< " "
					<< deg(g.lat(i,j,k))
				<< " "
					<< deg(g.lon(i,j,k))
				<< " "
					<< g.r(i,j,k)
				<< " "
					<< g.depth(i,j,k)
				<< " "
					<< g.val[i][j][k]
					<< endl;
			}
		}
	}
	return fout;
}
ostream& operator << (ostream& fout, GCLvectorfield& g)
{
	int i,j,k;

	fout << g.n1 << " " << g.n2 << " " << g.nv << endl;
	for(i=0;i<g.n1;++i)
	{
		for(j=0;j<g.n2;++j)
		{
			fout << g.x1[i][j]
				<< " "
				<< g.x2[i][j]
				<< " "
				<< g.x3[i][j]
				<< " "
				<< deg(g.lat(i,j))
				<< " "
				<< deg(g.lon(i,j))
				<< " "
				<< g.r(i,j)
				<< " "
				<< g.depth(i,j);
			for(k=0;k<g.nv;++k)
				fout<< " " << g.val[i][j][k];
			fout << endl;
		}
	}
	return fout;
}
ostream& operator << (ostream& fout, GCLvectorfield3d& g)
{
	int i,j,k,l;

	fout << g.n1 << " " << g.n2 << " " << g.n3 << " " << g.nv << endl;
	for(i=0;i<g.n1;++i)
	{
		for(j=0;j<g.n2;++j)
		{
			for(k=0;k<g.n3;++k)
			{
				fout << g.x1[i][j][k]
					<< " "
					<< g.x2[i][j][k]
					<< " "
					<< g.x3[i][j][k]
					<< " "
					<< deg(g.lat(i,j,k))
					<< " "
					<< deg(g.lon(i,j,k))
					<< " "
					<< g.r(i,j,k)
					<< " "
					<< g.depth(i,j,k);
				for(l=0;l<g.nv;++l) fout << " " << g.val[i][j][k][l];
				fout << endl;
			}
		}
	}
	return fout;
}
} //end namespace
