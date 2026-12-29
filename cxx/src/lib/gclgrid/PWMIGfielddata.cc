#include <mutex>
#include "pwmig/gclgrid/gclgrid.h"
#include "pwmig/gclgrid/PWMIGfielddata.h"
namespace pwmig::gclgrid {
using namespace pwmig::gclgrid;
using namespace mspass::utility;

PWMIGfielddata::PWMIGfielddata() : GCLvectorfield3d(),elog()
{};

PWMIGfielddata::PWMIGfielddata(const pwmig::gclgrid::GCLgrid3d& g, bool matched_normalization)
  : GCLvectorfield3d(g,matched_normalization ? 6 : 5),elog()
{};

PWMIGfielddata::PWMIGfielddata(const PWMIGfielddata& parent)
  : GCLvectorfield3d(dynamic_cast<const GCLvectorfield3d&>(parent)),elog(parent.elog)
{};

PWMIGfielddata& PWMIGfielddata::operator=(const PWMIGfielddata& parent)
{
  if(this != &parent)
  {
    this->GCLvectorfield3d::operator=(parent);
    elog=parent.elog;
  }
  return *this;
};

std::mutex elog_lock;
void PWMIGfielddata::accumulate(const pwmig::pwmigcore::PWMIGmigrated_seismogram& d,
                                double beam_weight)
{
  if (!(beam_weight>0.0 && beam_weight<=1.0))
    throw MsPASSError("PWMIGfielddata::accumulate: beam weight must be in (0, 1]",
                      ErrorSeverity::Invalid);
  if (nv!=6 && beam_weight!=1.0)
    throw MsPASSError("PWMIGfielddata::accumulate: nonunit beam weights require a matched field",
                      ErrorSeverity::Invalid);
  if(d.live)
  {
    const auto i=d.ix1;
    const auto j=d.ix2;
    const size_t n3=this->n3;
    if( (n3!=d.dweight.size()) || (n3!=d.domega.size()) || (n3!=d.migrated_data.columns()))
    {
      stringstream ss;
      ss << "PWMIGfielddata::accumulate:  inconsistent array sizes"<<endl
         << "dweight vector length="<<d.dweight.size()
         << " domega vector length="<<d.domega.size()<<endl
         << "migrated data matrix size="<<d.migrated_data.rows()<<"X"<<d.migrated_data.columns()<<endl
         << "Internal grid n3 dimension="<<n3<<endl;
      throw MsPASSError(ss.str(),ErrorSeverity::Fatal);
    }
    size_t k,kk;
    for(k=0,kk=n3-1;k<n3;++k,--kk)
    {
      if (nv == 6)
      {
        const double weight=d.dweight[kk]*d.domega[kk]*beam_weight;
        this->val[i][j][k][5]=weight;
        for (size_t l=0;l<3;++l)
          this->val[i][j][k][l]=d.migrated_data(l,kk)*weight;
      }
      else
      {
        for (size_t l=0;l<3;++l)
          this->val[i][j][k][l]=d.migrated_data(l,kk)*d.dweight[kk]*d.domega[kk];
      }
      this->val[i][j][k][3]=d.domega[kk];
      this->val[i][j][k][4]=d.dweight[kk];
    }
  }
  if(d.elog.size()>0)
  {
    const std::lock_guard<std::mutex> lock(elog_lock);
    list<LogData> logdata=d.elog.get_error_log();
    for(auto lptr=logdata.begin();lptr!=logdata.end();++lptr)
    {
      stringstream ss;
      ss << "Migrated data with ix1="<<d.ix1<<" and ix2="<<d.ix2<<" contained the following error message:"<<endl
          << lptr->message<<endl;
      this->elog.log_error(lptr->algorithm,string(ss.str()),lptr->badness);
    }
  }
}

} // End namespace
