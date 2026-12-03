#include "mex.h"
#include "physopt_c.h"
#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>

namespace {
using Array=std::unique_ptr<mxArray,decltype(&mxDestroyArray)>;
struct Callbacks {
    const mxArray *value, *gradient;
    bool has_parameter;
    std::thread::id owner;
    std::string error;
};
void check(int code) { if(code!=PO_OK) throw std::runtime_error(po_last_error()); }
const double* vector(const mxArray* a, mwSize length, bool bounds=false) {
    if (!mxIsDouble(a) || mxIsComplex(a) || mxIsSparse(a) || mxGetNumberOfDimensions(a)!=2 ||
        mxGetN(a)!=1 || mxGetM(a)!=length || !length) throw std::invalid_argument("Expected a real full double column vector");
    const double* data=mxGetDoubles(a);
    for(mwSize i=0;i<length;++i)
        if(bounds?std::isnan(data[i]):!std::isfinite(data[i])) throw std::invalid_argument("Invalid vector value");
    return data;
}
Array column(const double* data,mwSize n) {
    Array out(mxCreateDoubleMatrix(n,1,mxREAL),mxDestroyArray);
    std::copy_n(data,n,mxGetDoubles(out.get())); return out;
}
template<bool gradient>
int32_t PO_CALL evaluate(void* user,const double* x,uint64_t n,const po_parameters* params,
                         const double*,uint64_t,double* out,uint64_t count) {
    auto& h=*static_cast<Callbacks*>(user);
    if(std::this_thread::get_id()!=h.owner) return 1;
    try {
        auto input=column(x,n); Array param(nullptr,mxDestroyArray);
        mxArray* args[]={const_cast<mxArray*>(gradient?h.gradient:h.value),input.get(),nullptr};
        if(h.has_parameter) {
            const double* p=nullptr; uint64_t k=0;
            check(po_parameter_get(params,"value",&p,&k)); param=column(p,k);args[2]=param.get();
        }
        mxArray* raw=nullptr;
        Array error(mexCallMATLABWithTrap(1,&raw,h.has_parameter?3:2,args,"feval"),mxDestroyArray);
        Array result(raw,mxDestroyArray);
        if(error || !result) throw std::runtime_error("MATLAB callback raised an exception");
        std::copy_n(vector(result.get(),count),count,out);
        return 0;
    } catch(const std::exception& e){ h.error=e.what();return 1; }
}
void dispatch(int nlhs,mxArray** plhs,int nrhs,const mxArray** a) {
    if(nlhs!=1 || nrhs!=7 || !mxIsChar(a[0]) || !mxIsClass(a[1],"function_handle") ||
       !mxIsClass(a[2],"function_handle")) throw std::invalid_argument("Invalid PhysOpt gateway arguments");
    char command[16]{};
    if(mxGetString(a[0],command,sizeof(command))) throw std::invalid_argument("Invalid operation");
    const auto n=mxGetM(a[3]);
    const double* x=vector(a[3],n);
    Callbacks cb{a[1],a[2],!mxIsEmpty(a[6]),std::this_thread::get_id(),{}};
    po_problem* ptr=nullptr;
    check(po_problem_create(n,x,vector(a[4],n,true),vector(a[5],n,true),evaluate<false>,evaluate<true>,&cb,&ptr));
    std::unique_ptr<po_problem,decltype(&po_problem_destroy)> p(ptr,po_problem_destroy);
    if(cb.has_parameter) check(po_problem_set_parameter(ptr,"value",vector(a[6],mxGetM(a[6])),mxGetM(a[6])));
    if(std::string(command)=="verify") {
        po_report* r=nullptr;check(po_verify(ptr,x,n,42,&r));
        std::unique_ptr<po_report,decltype(&po_report_destroy)> report(r,po_report_destroy);
        if(!cb.error.empty()) throw std::runtime_error(cb.error);
        int32_t status;const char* md=nullptr;check(po_report_summary(r,&status));check(po_report_markdown(r,&md));
        const char* keys[]={"passed","markdown"};plhs[0]=mxCreateStructMatrix(1,1,2,keys);
        mxSetField(plhs[0],0,"passed",mxCreateLogicalScalar(status==PO_VERIFY_PASS));
        mxSetField(plhs[0],0,"markdown",mxCreateString(md)); return;
    }
    if(std::string(command)!="minimize") throw std::invalid_argument("Unknown operation");
    po_options o{};o.struct_size=sizeof(o);check(po_options_init(&o));o.backend=PO_LBFGSB;
    po_result* r=nullptr;check(po_solve(ptr,&o,&r));
    std::unique_ptr<po_result,decltype(&po_result_destroy)> result(r,po_result_destroy);
    if(!cb.error.empty()) throw std::runtime_error(cb.error);
    po_result_info info{}; info.struct_size=sizeof(info);check(po_result_get_info(r,&info));
    const char* keys[]={"success","termination","x","objective","message"};
    plhs[0]=mxCreateStructMatrix(1,1,5,keys);
    mxSetField(plhs[0],0,"success",mxCreateLogicalScalar(info.termination==PO_SUCCESS));
    mxSetField(plhs[0],0,"termination",mxCreateDoubleScalar(info.termination));
    mxSetField(plhs[0],0,"objective",mxCreateDoubleScalar(info.objective));
    const char* msg=nullptr;check(po_result_message(r,&msg));mxSetField(plhs[0],0,"message",mxCreateString(msg));
    Array solution(mxCreateDoubleMatrix(info.has_solution?n:0,1,mxREAL),mxDestroyArray);
    if(info.has_solution){uint64_t len=0;check(po_result_copy_x(r,mxGetDoubles(solution.get()),n,&len));}
    mxSetField(plhs[0],0,"x",solution.release());
}
}
void mexFunction(int nlhs,mxArray** plhs,int nrhs,const mxArray** prhs) {
    try { dispatch(nlhs,plhs,nrhs,prhs); }
    catch(const std::exception& e){ mexErrMsgIdAndTxt("physopt:gateway","%s",e.what()); }
}
