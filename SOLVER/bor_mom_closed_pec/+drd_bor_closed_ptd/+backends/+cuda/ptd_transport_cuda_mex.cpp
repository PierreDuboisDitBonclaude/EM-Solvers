#include "mex.h"
#include <windows.h>
void mexFunction(int nl,mxArray**pl,int nr,const mxArray**pr){
    if(nr!=3||nl!=2||!mxIsDouble(pr[0])||mxIsComplex(pr[0])||mxIsSparse(pr[0])||
        !mxIsDouble(pr[1])||mxGetNumberOfElements(pr[1])!=18||!mxIsChar(pr[2]))
        mexErrMsgIdAndTxt("ptd_shore_yaghjian:CUDAInput","Invalid transport call.");
    const double*cfg=mxGetPr(pr[1]);
    if(mxGetM(pr[0])!=22*cfg[0]+3*cfg[1]+7||mxGetN(pr[0])!=4*cfg[2])
        mexErrMsgIdAndTxt("ptd_shore_yaghjian:CUDAInput","Invalid transport dimensions.");
    char*path=mxArrayToString(pr[2]);
    HMODULE library=LoadLibraryExA(path,nullptr,LOAD_WITH_ALTERED_SEARCH_PATH);mxFree(path);
    if(!library)mexErrMsgIdAndTxt("ptd_shore_yaghjian:CUDALibrary","Could not load the solver-local CUDA library.");
    using Run=int(*)(const double*,const double*,double*,double*,char*,int);
    Run run=(Run)GetProcAddress(library,"ptd_transport_cuda_run_v2");
    if(!run){FreeLibrary(library);mexErrMsgIdAndTxt("ptd_shore_yaghjian:CUDALibrary","Rebuild PTD CUDA: per-limb exponent transport v2 is required.");}
    pl[0]=mxCreateDoubleMatrix((mwSize)(3*cfg[1]),(mwSize)(4*cfg[3]),mxREAL);
    pl[1]=mxCreateDoubleMatrix((mwSize)(3*cfg[1]),(mwSize)(4*cfg[3]),mxREAL);
    char message[1024]={0};int status=run(mxGetPr(pr[0]),cfg,mxGetPr(pl[0]),mxGetPr(pl[1]),message,1024);
    FreeLibrary(library);
    if(status==1)mexErrMsgIdAndTxt("ptd_shore_yaghjian:Direction","Zero direction vector.");
    if(status==2)mexErrMsgIdAndTxt("ptd_shore_yaghjian:PhysicalScalar","Impedance, radius and regularization must be positive.");
    if(status==3)mexErrMsgIdAndTxt("ptd_shore_yaghjian:CoincidentPoints","PTD source and target coincide.");
    if(status==4)mexErrMsgIdAndTxt("ptd_shore_yaghjian:PhaseRange","CUDA phase magnitude must be below 2^45.");
    if(status)mexErrMsgIdAndTxt("ptd_shore_yaghjian:CUDAFailure","CUDA status %d: %s",status,message);
}
