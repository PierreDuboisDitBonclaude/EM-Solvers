"""Build the common FP64 plane-spectrum sum for MATLAB/Octave and the CUDA driver."""
import ctypes as C
import os
from pathlib import Path
import shutil
import subprocess

here=Path(__file__).resolve().parent
pf=Path(os.environ["ProgramFiles"])
cuda=Path(os.environ.get("DRD_CUDA_ROOT",Path(shutil.which("nvcc")).parents[1]))
octave=Path(os.environ.get("OCTAVE_ROOT",pf/"GNU Octave/Octave-10.3.0"))/"mingw64"
matlab=Path(os.environ.get("MATLAB_ROOT",Path(shutil.which("matlab")).parents[1]))
octver=next(p.name.removeprefix("octave-") for p in (octave/"include").glob("octave-*") if p.is_dir())
dll_dir=os.add_dll_directory(str(cuda/"bin"))
dll=next(p for p in (cuda/"bin").glob("nvrtc64*.dll") if ".alt." not in p.name)
lib=C.CDLL(str(dll)); prog=C.c_void_p()
headers=(C.c_char_p*1)((here/"spectrum_sum.h").read_bytes());names=(C.c_char_p*1)(b"spectrum_sum.h")
def ck(rc):
    if rc!=0: raise RuntimeError(f"NVRTC status {rc}")
ck(lib.nvrtcCreateProgram(C.byref(prog),(here/"strut_spectrum.cu").read_bytes(),b"strut_spectrum.cu",1,headers,names))
try:
    opts=(C.c_char_p*3)(b"--gpu-architecture=compute_75",b"--std=c++14",b"--fmad=false")
    rc=lib.nvrtcCompileProgram(prog,len(opts),opts)
    if rc:
        size=C.c_size_t();lib.nvrtcGetProgramLogSize(prog,C.byref(size));msg=C.create_string_buffer(size.value)
        lib.nvrtcGetProgramLog(prog,msg);raise RuntimeError(msg.value.decode())
    size=C.c_size_t();ck(lib.nvrtcGetPTXSize(prog,C.byref(size)));ptx=C.create_string_buffer(size.value)
    ck(lib.nvrtcGetPTX(prog,ptx))
    (here/"strut_spectrum.ptx").write_bytes(b"\n".join(line.rstrip() for line in ptx.value.rstrip().splitlines())+b"\n")
finally:
    lib.nvrtcDestroyProgram(C.byref(prog))
cmd=[str(octave/"bin/g++.exe"),"-std=c++14","-O3","-shared","-fopenmp","-ffp-contract=off","-Wl,--export-all-symbols","-I"+str(cuda/"include")]
env=dict(os.environ,PATH=str(octave/"bin")+os.pathsep+os.environ["PATH"])
for rt,ext,flags,lflags in (
    ("octave","mex",["-DSTRUT_OCTAVE_MEX_ABI=1","-I"+str(octave/f"include/octave-{octver}/octave")],["-L"+str(octave/f"lib/octave/{octver}"),"-loctmex","-loctinterp"]),
    ("matlab","mexw64",["-DMATLAB_MEX_FILE","-I"+str(matlab/"extern/include")],["-L"+str(matlab/"bin/win64"),"-l:libmex.dll","-l:libmx.dll"])):
    dst=here/rt;dst.mkdir(exist_ok=True)
    subprocess.run(cmd+flags+["-DSTRUT_CPU_ONLY",str(here/"strut_spectrum.cpp")]+lflags+["-o",str(dst/("strut_spectrum_cpu."+ext))],env=env,check=True)
    subprocess.run(cmd+flags+[str(here/"strut_spectrum.cpp"),str(cuda/"lib/x64/cuda.lib")]+lflags+["-o",str(dst/("strut_spectrum."+ext))],env=env,check=True)
