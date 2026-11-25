// fk-cuda-cflags: -arch=sm_120 -lineinfo
#include <cuda_runtime.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <vector>
#include <stdexcept>
static void ck(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
// Full physical warps participate, even when their input is padding.
__global__ void warp_shuffle(const float* a,float* b,int n,int mode){
 int i=blockIdx.x*128+threadIdx.x,lane=threadIdx.x&31;
 float v=i<n?a[i]:0.f;
 if(mode<2){
  int peer=lane^(mode==0?1:16);
  float out=__shfl_sync(0xffffffffu,v,peer,32);
  if(i<n)b[i]=out;
 }else{
  for(int delta=16;delta>0;delta>>=1){
   float other=__shfl_down_sync(0xffffffffu,v,delta,32);
   if(lane+delta<32)v+=other;
  }
  if(lane==0 && i<n)b[i/32]=v;
 }
}
static std::vector<float> probe(const std::vector<float>& x,int mode){
 if(x.empty()||x.size()>4097||mode<0||mode>2)throw std::runtime_error("budget");
 int count;ck(cudaGetDeviceCount(&count));if(count!=1)throw std::runtime_error("one GPU required");
 ck(cudaSetDevice(0));cudaDeviceProp p{};ck(cudaGetDeviceProperties(&p,0));if(p.major!=12||p.minor!=0)throw std::runtime_error("SM120 required");
 int n=x.size(),nout=mode==2?(n+31)/32:n;
 std::vector<float>a(n+8,-8192.f),b(nout+8,-8192.f);for(int i=0;i<n;i++)a[4+i]=x[i];
 float *da=nullptr,*db=nullptr;
 try{ck(cudaMalloc(&da,a.size()*4));ck(cudaMalloc(&db,b.size()*4));ck(cudaMemcpy(da,a.data(),a.size()*4,cudaMemcpyHostToDevice));ck(cudaMemcpy(db,b.data(),b.size()*4,cudaMemcpyHostToDevice));
 warp_shuffle<<<(n+127)/128,128>>>(da+4,db+4,n,mode);ck(cudaGetLastError());ck(cudaDeviceSynchronize());ck(cudaMemcpy(b.data(),db,b.size()*4,cudaMemcpyDeviceToHost));ck(cudaFree(db));db=nullptr;ck(cudaFree(da));da=nullptr;
 }catch(...){if(da)cudaFree(da);if(db)cudaFree(db);throw;}
 return b;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("probe",&probe);}
