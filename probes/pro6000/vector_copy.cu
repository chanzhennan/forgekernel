// fk-cuda-cflags: -arch=sm_120 -lineinfo
#include <cuda_runtime.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <vector>
#include <stdexcept>
#include <cstdint>
static void ck(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
__global__ void vector_copy(const float* a,float* b,int n){
 int t=blockIdx.x*blockDim.x+threadIdx.x;
 if(((reinterpret_cast<uintptr_t>(a)|reinterpret_cast<uintptr_t>(b))&15)==0){
  int q=n/4;
  if(t<q)reinterpret_cast<float4*>(b)[t]=reinterpret_cast<const float4*>(a)[t];
  if(t<n%4)b[4*q+t]=a[4*q+t];
 }else if(t<n)b[t]=a[t];
}
static std::vector<float> probe(const std::vector<float>& x,int src_off,int dst_off){
 if(x.empty()||x.size()>4097||src_off<0||src_off>3||dst_off<0||dst_off>3)throw std::runtime_error("budget");
 int count;ck(cudaGetDeviceCount(&count));if(count!=1)throw std::runtime_error("one GPU required");
 cudaDeviceProp p{};ck(cudaGetDeviceProperties(&p,0));if(p.major!=12||p.minor!=0)throw std::runtime_error("SM120 required");
 int n=x.size(), total=n+12;size_t bytes=total*sizeof(float);
 std::vector<float>a(total,-8192.f),b(total,-8192.f);for(int i=0;i<n;i++)a[4+src_off+i]=x[i];
 float *da=nullptr,*db=nullptr;
 try{ck(cudaMalloc(&da,bytes));ck(cudaMalloc(&db,bytes));ck(cudaMemcpy(da,a.data(),bytes,cudaMemcpyHostToDevice));ck(cudaMemcpy(db,b.data(),bytes,cudaMemcpyHostToDevice));
 vector_copy<<<(n+127)/128,128>>>(da+4+src_off,db+4+dst_off,n);ck(cudaGetLastError());ck(cudaDeviceSynchronize());ck(cudaMemcpy(b.data(),db,bytes,cudaMemcpyDeviceToHost));ck(cudaFree(db));db=nullptr;ck(cudaFree(da));da=nullptr;
 }catch(...){if(da)cudaFree(da);if(db)cudaFree(db);throw;}
 return b;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("probe",&probe);}
