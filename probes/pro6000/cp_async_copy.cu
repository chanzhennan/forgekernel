// fk-cuda-cflags: -arch=sm_120 -lineinfo
#include <cuda_runtime.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <vector>
#include <stdexcept>
#include <cstdint>
static void ck(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
// Full tiles only: 128 threads * 16 bytes = 2048 bytes per CTA.
__global__ void cp_async_copy(const float* a,float* b,int mode){
 __shared__ __align__(16) float tile[512];
 int t=threadIdx.x,base=blockIdx.x*512;
 unsigned shared_addr=static_cast<unsigned>(__cvta_generic_to_shared(tile+4*t));
 asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(shared_addr),"l"(a+base+4*t) : "memory");
 asm volatile("cp.async.commit_group;" ::: "memory");
 asm volatile("cp.async.wait_group 0;" ::: "memory");
 // Each producer waits for its own copy, then all threads rendezvous.
 __syncthreads();
 int peer=mode==0?(t^65):(t+33)%128;
 reinterpret_cast<float4*>(b+base)[t]=reinterpret_cast<const float4*>(tile)[peer];
}
static std::vector<float> probe(const std::vector<float>& x,int mode){
 if(x.empty()||x.size()>8192||x.size()%512||mode<0||mode>1)throw std::runtime_error("full-tile budget");
 int count;ck(cudaGetDeviceCount(&count));if(count!=1)throw std::runtime_error("one GPU required");
 ck(cudaSetDevice(0));cudaDeviceProp p{};ck(cudaGetDeviceProperties(&p,0));if(p.major!=12||p.minor!=0)throw std::runtime_error("SM120 required");
 int n=x.size();std::vector<float>a(n+8,-16384.f),b(n+8,-16384.f);for(int i=0;i<n;i++)a[4+i]=x[i];
 float *da=nullptr,*db=nullptr;
 try{ck(cudaMalloc(&da,a.size()*4));ck(cudaMalloc(&db,b.size()*4));
 if((reinterpret_cast<uintptr_t>(da+4)|reinterpret_cast<uintptr_t>(db+4))&15)throw std::runtime_error("16-byte alignment required");
 ck(cudaMemcpy(da,a.data(),a.size()*4,cudaMemcpyHostToDevice));ck(cudaMemcpy(db,b.data(),b.size()*4,cudaMemcpyHostToDevice));
 cp_async_copy<<<n/512,128>>>(da+4,db+4,mode);ck(cudaGetLastError());ck(cudaDeviceSynchronize());ck(cudaMemcpy(b.data(),db,b.size()*4,cudaMemcpyDeviceToHost));ck(cudaFree(db));db=nullptr;ck(cudaFree(da));da=nullptr;
 }catch(...){if(da)cudaFree(da);if(db)cudaFree(db);throw;}
 return b;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("probe",&probe);}
