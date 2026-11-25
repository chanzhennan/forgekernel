// fk-cuda-cflags: -arch=sm_120 -lineinfo
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <cstdint>
__global__ void scalar_copy_timing(const float* a,float* b,int n){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)b[i]=a[i];
}
__global__ void vector_copy_timing(const float* a,float* b,int n){
 int t=blockIdx.x*blockDim.x+threadIdx.x,q=n/4;
 if(t<q)reinterpret_cast<float4*>(b)[t]=reinterpret_cast<const float4*>(a)[t];
 if(t<n%4)b[q*4+t]=a[q*4+t];
}
void copy(torch::Tensor a,torch::Tensor b,bool vector){
 TORCH_CHECK(a.is_cuda()&&b.is_cuda()&&a.device()==b.device(),"same CUDA device required");
 TORCH_CHECK(a.scalar_type()==torch::kFloat32&&b.scalar_type()==torch::kFloat32,"float32");
 TORCH_CHECK(a.is_contiguous()&&b.is_contiguous()&&a.numel()==b.numel(),"contiguous same size");
 TORCH_CHECK(a.numel()>0&&a.numel()<=4194304,"size budget");
 auto x=a.data_ptr<float>();auto y=b.data_ptr<float>();
 TORCH_CHECK(((reinterpret_cast<uintptr_t>(x)|reinterpret_cast<uintptr_t>(y))&15)==0,"16B alignment");
 int n=a.numel();auto stream=c10::cuda::getCurrentCUDAStream(a.get_device());
 if(vector)vector_copy_timing<<<((n+3)/4+255)/256,256,0,stream>>>(x,y,n);
 else scalar_copy_timing<<<(n+255)/256,256,0,stream>>>(x,y,n);
 auto e=cudaGetLastError();TORCH_CHECK(e==cudaSuccess,cudaGetErrorString(e));
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("copy",&copy);}
