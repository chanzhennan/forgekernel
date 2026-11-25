// fk-cuda-cflags: -arch=sm_120 -lineinfo
#include <cuda_runtime.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <vector>
#include <stdexcept>
static void ck(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
// All 128 lanes publish, including inactive tail lanes; all reach the barrier.
__global__ void shared_exchange(const float* a,float* b,int n,int padded,int mode){
 __shared__ float tile[132];
 int lane=threadIdx.x, base=blockIdx.x*128, i=base+lane;
 int slot=lane+(padded?lane/32:0);
 tile[slot]=i<n?a[i]:-4096.f;
 __syncthreads();
 int peer=mode==0?(lane^65):(mode==1?(lane+33)%128:127-lane);
 float v=tile[peer+(padded?peer/32:0)];
 if(i<n)b[i]=v;
}
static std::vector<float> probe(const std::vector<float>& x,int padded,int mode){
 if(x.empty()||x.size()>4097||padded<0||padded>1||mode<0||mode>2)throw std::runtime_error("budget");
 int count;ck(cudaGetDeviceCount(&count));if(count!=1)throw std::runtime_error("one GPU required");
 ck(cudaSetDevice(0));cudaDeviceProp p{};ck(cudaGetDeviceProperties(&p,0));if(p.major!=12||p.minor!=0)throw std::runtime_error("SM120 required");
 int n=x.size(),total=n+8;size_t bytes=total*sizeof(float);
 std::vector<float>a(total,-8192.f),b(total,-8192.f);for(int i=0;i<n;i++)a[4+i]=x[i];
 float *da=nullptr,*db=nullptr;
 try{ck(cudaMalloc(&da,bytes));ck(cudaMalloc(&db,bytes));ck(cudaMemcpy(da,a.data(),bytes,cudaMemcpyHostToDevice));ck(cudaMemcpy(db,b.data(),bytes,cudaMemcpyHostToDevice));
 shared_exchange<<<(n+127)/128,128>>>(da+4,db+4,n,padded,mode);ck(cudaGetLastError());ck(cudaDeviceSynchronize());ck(cudaMemcpy(b.data(),db,bytes,cudaMemcpyDeviceToHost));ck(cudaFree(db));db=nullptr;ck(cudaFree(da));da=nullptr;
 }catch(...){if(da)cudaFree(da);if(db)cudaFree(db);throw;}
 return b;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("probe",&probe);}
