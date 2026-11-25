// fk-cuda-cflags: -arch=sm_120 -lineinfo
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <vector>
#include <stdexcept>
#include <cmath>
static void ck(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
// Public CUDA WMMA API owns fragment lane mapping. Exactly one full warp.
__global__ void wmma_fp16(const half* a,const half* b,const float* c,float* d){
 using namespace nvcuda;
 wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major> af;
 wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::col_major> bf;
 wmma::fragment<wmma::accumulator,16,16,16,float> cf,df;
 wmma::load_matrix_sync(af,a,16);wmma::load_matrix_sync(bf,b,16);
 wmma::load_matrix_sync(cf,c,16,wmma::mem_row_major);
 wmma::mma_sync(df,af,bf,cf);
 wmma::store_matrix_sync(d,df,16,wmma::mem_row_major);
}
static std::vector<float> probe(const std::vector<float>& a,const std::vector<float>& b,const std::vector<float>& c){
 if(a.size()!=256||b.size()!=256||c.size()!=256)throw std::runtime_error("one 16x16 tile required");
 for(const auto* v:{&a,&b,&c})for(float x:*v)if(!std::isfinite(x)||std::abs(x)>512||x!=std::floor(x))throw std::runtime_error("small exact integers required");
 int count;ck(cudaGetDeviceCount(&count));if(count!=1)throw std::runtime_error("one GPU required");
 ck(cudaSetDevice(0));cudaDeviceProp p{};ck(cudaGetDeviceProperties(&p,0));if(p.major!=12||p.minor!=0)throw std::runtime_error("SM120 required");
 std::vector<half> ha(256),hb(256);for(int i=0;i<16;i++)for(int j=0;j<16;j++){ha[i*16+j]=__float2half(a[i*16+j]);hb[j*16+i]=__float2half(b[i*16+j]);}
 // 8 float guard prefix keeps D payload 32-byte aligned.
 std::vector<float> out(272,-32768.f);half *da=nullptr,*db=nullptr;float *dc=nullptr,*dd=nullptr;
 try{ck(cudaMalloc(&da,512));ck(cudaMalloc(&db,512));ck(cudaMalloc(&dc,1024));ck(cudaMalloc(&dd,1088));
 ck(cudaMemcpy(da,ha.data(),512,cudaMemcpyHostToDevice));ck(cudaMemcpy(db,hb.data(),512,cudaMemcpyHostToDevice));ck(cudaMemcpy(dc,c.data(),1024,cudaMemcpyHostToDevice));ck(cudaMemcpy(dd,out.data(),1088,cudaMemcpyHostToDevice));
 wmma_fp16<<<1,32>>>(da,db,dc,dd+8);ck(cudaGetLastError());ck(cudaDeviceSynchronize());ck(cudaMemcpy(out.data(),dd,1088,cudaMemcpyDeviceToHost));
 ck(cudaFree(dd));dd=nullptr;ck(cudaFree(dc));dc=nullptr;ck(cudaFree(db));db=nullptr;ck(cudaFree(da));da=nullptr;
 }catch(...){if(da)cudaFree(da);if(db)cudaFree(db);if(dc)cudaFree(dc);if(dd)cudaFree(dd);throw;}
 return out;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("probe",&probe);}
