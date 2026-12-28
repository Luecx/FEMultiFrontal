#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

namespace mf::kernel {
// Unscaled norm is never squared; scaling also keeps subnormals usable.
inline double qr_dot(int n,const double* x,const double* y) {
    int i=0;double sum=0;
#if defined(__AVX2__) && defined(__FMA__)
    __m256d a=_mm256_setzero_pd(),b=a,c=a,d=a;
    for(;i+16<=n;i+=16){
        a=_mm256_fmadd_pd(_mm256_loadu_pd(x+i),_mm256_loadu_pd(y+i),a);
        b=_mm256_fmadd_pd(_mm256_loadu_pd(x+i+4),_mm256_loadu_pd(y+i+4),b);
        c=_mm256_fmadd_pd(_mm256_loadu_pd(x+i+8),_mm256_loadu_pd(y+i+8),c);
        d=_mm256_fmadd_pd(_mm256_loadu_pd(x+i+12),_mm256_loadu_pd(y+i+12),d);
    }
    alignas(32) double v[4];_mm256_store_pd(v,_mm256_add_pd(_mm256_add_pd(a,b),_mm256_add_pd(c,d)));
    sum=(v[0]+v[1])+(v[2]+v[3]);
#endif
    for(;i<n;++i)sum+=x[i]*y[i];
    return sum;
}
inline void qr_axpy(int n,double a,const double* __restrict x,double* __restrict y) {
    for(int i=0;i<n;++i)y[i]+=a*x[i];
}
struct QRReflectorResult { double tau=0; bool nonzero=false; };
// In place: x[0] becomes beta, x[1:] becomes v with implicit v[0]=1.
// No magnitude tolerance: every computed nonzero direction is retained.
inline QRReflectorResult larfg(int n,double* x) {
    if(n<=0)return {};
    double scale=0,tail=0;
    for(int i=0;i<n;++i){if(!std::isfinite(x[i]))throw std::runtime_error("Nonfinite QR front");scale=std::max(scale,std::abs(x[i]));if(i)tail=std::max(tail,std::abs(x[i]));}
    if(scale==0)return {};
    if(tail==0)return {0,true};
    double ssq=0;
    for(int i=0;i<n;++i){double z=x[i]/scale;ssq+=z*z;}
    double alpha=x[0]/scale,beta=-std::copysign(std::sqrt(ssq),alpha);
    double tau=(beta-alpha)/beta,denom=alpha-beta;
    for(int i=1;i<n;++i)x[i]=(x[i]/scale)/denom;
    x[0]=beta*scale;
    if(!std::isfinite(x[0]))throw std::runtime_error("QR pivot overflow");
    return {tau,true};
}
inline void larf(int n,const double* v,double tau,double* x) {
    if(tau==0)return;
    const double a=-tau*(x[0]+qr_dot(n-1,v+1,x+1));
    x[0]+=a;qr_axpy(n-1,a,v+1,x+1);
}

// V is column-major with explicit leading ones/zeros and T upper triangular.
// T represents H_0 ... H_(b-1) = I - V T V^T.
inline void larft(int h,int b,const double* v,const double* tau,double* t) {
    std::fill(t,t+static_cast<std::size_t>(b)*b,0.);
    std::vector<double> w(b);
    for(int j=0;j<b;++j) {
        for(int i=0;i<j;++i)w[i]=-tau[j]*qr_dot(h,v+static_cast<std::size_t>(i)*h,v+static_cast<std::size_t>(j)*h);
        for(int i=0;i<j;++i){
            double s=0;for(int k=i;k<j;++k)s+=t[static_cast<std::size_t>(k)*b+i]*w[k];
            t[static_cast<std::size_t>(j)*b+i]=s;
        }
        t[static_cast<std::size_t>(j)*b+j]=tau[j];
    }
}

// B -= V (T^T or T) V^T B. The two rectangular products are dense BLAS-3
// contractions. Tile columns to reuse V and keep workspace bounded.
// B columns are independent; caller can dispatch disjoint tiles as tasks.
inline void larfb(int h,int b,int cols,const double* v,const double* t,double* a,int lda,bool transpose,double* work) {
    for(int c=0;c<cols;++c) {
        auto* w=work+static_cast<std::size_t>(c)*b;
        auto* x=a+static_cast<std::size_t>(c)*lda;
        for(int j=0;j<b;++j)w[j]=qr_dot(h,v+static_cast<std::size_t>(j)*h,x);
        if(transpose){
            for(int j=b-1;j>=0;--j){double z=0;for(int i=0;i<=j;++i)z+=t[static_cast<std::size_t>(j)*b+i]*w[i];w[j]=z;}
        }else{
            for(int i=0;i<b;++i){double z=0;for(int j=i;j<b;++j)z+=t[static_cast<std::size_t>(j)*b+i]*w[j];w[i]=z;}
        }
    }
    // Four RHS columns together; AVX2 rows arranged in independent accumulators.
    int c=0;
#if defined(__AVX2__) && defined(__FMA__)
    for(;c+4<=cols;c+=4){
        int i=0;
        for(;i+4<=h;i+=4){
            __m256d x0=_mm256_loadu_pd(a+static_cast<std::size_t>(c)*lda+i);
            __m256d x1=_mm256_loadu_pd(a+static_cast<std::size_t>(c+1)*lda+i);
            __m256d x2=_mm256_loadu_pd(a+static_cast<std::size_t>(c+2)*lda+i);
            __m256d x3=_mm256_loadu_pd(a+static_cast<std::size_t>(c+3)*lda+i);
            for(int j=0;j<b;++j){
                auto vv=_mm256_loadu_pd(v+static_cast<std::size_t>(j)*h+i);
                x0=_mm256_fnmadd_pd(vv,_mm256_set1_pd(work[static_cast<std::size_t>(c)*b+j]),x0);
                x1=_mm256_fnmadd_pd(vv,_mm256_set1_pd(work[static_cast<std::size_t>(c+1)*b+j]),x1);
                x2=_mm256_fnmadd_pd(vv,_mm256_set1_pd(work[static_cast<std::size_t>(c+2)*b+j]),x2);
                x3=_mm256_fnmadd_pd(vv,_mm256_set1_pd(work[static_cast<std::size_t>(c+3)*b+j]),x3);
            }
            _mm256_storeu_pd(a+static_cast<std::size_t>(c)*lda+i,x0);
            _mm256_storeu_pd(a+static_cast<std::size_t>(c+1)*lda+i,x1);
            _mm256_storeu_pd(a+static_cast<std::size_t>(c+2)*lda+i,x2);
            _mm256_storeu_pd(a+static_cast<std::size_t>(c+3)*lda+i,x3);
        }
        for(int j=0;j<b;++j)for(int k=0;k<4;++k)
            qr_axpy(h-i,-work[static_cast<std::size_t>(c+k)*b+j],v+static_cast<std::size_t>(j)*h+i,a+static_cast<std::size_t>(c+k)*lda+i);
    }
#endif
    for(;c<cols;++c)for(int j=0;j<b;++j)
        qr_axpy(h,-work[static_cast<std::size_t>(c)*b+j],v+static_cast<std::size_t>(j)*h,a+static_cast<std::size_t>(c)*lda);
}
} // namespace mf::kernel
