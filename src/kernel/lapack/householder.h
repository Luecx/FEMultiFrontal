#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <limits>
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
    int i=0;
#if defined(__AVX2__) && defined(__FMA__)
    const auto alpha=_mm256_set1_pd(a);
    for(;i+8<=n;i+=8){
        _mm256_storeu_pd(y+i,_mm256_fmadd_pd(alpha,_mm256_loadu_pd(x+i),_mm256_loadu_pd(y+i)));
        _mm256_storeu_pd(y+i+4,_mm256_fmadd_pd(alpha,_mm256_loadu_pd(x+i+4),_mm256_loadu_pd(y+i+4)));
    }
#endif
    for(;i<n;++i)y[i]+=a*x[i];
}
#if defined(__AVX2__) && defined(__FMA__)
inline double qr_sum4(__m256d v){
    auto x=_mm_add_pd(_mm256_castpd256_pd128(v),_mm256_extractf128_pd(v,1));
    return _mm_cvtsd_f64(_mm_add_sd(x,_mm_unpackhi_pd(x,x)));
}
// Four RHS columns, one or two reflector columns, reusing loaded vectors.
// Independent accumulators avoid the dot-product dependency bottleneck.
template<bool Two>
inline void qr_dot_tile(int h,const double* v,const double* x,int ld,
                        double* w,int stride,int vstride=0){
    __m256d a0=_mm256_setzero_pd(),a1=a0,a2=a0,a3=a0;
    __m256d b0=a0,b1=a0,b2=a0,b3=a0;
    const auto* v2=Two?v+(vstride?vstride:h):nullptr;
    const auto* x1=x+ld;const auto* x2=x+2*static_cast<std::size_t>(ld);const auto* x3=x+3*static_cast<std::size_t>(ld);
    int i=0;
    for(;i+4<=h;i+=4){
        auto z=_mm256_loadu_pd(v+i);
        auto y0=_mm256_loadu_pd(x+i),y1=_mm256_loadu_pd(x1+i),y2=_mm256_loadu_pd(x2+i),y3=_mm256_loadu_pd(x3+i);
        a0=_mm256_fmadd_pd(z,y0,a0);a1=_mm256_fmadd_pd(z,y1,a1);
        a2=_mm256_fmadd_pd(z,y2,a2);a3=_mm256_fmadd_pd(z,y3,a3);
        if constexpr(Two){
            z=_mm256_loadu_pd(v2+i);
            b0=_mm256_fmadd_pd(z,y0,b0);b1=_mm256_fmadd_pd(z,y1,b1);
            b2=_mm256_fmadd_pd(z,y2,b2);b3=_mm256_fmadd_pd(z,y3,b3);
        }
    }
    const double* xx[4]={x,x1,x2,x3};
    double aa[4]={qr_sum4(a0),qr_sum4(a1),qr_sum4(a2),qr_sum4(a3)};
    double bb[4]={qr_sum4(b0),qr_sum4(b1),qr_sum4(b2),qr_sum4(b3)};
    for(int k=0;k<4;++k){
        for(int p=i;p<h;++p){aa[k]+=v[p]*xx[k][p];if constexpr(Two)bb[k]+=v2[p]*xx[k][p];}
        w[static_cast<std::size_t>(k)*stride]=aa[k];
        if constexpr(Two)w[static_cast<std::size_t>(k)*stride+1]=bb[k];
    }
}
#endif
struct QRReflectorResult { double tau=0; bool nonzero=false; };
// In place: x[0] becomes beta, x[1:] becomes v with implicit v[0]=1.
// No magnitude tolerance: every computed nonzero direction is retained.
inline QRReflectorResult larfg(int n,double* x) {
    if(n<=0)return {};
    double scale=0,tail=0;
    for(int i=0;i<n;++i){if(!std::isfinite(x[i]))throw std::runtime_error("Nonfinite QR front");scale=std::max(scale,std::abs(x[i]));if(i)tail=std::max(tail,std::abs(x[i]));}
    if(scale==0)return {};
    if(tail==0)return {0,true};
    double ssq=0,alpha;
    constexpr double tiny=std::numeric_limits<double>::min();
    const bool reciprocal_safe=scale>=tiny && scale<=1.0/tiny;
    const double inv=reciprocal_safe?1.0/scale:0.;
    if(reciprocal_safe){
        for(int i=0;i<n;++i){double z=x[i]*inv;ssq+=z*z;}
        alpha=x[0]*inv;
    }else{
        // Division retains the scaled norm even for subnormals and
        // values whose reciprocal would overflow/underflow.
        for(int i=0;i<n;++i){double z=x[i]/scale;ssq+=z*z;}
        alpha=x[0]/scale;
    }
    double beta=-std::copysign(std::sqrt(ssq),alpha);
    double tau=(beta-alpha)/beta,denom=alpha-beta;
    if(reciprocal_safe){
        const double inv_denom=1.0/denom;
        for(int i=1;i<n;++i)x[i]=(x[i]*inv)*inv_denom;
    }else for(int i=1;i<n;++i)x[i]=(x[i]/scale)/denom;
    x[0]=beta*scale;
    if(!std::isfinite(x[0]))throw std::runtime_error("QR pivot overflow");
    return {tau,true};
}
inline void larf(int n,const double* v,double tau,double* x) {
    if(tau==0)return;
    const double a=-tau*(x[0]+qr_dot(n-1,v+1,x+1));
    x[0]+=a;qr_axpy(n-1,a,v+1,x+1);
}

// Consecutive panel columns share one reflector and one leading row.
inline void larf_columns(int n,const double* v,double tau,double* x,int ld,int cols){
    if(tau==0||cols<=0)return;
    int c=0;
#if defined(__AVX2__) && defined(__FMA__)
    for(;c+4<=cols;c+=4){
        double w[4];auto* p=x+static_cast<std::size_t>(c)*ld;
        qr_dot_tile<false>(n-1,v+1,p+1,ld,w,1);
        for(int j=0;j<4;++j){
            auto* y=p+static_cast<std::size_t>(j)*ld;
            const double a=-tau*(y[0]+w[j]);y[0]+=a;qr_axpy(n-1,a,v+1,y+1);
        }
    }
#endif
    for(;c<cols;++c)larf(n,v,tau,x+static_cast<std::size_t>(c)*ld);
}
// V is column-major with explicit leading ones/zeros and T upper triangular.
// T represents H_0 ... H_(b-1) = I - V T V^T.
inline void larft(int h,int b,const double* v,const double* tau,double* t,const int* first=nullptr,const int* last=nullptr) {
    std::fill(t,t+static_cast<std::size_t>(b)*b,0.);
    for(int j=0;j<b;++j) {
        // Use the uninitialized destination column as work, consuming it in
        // ascending order; row i only reads entries k >= i.
        auto* w=t+static_cast<std::size_t>(j)*b;
        for(int i=0;i<j;++i){
            int lo=first?std::max(first[i],first[j]):0,hi=last?std::min(last[i],last[j]):h;
            w[i]=hi>lo?-tau[j]*qr_dot(hi-lo,v+static_cast<std::size_t>(i)*h+lo,v+static_cast<std::size_t>(j)*h+lo):0.;
        }
        for(int i=0;i<j;++i){
            double s=0;for(int k=i;k<j;++k)s+=t[static_cast<std::size_t>(k)*b+i]*w[k];
            w[i]=s;
        }
        t[static_cast<std::size_t>(j)*b+j]=tau[j];
    }
}

// B -= V (T^T or T) V^T B. The two rectangular products are dense BLAS-3
// contractions. Tile columns to reuse V and keep workspace bounded.
// B columns are independent; caller can dispatch disjoint tiles as tasks.
inline void larfb(int h,int b,int cols,const double* v,const double* t,double* a,int lda,bool transpose,double* work,
                  const int* first=nullptr,const int* last=nullptr,const double* packed=nullptr,const std::size_t* offsets=nullptr,const int* block_first=nullptr,const int* block_last=nullptr) {
    int column=0;
#if defined(__AVX2__) && defined(__FMA__)
    for(;column+4<=cols;column+=4){
        auto* w=work+static_cast<std::size_t>(column)*b;
        auto* x=a+static_cast<std::size_t>(column)*lda;
        int j=0;
        for(;j+2<=b;j+=2){
            int lo=first?first[j]:0,hi=last?last[j+1]:h;
            qr_dot_tile<true>(hi-lo,v+static_cast<std::size_t>(j)*h+lo,x+lo,lda,w+j,b,h);
        }
        if(j<b){int lo=first?first[j]:0,hi=last?last[j]:h;
            qr_dot_tile<false>(hi-lo,v+static_cast<std::size_t>(j)*h+lo,x+lo,lda,w+j,b);
        }
    }
#endif
    for(;column<cols;++column){
        auto* w=work+static_cast<std::size_t>(column)*b;
        auto* x=a+static_cast<std::size_t>(column)*lda;
        for(int j=0;j<b;++j){int lo=first?first[j]:0,hi=last?last[j]:h;
            w[j]=qr_dot(hi-lo,v+static_cast<std::size_t>(j)*h+lo,x+lo);
        }
    }
    for(int c=0;c<cols;++c) {
        auto* w=work+static_cast<std::size_t>(c)*b;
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
        for(;i+8<=h;i+=8){
            auto* p0=a+static_cast<std::size_t>(c)*lda+i;auto* p1=p0+lda;
            auto* p2=p1+lda;auto* p3=p2+lda;
            auto x0=_mm256_loadu_pd(p0),x1=_mm256_loadu_pd(p1),x2=_mm256_loadu_pd(p2),x3=_mm256_loadu_pd(p3);
            auto y0=_mm256_loadu_pd(p0+4),y1=_mm256_loadu_pd(p1+4),y2=_mm256_loadu_pd(p2+4),y3=_mm256_loadu_pd(p3+4);
            const int lo=packed?block_first[i/8]:0,hi=packed?block_last[i/8]:b;
            for(int j=lo;j<hi;++j){
                const auto* p=packed?packed+offsets[i/8]+static_cast<std::size_t>(j-lo)*8:v+static_cast<std::size_t>(j)*h+i;
                auto vv=_mm256_loadu_pd(p),uu=_mm256_loadu_pd(p+4);
                auto w0=_mm256_set1_pd(work[static_cast<std::size_t>(c)*b+j]);
                x0=_mm256_fnmadd_pd(vv,w0,x0);y0=_mm256_fnmadd_pd(uu,w0,y0);
                auto w1=_mm256_set1_pd(work[static_cast<std::size_t>(c+1)*b+j]);
                x1=_mm256_fnmadd_pd(vv,w1,x1);y1=_mm256_fnmadd_pd(uu,w1,y1);
                auto w2=_mm256_set1_pd(work[static_cast<std::size_t>(c+2)*b+j]);
                x2=_mm256_fnmadd_pd(vv,w2,x2);y2=_mm256_fnmadd_pd(uu,w2,y2);
                auto w3=_mm256_set1_pd(work[static_cast<std::size_t>(c+3)*b+j]);
                x3=_mm256_fnmadd_pd(vv,w3,x3);y3=_mm256_fnmadd_pd(uu,w3,y3);
            }
            _mm256_storeu_pd(p0,x0);_mm256_storeu_pd(p1,x1);_mm256_storeu_pd(p2,x2);_mm256_storeu_pd(p3,x3);
            _mm256_storeu_pd(p0+4,y0);_mm256_storeu_pd(p1+4,y1);_mm256_storeu_pd(p2+4,y2);_mm256_storeu_pd(p3+4,y3);
        }
        for(int j=0;j<b;++j){int lo=first?std::max(i,first[j]):i,hi=last?last[j]:h;
            if(hi>lo)for(int k=0;k<4;++k)
                qr_axpy(hi-lo,-work[static_cast<std::size_t>(c+k)*b+j],v+static_cast<std::size_t>(j)*h+lo,a+static_cast<std::size_t>(c+k)*lda+lo);
        }
    }
#endif
    for(;c<cols;++c)for(int j=0;j<b;++j){
        int lo=first?first[j]:0,hi=last?last[j]:h;
        qr_axpy(hi-lo,-work[static_cast<std::size_t>(c)*b+j],v+static_cast<std::size_t>(j)*h+lo,a+static_cast<std::size_t>(c)*lda+lo);
    }
}
} // namespace mf::kernel
