#pragma once
#include "householder.h"

namespace mf::kernel {
// Reflector on [alpha; x]. The implicit unit lives in an upper triangular
// block, and x is the contiguous active prefix of the pentagonal block.
inline QRReflectorResult tp_larfg(double& alpha,int n,double* x){
    if(!std::isfinite(alpha))throw std::runtime_error("Nonfinite TPQR pivot");
    double tail=0;
    for(int i=0;i<n;++i){
        if(!std::isfinite(x[i]))throw std::runtime_error("Nonfinite TPQR tail");
        tail=std::max(tail,std::abs(x[i]));
    }
    const double scale=std::max(std::abs(alpha),tail);
    if(scale==0)return {};
    if(tail==0)return {0,true};
    constexpr double tiny=std::numeric_limits<double>::min();
    const bool safe=scale>=tiny&&scale<=1./tiny;
    const double inv=safe?1./scale:0.;
    const double a=safe?alpha*inv:alpha/scale;
    double ssq=a*a;
    if(safe){for(int i=0;i<n;++i){double z=x[i]*inv;ssq+=z*z;}}
    else{for(int i=0;i<n;++i){double z=x[i]/scale;ssq+=z*z;}}
    const double beta=-std::copysign(std::sqrt(ssq),a),tau=(beta-a)/beta,denom=a-beta;
    if(safe){const double d=1./denom;for(int i=0;i<n;++i)x[i]=(x[i]*inv)*d;}
    else for(int i=0;i<n;++i)x[i]=(x[i]/scale)/denom;
    alpha=beta*scale;
    if(!std::isfinite(alpha))throw std::runtime_error("TPQR pivot overflow");
    return {tau,true};
}
inline void tp_larf_columns(int h,const double* v,double tau,double* top,double* lower,int ld,int cols){
    int c=0;
#if defined(__AVX2__) && defined(__FMA__)
    for(;c+4<=cols;c+=4){
        double w[4];qr_dot_tile<false>(h,v,lower+static_cast<std::size_t>(c)*ld,ld,w,1);
        for(int k=0;k<4;++k){
            const auto o=static_cast<std::size_t>(c+k)*ld;
            const double a=-tau*(top[o]+w[k]);top[o]+=a;qr_axpy(h,a,v,lower+o);
        }
    }
#endif
    for(;c<cols;++c){
        const auto o=static_cast<std::size_t>(c)*ld;
        const double a=-tau*(top[o]+qr_dot(h,v,lower+o));top[o]+=a;qr_axpy(h,a,v,lower+o);
    }
}
// V_full = [selected columns of I; V]. The top part contributes only the
// selected R rows to W; cross-reflector Gram products use just V.
// last[j] is the active prefix of V(:,j), in monotonically increasing order.
inline void tp_larfb(int h,int b,int cols,const double* v,const double* t,
                     const int* rows,const int* last,double* top,double* lower,int ld,
                     double* work,const double* packed,const std::size_t* offsets,const int* block_first){
    int c=0;
#if defined(__AVX2__) && defined(__FMA__)
    for(;c+4<=cols;c+=4){
        double* w=work+static_cast<std::size_t>(c)*b;
        auto* x=lower+static_cast<std::size_t>(c)*ld;
        int j=0;
        for(;j+2<=b;j+=2)qr_dot_tile<true>(last[j+1],v+static_cast<std::size_t>(j)*h,x,ld,w+j,b,h);
        if(j<b)qr_dot_tile<false>(last[j],v+static_cast<std::size_t>(j)*h,x,ld,w+j,b);
    }
#endif
    for(;c<cols;++c){
        double* w=work+static_cast<std::size_t>(c)*b;
        for(int j=0;j<b;++j)w[j]=qr_dot(last[j],v+static_cast<std::size_t>(j)*h,lower+static_cast<std::size_t>(c)*ld);
    }
    for(c=0;c<cols;++c){
        auto* w=work+static_cast<std::size_t>(c)*b;auto* r=top+static_cast<std::size_t>(c)*ld;
        for(int j=0;j<b;++j)w[j]+=r[rows[j]];
        for(int j=b-1;j>=0;--j){
            double z=0;for(int i=0;i<=j;++i)z+=t[static_cast<std::size_t>(j)*b+i]*w[i];w[j]=z;
        }
        for(int j=0;j<b;++j)r[rows[j]]-=w[j];
    }
    c=0;
#if defined(__AVX2__) && defined(__FMA__)
    for(;c+4<=cols;c+=4){
        int i=0;
        for(;i+8<=h;i+=8){
            auto* p0=lower+static_cast<std::size_t>(c)*ld+i;auto* p1=p0+ld;auto* p2=p1+ld;auto* p3=p2+ld;
            auto x0=_mm256_loadu_pd(p0),x1=_mm256_loadu_pd(p1),x2=_mm256_loadu_pd(p2),x3=_mm256_loadu_pd(p3);
            auto y0=_mm256_loadu_pd(p0+4),y1=_mm256_loadu_pd(p1+4),y2=_mm256_loadu_pd(p2+4),y3=_mm256_loadu_pd(p3+4);
            const int lo=packed?block_first[i/8]:0;
            for(int j=lo;j<b;++j){
                const auto* p=packed?packed+offsets[i/8]+static_cast<std::size_t>(j-lo)*8:v+static_cast<std::size_t>(j)*h+i;
                auto vv=_mm256_loadu_pd(p),uu=_mm256_loadu_pd(p+4);
                auto w0=_mm256_set1_pd(work[static_cast<std::size_t>(c)*b+j]);
                auto w1=_mm256_set1_pd(work[static_cast<std::size_t>(c+1)*b+j]);
                auto w2=_mm256_set1_pd(work[static_cast<std::size_t>(c+2)*b+j]);
                auto w3=_mm256_set1_pd(work[static_cast<std::size_t>(c+3)*b+j]);
                x0=_mm256_fnmadd_pd(vv,w0,x0);y0=_mm256_fnmadd_pd(uu,w0,y0);
                x1=_mm256_fnmadd_pd(vv,w1,x1);y1=_mm256_fnmadd_pd(uu,w1,y1);
                x2=_mm256_fnmadd_pd(vv,w2,x2);y2=_mm256_fnmadd_pd(uu,w2,y2);
                x3=_mm256_fnmadd_pd(vv,w3,x3);y3=_mm256_fnmadd_pd(uu,w3,y3);
            }
            _mm256_storeu_pd(p0,x0);_mm256_storeu_pd(p1,x1);_mm256_storeu_pd(p2,x2);_mm256_storeu_pd(p3,x3);
            _mm256_storeu_pd(p0+4,y0);_mm256_storeu_pd(p1+4,y1);_mm256_storeu_pd(p2+4,y2);_mm256_storeu_pd(p3+4,y3);
        }
        for(int j=0;j<b;++j)if(last[j]>i)for(int k=0;k<4;++k)
            qr_axpy(last[j]-i,-work[static_cast<std::size_t>(c+k)*b+j],v+static_cast<std::size_t>(j)*h+i,lower+static_cast<std::size_t>(c+k)*ld+i);
    }
#else
    (void)packed;(void)offsets;(void)block_first;
#endif
    for(;c<cols;++c)for(int j=0;j<b;++j)
        qr_axpy(last[j],-work[static_cast<std::size_t>(c)*b+j],v+static_cast<std::size_t>(j)*h,lower+static_cast<std::size_t>(c)*ld);
}
}
