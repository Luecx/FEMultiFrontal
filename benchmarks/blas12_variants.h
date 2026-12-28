#pragma once
// Experimental kernels only. No production dispatch is changed.
#include "kernel/blas1/amax.h"
#include "kernel/blas1/axpy.h"
#include "kernel/blas1/axpy_active.h"
#include "kernel/blas1/axpy_indexed.h"
#include "kernel/blas1/dot_indexed.h"
#include "kernel/blas2/gemv.h"
#include "kernel/blas2/ger.h"
#include "kernel/blas2/spr.h"
#include "kernel/blas2/trsv_panel.h"
#include <array>
#include <cmath>
#include <span>
#include <algorithm>
#include <limits>

namespace mf::experiment {
using Ind = std::span<const int>;
#define EXP_NOINLINE [[gnu::noinline]]
#if defined(__AVX2__) && defined(__FMA__)
constexpr bool simd = true;
inline __m256d gather(const double* x, const int* ids) {
    return _mm256_i32gather_pd(x, _mm_loadu_si128(reinterpret_cast<const __m128i*>(ids)), 8);
}
inline __m256d load4(const double* x, const int* ids) {
    return _mm256_setr_pd(x[ids[0]], x[ids[1]], x[ids[2]], x[ids[3]]);
}
inline void scatter(double* y, const int* ids, __m256d v) {
    alignas(32) double tmp[4]; _mm256_store_pd(tmp,v);
    for (int j=0;j<4;++j) y[ids[j]]=tmp[j];
}
inline double sum4(__m256d v) {
    alignas(32) double a[4]; _mm256_store_pd(a,v); return (a[0]+a[1])+(a[2]+a[3]);
}
#else
constexpr bool simd = false;
#endif

// Dense AXPY: compiler alias optimization, explicit unroll, AVX2 register widths.
template<int U> inline void dense(int n, double a, const double* __restrict x, double* __restrict y) {
    int i=0;
    if constexpr (U>1) for (;i+U<=n;i+=U) for(int j=0;j<U;++j) y[i+j]+=a*x[i+j];
    for (;i<n;++i) y[i]+=a*x[i];
}
template<int U> inline void dense_vec(int n,double a,const double* x,double* y) {
    int i=0;
#if defined(__AVX2__) && defined(__FMA__)
    const auto alpha=_mm256_set1_pd(a);
    for(;i+4*U<=n;i+=4*U) for(int j=0;j<U;++j) {
        const int k=i+4*j; _mm256_storeu_pd(y+k,_mm256_fmadd_pd(alpha,_mm256_loadu_pd(x+k),_mm256_loadu_pd(y+k)));
    }
    for(;i+4<=n;i+=4) _mm256_storeu_pd(y+i,_mm256_fmadd_pd(alpha,_mm256_loadu_pd(x+i),_mm256_loadu_pd(y+i)));
#endif
    for(;i<n;++i) y[i]+=a*x[i];
}
template<int V> EXP_NOINLINE void axpy(int n,double a,const double* x,double* y) {
    if constexpr(V==0) kernel::axpy(n,a,x,y);
    else if constexpr(V<=4) dense<(1<<(V-1))>(n,a,x,y);
    else dense_vec<(1<<(V-5))>(n,a,x,y);
}

// Indexed updates. Sorted unique IDs are used by FEMF. The vector path only
// groups contiguous IDs for indexed AXPY (also safe for arbitrary/repeated IDs).
template<int V> EXP_NOINLINE void axpy_indexed(int n,double a,const double* x,const int* ids,double* y) {
    if constexpr(V==0) {kernel::axpy_indexed(n,a,x,ids,y); return;}
    int i=0;
    if constexpr(V<=3) {
        constexpr int U=1<<V;
        for(;i+U<=n;i+=U) for(int j=0;j<U;++j) y[ids[i+j]]+=a*x[i+j];
    } else if constexpr(V==4 || V==5) {
        while(i<n) {
            int end=i+1; while(end<n && ids[end]==ids[end-1]+1) ++end;
            if constexpr(V==4) dense<1>(end-i,a,x+i,y+ids[i]);
            else dense_vec<2>(end-i,a,x+i,y+ids[i]);
            i=end;
        }
    } else {
#if defined(__AVX2__) && defined(__FMA__)
        constexpr int U=1<<(V-6);
        const auto alpha=_mm256_set1_pd(a);
        for(;i+4*U<=n;) {
            bool contiguous=true; for(int j=1;j<4*U;++j) contiguous &= ids[i+j]==ids[i]+j;
            if(contiguous) {dense_vec<U>(4*U,a,x+i,y+ids[i]);i+=4*U;}
            else if constexpr(V==6) { // gather + scalar scatter, guard duplicate IDs
                bool unique=true; for(int j=0;j<4;++j) for(int k=0;k<j;++k) unique &= ids[i+j]!=ids[i+k];
                if(unique) {scatter(y,ids+i,_mm256_fmadd_pd(alpha,_mm256_loadu_pd(x+i),gather(y,ids+i)));i+=4;}
                else {y[ids[i]]+=a*x[i];++i;}
            } else {y[ids[i]]+=a*x[i];++i;}
        }
#endif
    }
    for(;i<n;++i) y[ids[i]]+=a*x[i];
}

// Active AXPY: finite checks are retained; two-pass variants may modify more
// entries before reporting failure (callers discard the failed factorization).
template<int V> inline bool active_impl(Ind ids,double a,const double* x,double* y) {
    int n=int(ids.size()),i=0;
    if constexpr(V==0) return kernel::axpy_active(ids,a,x,y);
    else if constexpr(V==1) {
        for(int k:ids) {y[k]+=a*x[k]; if(!all_finite(y[k])) return false;} return true;
    } else if constexpr(V==2) {
        for(int k:ids) y[k]+=a*x[k];
        for(int k:ids) if(!all_finite(y[k])) return false;
        return true;
    } else if constexpr(V==3) {
        while(i<n) {int e=i+1;while(e<n && ids[e]==ids[e-1]+1) ++e;
            dense<1>(e-i,a,x+ids[i],y+ids[i]);
            for(int j=i;j<e;++j) if(!all_finite(y[ids[j]])) return false;
            i=e;
        } return true;
    } else {
#if defined(__AVX2__) && defined(__FMA__)
        constexpr int U= V<=6 ? (1<<(V-4)) : 1;
        const auto alpha=_mm256_set1_pd(a);
        for(;i+4<=n;) {
            int start=ids[i];
            if(i+4*U<=n && ids[i+4*U-1]==start+4*U-1) {
                for(int j=0;j<U;++j) {int k=start+4*j; auto v=_mm256_fmadd_pd(alpha,_mm256_loadu_pd(x+k),_mm256_loadu_pd(y+k));if(!all_finite(v))return false;_mm256_storeu_pd(y+k,v);} i+=4*U;
            } else if(ids[i+3]==start+3) {
                auto v=_mm256_fmadd_pd(alpha,_mm256_loadu_pd(x+start),_mm256_loadu_pd(y+start));if(!all_finite(v))return false;_mm256_storeu_pd(y+start,v);i+=4;
            } else if constexpr(V>=7) {
                auto xx= V==7 ? gather(x,ids.data()+i) : load4(x,ids.data()+i);
                auto yy= V==7 ? gather(y,ids.data()+i) : load4(y,ids.data()+i);
                auto v=_mm256_fmadd_pd(alpha,xx,yy); if(!all_finite(v))return false;scatter(y,ids.data()+i,v);i+=4;
            } else {y[start]+=a*x[start];if(!all_finite(y[start]))return false;++i;}
        }
#endif
        for(;i<n;++i){int k=ids[i];y[k]+=a*x[k];if(!all_finite(y[k]))return false;} return true;
    }
}
template<int V> EXP_NOINLINE bool axpy_active(Ind ids,double a,const double* x,double* y) {return active_impl<V>(ids,a,x,y);}

// Indexed dot: independent scalar sums, hardware gather, scalar loads assembled
// into a vector, and contiguous-run fast path (reduction order can change).
template<int V> EXP_NOINLINE double dot_indexed(int n,const double* x,const int* ids,const double* y) {
    if constexpr(V==0) return kernel::dot_indexed(n,x,ids,y);
    int i=0; double result=0;
    if constexpr(V<=3) {
        constexpr int U=1<<std::max(0,V-1); double s[U]{};
        for(;i+U<=n;i+=U) for(int j=0;j<U;++j)s[j]+=x[i+j]*y[ids[i+j]];
        for(double v:s)result+=v;
    } else {
#if defined(__AVX2__) && defined(__FMA__)
        constexpr int U=V==4?1:V==5?2:V==6?4:V==7?2:4;
        __m256d s[U];for(auto& v:s)v=_mm256_setzero_pd();
        for(;i+4*U<=n;i+=4*U) for(int j=0;j<U;++j){int k=i+4*j;
            __m256d v;
            if constexpr(V==9) {v=(ids[k+3]==ids[k]+3 && ids[k+1]==ids[k]+1 && ids[k+2]==ids[k]+2)?_mm256_loadu_pd(y+ids[k]):gather(y,ids+k);}
            else if constexpr(V>=7) v=load4(y,ids+k);
            else v=gather(y,ids+k);
            s[j]=_mm256_fmadd_pd(_mm256_loadu_pd(x+k),v,s[j]);
        }
        for(auto v:s)result+=sum4(v);
#endif
    }
    for(;i<n;++i)result+=x[i]*y[ids[i]];
    return result;
}

// Preserve incumbent amax semantics (NaN entries ignored, infinity accepted).
template<int V> EXP_NOINLINE double amax(Ind ids,const double* x) {
    if constexpr(V==0) return kernel::amax(ids,x);
    int n=int(ids.size()),i=0;double result=0;
    if constexpr(V<=3) {
        constexpr int U=1<<V;double s[U]{};
        for(;i+U<=n;i+=U) for(int j=0;j<U;++j)s[j]=std::max(s[j],std::abs(x[ids[i+j]]));
        for(double v:s)result=std::max(result,v);
    } else {
#if defined(__AVX2__) && defined(__FMA__)
        constexpr int U=(V==4 || V==7)?1:2;__m256d s[U];for(auto& v:s)v=_mm256_setzero_pd();
        const auto sign=_mm256_set1_pd(-0.0);
        for(;i+4*U<=n;i+=4*U)for(int j=0;j<U;++j){int k=i+4*j;__m256d v;
            if constexpr(V==6 || V==7) v=load4(x,ids.data()+k);
            else if constexpr(V==8) v=ids[k+3]==ids[k]+3?_mm256_loadu_pd(x+ids[k]):gather(x,ids.data()+k);
            else v=gather(x,ids.data()+k);
            s[j]=_mm256_max_pd(_mm256_andnot_pd(sign,v),s[j]); // second operand wins on NaN
        }
        for(auto v:s){alignas(32) double t[4];_mm256_store_pd(t,v);for(double z:t)result=std::max(result,z);}
#endif
    }
    for(;i<n;++i)result=std::max(result,std::abs(x[ids[i]]));
    return result;
}

// GEMV: retain pivot order per entry. Compare scalar row/column traversal,
// register block sizes and an indexed gather/scatter tile for holes.
template<int V> EXP_NOINLINE bool gemv(Panel<const double> a,const double* x,std::ptrdiff_t xs,Ind ids,double* y) {
    int i=0,n=int(ids.size());
    if constexpr(V==0) return kernel::gemv(a,x,xs,ids,y);
    else if constexpr(V==1) {
        for(int r:ids){double t=y[r];for(int p=0;p<a.cols;++p)t-=x[p*xs]*a(r,p);y[r]=t;if(!all_finite(t))return false;}return true;
    } else if constexpr(V==2 || V==3) {
        for(int p=0;p<a.cols;++p){auto col=a.col(p);double alpha=-x[p*xs];
            if constexpr(V==2) {for(int r:ids)y[r]+=alpha*col[r];}
            else if(!active_impl<3>(ids,alpha,col,y))return false;
        }
        for(int r:ids)if(!all_finite(y[r]))return false;
        return true;
    } else {
#if defined(__AVX2__) && defined(__FMA__)
        constexpr int U=V<=7?(1<<(V-4)): (V==8?1:2);
        for(;i+4<=n;){int r=ids[i];
            if(i+4*U<=n && ids[i+4*U-1]==r+4*U-1){if(!kernel::gemv_tile<U>(a.cols,a.data+r,a.stride,x,xs,y+r))return false;i+=4*U;}
            else if(ids[i+3]==r+3){if(!kernel::gemv_tile<1>(a.cols,a.data+r,a.stride,x,xs,y+r))return false;i+=4;}
            else if constexpr(V>=8){auto v=gather(y,ids.data()+i);for(int p=0;p<a.cols;++p){auto av=V==8?gather(a.col(p),ids.data()+i):load4(a.col(p),ids.data()+i);v=_mm256_fnmadd_pd(_mm256_set1_pd(x[p*xs]),av,v);}if(!all_finite(v))return false;scatter(y,ids.data()+i,v);i+=4;}
            else {double t=y[r];for(int p=0;p<a.cols;++p)t-=x[p*xs]*a(r,p);if(!all_finite(t))return false;y[r]=t;++i;}
        }
#endif
        for(;i<n;++i){int r=ids[i];double t=y[r];for(int p=0;p<a.cols;++p)t-=x[p*xs]*a(r,p);if(!all_finite(t))return false;y[r]=t;}return true;
    }
}

// GER: row-based active kernels, or two/four-row register tiles reusing y.
template<int V> EXP_NOINLINE bool ger(Ind rows,const double* x,Ind cols,const double* y,double* a,int stride) {
    if constexpr(V==0) return kernel::ger(rows,x,cols,y,a,stride);
    if constexpr(V<=5) {for(std::size_t i=0;i<rows.size();++i)if(!active_impl<V>(cols,-x[i],y,a+std::size_t(rows[i])*stride))return false;return true;}
    else {
        constexpr int R=V==6?2:V==7?4:2;
        int i=0,n=int(rows.size()),m=int(cols.size());
        for(;i+R<=n;i+=R){double* out[R];for(int r=0;r<R;++r)out[r]=a+std::size_t(rows[i+r])*stride;
            int j=0;
#if defined(__AVX2__) && defined(__FMA__)
            for(;j+4<=m;){int c=cols[j];if(cols[j+3]==c+3){auto yy=_mm256_loadu_pd(y+c);for(int r=0;r<R;++r){auto vv=_mm256_fnmadd_pd(_mm256_set1_pd(x[i+r]),yy,_mm256_loadu_pd(out[r]+c));if(!all_finite(vv))return false;_mm256_storeu_pd(out[r]+c,vv);}j+=4;}
                else if constexpr(V==8){auto yy=gather(y,cols.data()+j);for(int r=0;r<R;++r){auto vv=_mm256_fnmadd_pd(_mm256_set1_pd(x[i+r]),yy,gather(out[r],cols.data()+j));if(!all_finite(vv))return false;scatter(out[r],cols.data()+j,vv);}j+=4;}
                else {for(int r=0;r<R;++r){out[r][c]-=x[i+r]*y[c];if(!all_finite(out[r][c]))return false;}++j;}}
#endif
            for(;j<m;++j){int c=cols[j];for(int r=0;r<R;++r){out[r][c]-=x[i+r]*y[c];if(!all_finite(out[r][c]))return false;}}
        }
        for(;i<n;++i)if(!active_impl<0>(cols,-x[i],y,a+std::size_t(rows[i])*stride))return false;
        return true;
    }
}

// SPR: dense row update, or reuse x vectors across multiple packed rows.
template<int V> EXP_NOINLINE void spr(int n,const double* x,PackedLower<> c) {
    if constexpr(V==0) kernel::spr(n,x,c);
    else if constexpr(V<=5) {for(int r=0;r<n;++r){if constexpr(V<=2)dense<(1<<(V-1))>(r+1,-x[r],x,c.row(r));else dense_vec<(1<<(V-3))>(r+1,-x[r],x,c.row(r));}}
    else {constexpr int R=V==6?2:V==7?4:8;int i=0;
        for(;i+R<=n;i+=R){double* out[R];for(int r=0;r<R;++r)out[r]=c.row(i+r);int j=0;
#if defined(__AVX2__) && defined(__FMA__)
            for(;j+4<=i+1;j+=4){auto xx=_mm256_loadu_pd(x+j);for(int r=0;r<R;++r)_mm256_storeu_pd(out[r]+j,_mm256_fnmadd_pd(_mm256_set1_pd(x[i+r]),xx,_mm256_loadu_pd(out[r]+j)));}
#endif
            for(int r=0;r<R;++r)dense<1>(i+r+1-j,-x[i+r],x+j,out[r]+j);
        }
        for(;i<n;++i)dense<1>(i+1,-x[i],x,c.row(i));
    }
}

// TRSV panel: both production overloads share the same experiment. Variant 1
// streams each pivot through its full column; others keep the trailing rows in
// registers, optionally using scalar loads or scalar indexed fallback.
template<int V,bool Separate> EXP_NOINLINE void trsv(ColumnPanel<const double> l,const double* diag,int first,const int* rows,double* work,const double* rhs) {
    if constexpr(V==0){if constexpr(Separate)kernel::trsv_panel(l,diag,first,rows,work);else kernel::trsv_panel(l,rows,work,rhs);return;}
    constexpr int shift=Separate?1:0; auto id=[&](int r){return Separate && r==0?first:rows[r-shift];};double piv[8]{};
    for(int j=0;j<l.cols;++j){int k=id(j);if constexpr(!Separate)if(rhs)work[k]+=rhs[k];work[k]/=Separate?diag[j]:l.col(j)[0];piv[j]=work[k];
        int end= V==1 ? l.rows:l.cols;for(int r=j+1;r<end;++r)work[id(r)]-=l.col(j)[r-j-shift]*piv[j];}
    if constexpr(V==1)return;
    int r=l.cols;
    if constexpr(V>=3){
#if defined(__AVX2__) && defined(__FMA__)
        constexpr int U=V<=5?(1<<(V-3)):V==6?2:V==7?4:2;
        for(;r+4*U<=l.rows;r+=4*U){const int* ids=rows+r-shift;bool contig=ids[4*U-1]==ids[0]+4*U-1;
            if(!contig && V==8){for(int k=0;k<4*U;++k){double t=work[id(r+k)];for(int j=0;j<l.cols;++j)t-=l.col(j)[r+k-j-shift]*piv[j];work[id(r+k)]=t;}continue;}
            __m256d v[U];for(int k=0;k<U;++k)v[k]=contig?_mm256_loadu_pd(work+ids[0]+4*k):((V==6||V==7)?load4(work,ids+4*k):gather(work,ids+4*k));
            for(int j=0;j<l.cols;++j){auto p=_mm256_set1_pd(piv[j]);auto col=l.col(j)+r-j-shift;for(int k=0;k<U;++k)v[k]=_mm256_fnmadd_pd(p,_mm256_loadu_pd(col+4*k),v[k]);}
            for(int k=0;k<U;++k){if(contig)_mm256_storeu_pd(work+ids[0]+4*k,v[k]);else scatter(work,ids+4*k,v[k]);}
        }
#endif
    }
    for(;r<l.rows;++r){double t=work[id(r)];for(int j=0;j<l.cols;++j)t-=l.col(j)[r-j-shift]*piv[j];work[id(r)]=t;}
}
#undef EXP_NOINLINE
} // namespace mf::experiment
