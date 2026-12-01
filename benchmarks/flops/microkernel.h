// Diagnostic only. Included after the counter/report helpers in flops.cpp.
#include <immintrin.h>

template<int R,int C,int Stage>
inline __attribute__((always_inline)) void micro_tile(
    const double* a,const double* b,double* const* target,int k);

template<int Stage>
inline __attribute__((always_inline)) void micro_4x8(
    const double* a,const double* b,double* const* target,int k) {
    __m256d c00;
    if constexpr(Stage==1) c00=_mm256_setzero_pd();
    else c00=_mm256_loadu_pd(target[0]+0);
    __m256d c01;
    if constexpr(Stage==1) c01=_mm256_setzero_pd();
    else c01=_mm256_loadu_pd(target[0]+4);
    __m256d c10;
    if constexpr(Stage==1) c10=_mm256_setzero_pd();
    else c10=_mm256_loadu_pd(target[1]+0);
    __m256d c11;
    if constexpr(Stage==1) c11=_mm256_setzero_pd();
    else c11=_mm256_loadu_pd(target[1]+4);
    __m256d c20;
    if constexpr(Stage==1) c20=_mm256_setzero_pd();
    else c20=_mm256_loadu_pd(target[2]+0);
    __m256d c21;
    if constexpr(Stage==1) c21=_mm256_setzero_pd();
    else c21=_mm256_loadu_pd(target[2]+4);
    __m256d c30;
    if constexpr(Stage==1) c30=_mm256_setzero_pd();
    else c30=_mm256_loadu_pd(target[3]+0);
    __m256d c31;
    if constexpr(Stage==1) c31=_mm256_setzero_pd();
    else c31=_mm256_loadu_pd(target[3]+4);
    for(int p=0;p<k;++p) {
        const __m256d b0=_mm256_loadu_pd(b+0);
        const __m256d b1=_mm256_loadu_pd(b+4);
        __m256d alpha;
        alpha=_mm256_set1_pd(a[0]);
        c00=_mm256_fnmadd_pd(alpha,b0,c00);
        c01=_mm256_fnmadd_pd(alpha,b1,c01);
        alpha=_mm256_set1_pd(a[1]);
        c10=_mm256_fnmadd_pd(alpha,b0,c10);
        c11=_mm256_fnmadd_pd(alpha,b1,c11);
        alpha=_mm256_set1_pd(a[2]);
        c20=_mm256_fnmadd_pd(alpha,b0,c20);
        c21=_mm256_fnmadd_pd(alpha,b1,c21);
        alpha=_mm256_set1_pd(a[3]);
        c30=_mm256_fnmadd_pd(alpha,b0,c30);
        c31=_mm256_fnmadd_pd(alpha,b1,c31);
        a+=4; b+=8;
    }
    if constexpr(Stage==1) {
        asm volatile("" : : "x"(c00), "x"(c01), "x"(c10), "x"(c11), "x"(c20), "x"(c21), "x"(c30), "x"(c31) : "memory");
    } else {
        if constexpr(Stage>=3) {
            const auto sign=_mm256_set1_pd(-0.0);
            const auto limit=_mm256_set1_pd(std::numeric_limits<double>::max());
            auto finite=[&](__m256d x) {
                return _mm256_movemask_pd(_mm256_cmp_pd(_mm256_andnot_pd(sign,x),limit,_CMP_LE_OQ))==15;
            };
            if (!(finite(c00)&&finite(c01)&&finite(c10)&&finite(c11)&&finite(c20)&&finite(c21)&&finite(c30)&&finite(c31)))
                throw std::runtime_error("Nonfinite microkernel");
        }
        _mm256_storeu_pd(target[0]+0,c00);
        _mm256_storeu_pd(target[0]+4,c01);
        _mm256_storeu_pd(target[1]+0,c10);
        _mm256_storeu_pd(target[1]+4,c11);
        _mm256_storeu_pd(target[2]+0,c20);
        _mm256_storeu_pd(target[2]+4,c21);
        _mm256_storeu_pd(target[3]+0,c30);
        _mm256_storeu_pd(target[3]+4,c31);
    }
}
template<int Stage>
inline __attribute__((always_inline)) void micro_6x8(
    const double* a,const double* b,double* const* target,int k) {
    __m256d c00;
    if constexpr(Stage==1) c00=_mm256_setzero_pd();
    else c00=_mm256_loadu_pd(target[0]+0);
    __m256d c01;
    if constexpr(Stage==1) c01=_mm256_setzero_pd();
    else c01=_mm256_loadu_pd(target[0]+4);
    __m256d c10;
    if constexpr(Stage==1) c10=_mm256_setzero_pd();
    else c10=_mm256_loadu_pd(target[1]+0);
    __m256d c11;
    if constexpr(Stage==1) c11=_mm256_setzero_pd();
    else c11=_mm256_loadu_pd(target[1]+4);
    __m256d c20;
    if constexpr(Stage==1) c20=_mm256_setzero_pd();
    else c20=_mm256_loadu_pd(target[2]+0);
    __m256d c21;
    if constexpr(Stage==1) c21=_mm256_setzero_pd();
    else c21=_mm256_loadu_pd(target[2]+4);
    __m256d c30;
    if constexpr(Stage==1) c30=_mm256_setzero_pd();
    else c30=_mm256_loadu_pd(target[3]+0);
    __m256d c31;
    if constexpr(Stage==1) c31=_mm256_setzero_pd();
    else c31=_mm256_loadu_pd(target[3]+4);
    __m256d c40;
    if constexpr(Stage==1) c40=_mm256_setzero_pd();
    else c40=_mm256_loadu_pd(target[4]+0);
    __m256d c41;
    if constexpr(Stage==1) c41=_mm256_setzero_pd();
    else c41=_mm256_loadu_pd(target[4]+4);
    __m256d c50;
    if constexpr(Stage==1) c50=_mm256_setzero_pd();
    else c50=_mm256_loadu_pd(target[5]+0);
    __m256d c51;
    if constexpr(Stage==1) c51=_mm256_setzero_pd();
    else c51=_mm256_loadu_pd(target[5]+4);
    for(int p=0;p<k;++p) {
        const __m256d b0=_mm256_loadu_pd(b+0);
        const __m256d b1=_mm256_loadu_pd(b+4);
        __m256d alpha;
        alpha=_mm256_set1_pd(a[0]);
        c00=_mm256_fnmadd_pd(alpha,b0,c00);
        c01=_mm256_fnmadd_pd(alpha,b1,c01);
        alpha=_mm256_set1_pd(a[1]);
        c10=_mm256_fnmadd_pd(alpha,b0,c10);
        c11=_mm256_fnmadd_pd(alpha,b1,c11);
        alpha=_mm256_set1_pd(a[2]);
        c20=_mm256_fnmadd_pd(alpha,b0,c20);
        c21=_mm256_fnmadd_pd(alpha,b1,c21);
        alpha=_mm256_set1_pd(a[3]);
        c30=_mm256_fnmadd_pd(alpha,b0,c30);
        c31=_mm256_fnmadd_pd(alpha,b1,c31);
        alpha=_mm256_set1_pd(a[4]);
        c40=_mm256_fnmadd_pd(alpha,b0,c40);
        c41=_mm256_fnmadd_pd(alpha,b1,c41);
        alpha=_mm256_set1_pd(a[5]);
        c50=_mm256_fnmadd_pd(alpha,b0,c50);
        c51=_mm256_fnmadd_pd(alpha,b1,c51);
        a+=6; b+=8;
    }
    if constexpr(Stage==1) {
        asm volatile("" : : "x"(c00), "x"(c01), "x"(c10), "x"(c11), "x"(c20), "x"(c21), "x"(c30), "x"(c31), "x"(c40), "x"(c41), "x"(c50), "x"(c51) : "memory");
    } else {
        if constexpr(Stage>=3) {
            const auto sign=_mm256_set1_pd(-0.0);
            const auto limit=_mm256_set1_pd(std::numeric_limits<double>::max());
            auto finite=[&](__m256d x) {
                return _mm256_movemask_pd(_mm256_cmp_pd(_mm256_andnot_pd(sign,x),limit,_CMP_LE_OQ))==15;
            };
            if (!(finite(c00)&&finite(c01)&&finite(c10)&&finite(c11)&&finite(c20)&&finite(c21)&&finite(c30)&&finite(c31)&&finite(c40)&&finite(c41)&&finite(c50)&&finite(c51)))
                throw std::runtime_error("Nonfinite microkernel");
        }
        _mm256_storeu_pd(target[0]+0,c00);
        _mm256_storeu_pd(target[0]+4,c01);
        _mm256_storeu_pd(target[1]+0,c10);
        _mm256_storeu_pd(target[1]+4,c11);
        _mm256_storeu_pd(target[2]+0,c20);
        _mm256_storeu_pd(target[2]+4,c21);
        _mm256_storeu_pd(target[3]+0,c30);
        _mm256_storeu_pd(target[3]+4,c31);
        _mm256_storeu_pd(target[4]+0,c40);
        _mm256_storeu_pd(target[4]+4,c41);
        _mm256_storeu_pd(target[5]+0,c50);
        _mm256_storeu_pd(target[5]+4,c51);
    }
}
template<int Stage>
inline __attribute__((always_inline)) void micro_4x12(
    const double* a,const double* b,double* const* target,int k) {
    __m256d c00;
    if constexpr(Stage==1) c00=_mm256_setzero_pd();
    else c00=_mm256_loadu_pd(target[0]+0);
    __m256d c01;
    if constexpr(Stage==1) c01=_mm256_setzero_pd();
    else c01=_mm256_loadu_pd(target[0]+4);
    __m256d c02;
    if constexpr(Stage==1) c02=_mm256_setzero_pd();
    else c02=_mm256_loadu_pd(target[0]+8);
    __m256d c10;
    if constexpr(Stage==1) c10=_mm256_setzero_pd();
    else c10=_mm256_loadu_pd(target[1]+0);
    __m256d c11;
    if constexpr(Stage==1) c11=_mm256_setzero_pd();
    else c11=_mm256_loadu_pd(target[1]+4);
    __m256d c12;
    if constexpr(Stage==1) c12=_mm256_setzero_pd();
    else c12=_mm256_loadu_pd(target[1]+8);
    __m256d c20;
    if constexpr(Stage==1) c20=_mm256_setzero_pd();
    else c20=_mm256_loadu_pd(target[2]+0);
    __m256d c21;
    if constexpr(Stage==1) c21=_mm256_setzero_pd();
    else c21=_mm256_loadu_pd(target[2]+4);
    __m256d c22;
    if constexpr(Stage==1) c22=_mm256_setzero_pd();
    else c22=_mm256_loadu_pd(target[2]+8);
    __m256d c30;
    if constexpr(Stage==1) c30=_mm256_setzero_pd();
    else c30=_mm256_loadu_pd(target[3]+0);
    __m256d c31;
    if constexpr(Stage==1) c31=_mm256_setzero_pd();
    else c31=_mm256_loadu_pd(target[3]+4);
    __m256d c32;
    if constexpr(Stage==1) c32=_mm256_setzero_pd();
    else c32=_mm256_loadu_pd(target[3]+8);
    for(int p=0;p<k;++p) {
        const __m256d b0=_mm256_loadu_pd(b+0);
        const __m256d b1=_mm256_loadu_pd(b+4);
        const __m256d b2=_mm256_loadu_pd(b+8);
        __m256d alpha;
        alpha=_mm256_set1_pd(a[0]);
        c00=_mm256_fnmadd_pd(alpha,b0,c00);
        c01=_mm256_fnmadd_pd(alpha,b1,c01);
        c02=_mm256_fnmadd_pd(alpha,b2,c02);
        alpha=_mm256_set1_pd(a[1]);
        c10=_mm256_fnmadd_pd(alpha,b0,c10);
        c11=_mm256_fnmadd_pd(alpha,b1,c11);
        c12=_mm256_fnmadd_pd(alpha,b2,c12);
        alpha=_mm256_set1_pd(a[2]);
        c20=_mm256_fnmadd_pd(alpha,b0,c20);
        c21=_mm256_fnmadd_pd(alpha,b1,c21);
        c22=_mm256_fnmadd_pd(alpha,b2,c22);
        alpha=_mm256_set1_pd(a[3]);
        c30=_mm256_fnmadd_pd(alpha,b0,c30);
        c31=_mm256_fnmadd_pd(alpha,b1,c31);
        c32=_mm256_fnmadd_pd(alpha,b2,c32);
        a+=4; b+=12;
    }
    if constexpr(Stage==1) {
        asm volatile("" : : "x"(c00), "x"(c01), "x"(c02), "x"(c10), "x"(c11), "x"(c12), "x"(c20), "x"(c21), "x"(c22), "x"(c30), "x"(c31), "x"(c32) : "memory");
    } else {
        if constexpr(Stage>=3) {
            const auto sign=_mm256_set1_pd(-0.0);
            const auto limit=_mm256_set1_pd(std::numeric_limits<double>::max());
            auto finite=[&](__m256d x) {
                return _mm256_movemask_pd(_mm256_cmp_pd(_mm256_andnot_pd(sign,x),limit,_CMP_LE_OQ))==15;
            };
            if (!(finite(c00)&&finite(c01)&&finite(c02)&&finite(c10)&&finite(c11)&&finite(c12)&&finite(c20)&&finite(c21)&&finite(c22)&&finite(c30)&&finite(c31)&&finite(c32)))
                throw std::runtime_error("Nonfinite microkernel");
        }
        _mm256_storeu_pd(target[0]+0,c00);
        _mm256_storeu_pd(target[0]+4,c01);
        _mm256_storeu_pd(target[0]+8,c02);
        _mm256_storeu_pd(target[1]+0,c10);
        _mm256_storeu_pd(target[1]+4,c11);
        _mm256_storeu_pd(target[1]+8,c12);
        _mm256_storeu_pd(target[2]+0,c20);
        _mm256_storeu_pd(target[2]+4,c21);
        _mm256_storeu_pd(target[2]+8,c22);
        _mm256_storeu_pd(target[3]+0,c30);
        _mm256_storeu_pd(target[3]+4,c31);
        _mm256_storeu_pd(target[3]+8,c32);
    }
}

template<int R,int C,int Stage>
inline __attribute__((always_inline)) void micro_tile(
    const double* a,const double* b,double* const* target,int k) {
    if constexpr(R==4 && C==8) micro_4x8<Stage>(a,b,target,k);
    else if constexpr(R==6 && C==8) micro_6x8<Stage>(a,b,target,k);
    else if constexpr(R==4 && C==12) micro_4x12<Stage>(a,b,target,k);
}

template<int R,int C,int Stage>
__attribute__((noinline)) void hot_tiles(
    const double* a,const double* b,double* const* rows,int k,uint64_t calls) {
    for(uint64_t j=0;j<calls;++j) {
        // Prevent loop invariant hoisting of the no-output stage.
        asm volatile("" : : "r"(a),"r"(b),"r"(rows) : "memory");
        micro_tile<R,C,Stage>(a,b,rows,k);
    }
}

template<int R,int C>
struct MicroFront {
    int n,k;
    std::vector<double> w,sign,a,b,c,scratch;
    std::vector<const double*> columns;
    MicroFront(int n_,int k_):n(n_),k(k_),w(size_t(n)*k),
        sign(k),a(size_t((n+R-1)/R)*k*R),
        b(size_t((n+C-1)/C)*k*C),c(size_t(n)*(n+1)/2,1.0),columns(k) {
        for(int p=0;p<k;++p) {
            columns[p]=w.data()+size_t(p)*n;
            sign[p]=p%5==0?-1.0:1.0;
            for(int i=0;i<n;++i) w[size_t(p)*n+i]=0.001*std::sin(0.13*i+0.17*p);
        }
        pack();
    }
    __attribute__((noinline)) void pack() {
        for(int i=0;i<n;i+=R) for(int p=0;p<k;++p) {
            double* dst=a.data()+size_t(i/R)*k*R+p*R;
            for(int r=0;r<std::min(R,n-i);++r)
                dst[r]=sign[p]*columns[p][i+r];
        }
        for(int j=0;j<n;j+=C) for(int p=0;p<k;++p) {
            double* dst=b.data()+size_t(j/C)*k*C+p*C;
            std::copy_n(columns[p]+j,std::min(C,n-j),dst);
        }
    }
    __attribute__((noinline)) void update() {
        for(int i=0;i<n;i+=R) {
            int j=0;
            double* rows[R];
            if(i+R<=n) {
                for(int r=0;r<R;++r) rows[r]=c.data()+size_t(i+r)*(i+r+1)/2;
                for(;j+C<=i;j+=C) {
                    double* target[R];
                    for(int r=0;r<R;++r) target[r]=rows[r]+j;
                    micro_tile<R,C,3>(a.data()+size_t(i/R)*k*R,
                        b.data()+size_t(j/C)*k*C,target,k);
                }
            }
            for(int r=i;r<std::min(i+R,n);++r) for(int col=j;col<=r;++col) {
                double value=c[size_t(r)*(r+1)/2+col];
                for(int p=0;p<k;++p) value-=sign[p]*columns[p][r]*columns[p][col];
                if(!std::isfinite(value)) throw std::runtime_error("Nonfinite tail");
                c[size_t(r)*(r+1)/2+col]=value;
            }
        }
    }
    void verify() {
        for(int r=0;r<n;++r) for(int col=0;col<=r;++col) {
            double expected=1.0;
            for(int p=0;p<k;++p) expected-=sign[p]*columns[p][r]*columns[p][col];
            double actual=c[size_t(r)*(r+1)/2+col];
            if(!std::isfinite(actual)||std::abs(actual-expected)>1e-11)
                throw std::runtime_error("Microfront reference mismatch");
        }
    }
};

template<int R,int C>
void run_micro(Counter& cycles,Counter& fp,int repeats,bool quick,
               const std::vector<int>& sizes,const std::vector<int>& ranks) {
    const std::string name=std::to_string(R)+"x"+std::to_string(C);
    const double budget=quick?5e7:3e8;
    for(int k:ranks) {
        // Repeated hot L1 tile. Stage 1 starts from zero and escapes registers;
        // stages 2/3 load and store the same rectangular C tile.
        std::vector<double> a(static_cast<std::size_t>(R)*k,0.001),b(static_cast<std::size_t>(C)*k,0.002),
                            c(R*C,1.0);
        double* rows[R];
        for(int r=0;r<R;++r) rows[r]=c.data()+r*C;
        const double work=2.0*R*C*k;
        const uint64_t calls=std::max<uint64_t>(1,uint64_t(std::ceil(budget/work)));
        for(int stage=1;stage<=3;++stage) {
            auto f=[&](uint64_t count) {
                if(stage==1) hot_tiles<R,C,1>(a.data(),b.data(),rows,k,count);
                else if(stage==2) hot_tiles<R,C,2>(a.data(),b.data(),rows,k,count);
                else hot_tiles<R,C,3>(a.data(),b.data(),rows,k,count);
            };
            std::fill(c.begin(),c.end(),1.0); f(1);
            if(stage>1) for(double v:c)
                if(std::abs(v-(1.0-k*0.000002))>1e-12)
                    throw std::runtime_error("Hot tile mismatch");
            std::vector<Sample> samples;
            for(int r=0;r<repeats;++r) {
                std::fill(c.begin(),c.end(),1.0);
                samples.push_back(measure(cycles,fp,[&]{f(calls);}));
            }
            report(name+(stage==1?"_1_hot_compute":stage==2?"_2_hot_loadstore":"_3_hot_checked"),
                R*C,k,calls,work*calls,samples);
        }
        for(int n:sizes) {
            MicroFront<R,C> front(n,k);
            const double work=double(n)*(n+1)*k;
            const uint64_t calls=std::max<uint64_t>(1,uint64_t(std::ceil(budget/work)));
            front.update(); front.verify();
            for(int stage=4;stage<=5;++stage) {
                std::vector<Sample> samples;
                for(int r=0;r<repeats;++r) {
                    std::fill(front.c.begin(),front.c.end(),1.0);
                    samples.push_back(measure(cycles,fp,[&]{
                        for(uint64_t j=0;j<calls;++j) {
                            if(stage==5) front.pack();
                            front.update();
                        }
                    }));
                }
                report(name+(stage==4?"_4_prepacked_front":"_5_full_front"),
                    n,k,calls,work*calls,samples);
            }
            if constexpr(R==6 && C==8) {
                auto production=[&] {
                    mf::dense::rank_k_subtract_normalized(n,k,front.columns.data(),
                        front.c.data(),0,front.scratch,front.sign.data());
                };
                std::fill(front.c.begin(),front.c.end(),1.0);
                production(); front.verify();
                std::vector<Sample> samples;
                for(int r=0;r<repeats;++r) {
                    std::fill(front.c.begin(),front.c.end(),1.0);
                    samples.push_back(measure(cycles,fp,[&]{
                        for(uint64_t j=0;j<calls;++j) production();
                    }));
                }
                report("production_signed",n,k,calls,work*calls,samples);
            }
        }
    }
}
