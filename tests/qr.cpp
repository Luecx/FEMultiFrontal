#include "qr_factor.h"
#include "kernel/lapack/householder.h"
#include "factor.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace mf;
static int cases=0;
void require(bool ok,const char* msg){if(!ok)throw std::runtime_error(msg);}
double norm(const std::vector<double>& x){double d=0;for(double v:x)d=std::hypot(d,v);return d;}
void close(const std::vector<double>& a,const std::vector<double>& b,double tol=2e-11){
    require(a.size()==b.size(),"vector size mismatch");
    std::vector<double> d(a.size());for(std::size_t i=0;i<a.size();++i)d[i]=a[i]-b[i];
    double err=norm(d),scale=std::max({norm(a),norm(b),1e-300});
    if(!(err<=tol*scale)){std::cerr<<"relative mismatch "<<err/scale<<" norm "<<scale<<'\n';throw std::runtime_error("QR numerical mismatch");}
}
GeneralMatrix matrix(int m,int n,const std::vector<double>& dense){
    GeneralMatrix a;a.m=m;a.n=n;a.ptr.push_back(0);
    for(int j=0;j<n;++j){for(int i=0;i<m;++i){double x=dense[static_cast<std::size_t>(j)*m+i];if(x!=0){a.value.push_back(x);a.row.push_back(i);}}a.ptr.push_back(a.row.size());}
    return a;
}
GeneralMatrix random_matrix(int m,int n,int seed,int density){
    std::mt19937 gen(seed);std::uniform_real_distribution<double> value(-1,1);
    std::vector<double> a(static_cast<std::size_t>(m)*n);
    for(int j=0;j<n;++j)for(int r=0;r<m;++r)if(gen()%100<static_cast<unsigned>(density))a[static_cast<std::size_t>(j)*m+r]=value(gen);
    // Each column/row up to min(m,n) has a distinct strong pivot in these cases.
    for(int j=0;j<std::min(m,n);++j)a[static_cast<std::size_t>(j)*m+j]+=3.;
    return matrix(m,n,a);
}
std::vector<double> wave(int n,double s=.13){std::vector<double> v(n);for(int i=0;i<n;++i)v[i]=std::sin(s*i+.4);return v;}
void check(const GeneralMatrix& a,QROptions opt,int expected=-1,bool minimum=true,bool basic=true){
    ++cases;
    auto p=QRSymbolic::analyze(a,opt);
    require(p.order.size()==static_cast<std::size_t>(a.n),"permutation dimension");
    for(int j=0;j<a.n;++j)require(p.order[j]>=0&&p.order[j]<a.n&&p.inverse_order[p.order[j]]==j,"invalid permutation");
    if(opt.ordering==QROrdering::COLAMD||opt.ordering==QROrdering::NDCCOLAMD||opt.ordering==QROrdering::RefinedNDCCOLAMD){
        require(p.order==QRSymbolic::analyze(a,opt).order,"non-deterministic COLAMD");
        auto pattern=a;for(double& value:pattern.value)value*=2.;
        require(p.order==QRSymbolic::analyze(pattern,opt).order,"value-dependent COLAMD");
    }
    QRFactor qr;qr.factorize(a,p,opt);
    if(expected>=0)require(qr.rank()==expected,"unexpected computed rank");
    require(qr.rank()<=std::min(a.rows(),a.n),"rank exceeds dimensions");
    auto r=qr.R();r.validate();
    // Independently verify AP=QR and triangular shape, including zero and
    // unaccepted columns, disconnected subtrees, and compressed child rows.
    for(int j=0;j<a.n;++j){
        std::vector<double> av(a.rows(),0),rv(a.rows(),0);
        int original=qr.column_order()[j];
        for(auto k=a.ptr[original];k<a.ptr[original+1];++k)av[a.row[k]]=a.value[k];
        for(auto k=r.ptr[j];k<r.ptr[j+1];++k){require(r.row[k]<=j,"R not upper trapezoidal");rv[r.row[k]]=r.value[k];}
        close(qr.apply_QT(av),rv);
        close(qr.apply_Q(rv),av);
    }
    auto x=wave(a.rows()*5);
    for(int nrhs:{1,5}){auto test=x;test.resize(static_cast<std::size_t>(a.rows())*nrhs);close(qr.apply_Q(qr.apply_QT(test,nrhs),nrhs),test);close(qr.apply_QT(qr.apply_Q(test,nrhs),nrhs),test);}
    auto z=wave(a.n),b=a.multiply(z);
    if(!basic)qr.prepare_minimum_norm();
    auto solve=[&](const std::vector<double>& rhs){return basic?qr.solve(rhs):qr.solve_minimum_norm(rhs);};
    close(a.multiply(solve(b)),b);
    // Arbitrary generally inconsistent rhs: verify least-squares normal residual.
    auto rhs=wave(a.rows(),.41),sol=solve(rhs),res=a.multiply(sol);
    for(int i=0;i<a.rows();++i)res[i]-=rhs[i];
    auto grad=a.multiply_transpose(res);
    double as=0;for(double v:a.value)as=std::hypot(as,v);
    require(norm(grad)<=3e-10*std::max(1e-300,as*norm(rhs)),"least-squares stationarity");
    if(minimum){
        qr.prepare_minimum_norm();
        auto mn=qr.solve_minimum_norm(b);
        close(a.multiply(mn),b);
        require(norm(mn)<=norm(z)+1e-10*std::max(1.,norm(z)),"minimum norm larger than feasible solution");
        // A^T w is in the true row space, hence already the minimum-norm
        // solution of its consistent system, regardless of rectangular shape.
        auto rowspace=a.multiply_transpose(wave(a.rows(),.27));
        close(qr.solve_minimum_norm(a.multiply(rowspace)),rowspace,1e-10);
        close(a.multiply(qr.solve_minimum_norm(rhs)),a.multiply(sol),1e-10);
    }
    // Same sparsity, changed values: immutable plan can be reused.
    auto changed=a;for(double& v:changed.value)v*=.5;
    qr.factorize(changed,p,opt);if(!basic)qr.prepare_minimum_norm();
    close(changed.multiply(solve(changed.multiply(z))),changed.multiply(z));
}
void io(){
    const std::string path="build/qr-rectangular-test.mtx",bin="build/qr-rectangular-test.femf";
    {std::ofstream f(path);f<<"%%MatrixMarket matrix coordinate real general\n3 5 4\n1 1 2\n3 4 5\n2 5 -1\n1 1 3\n";}
    auto a=GeneralMatrix::read_market(path);require(a.m==3&&a.n==5&&a.row.size()==3,"rectangular MM import");
    a.write_binary(bin);auto b=GeneralMatrix::read_binary(bin);require(b.rows()==3&&b.n==5&&b.row==a.row&&b.ptr==a.ptr&&b.value==a.value,"rectangular binary");
    auto t=a.transpose();require(t.rows()==5&&t.n==3,"transpose dimensions");
    close(t.multiply(wave(3)),a.multiply_transpose(wave(3)));
    auto p=a.permute({2,0,1},{4,3,2,1,0});close(p.multiply({1,2,3,4,5}),{a.multiply({5,4,3,2,1})[2],a.multiply({5,4,3,2,1})[0],a.multiply({5,4,3,2,1})[1]});
    bool bad=false;try{(void)a.ordering_graph();}catch(const std::exception&){bad=true;}require(bad,"rectangular A+A^T must reject");
    QROptions opt;auto plan=QRSymbolic::analyze(a,opt);Factor f;f.factorize(a,plan,opt);
    close(a.multiply(f.solve(a.multiply(wave(a.n)))),a.multiply(wave(a.n)));
    require(f.statistics().rank==3,"public factor dispatch");
    std::remove(path.c_str());std::remove(bin.c_str());
}
// Independent scalar reference for the SIMD dot/update tiles, including odd
// reflector counts, short tails, 1..9 RHS columns, both WY orientations.
void test_wy_tiles(){
    for(int h:{3,7,8,9,17,35,67}){
        for(int b:{1,2,3,5}){
            if(b>h)continue;
            std::vector<double> v(static_cast<std::size_t>(h)*b,0.),tau(b),t(b*b);
            for(int j=0;j<b;++j){
                auto* x=v.data()+static_cast<std::size_t>(j)*h+j;
                for(int i=j;i<h;++i)x[i-j]=std::sin(.17*(i+3*j)+.3);
                auto hh=kernel::larfg(h-j,x);tau[j]=hh.tau;x[0]=1.;
            }
            kernel::larft(h,b,v.data(),tau.data(),t.data());
            for(int nrhs:{1,3,4,5,8,9})for(bool tr:{false,true}){
                const int lda=h+3;
                auto a=wave(lda*nrhs,.21),ref=a,work=std::vector<double>(b*nrhs);
                for(int c=0;c<nrhs;++c)for(int ii=0;ii<b;++ii){
                    int j=tr?ii:b-1-ii;double w=0;
                    for(int i=0;i<h;++i)w+=v[j*h+i]*ref[c*lda+i];
                    for(int i=0;i<h;++i)ref[c*lda+i]-=tau[j]*w*v[j*h+i];
                }
                kernel::larfb(h,b,nrhs,v.data(),t.data(),a.data(),lda,tr,work.data());
                close(a,ref,1e-12);
            }
        }
        for(double scale:{1e-310,1e-150,1.,1e150,1e307}){
            auto a=wave(h,.23),ref=a;
            for(double& x:a)x*=scale;
            for(int i=0;i<h;++i)ref[i]=a[i]/scale;
            auto hh=kernel::larfg(h,a.data());
            require(hh.nonzero&&std::isfinite(a[0]),"scaled reflector");
            double dot=ref[0];for(int i=1;i<h;++i)dot+=a[i]*ref[i];
            ref[0]-=hh.tau*dot;
            for(int i=1;i<h;++i)ref[i]-=hh.tau*dot*a[i];
            std::vector<double> expected(h,0.);expected[0]=a[0]/scale;
            close(ref,expected,1e-11);
        }
    }
}

int main(){
    try{
        test_wy_tiles();
        io();
        for(auto ordering:{QROrdering::Natural,QROrdering::NestedDissection,QROrdering::COLAMD,QROrdering::NDCCOLAMD,QROrdering::RefinedNDCCOLAMD}){
            for(int width:{1,3,16,96}){
                QROptions opt;opt.ordering=ordering;opt.supernode_size=width;opt.block_size=3;
                for(auto [m,n]:std::vector<std::pair<int,int>>{{1,1},{1,7},{7,1},{17,9},{9,17},{24,24},{41,67},{67,41}}){
                    check(random_matrix(m,n,77+m+n,12),opt,std::min(m,n));
                }
                check(matrix(0,3,{}),opt,0);check(matrix(3,0,{}),opt,0);check(matrix(0,0,{}),opt,0);
                check(matrix(7,9,std::vector<double>(63)),opt,0);
                // Exact rank deficiency: empty and proportional columns whose
                // active trailing residual is identically zero in FP.
                std::vector<double> d(6*7);
                d[1]=2;d[6*2+1]=4;d[6*3+4]=-3;d[6*6+4]=8;
                check(matrix(6,7,d),opt,2);
                // Tall front with large compression factor to parent.
                std::vector<double> tall(80*5);
                for(int r=0;r<80;++r){tall[r]=1+.1*r;tall[80*3+r]=std::sin(r*.1);}
                for(int j=1;j<5;++j)tall[80*j+j]+=5;
                check(matrix(80,5,tall),opt,5);
            }
        }
        // Force actual recursive groups rather than only testing small
        // matrices where the hybrid has a single CCOLAMD constraint set.
        for(auto order:{QROrdering::NDCCOLAMD,QROrdering::RefinedNDCCOLAMD})for(int leaf:{4,16,32,128}){
            QROptions opt;opt.ordering=order;opt.hybrid_leaf_size=leaf;
            check(random_matrix(83,61,23,4),opt,61);
            // This full-row-rank wide case can select a nearly singular
            // basic column basis in fixed-order ND as well as the hybrid.
            // Verify AP=QR, orthogonality and the stable minimum-norm solve.
            check(random_matrix(40,76,45,5),opt,40,true,false);
        }
        {
            QROptions opt;opt.ordering=QROrdering::NestedDissection;
            check(random_matrix(40,76,45,5),opt,40,true,false);
        }
        // Exercise the new relaxed-fill controls on branching, rectangular
        // patterns. Every variant must preserve AP=QR and the full rank.
        for(int width:{16,96,256})for(auto limits:std::vector<std::pair<int,int>>{{1,128},{4,32},{16,8}}){
            QROptions opt;opt.supernode_size=width;
            opt.relaxed_min_extra=limits.first;opt.relaxed_divisor=limits.second;
            check(random_matrix(83,61,23,12),opt,61);
            check(random_matrix(40,76,45,25),opt,40);
        }
        // Random larger connected and branching patterns, multiple block widths.
        for(int block:{1,2,7,32}){
            QROptions opt;opt.block_size=block;opt.supernode_size=96;
            check(random_matrix(83,61,23,70),opt,61);
            check(random_matrix(40,76,45,25),opt,40);
            opt.relaxed_amalgamation=false;
            check(random_matrix(64,55,67,6),opt,55);
        }
        // Large sparse band, several independent subtrees and supernodes.
        {
            constexpr int n=256;std::vector<double> a(n*n,0);
            for(int j=0;j<n;++j){a[j*n+j]=5;if(j%64<63)a[j*n+j+1]=1;if(j%64>0)a[j*n+j-1]=-.4;}
            QROptions opt;opt.supernode_size=12;opt.block_size=4;
#ifdef _OPENMP
            opt.threads=4;
#endif
            check(matrix(n,n,a),opt,n);
        }
        // Two independent large tall fronts: exercise actual OpenMP tree
        // tasks and multi-tile WY updates, including reverse Q traversal.
        {
            constexpr int h=420,w=240,m=2*h,n=2*w;
            std::vector<double> dense(static_cast<std::size_t>(m)*n);
            std::mt19937 gen(97);std::uniform_real_distribution<double> value(-.5,.5);
            for(int j=0;j<n;++j){
                int first=(j/w)*h;
                for(int r=0;r<h;++r)dense[static_cast<std::size_t>(j)*m+first+r]=value(gen);
                dense[static_cast<std::size_t>(j)*m+first+j%w]+=20.;
            }
            auto a=matrix(m,n,dense);
            QROptions opt;opt.ordering=QROrdering::Natural;opt.supernode_size=64;opt.block_size=32;
            auto p=QRSymbolic::analyze(a,opt);QRFactor serial,parallel;
            serial.factorize(a,p,opt);
#ifdef _OPENMP
            opt.threads=4;
#endif
            opt.profile=true;
            parallel.factorize(a,p,opt);
            require(parallel.profile_seconds()[QRFactor::PivotPanel]>0,"QR phase profiling");
            require(parallel.rank()==n,"large-front rank");
#ifdef _OPENMP
            require(parallel.threads_used()>1,"OpenMP team not used");
#endif
            auto b=a.multiply(wave(n));
            close(a.multiply(parallel.solve(b)),b);
            close(serial.solve(b),parallel.solve(b));
            auto rhs=wave(m*5);
            close(parallel.apply_Q(parallel.apply_QT(rhs,5),5),rhs);
            close(parallel.apply_QT(rhs,5),serial.apply_QT(rhs,5));
            auto r=parallel.R();
            for(int j:{0,63,64,127,239,240,479}){
                std::vector<double> v(m),expected(m);
                for(auto k=r.ptr[j];k<r.ptr[j+1];++k)v[r.row[k]]=r.value[k];
                int orig=parallel.column_order()[j];for(auto k=a.ptr[orig];k<a.ptr[orig+1];++k)expected[a.row[k]]=a.value[k];
                close(parallel.apply_Q(v),expected);
            }
            ++cases;
        }
        // A dense natural-order chain with small supernodes must hand off
        // compatible buffers without losing R entries or compressed Q tails.
        {
            constexpr int m=200,n=160;
            std::vector<double> dense(static_cast<std::size_t>(m)*n);
            std::mt19937 gen(113);std::uniform_real_distribution<double> value(-.5,.5);
            for(double& x:dense)x=value(gen);
            for(int j=0;j<n;++j)dense[static_cast<std::size_t>(j)*m+j]+=10.;
            auto a=matrix(m,n,dense);
            QROptions opt;opt.ordering=QROrdering::Natural;opt.supernode_size=16;opt.rank_revealing=false;
            auto p=QRSymbolic::analyze(a,opt);QRFactor adaptive,fixed;
            adaptive.factorize(a,p,opt);
            require(adaptive.inherited_fronts()>0,"compatible buffer was not inherited");
            opt.adaptive_panels=false;
#ifdef _OPENMP
            opt.threads=4;
#endif
            fixed.factorize(a,p,opt);
            auto rhs=wave(m*5);
            close(adaptive.apply_Q(adaptive.apply_QT(rhs,5),5),rhs);
            close(fixed.apply_Q(fixed.apply_QT(rhs,5),5),rhs);
            auto b=a.multiply(wave(n));
            close(adaptive.solve(b),fixed.solve(b));
            for(auto* q:{&adaptive,&fixed}){
                const auto r=q->R();
                for(int j=0;j<n;++j){
                    std::vector<double> v(m),expected(m);
                    for(auto k=r.ptr[j];k<r.ptr[j+1];++k)v[r.row[k]]=r.value[k];
                    for(auto k=a.ptr[j];k<a.ptr[j+1];++k)expected[a.row[k]]=a.value[k];
                    close(q->apply_Q(v),expected);
                }
            }
            ++cases;
        }
        // A numerically small but genuinely nonzero independent column
        // remains in the full decomposition. Only the solve rank is reduced.
        for(auto order:{QROrdering::Natural,QROrdering::COLAMD,QROrdering::NestedDissection}){
            QROptions opt;opt.ordering=order;opt.rank_tolerance=1e-12;opt.supernode_size=1;
            auto a=matrix(3,3,{1e-20,0.,0.,0.,1.,0.,0.,0.,1e-16});
            auto p=QRSymbolic::analyze(a,opt);QRFactor f;f.factorize(a,p,opt);
            require(f.rank()==1&&f.factorization_rank()==3,"numerical rank must not discard R");
            auto r=f.R();
            for(int j=0;j<a.n;++j){
                std::vector<double> rv(a.rows()),av(a.rows());
                for(auto k=r.ptr[j];k<r.ptr[j+1];++k)rv[r.row[k]]=r.value[k];
                int orig=f.column_order()[j];
                for(auto k=a.ptr[orig];k<a.ptr[orig+1];++k)av[a.row[k]]=a.value[k];
                close(f.apply_Q(rv),av,1e-13);
            }
            close(a.multiply(f.solve(a.multiply({1.,2.,3.}))),a.multiply({1.,2.,3.}));
            opt.rank_tolerance=0.;f.factorize(a,p,opt);
            require(f.rank()==3&&f.factorization_rank()==3,"explicit zero rank tolerance lost direction");
            close(f.solve(a.multiply({1.,2.,3.})),{1.,2.,3.});
            // Two nearly dependent leading columns, followed by strong
            // alternatives. The weak direction must not consume a row.
            auto wide=matrix(3,5,{1.,1.,0.,1.,1.+1e-15,0.,0.,1.,0.,0.,0.,1.,1.,0.,1.});
            opt.rank_tolerance=-1.;check(wide,opt,3);
            // Exact proportional columns with nonzero FP cancellation
            // and multiple fronts; stable minimum-norm and basic solves.
            auto dep=matrix(5,4,{1.,2.,3.,4.,5.,2.,4.,6.,8.,10.,0.,1.,-1.,2.,-2.,1.,3.,2.,6.,3.});
            check(dep,opt,2);
            ++cases;
        }
        // Local pivot quality changes the pivot sequence, not the rank
        // threshold or the requirement to preserve the complete factor.
        {
            auto a=matrix(3,3,{1.,1.,0.,1.,1.001,0.,0.,1.,1.});
            QROptions opt;opt.ordering=QROrdering::Natural;opt.supernode_size=1;
            opt.relaxed_amalgamation=false;
            auto p=QRSymbolic::analyze(a,opt);QRFactor f;
            double tolerance=-1.;std::size_t delays0=0,delays1=0;
            for(double quality:{0.,.0001,.001,.005,.01,.05}){
                opt.local_pivot_quality=quality;f.factorize(a,p,opt);
                if(tolerance<0.)tolerance=f.absolute_rank_tolerance();
                require(f.absolute_rank_tolerance()==tolerance,"quality changed rank tolerance");
                require(f.rank()==3&&f.factorization_rank()==3,"quality lost independent direction");
                if(quality==0.)delays0=f.delayed_pivots();
                if(quality==.01)delays1=f.delayed_pivots();
                check(a,opt,3,false);
                for(auto order:{QROrdering::COLAMD,QROrdering::RefinedNDCCOLAMD}){
                    auto other=opt;other.ordering=order;
                    check(random_matrix(17,9,142,18),other,9);
                    check(random_matrix(9,17,143,18),other,9);
                    auto dep=matrix(5,4,{1.,2.,3.,4.,5.,2.,4.,6.,8.,10.,0.,1.,-1.,2.,-2.,1.,3.,2.,6.,3.});
                    check(dep,other,2);
                }
            }
            require(delays1>delays0,"local pivot quality did not affect delays");
            for(double invalid:{-0.01,1.01,std::numeric_limits<double>::quiet_NaN(),std::numeric_limits<double>::infinity()}){
                opt.local_pivot_quality=invalid;
                bool rejected=false;try{f.factorize(a,p,opt);}catch(const std::runtime_error&){rejected=true;}
                require(rejected,"invalid pivot quality accepted");
            }
        }
        // Multi-column blocks and nontrivial scaling; no tiny pivot is discarded.
        {
            QROptions opt;opt.rank_tolerance=1e-9;opt.rank_revealing=false;auto a=matrix(3,3,{1e-20,0.,0.,0.,1.,0.,0.,0.,1e-10});auto p=QRSymbolic::analyze(a,opt);
            QRFactor f;f.factorize(a,p,opt);require(f.rank()==3&&f.estimated_rank()==1,"diagnostic tolerance discarded pivot");
            close(f.solve(a.multiply({1,2,3})),{1,2,3});
        }
        std::cout<<"PASS: "<<cases<<" QR configurations, AP=QR, Q^TQ, LS, minimum norm, refactorization and rectangular I/O\n";
        return 0;
    }catch(const std::exception& e){std::cerr<<"FAIL case="<<cases<<": "<<e.what()<<'\n';return 1;}
}
