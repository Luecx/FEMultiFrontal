#include "qr_partition.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

namespace mf::qr_detail {
namespace {
constexpr int L=0,R=1,S=2;
using Label=unsigned char;
using Counts=std::array<int,3>;
struct LocalGraph {
    // All edges remain implicit row incidences, not row cliques.
    std::vector<std::size_t> cp,rp;
    std::vector<int> cr,rc;
    std::vector<double> weight,row_weight;
    double total_weight=0.,total_row_weight=0.;
    int n()const{return static_cast<int>(weight.size());}
    int m()const{return static_cast<int>(row_weight.size());}
    LocalGraph(const GeneralMatrix& a,const std::vector<std::size_t>& global_row_ptr,
               const std::vector<int>& cols,std::vector<int>& row_map) {
        cp.push_back(0);
        std::vector<int> global_rows;
        weight.resize(cols.size(),1.);
        for(std::size_t j=0;j<cols.size();++j){
            int c=cols[j];
            for(auto p=a.ptr[c];p<a.ptr[c+1];++p){
                int r=a.row[p],i=row_map[r];
                if(i<0){i=static_cast<int>(global_rows.size());row_map[r]=i;global_rows.push_back(r);}
                cr.push_back(i);
                // Capped structural degree proxy includes ancestor separators.
                weight[j]+=std::min<std::size_t>(32,global_row_ptr[r+1]-global_row_ptr[r]);
            }
            cp.push_back(cr.size());total_weight+=weight[j];
        }
        rp.assign(global_rows.size()+1,0);row_weight.resize(global_rows.size());
        for(int r:cr)++rp[r+1];
        std::partial_sum(rp.begin(),rp.end(),rp.begin());
        rc.resize(cr.size());auto next=rp;
        for(int j=0;j<n();++j)for(auto p=cp[j];p<cp[j+1];++p)rc[next[cr[p]]++]=j;
        for(int i=0;i<m();++i){
            row_weight[i]=std::min<std::size_t>(32,rp[i+1]-rp[i]);
            total_row_weight+=row_weight[i];
            row_map[global_rows[i]]=-1;
        }
    }
    // A row is visited once in a traversal, even if it is dense.
    void expand(std::vector<int>& q,std::vector<int>& dist,std::vector<unsigned char>& seen)const{
        for(std::size_t h=0;h<q.size();++h){
            int c=q[h];
            for(auto p=cp[c];p<cp[c+1];++p){
                int r=cr[p];if(seen[r])continue;seen[r]=1;
                for(auto k=rp[r];k<rp[r+1];++k){
                    int v=rc[k];if(dist[v]>=0)continue;dist[v]=dist[c]+1;q.push_back(v);
                }
            }
        }
    }
    std::vector<std::vector<int>> components()const{
        std::vector<int> dist(n(),-1);std::vector<unsigned char> seen(m(),0);
        std::vector<std::vector<int>> out;
        for(int j=0;j<n();++j)if(dist[j]<0){
            std::vector<int> q{j};dist[j]=0;expand(q,dist,seen);
            out.push_back(std::move(q));
        }
        return out;
    }
    std::pair<std::vector<int>,std::vector<int>> bfs(int seed)const{
        std::vector<int> dist(n(),-1),q{seed};q.reserve(n());
        std::vector<unsigned char> seen(m(),0);dist[seed]=0;expand(q,dist,seen);
        return {std::move(dist),std::move(q)};
    }
};
struct Metrics {
    Counts count{};
    std::array<double,3> work{};
    double coupled=0.;
};
double objective(const LocalGraph& g,const Metrics& m){
    // Avoid trivially unbalanced or separator-dominated cuts. This is a
    // symbolic cost proxy, not a measured FLOP count or numerical threshold.
    const int min_side=std::max(1,g.n()/10);
    if(m.count[L]<min_side||m.count[R]<min_side||m.count[S]>0.6*g.n())
        return std::numeric_limits<double>::infinity();
    const double interior=m.work[L]+m.work[R];
    if(std::min(m.work[L],m.work[R])<0.10*interior)
        return std::numeric_limits<double>::infinity();
    double span=(std::max(m.work[L],m.work[R])+m.work[S])/g.total_weight;
    return 2.0*m.count[S]/g.n()+0.5*m.work[S]/g.total_weight+span+
           (g.total_row_weight>0.?0.35*m.coupled/g.total_row_weight:0.);
}
struct Candidate {
    double score;
    std::vector<Label> side;
};
// Enumerate all BFS separator levels cheaply using prefix counts and the
// fact that a hyperedge lies on at most two adjacent BFS levels.
void bfs_candidates(const LocalGraph& g,const std::vector<int>& dist,int depth,
                    std::vector<Candidate>& best){
    if(depth<2)return;
    std::vector<int> count(depth+1,0);
    std::vector<double> work(depth+1,0.),coupled(depth+1,0.);
    for(int j=0;j<g.n();++j){++count[dist[j]];work[dist[j]]+=g.weight[j];}
    for(int r=0;r<g.m();++r){
        int lo=depth,hi=0;
        for(auto p=g.rp[r];p<g.rp[r+1];++p){int x=dist[g.rc[p]];lo=std::min(lo,x);hi=std::max(hi,x);}
        if(lo!=hi){
            if(hi-lo!=1)throw std::logic_error("Invalid implicit BFS levels");
            coupled[lo]+=g.row_weight[r];coupled[hi]+=g.row_weight[r];
        }
    }
    int nl=0;double wl=0.;
    std::vector<std::pair<double,int>> cuts;
    cuts.reserve(4);
    for(int k=0;k<=depth;++k){
        Metrics m;
        m.count={nl,g.n()-nl-count[k],count[k]};
        m.work={wl,g.total_weight-wl-work[k],work[k]};
        m.coupled=coupled[k];
        double cost=objective(g,m);
        if(std::isfinite(cost)&&(cuts.size()<3||cost<cuts.back().first)){
            auto at=std::upper_bound(cuts.begin(),cuts.end(),cost,
                [](double x,const auto& y){return x<y.first;});
            cuts.insert(at,{cost,k});if(cuts.size()>3)cuts.pop_back();
        }
        nl+=count[k];wl+=work[k];
    }
    // Materialize at most three label vectors per sweep, even on a long
    // path with O(n) distinct BFS levels and monotonically improving cuts.
    for(auto [cost,k]:cuts)if(best.size()<3||cost<best.back().score){
        Candidate c{cost,std::vector<Label>(g.n())};
        for(int j=0;j<g.n();++j)c.side[j]=dist[j]<k?L:dist[j]>k?R:S;
        auto at=std::upper_bound(best.begin(),best.end(),cost,
            [](double x,const Candidate& y){return x<y.score;});
        best.insert(at,std::move(c));if(best.size()>3)best.pop_back();
    }

}
struct Refinement {
    const LocalGraph& g;
    std::vector<Label> side;
    std::vector<Counts> row;
    std::vector<int> mark;
    int epoch=0;
    Metrics m;
    Refinement(const LocalGraph& graph,std::vector<Label> labels):
        g(graph),side(std::move(labels)),row(g.m()),mark(g.n(),-1){
        for(int j=0;j<g.n();++j){
            int s=side[j];++m.count[s];m.work[s]+=g.weight[j];
            for(auto p=g.cp[j];p<g.cp[j+1];++p)++row[g.cr[p]][s];
        }
        for(int r=0;r<g.m();++r){
            if(row[r][L]&&row[r][R])throw std::logic_error("Nonseparating initial QR partition");
            if(coupled(r))m.coupled+=g.row_weight[r];
        }
    }
    bool coupled(int r)const{return row[r][S]&&(row[r][L]||row[r][R]);}
    void move(int j,int to){
        int from=side[j];if(from==to)return;
        --m.count[from];++m.count[to];
        m.work[from]-=g.weight[j];m.work[to]+=g.weight[j];
        for(auto p=g.cp[j];p<g.cp[j+1];++p){
            int r=g.cr[p];bool before=coupled(r);
            --row[r][from];++row[r][to];
            bool after=coupled(r);
            if(before!=after)m.coupled+=(after?1.:-1.)*g.row_weight[r];
        }
        side[j]=static_cast<Label>(to);
    }
    // Moving a separator vertex to one interior requires promotion of all
    // opposite-side neighbours. Bound the swap and traversed incidences.
    bool opposite(int c,int to,std::vector<int>& promote){
        promote.clear();
        // Keep stamps bounded even for very large regions.
        if(epoch==std::numeric_limits<int>::max()){
            std::fill(mark.begin(),mark.end(),-1);epoch=0;
        }
        ++epoch;
        constexpr int max_promote=8;
        constexpr std::size_t budget=4096;
        int other=1-to;std::size_t scanned=0;
        for(auto p=g.cp[c];p<g.cp[c+1];++p){
            int r=g.cr[p];if(!row[r][other])continue;
            if(row[r][other]>max_promote)return false;
            scanned+=g.rp[r+1]-g.rp[r];if(scanned>budget)return false;
            for(auto k=g.rp[r];k<g.rp[r+1];++k){
                int v=g.rc[k];if(side[v]!=other||mark[v]==epoch)continue;
                mark[v]=epoch;promote.push_back(v);
                if(promote.size()>max_promote)return false;
            }
        }
        return true;
    }
    Candidate run(){
        std::vector<int> promote,best_promote;
        promote.reserve(8);best_promote.reserve(8);
        for(int pass=0;pass<2;++pass){
            bool changed=false;
            for(int z=0;z<g.n();++z){
                int c=pass?g.n()-1-z:z;if(side[c]!=S)continue;
                double before=objective(g,m),best=before;int to_best=-1;
                for(int to:{L,R}){
                    if(!opposite(c,to,promote))continue;
                    for(int v:promote)move(v,S);
                    move(c,to);
                    double score=objective(g,m);
                    if(score+1e-12<best){best=score;to_best=to;best_promote=promote;}
                    move(c,S);
                    for(int v:promote)move(v,1-to);
                }
                if(to_best>=0){
                    for(int v:best_promote)move(v,S);
                    move(c,to_best);changed=true;
                }
            }
            if(!changed)break;
        }
        for(int r=0;r<g.m();++r)if(row[r][L]&&row[r][R])
            throw std::logic_error("QR refinement violates separator");
        return {objective(g,m),std::move(side)};
    }
};
std::vector<Label> split(const LocalGraph& g){
    // Deterministic multi-seed BFS, including two peripheral sweeps.
    std::vector<int> seeds{0};
    std::vector<Candidate> best;
    auto add_seed=[&](int s){if(std::find(seeds.begin(),seeds.end(),s)==seeds.end())seeds.push_back(s);};
    add_seed(static_cast<int>(std::max_element(g.weight.begin(),g.weight.end())-g.weight.begin()));
    add_seed(g.n()/2);add_seed(g.n()-1);
    // First sweep also discovers a peripheral vertex; its sweep discovers
    // another. Cap the total independently of matrix size.
    for(std::size_t i=0;i<seeds.size()&&i<6;++i){
        auto [dist,q]=g.bfs(seeds[i]);
        if(q.size()!=static_cast<std::size_t>(g.n()))throw std::logic_error("Disconnected QR partition");
        add_seed(q.back());
        bfs_candidates(g,dist,dist[q.back()],best);
    }
    Candidate winner{std::numeric_limits<double>::infinity(),{}};
    for(auto& c:best){
        auto refined=Refinement(g,std::move(c.side)).run();
        if(refined.score<winner.score)winner=std::move(refined);
    }
    return winner.side;
}
struct Partition {
    const GeneralMatrix& a;
    const std::vector<std::size_t>& rp;
    const int leaf;
    std::vector<int> groups,row_map;
    int next=0;
    Partition(const GeneralMatrix& matrix,const std::vector<std::size_t>& ptr,int size):
        a(matrix),rp(ptr),leaf(size),groups(a.n,-1),row_map(a.rows(),-1){}
    void record(const std::vector<int>& cols){
        if(cols.empty())return;
        for(int c:cols)groups[c]=next;
        ++next;
    }
    void visit(std::vector<int> cols,int depth=0){
        if(cols.size()<=static_cast<std::size_t>(leaf)||depth>=64){record(cols);return;}
        std::vector<std::vector<int>> components;
        std::vector<Label> sides;
        {
            LocalGraph graph(a,rp,cols,row_map);
            components=graph.components();
            if(components.size()==1)sides=split(graph);
        } // release incidence workspace before recursion
        if(components.size()>1){
            for(const auto& part:components){
                std::vector<int> global;global.reserve(part.size());
                for(int j:part)global.push_back(cols[j]);
                visit(std::move(global),depth+1);
            }
            return;
        }
        if(sides.empty()){record(cols);return;}
        std::array<std::vector<int>,3> part;
        for(std::size_t j=0;j<cols.size();++j)part[sides[j]].push_back(cols[j]);
        if(part[L].empty()||part[R].empty())throw std::logic_error("Invalid QR partition");
        visit(std::move(part[L]),depth+1);
        visit(std::move(part[R]),depth+1);
        record(part[S]);
    }
};
}
std::vector<int> refined_nd_groups(const GeneralMatrix& a,
                                   const std::vector<std::size_t>& row_ptr,int leaf_size){
    if(leaf_size<1||row_ptr.size()!=static_cast<std::size_t>(a.rows())+1)
        throw std::invalid_argument("Invalid QR partition options");
    Partition p(a,row_ptr,leaf_size);
    std::vector<int> cols(a.n);std::iota(cols.begin(),cols.end(),0);
    p.visit(std::move(cols));
    return std::move(p.groups);
}
}
