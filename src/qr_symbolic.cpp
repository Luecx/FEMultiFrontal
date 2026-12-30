#include "qr_symbolic.h"
#include "qr_colamd.h"
#include "qr_ccolamd.h"
#include "qr_partition.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <utility>

namespace mf {
namespace {
struct Incidence {
    std::vector<std::size_t> ptr, source;
    std::vector<int> col;
    explicit Incidence(const GeneralMatrix& a) : ptr(static_cast<std::size_t>(a.rows())+1,0) {
        for(int r:a.row) ++ptr[r+1];
        std::partial_sum(ptr.begin(),ptr.end(),ptr.begin());
        col.resize(a.row.size()); source.resize(a.row.size()); auto next=ptr;
        for(int j=0;j<a.n;++j) for(auto p=a.ptr[j];p<a.ptr[j+1];++p) {
            auto k=next[a.row[p]]++;col[k]=j;source[k]=p;
        }
    }
};

// Nested dissection of the implicit column intersection graph. A row is a
// hyperedge, traversed once per BFS rather than expanding its column clique.
struct HyperND {
    const GeneralMatrix& a; const Incidence& inc;
    std::vector<int> region,level,seen_row,order;
    int epoch=0,region_epoch=0;
    int leaf_limit=32,group_count=0;
    std::vector<int>* group=nullptr;
    HyperND(const GeneralMatrix& a_,const Incidence& i) : a(a_),inc(i),region(a.n,-1),level(a.n,-1),seen_row(a.rows(),-1) {}
    void record_group(const std::vector<int>& cols) {
        if(cols.empty())return;
        for(int c:cols)(*group)[c]=group_count;
        ++group_count;
    }
    void leaf(std::vector<int>& cols) {
        if(group){record_group(cols);return;}
        // Cheap degree heuristic, with deterministic tie break.
        std::stable_sort(cols.begin(),cols.end(),[&](int x,int y){
            return a.ptr[x+1]-a.ptr[x]<a.ptr[y+1]-a.ptr[y];});
        order.insert(order.end(),cols.begin(),cols.end());
    }
    void visit(std::vector<int> cols,int depth=0) {
        if(cols.size()<=static_cast<std::size_t>(leaf_limit) || depth>=64) { leaf(cols);return; }
        const int tag=++region_epoch;
        for(int c:cols){region[c]=tag;level[c]=-1;}
        // Partition disconnected components without ever forming pairwise edges.
        std::vector<std::vector<int>> components;
        const int stamp=++epoch;
        for(int seed:cols) if(level[seed]<0) {
            std::vector<int> q{seed};level[seed]=0;
            for(std::size_t k=0;k<q.size();++k) {
                int c=q[k];for(auto p=a.ptr[c];p<a.ptr[c+1];++p) {
                    int r=a.row[p];if(seen_row[r]==stamp)continue;seen_row[r]=stamp;
                    for(auto t=inc.ptr[r];t<inc.ptr[r+1];++t){int v=inc.col[t];if(region[v]==tag&&level[v]<0){level[v]=level[c]+1;q.push_back(v);}}
                }
            }
            components.push_back(std::move(q));
        }
        if(components.size()>1){for(auto& part:components)visit(std::move(part),depth+1);return;}
        // BFS from a peripheral column, choose a middle level as separator.
        int seed=components.front().back();for(int c:cols)level[c]=-1;
        const int sweep=++epoch;std::vector<int> q{seed};level[seed]=0;
        for(std::size_t k=0;k<q.size();++k){int c=q[k];for(auto p=a.ptr[c];p<a.ptr[c+1];++p){int r=a.row[p];if(seen_row[r]==sweep)continue;seen_row[r]=sweep;
            for(auto t=inc.ptr[r];t<inc.ptr[r+1];++t){int v=inc.col[t];if(region[v]==tag&&level[v]<0){level[v]=level[c]+1;q.push_back(v);}}}}
        int middle=level[q[q.size()/2]];
        if(middle==0 || middle==level[q.back()]) {leaf(cols);return;}
        std::vector<int> left,right,sep;
        for(int c:cols){if(level[c]<middle)left.push_back(c);else if(level[c]>middle)right.push_back(c);else sep.push_back(c);}
        if(left.empty()||right.empty()){leaf(cols);return;}
        visit(std::move(left),depth+1);visit(std::move(right),depth+1);
        // The hybrid allows CCOLAMD to order the entire separator as one
        // group, after its interiors. Plain ND follows its original recursion.
        if(group)record_group(sep);
        else visit(std::move(sep),depth+1);
    }
};

// Liu's column elimination tree of A^T A without forming the pattern.
std::vector<int> column_etree(const GeneralMatrix& a,const std::vector<int>& order) {
    std::vector<int> parent(a.n,-1),ancestor(a.n,-1),previous(a.rows(),-1);
    for(int j=0;j<a.n;++j)for(auto p=a.ptr[order[j]];p<a.ptr[order[j]+1];++p){
        int r=a.row[p],k=previous[r];
        while(k>=0&&k<j){int next=ancestor[k];ancestor[k]=j;if(next<0)parent[k]=j;k=next;}
        previous[r]=j;
    }
    return parent;
}

// Unweighted elimination-tree postorder, with increasing child/root IDs.
// Iterative DFS keeps even very deep elimination trees off the call stack.
void postorder_columns(std::vector<int>& order,std::vector<int>& parent) {
    const int n=static_cast<int>(order.size());
    std::vector<int> head(n,-1),next(n,-1),stack,post;
    stack.reserve(n);post.reserve(n);
    for(int j=n-1;j>=0;--j)if(parent[j]>=0){
        next[j]=head[parent[j]];head[parent[j]]=j;
    }
    for(int root=0;root<n;++root)if(parent[root]<0){
        stack.push_back(root);
        while(!stack.empty()){
            int node=stack.back(),child=head[node];
            if(child<0){post.push_back(node);stack.pop_back();}
            else{head[node]=next[child];stack.push_back(child);}
        }
    }
    std::vector<int> reordered(n),inverse(n),new_parent(n,-1);
    for(int j=0;j<n;++j){reordered[j]=order[post[j]];inverse[post[j]]=j;}
    for(int j=0;j<n;++j)if(parent[post[j]]>=0)new_parent[j]=inverse[parent[post[j]]];
    order=std::move(reordered);parent=std::move(new_parent);
}
}

QRSymbolic QRSymbolic::analyze(const GeneralMatrix& a,const QROptions& options) {
    a.validate();
    if(options.supernode_size<1||options.supernode_size>256||options.block_size<1||options.block_size>256||options.threads<1||
       options.relaxed_min_extra<0||options.relaxed_divisor<1||options.hybrid_leaf_size<1)
        throw std::runtime_error("Invalid QR options");
    QRSymbolic out;out.m=a.rows();out.n=a.n;out.input_ptr=a.ptr;out.input_row=a.row;
    Incidence rows(a);
    out.order.resize(a.n);std::iota(out.order.begin(),out.order.end(),0);
    if(options.ordering==QROrdering::NestedDissection){HyperND nd(a,rows);nd.visit(out.order);out.order=std::move(nd.order);}
    else if(options.ordering==QROrdering::COLAMD)out.order=qr_detail::colamd_order(a);
    else if(options.ordering==QROrdering::NDCCOLAMD){
        std::vector<int> groups(a.n,-1);
        HyperND nd(a,rows);
        nd.group=&groups;nd.leaf_limit=options.hybrid_leaf_size;
        nd.visit(out.order);
        out.order=qr_detail::ccolamd_order(a,groups);
        // CCOLAMD already postorders subject to its group constraints.
        // Do not reorder across those constraints here.
    }
    else if(options.ordering==QROrdering::RefinedNDCCOLAMD){
        auto groups=qr_detail::refined_nd_groups(a,rows.ptr,options.hybrid_leaf_size);
        out.order=qr_detail::ccolamd_order(a,groups);
    }
    out.column_parent=column_etree(a,out.order);
    if(options.ordering==QROrdering::COLAMD)postorder_columns(out.order,out.column_parent);
    const int n=a.n,m=a.rows();out.inverse_order.resize(n);
    for(int j=0;j<n;++j)out.inverse_order[out.order[j]]=j;

    std::vector<std::vector<int>> owned(n),children(n);
    std::vector<int> row_first(m,n),mark(n,-1);
    for(int r=0;r<m;++r){
        for(auto p=rows.ptr[r];p<rows.ptr[r+1];++p)row_first[r]=std::min(row_first[r],out.inverse_order[rows.col[p]]);
        if(row_first[r]<n)owned[row_first[r]].push_back(r);
    }
    for(int j=0;j<n;++j)if(out.column_parent[j]>=0)children[out.column_parent[j]].push_back(j);

    // Stream structural suffixes through the etree. A suffix is retained only
    // until its parent consumes it; group finalization happens online. Pure
    // unary links transfer ownership of a sorted suffix and advance its start
    // rather than copying and sorting every scalar column of a dense chain.
    struct Pending {
        std::vector<int> values;
        std::size_t begin=0;
        std::span<const int> suffix()const{return std::span<const int>(values).subspan(begin);}
        void release(){std::vector<int>().swap(values);begin=0;}
    };
    std::vector<Pending> pending(n);
    out.owner.resize(n);
    int first=0;
    auto finalize=[&](int last){
        int f=static_cast<int>(out.fronts.size());out.fronts.emplace_back();
        auto& plan=out.fronts.back();plan.first=first;plan.pivots=last-first+1;
        const auto suffix=pending[last].suffix();
        plan.columns.reserve(static_cast<std::size_t>(plan.pivots)+suffix.size());
        for(int j=first;j<=last;++j){
            out.owner[j]=f;plan.columns.push_back(j);
            for(int r:owned[j])plan.original_rows.push_back(r);
        }
        plan.columns.insert(plan.columns.end(),suffix.begin(),suffix.end());
    };
    for(int j=0;j<n;++j){
        const bool candidate=j>0&&j-first<options.supernode_size&&out.column_parent[j-1]==j;
        const bool unary=owned[j].empty()&&children[j].size()==1;
        bool join=false;
        if(unary){
            int child=children[j][0];
            // The child's first external column is j, so this is an exact
            // suffix match when the child is the preceding scalar column.
            join=candidate&&child==j-1;
            if(j>0&&!join){finalize(j-1);first=j;}
            pending[j]=std::move(pending[child]);++pending[j].begin;
            pending[child].begin=0;
        }else{
            auto& v=pending[j].values;
            auto add=[&](int c){if(c>j&&mark[c]!=j){mark[c]=j;v.push_back(c);}};
            for(int r:owned[j])for(auto p=rows.ptr[r];p<rows.ptr[r+1];++p)add(out.inverse_order[rows.col[p]]);
            for(int child:children[j])for(int c:pending[child].suffix())add(c);
            if(!std::is_sorted(v.begin(),v.end()))std::sort(v.begin(),v.end());
            if(candidate){
                const auto u=pending[j-1].suffix();
                const bool exact=u.size()==v.size()+1&&std::equal(u.begin()+1,u.end(),v.begin());
                const bool relaxed=options.relaxed_amalgamation&&children[j].size()==1&&
                    u.size()<=v.size()+1&&v.size()+1-u.size()<=std::max<std::size_t>(options.relaxed_min_extra,u.size()/options.relaxed_divisor);
                join=exact||relaxed;
            }
            if(j>0&&!join){finalize(j-1);first=j;}
            for(int child:children[j])pending[child].release();
        }
        // A root has no later consumer; its (empty) suffix can be discarded
        // after finalization. Other live suffixes are needed by their parent.
        if(j>0&&out.column_parent[j-1]<0)pending[j-1].release();
        const auto v=pending[j].suffix();
        if((v.empty()?-1:v.front())!=out.column_parent[j])throw std::logic_error("QR symbolic tree mismatch");
    }
    if(n)finalize(n-1);
    const int nf=static_cast<int>(out.fronts.size());
    out.parent.assign(nf,-1);out.first_child.assign(nf,-1);out.next_child.assign(nf,-1);
    out.r_ptr.assign(static_cast<std::size_t>(n)+1,0);
    std::vector<int> local(n,-1);
    for(int f=0;f<nf;++f){
        auto& plan=out.fronts[f];const int nc=static_cast<int>(plan.columns.size());
        for(int j=0;j<nc;++j)local[plan.columns[j]]=j;
        // Stable counting sort by local column, linear in the original
        // entries rather than a comparison sort of three-word records.
        std::vector<std::size_t> entry_ptr(static_cast<std::size_t>(nc)+1,0);
        plan.original_first.reserve(plan.original_rows.size());
        for(int r:plan.original_rows){
            plan.original_first.push_back(local[row_first[r]]);
            for(auto p=rows.ptr[r];p<rows.ptr[r+1];++p)
                ++entry_ptr[local[out.inverse_order[rows.col[p]]]+1];
        }
        std::partial_sum(entry_ptr.begin(),entry_ptr.end(),entry_ptr.begin());
        plan.entries.resize(entry_ptr.back());plan.entry_ptr=entry_ptr;
        for(int i=0;i<static_cast<int>(plan.original_rows.size());++i){
            int r=plan.original_rows[i];
            for(auto p=rows.ptr[r];p<rows.ptr[r+1];++p){
                int column=local[out.inverse_order[rows.col[p]]];
                plan.entries[entry_ptr[column]++]={rows.source[p],i,column};
            }
        }
        plan.row_bound=plan.original_rows.size();
        std::vector<int> counts(nc,0);
        for(int j:plan.original_first)++counts[j];
        for(int c=out.first_child[f];c>=0;c=out.next_child[c]){
            const auto& child=out.fronts[c];QRFrontPlan::Child cp;cp.id=c;
            for(int j=child.pivots;j<static_cast<int>(child.columns.size());++j){
                if(local[child.columns[j]]<0)throw std::logic_error("Missing QR separator column");
                cp.map.push_back(local[child.columns[j]]);
            }
            for(int j:child.contribution_first)++counts[cp.map[j]];
            plan.row_bound+=std::min(child.row_bound,cp.map.size());
            plan.children.push_back(std::move(cp));
        }
        // Generic structural staircase simulation. Only tall updates
        // require orthogonal compression; forward short updates unchanged.
        plan.staircase.resize(nc);int end=0,pivot=0;
        for(int j=0;j<nc;++j){end+=counts[j];plan.staircase[j]=end;}
        plan.generic_rows=end;
        auto eliminate=[&](int j){
            int h=plan.staircase[j]-pivot;
            if(h<=0)return false;
            plan.work+=4.0*h*(nc-j-1)+3.0*h;
            ++pivot;return true;
        };
        for(int j=0;j<plan.pivots;++j)if(eliminate(j))++plan.generic_pivots;
        const int s=nc-plan.pivots;
        if(s && end-pivot>s){
            for(int j=plan.pivots;j<nc;++j)if(eliminate(j))plan.contribution_first.push_back(j-plan.pivots);
        }else if(s){
            int first=plan.pivots;
            for(int r=pivot;r<end;++r){
                while(plan.staircase[first]<=r)++first;
                plan.contribution_first.push_back(first-plan.pivots);
            }
        }
        out.max_rows=std::max(out.max_rows,plan.row_bound);out.max_columns=std::max(out.max_columns,plan.columns.size());
        out.factor_flops+=plan.work;
        for(int j=0;j<plan.pivots;++j)out.r_ptr[plan.first+j+1]=nc-j;
        if(plan.pivots<nc){
            int p=out.owner[plan.columns[plan.pivots]];out.parent[f]=p;
            out.next_child[f]=out.first_child[p];out.first_child[p]=f;
        }else out.roots.push_back(f);
        for(int c:plan.columns)local[c]=-1;
    }
    for(int f=0;f<nf;++f)if(out.parent[f]>=0){
        auto& child=out.fronts[f];const auto& parent=out.fronts[out.parent[f]];
        child.direct_parent=parent.original_rows.empty()&&parent.children.size()==1&&
            parent.columns.size()==child.columns.size()-child.pivots&&
            std::equal(child.columns.begin()+child.pivots,child.columns.end(),parent.columns.begin());
    }
    std::partial_sum(out.r_ptr.begin(),out.r_ptr.end(),out.r_ptr.begin());
    out.subtree_begin.resize(nf);out.subtree_size.resize(nf);out.subtree_work.resize(nf);
    // Iterative DFS to avoid stack overflow on long elimination chains.
    for(int root:out.roots){
        std::vector<std::pair<int,bool>> stack{{root,false}};
        while(!stack.empty()){
            auto [f,exit]=stack.back();stack.pop_back();
            if(!exit){out.subtree_begin[f]=static_cast<int>(out.postorder.size());stack.emplace_back(f,true);
                for(int c=out.first_child[f];c>=0;c=out.next_child[c])stack.emplace_back(c,false);
            }else{
                out.postorder.push_back(f);out.subtree_size[f]=static_cast<int>(out.postorder.size())-out.subtree_begin[f];
                out.subtree_work[f]=out.fronts[f].work;for(int c=out.first_child[f];c>=0;c=out.next_child[c])out.subtree_work[f]+=out.subtree_work[c];
            }
        }
    }
    return out;
}
} // namespace mf
