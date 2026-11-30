// Symbolic serial LDLT cost model. No numerical values or dense buffers.
#pragma once
#include "symbolic.h"
#include <algorithm>
#include <cstdint>
#include <iterator>
#include <stdexcept>
#include <vector>

namespace mf {
struct OrderingCost {
    std::uint64_t fronts=0, relaxed=0, panels=0, max_front=0;
    std::uint64_t schur_flops=0, panel_work=0, copy_entries=0, extend_entries=0;
    std::uint64_t zero_entries=0, moved=0, inherited=0, factor_entries=0;
};
inline OrderingCost estimate_ordering_cost(const Symbolic& s,int block,int supernode,bool relaxed) {
    if (block<2 || supernode<1) { throw std::runtime_error("Invalid cost-model blocking"); }
    const int n=static_cast<int>(s.parent.size());
    std::vector<int> first(n,-1), widths(n,0);
    // Mirrors blocked_ldlt.cpp's exact/unary relaxed grouping rule.
    for (int i=0;i<n;++i) {
        if (first[i]!=-1) { continue; }
        int head=i,count=1;
        first[i]=i;
        while (count<supernode) {
            const int parent=s.parent[head];
            if (parent==-1) { break; }
            if (s.reuse_child[parent]!=head) {
                const bool unary=s.first_child[parent]==head && s.next_child[head]==-1;
                const int current=static_cast<int>(s.ptr[head+1]-s.ptr[head]);
                const int next=static_cast<int>(s.ptr[parent+1]-s.ptr[parent]);
                if (!relaxed || !unary || next-(current-1)>std::max(4,current/32)) { break; }
            }
            head=parent; first[head]=i; ++count;
        }
        widths[head]=count;
    }
    struct Contribution { std::vector<int> rows; int origin=0,stride=0; };
    std::vector<Contribution> children(n);
    OrderingCost cost;
    auto triangle=[](std::uint64_t n) { return n*(n+1)/2; };
    for (int owner:s.postorder) {
        if (!widths[owner]) { continue; }
        ++cost.fronts;
        const int bottom=first[owner], count=widths[owner];
        std::vector<int> members,rows,scratch;
        bool exact=true;
        for (int v=bottom;;v=s.parent[v]) {
            if (!members.empty() && s.reuse_child[v]!=members.back()) { exact=false; }
            members.push_back(v);
            if (v==owner) { break; }
        }
        cost.relaxed+=!exact;
        auto merge=[&](auto begin,auto end) {
            if (std::includes(rows.begin(),rows.end(),begin,end)) { return; }
            scratch.clear();
            std::set_union(rows.begin(),rows.end(),begin,end,std::back_inserter(scratch));
            rows.swap(scratch);
        };
        rows.assign(s.row.begin()+s.ptr[bottom],s.row.begin()+s.ptr[bottom+1]);
        for (int v:members) { merge(s.row.begin()+s.ptr[v],s.row.begin()+s.ptr[v+1]); }
        for (int c=s.first_child[bottom];c!=-1;c=s.next_child[c]) {
            merge(children[c].rows.begin(),children[c].rows.end());
        }
        int reusable=s.reuse_child[bottom];
        bool inherit=exact && reusable!=-1 && children[reusable].rows==rows;
        if (!inherit && s.first_child[bottom]!=-1 && children[s.first_child[bottom]].rows==rows) {
            reusable=s.first_child[bottom]; inherit=true;
        }
        const int width=static_cast<int>(rows.size());
        int origin=0,stride=width;
        if (inherit) {
            ++cost.inherited; origin=children[reusable].origin; stride=children[reusable].stride;
        } else { cost.zero_entries+=triangle(width); }
        for (int c=s.first_child[bottom];c!=-1;c=s.next_child[c]) {
            if (!inherit || c!=reusable) { cost.extend_entries+=triangle(children[c].rows.size()); }
            children[c]=Contribution{};
        }
        cost.max_front=std::max(cost.max_front,static_cast<std::uint64_t>(width));
        // Ideal accepted 1x1 pivots in member order. All postponed
        // variables from numerical pivoting are intentionally excluded.
        for (int done=0;done<count;) {
            const int k=std::min(block-1,count-done);
            for (int j=0;j<k;++j) {
                const std::uint64_t remaining=width-done-j-1;
                cost.panel_work+=remaining*static_cast<std::uint64_t>(j+1);
                cost.factor_entries+=remaining+1;
            }
            done+=k;
            const std::uint64_t remaining=width-done;
            cost.schur_flops+=remaining*(remaining+1)*k;
            ++cost.panels;
        }
        if (s.parent[owner]!=-1) {
            auto& out=children[owner];
            // Members may be noncontiguous. Test actual tail, not just size.
            std::sort(members.begin(),members.end());
            std::set_difference(rows.begin(),rows.end(),members.begin(),members.end(),std::back_inserter(out.rows));
            const bool tail=static_cast<int>(out.rows.size())==width-count &&
                std::equal(out.rows.begin(),out.rows.end(),rows.begin()+count);
            if (!out.rows.empty() && tail && origin+count<=stride/2) {
                ++cost.moved; out.origin=origin+count; out.stride=stride;
            } else {
                cost.copy_entries+=triangle(out.rows.size()); out.stride=static_cast<int>(out.rows.size());
            }
        }
    }
    return cost;
}
} // namespace mf
