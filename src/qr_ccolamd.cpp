#include "qr_ccolamd.h"
#include "third_party/ccolamd/ccolamd.h"
#include <algorithm>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>

namespace mf::qr_detail {
std::vector<int> ccolamd_order(const GeneralMatrix& a,const std::vector<int>& group) {
    if(group.size()!=static_cast<std::size_t>(a.n))
        throw std::invalid_argument("CCOLAMD group size mismatch");
    for(int g:group)if(g<0||g>=a.n)throw std::invalid_argument("CCOLAMD invalid group");
    std::vector<int> order(a.n);
    if(a.n==0||a.row.empty()){
        std::iota(order.begin(),order.end(),0);
        std::stable_sort(order.begin(),order.end(),[&](int i,int j){return group[i]<group[j];});
        return order;
    }
    using Index=std::int64_t;
    constexpr auto max_index=std::numeric_limits<Index>::max();
    if(a.row.size()>static_cast<std::uint64_t>(max_index))
        throw std::length_error("CCOLAMD pattern exceeds 64-bit index range");
    auto length=ccolamd_l_recommended(static_cast<Index>(a.row.size()),a.rows(),a.n);
    if(!length||length>static_cast<std::uint64_t>(max_index))
        throw std::length_error("CCOLAMD workspace too large");
    std::vector<Index> workspace(length),ptr(a.ptr.begin(),a.ptr.end()),groups(group.begin(),group.end());
    std::copy(a.row.begin(),a.row.end(),workspace.begin());
    double knobs[CCOLAMD_KNOBS];Index stats[CCOLAMD_STATS];
    ccolamd_l_set_defaults(knobs);
    knobs[CCOLAMD_DENSE_ROW]=-1;
    knobs[CCOLAMD_LU]=0; // structural Cholesky mode, appropriate for QR's column pattern
    if(!ccolamd_l(a.rows(),a.n,static_cast<Index>(length),workspace.data(),ptr.data(),knobs,stats,groups.data()))
        throw std::runtime_error("CCOLAMD failed, status="+std::to_string(stats[CCOLAMD_STATUS]));
    std::vector<unsigned char> seen(a.n,0);
    int last=-1;
    for(int j=0;j<a.n;++j){
        Index c=ptr[j];
        if(c<0||c>=a.n||seen[c]||group[c]<last)
            throw std::runtime_error("Invalid CCOLAMD constrained permutation");
        seen[c]=1;last=group[c];order[j]=static_cast<int>(c);
    }
    return order;
}
}
