#include "qr_colamd.h"
#include "third_party/colamd/colamd.h"
#include <algorithm>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>

namespace mf::qr_detail {
std::vector<int> colamd_order(const GeneralMatrix& a) {
    std::vector<int> order(a.n);
    if(a.n==0 || a.row.empty()) {
        std::iota(order.begin(),order.end(),0);
        return order;
    }
    using Index=std::int64_t;
    constexpr auto max_index=std::numeric_limits<Index>::max();
    if(a.row.size()>static_cast<std::uint64_t>(max_index))
        throw std::length_error("COLAMD pattern exceeds 64-bit index range");
    const auto length=colamd_l_recommended(static_cast<Index>(a.row.size()),a.rows(),a.n);
    if(length==0 || length>static_cast<std::uint64_t>(max_index))
        throw std::length_error("COLAMD workspace too large");
    std::vector<Index> workspace(length),ptr(a.ptr.begin(),a.ptr.end());
    std::copy(a.row.begin(),a.row.end(),workspace.begin());
    double knobs[COLAMD_KNOBS];
    Index stats[COLAMD_STATS];
    colamd_l_set_defaults(knobs);
    // Match CHOLMOD's standard COLAMD ordering: only completely dense rows
    // are ignored by the heuristic. This does not drop any numerical entries.
    knobs[COLAMD_DENSE_ROW]=-1;
    if(!colamd_l(a.rows(),a.n,static_cast<Index>(length),workspace.data(),ptr.data(),knobs,stats))
        throw std::runtime_error("COLAMD failed, status="+std::to_string(stats[COLAMD_STATUS]));
    std::vector<unsigned char> seen(a.n,0);
    for(int j=0;j<a.n;++j) {
        const Index c=ptr[j];
        if(c<0 || c>=a.n || seen[c])
            throw std::runtime_error("Invalid COLAMD permutation");
        seen[c]=1;
        order[j]=static_cast<int>(c);
    }
    return order;
}
}
