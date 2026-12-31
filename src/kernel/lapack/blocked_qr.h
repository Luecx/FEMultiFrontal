#pragma once

#include <vector>

namespace mf::kernel {

// Blocked Householder QR of the n x k matrix x (column-major, no gaps, k <= n),
// which is overwritten. Meant for matrices that fit into the cache or are not
// much taller than wide, see orthonormalize and geqr for tall ones.
class BlockedQR {
public:
    BlockedQR(int n, int k, double* x, int threads);

    // Upper triangle to r with leading dimension ldr. Rows below the diagonal
    // are set to zero. Only before form_q.
    void copy_r(double* r, int ldr) const;

    // Replace x by the first k columns of Q
    void form_q();

private:
    // Reflectors first .. first+width-1 as V (explicit ones and zeros) and T
    struct BlockReflector {
        int first;
        int width;
        int height;
        std::vector<double> v;
        std::vector<double> t;
    };

    // Apply a block reflector or its transpose to columns begin .. k-1 of x
    void apply(const BlockReflector& h, int begin, bool transpose);

    int     n_;
    int     k_;
    double* x_;
    int     threads_;
    std::vector<BlockReflector> reflectors_;
};

} // namespace mf::kernel
