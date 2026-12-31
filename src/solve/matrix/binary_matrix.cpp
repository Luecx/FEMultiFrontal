/** Versioned little-endian CSC file I/O. No numeric or symbolic solver state. */
#include "femf/matrix.h"
#include "femf/general_matrix.h"
#include "math/packed_lower.h"

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace mf {
namespace {
constexpr std::array<char,8> magic={'F','E','M','F','C','S','C','\0'};
constexpr std::uint32_t version=1, lower=1, full=2;
static_assert(sizeof(std::size_t)==8 && sizeof(int)==4 && sizeof(double)==8,
              "FEMF binary v1 requires 64-bit size_t, 32-bit int, binary64");
static_assert(std::numeric_limits<double>::is_iec559);
void platform() {
    if constexpr (std::endian::native!=std::endian::little) {
        throw std::runtime_error("FEMF binary v1 currently requires a little-endian host");
    }
}
void read_bytes(std::istream& f,void* p,std::size_t n) {
    if (n>static_cast<std::size_t>(std::numeric_limits<std::streamsize>::max())) {
        throw std::runtime_error("FEMF binary array exceeds stream limit");
    }
    if (n && !f.read(static_cast<char*>(p),static_cast<std::streamsize>(n))) {
        throw std::runtime_error("Truncated FEMF binary matrix");
    }
}
void write_bytes(std::ostream& f,const void* p,std::size_t n) {
    if (n>static_cast<std::size_t>(std::numeric_limits<std::streamsize>::max())) {
        throw std::runtime_error("FEMF binary array exceeds stream limit");
    }
    if (n && !f.write(static_cast<const char*>(p),static_cast<std::streamsize>(n))) {
        throw std::runtime_error("Cannot write FEMF binary matrix");
    }
}
template<class T> void read_scalar(std::istream& f,T& x) { read_bytes(f,&x,sizeof(x)); }
template<class T> void write_scalar(std::ostream& f,T x) { write_bytes(f,&x,sizeof(x)); }
struct Header { std::uint32_t kind; std::uint64_t m,n,nnz; };
std::ifstream open(const std::string& path) {
    std::ifstream f(path,std::ios::binary);
    if (!f) { throw std::runtime_error("Cannot open matrix: "+path); }
    return f;
}
bool binary_magic(const std::string& path) {
    auto f=open(path);
    std::array<char,8> m{};
    return bool(f.read(m.data(),m.size())) && m==magic;
}
std::uint64_t byte_count(std::uint64_t m,std::uint64_t n,std::uint64_t nnz,std::uint64_t header) {
    constexpr auto imax=static_cast<std::uint64_t>(std::numeric_limits<int>::max());
    if (m>imax || n>imax || nnz>m*n ||
        nnz>(std::numeric_limits<std::uint64_t>::max()-header-8*(n+1))/12)
        throw std::runtime_error("Invalid FEMF binary dimensions");
    return header+8*(n+1)+12*nnz;
}
Header read_header(std::ifstream& f) {
    platform();
    std::array<char,8> m{};
    read_bytes(f,m.data(),m.size());
    std::uint32_t v=0;
    Header h{};
    read_scalar(f,v); read_scalar(f,h.kind);
    if (m!=magic || (v!=1 && v!=2) || (h.kind!=lower && h.kind!=full))
        throw std::runtime_error("Invalid FEMF binary magic, version or storage kind");
    if (v==2) read_scalar(f,h.m);
    read_scalar(f,h.n); read_scalar(f,h.nnz);
    if (v==1) h.m=h.n;
    if (h.kind==lower && (!h.n || h.m!=h.n || h.nnz>packed_size(h.n)))
        throw std::runtime_error("Invalid FEMF lower-triangle dimensions");
    const auto header=v==1?32:40;
    const auto expected=byte_count(h.m,h.n,h.nnz,header);
    f.seekg(0,std::ios::end);
    const auto length=f.tellg();
    if (length<0 || static_cast<std::uint64_t>(length)!=expected)
        throw std::runtime_error("FEMF binary file size does not match header");
    f.seekg(header,std::ios::beg);
    if (!f) throw std::runtime_error("Cannot seek FEMF binary payload");
    return h;
}
template<class M> int row_count(const M& a) {
    if constexpr (std::is_same_v<M,GeneralMatrix>) return a.rows();
    else return a.n;
}
template<class M> void validate(const M& a,std::uint32_t kind) {
    if (a.n<0 || row_count(a)<0 || (kind==lower && a.n==0) || a.ptr.size()!=static_cast<std::size_t>(a.n)+1 ||
        a.row.size()!=a.value.size() || a.ptr.front()!=0 ||
        a.ptr.back()!=a.row.size()) {
        throw std::runtime_error("Invalid FEMF CSC shape");
    }
    for (int c=0;c<a.n;++c) {
        const auto begin=a.ptr[c],end=a.ptr[c+1];
        if (begin>end || end>a.row.size()) {
            throw std::runtime_error("Invalid FEMF CSC pointers");
        }
        int previous=kind==lower ? c-1 : -1;
        for (auto p=begin;p<end;++p) {
            if (a.row[p]<=previous || a.row[p]>=row_count(a) || !std::isfinite(a.value[p])) {
                throw std::runtime_error("Invalid FEMF CSC row order, bounds or numerical value");
            }
            previous=a.row[p];
        }
    }
}
template<class M> M payload(std::ifstream& f,const Header& h) {
    M a;
    a.n=static_cast<int>(h.n);
    if constexpr (std::is_same_v<M,GeneralMatrix>) a.m=static_cast<int>(h.m);
    a.ptr.resize(static_cast<std::size_t>(h.n)+1);
    a.row.resize(static_cast<std::size_t>(h.nnz));
    a.value.resize(static_cast<std::size_t>(h.nnz));
    read_bytes(f,a.ptr.data(),a.ptr.size()*sizeof(std::size_t));
    read_bytes(f,a.row.data(),a.row.size()*sizeof(int));
    read_bytes(f,a.value.data(),a.value.size()*sizeof(double));
    validate(a,h.kind);
    return a;
}
template<class M> void write(const M& a,const std::string& path,std::uint32_t kind) {
    platform();
    validate(a,kind);
    const bool rectangular=row_count(a)!=a.n;
    byte_count(row_count(a),a.n,a.row.size(),rectangular?40:32);
    std::ofstream f(path,std::ios::binary|std::ios::trunc);
    if (!f) { throw std::runtime_error("Cannot create FEMF binary matrix: "+path); }
    write_bytes(f,magic.data(),magic.size());
    write_scalar(f,rectangular?std::uint32_t(2):version); write_scalar(f,kind);
    if(rectangular) write_scalar(f,static_cast<std::uint64_t>(row_count(a)));
    write_scalar(f,static_cast<std::uint64_t>(a.n));
    write_scalar(f,static_cast<std::uint64_t>(a.row.size()));
    write_bytes(f,a.ptr.data(),a.ptr.size()*sizeof(std::size_t));
    write_bytes(f,a.row.data(),a.row.size()*sizeof(int));
    write_bytes(f,a.value.data(),a.value.size()*sizeof(double));
    f.close();
    if (!f) { throw std::runtime_error("Cannot finish FEMF binary matrix: "+path); }
}
} // namespace

Matrix Matrix::read(const std::string& path) {
    return binary_magic(path) ? read_binary(path) : read_market(path);
}
Matrix Matrix::read_binary(const std::string& path) {
    auto f=open(path);
    const auto h=read_header(f);
    if (h.kind!=lower) {
        throw std::runtime_error("Symmetric solver requires lower-triangle FEMF binary storage");
    }
    return payload<Matrix>(f,h);
}
void Matrix::write_binary(const std::string& path) const { write(*this,path,lower); }

GeneralMatrix GeneralMatrix::read(const std::string& path) {
    return binary_magic(path) ? read_binary(path) : read_market(path);
}
GeneralMatrix GeneralMatrix::read_binary(const std::string& path) {
    auto f=open(path);
    const auto h=read_header(f);
    if (h.kind==lower) { return from_symmetric(payload<Matrix>(f,h)); }
    return payload<GeneralMatrix>(f,h);
}
void GeneralMatrix::write_binary(const std::string& path) const { write(*this,path,full); }
} // namespace mf
