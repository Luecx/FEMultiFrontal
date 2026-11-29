#pragma once
#include <vector>
namespace mf::dense {
void full_4x8(int tile,int origin,int dim,const std::vector<int>& active,int rank,const double* left,const double* right,double* storage);
void full_4x8_u2(int tile,int origin,int dim,const std::vector<int>& active,int rank,const double* left,const double* right,double* storage);
void full_4x8_u4(int tile,int origin,int dim,const std::vector<int>& active,int rank,const double* left,const double* right,double* storage);
void full_4x8_fixed(int tile,int origin,int dim,const std::vector<int>& active,int rank,const double* left,const double* right,double* storage);
void full_8x4(int tile,int origin,int dim,const std::vector<int>& active,int rank,const double* left,const double* right,double* storage);
void full_2x16(int tile,int origin,int dim,const std::vector<int>& active,int rank,const double* left,const double* right,double* storage);
}
