// Paired bootstrap over multiplicities in the fixed first-confidence order.
// Columns per population: photographs, requests, correct with stopping, six
// weighted changes over all observations, and six changes on requested ones.
#include <algorithm>
#include <cstdint>
#include <cmath>

extern "C" void bootstrap(const uint16_t* weights, int rows, int n,
                          const int32_t* rank, const int8_t* common,
                          const int8_t* correct, const int8_t* gains, double* out) {
    for (int row=0; row<rows; ++row) {
        const auto* w=weights+row*n;
        int ncommon=0;
        for (int i=0;i<n;++i) ncommon+=w[i]*common[i];
        int remainFull=(3*n+5)/10;
        int remainCommon=(3*ncommon+5)/10;
        int sums[3][15]{};
        for (int k=0;k<n;++k) {
            int i=rank[k], count=w[i];
            if (!count) continue;
            int directed=std::min(remainFull,count);
            remainFull-=directed;
            int cc=common[i] ? count : 0;
            int dirCommon=std::min(remainCommon,cc);
            remainCommon-=dirCommon;
            const int counts[3]={count,cc,cc};
            const int dirs[3]={directed,dirCommon,common[i]?directed:0};
            for (int pop=0;pop<3;++pop) {
                if (!counts[pop]) continue;
                int* dest=sums[pop];
                dest[0]+=counts[pop];
                dest[1]+=dirs[pop];
                dest[2]+=counts[pop]*correct[i];
                for (int j=0;j<6;++j) {
                    int gain=gains[6*i+j];
                    dest[3+j]+=counts[pop]*gain;
                    dest[9+j]+=dirs[pop]*gain;
                }
            }
        }
        for (int pop=0;pop<3;++pop)
            for (int i=0;i<15;++i) out[(row*3+pop)*15+i]=sums[pop][i];
    }
}
