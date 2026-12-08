#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
// Apply the upstream 10-sigma pixel filter on a polarity-resolved 480x640 histogram.
extern "C" int histogram(const uint16_t* x, const uint16_t* y, const uint8_t* p, int n,
                         int dx, int dy, uint32_t* out) {
  constexpr int plane = 640*480, size = 2*plane;
  if (n < 1) return -1;
  std::fill_n(out, size, 0u);
  long long sum2=0;
  for (int i=0;i<n;i++) {
    int col=int(x[i])-dx, row=int(y[i])-dy;
    if(col<0 || row<0 || col>=640 || row>=480) return -2;
    auto& count=out[(row*640+col)*2+int(p[i]==0)]; sum2+=2*count+1;++count;
  }
  double mean=double(n)/size;
  double threshold=mean+10*std::sqrt(double(sum2)/size-mean*mean);
  uint32_t highest=0;
  for(int i=0;i<size;i++){if(out[i]>threshold)out[i]=0;highest=std::max(highest,out[i]);}
  return int(highest);
}
extern "C" void raster(const uint32_t* hist,const uint8_t* lut,int highest,uint8_t* out){
 for(int i=0;i<640*480;i++) out[i]=lut[hist[2*i]*(highest+1)+hist[2*i+1]];
}
