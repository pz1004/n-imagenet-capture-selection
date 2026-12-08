// Sum squared Sobel derivatives on the 640 x 480 unsigned event-count image.
// Exclude one pixel around the boundary; keep pixel counts for all active pixels.
#include <algorithm>
#include <cstdint>
#include <vector>
#include <cstring>
namespace {
constexpr int W = 640, H = 480;
struct Raster { std::vector<int> im = std::vector<int>(W*H); };
}
extern "C" int gradient(const uint8_t* base, int stride, int xoff, int yoff,
                        int n, int64_t* result) {
    static thread_local Raster raster;
    std::fill(raster.im.begin(), raster.im.end(), 0);
    int active=0;
    for (int i=0; i<n; ++i) {
        const auto* e = base + static_cast<int64_t>(i)*stride;
        uint16_t x,y;
        std::memcpy(&x,e+xoff,sizeof(x));
        std::memcpy(&y,e+yoff,sizeof(y));
        if(x>=W||y>=H) return -1;
        active += raster.im[y*W+x]++ == 0;
    }
    int64_t ex=0,ey=0;
    for(int j=1;j<H-1;++j) {
        const int* mid=raster.im.data()+j*W;
        const int* a=mid-W; const int* b=mid+W;
        for(int i=1; i<W-1; ++i) {
            int dx=(a[i+1]-a[i-1])+2*(mid[i+1]-mid[i-1])+(b[i+1]-b[i-1]);
            int dy=(b[i-1]-a[i-1])+2*(b[i]-a[i])+(b[i+1]-a[i+1]);
            ex+=static_cast<int64_t>(dx)*dx; ey+=static_cast<int64_t>(dy)*dy;
        }
    }
    result[0]=active; result[1]=ex; result[2]=ey;
    return 0;
}