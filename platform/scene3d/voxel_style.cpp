/* Voxel styles (voxel_style.h): ported from the voxel lab, tests/voxel_styles.html, function for function
   (buildGPU, buildFills, buildStairs, blur3, buildMesh, buildViews/epx, and its cubeP and meshP shaders), so a
   preset looks here as it does there. What the lab does on the GPU is done per pixel of the card. The lab's
   world (x right, y up, z = KVX y, one voxel a unit) is kept for all of that; only the camera works in the
   card's model axes (voxel_card.cpp raster). Its light is viewLight (-0.5,0.75,0.55) in view space, the
   coloured scene lights off, AO 0 (every preset's). A card is drawn at hdPixels a map unit (fewer for a model
   too wide for cardMost) with the preset's supersampling, then each pixel snapped to the nearest PLAYPAL
   colour; Retro pixel draws one pixel a voxel, as the lab's pixelize does once zoomed in. */
#include "voxel_style.h"
#include <atomic>
#include <future>
#include <mutex>
#include <unordered_map>

namespace doom3d {
namespace {
// A preset over the lab's defaults (P.voxel after its last Object.assign), the keys its voxel view reads.
struct Style {
    const char *name;
    int surf,tight,filt;float disp,bump,amb;int stairs,sreach;float samt;int fill,hemi;float rim,ss;
    int taubin,vup,vtol;float facet;int sm,lit;float wrap;int pix;
};
const Style styles[voxelStyles]={
    {"Original"},
    // name                surf tight filt disp  bump  amb  stairs sreach samt fill hemi rim   ss   taubin vup vtol facet sm lit wrap pix
    {"Lab defaults",        3,   1,   1,  1.3f, 1,    0.6f, 3,    1,   0.1f, 0,   0,  0,    1,    3,    0,  30, 0.2f, 3, 1, 0.3f, 1},
    {"HD sculpt",           4,   1,   1,  0.8f, 1.2f, 0.5f, 2,    2,   0.4f, 1,   1,  0.3f, 1.5f, 4,    0,  30, 0.2f, 3, 1, 0.3f, 1},
    {"Pixel-art HD",        4,   1,   0,  0.8f, 1.2f, 0.5f, 2,    2,   0.4f, 1,   1,  0.3f, 1.5f, 4,    4,  30, 0.2f, 3, 1, 0.3f, 1},
    {"Deep relief",         3,   1,   1,  1.3f, 1,    0.6f, 2,    2,   0.55f,0,   0,  0,    1,    3,    0,  30, 0.2f, 3, 1, 0.3f, 1},
    {"Soft clay",           4,   2,   2,  0.6f, 0.6f, 0.55f,2,    3,   0.5f, 0,   1,  0.2f, 1,    8,    0,  30, 0.2f, 3, 1, 0.3f, 1},
    {"Crisp pixel skin",    4,   0,   0,  0.5f, 1,    0.5f, 2,    2,   0.3f, 1,   1,  0.25f,1,    3,    0,  30, 0.2f, 3, 1, 0.3f, 1},
    {"Low-poly facets",     2,   1,   1,  0.4f, 0.5f, 0.5f, 2,    2,   0.4f, 1,   1,  0.2f, 1,    2,    0,  30, 0.6f, 1, 1, 0.3f, 1},
    {"Retro pixel",         4,   0,   0,  0.5f, 1,    0.5f, 2,    2,   0.3f, 1,   1,  0,    1,    3,    0,  30, 0.2f, 3, 1, 0.3f, 10},
    {"Classic voxel cubes", 0,   1,   1,  1.3f, 1,    0.4f, 0,    1,   0.1f, 0,   0,  0,    1,    3,    0,  30, 0.2f, 3, 1, 0.3f, 1},
    {"Plain voxels",        0,   1,   1,  1.3f, 1,    0.35f,0,    1,   0.1f, 0,   0,  0,    1,    3,    0,  30, 0.2f, 3, 0, 0,    1},
};
constexpr float hdPixels=4,cardMost=480;   // pixels a map unit for the drawn styles, the widest card they make
constexpr float retroPixels=1.5f;          // pixels a voxel for the pixelated ones (the lab's one, a little finer)

V3 mix(V3 a,V3 b,float t) {return a+(b-a)*t;}
V3 times(V3 a,V3 b) {return {a.x*b.x,a.y*b.y,a.z*b.z};}
float luma(V3 c) {return dot(c,V3{0.299f,0.587f,0.114f});}
V3 tangent(V3 n) {return unit(cross(n,std::abs(n.y)<0.9f?V3{0,1,0}:V3{1,0,0}));}
V3 rgb(const byte *pal,int index) {return {pal[index*3]/255.0f,pal[index*3+1]/255.0f,pal[index*3+2]/255.0f};}

// blurLine/blur3: a box of radius r, zero past the ends, along z, then y, then x, iters times.
// Grids are the lab's: index (i*ny+j)*nz+k.
void blurLine(float *f,size_t s,size_t st,int len,int r,float *buf) {
    for(int t=0;t<len;++t)buf[t]=f[s+t*st];
    double sum=0;
    for(int t=-r;t<=r;++t)if(t>=0&&t<len)sum+=buf[t];
    double inv=1.0/(2*r+1);
    for(int t=0;t<len;++t) {f[s+t*st]=(float)(sum*inv);int a=t+r+1,b=t-r;if(a<len)sum+=buf[a];if(b>=0)sum-=buf[b];}
}
void blur3(std::vector<float> &f,int nx,int ny,int nz,int r,int iters) {
    std::vector<float> buf(std::max({nx,ny,nz})+2);
    float *p=f.data();
    for(int it=0;it<iters;++it) {
        for(int i=0;i<nx;++i)for(int j=0;j<ny;++j)blurLine(p,((size_t)i*ny+j)*nz,1,nz,r,buf.data());
        for(int i=0;i<nx;++i)for(int k=0;k<nz;++k)blurLine(p,(size_t)i*ny*nz+k,nz,ny,r,buf.data());
        for(int j=0;j<ny;++j)for(int k=0;k<nz;++k)blurLine(p,(size_t)j*nz+k,(size_t)ny*nz,nx,r,buf.data());
    }
}

// The voxels in a grid pad cells wider than they reach, tiny leaks closed (dilated), and the outside flooded
// from the corner: what buildStairs and buildMesh both start with.
struct Padded {
    int pad=0,x0=0,y0=0,z0=0,nx=0,ny=0,nz=0;size_t sx=0,sy=0,n=0;
    std::vector<uint8_t> occ,reach;std::vector<int16_t> col;
};
Padded padded(const VoxelModel &m,int pad) {
    Padded g;g.pad=pad;
    int x1=-1000000,y1=-1000000,z1=-1000000;g.x0=g.y0=g.z0=1000000;
    for(const Voxel &v:m.voxels) {
        g.x0=std::min(g.x0,(int)v.x);x1=std::max(x1,(int)v.x);g.y0=std::min(g.y0,(int)v.y);y1=std::max(y1,(int)v.y);
        g.z0=std::min(g.z0,(int)v.z);z1=std::max(z1,(int)v.z);
    }
    g.nx=x1-g.x0+1+2*pad;g.ny=y1-g.y0+1+2*pad;g.nz=z1-g.z0+1+2*pad;
    g.sx=(size_t)g.ny*g.nz;g.sy=g.nz;g.n=g.sx*g.nx;
    size_t sx=g.sx,sy=g.sy;
    g.occ.assign(g.n,0);g.col.assign(g.n,-1);
    for(const Voxel &v:m.voxels) {size_t id=(v.x-g.x0+pad)*sx+(v.y-g.y0+pad)*sy+(v.z-g.z0+pad);g.occ[id]=1;g.col[id]=v.colour;}
    std::vector<uint8_t> dil(g.occ);
    for(int i=1;i<g.nx-1;++i)for(int j=1;j<g.ny-1;++j)for(int k=1;k<g.nz-1;++k) {
        size_t id=i*sx+j*sy+k;
        if(g.occ[id]) {dil[id-sx]=1;dil[id+sx]=1;dil[id-sy]=1;dil[id+sy]=1;dil[id-1]=1;dil[id+1]=1;}
    }
    g.reach.assign(g.n,0);
    std::vector<size_t> stack;stack.reserve(g.n/4+1);
    stack.push_back(0);g.reach[0]=1;
    while(!stack.empty()) {
        size_t id=stack.back();stack.pop_back();
        int i=(int)(id/sx),j=(int)((id%sx)/sy),k=(int)(id%sy);
        auto tryq=[&](size_t q) {if(!g.reach[q]&&!dil[q]) {g.reach[q]=1;stack.push_back(q);}};
        if(i>0)tryq(id-sx);
        if(i<g.nx-1)tryq(id+sx);
        if(j>0)tryq(id-sy);
        if(j<g.ny-1)tryq(id+sy);
        if(k>0)tryq(id-1);
        if(k<g.nz-1)tryq(id+1);
    }
    return g;
}

// buildFills: the corner fill's cubes, level 1 to L, where each lies in cubes of 1/2^level a voxel. Only
// where they are counts here (the mesh takes their volume); their colours the lab draws only as cubes.
std::vector<std::vector<std::array<int,3>>> fills(const VoxelModel &m,int L) {
    int xs=m.xs,ys=m.ys,zs=m.zs;
    std::vector<int16_t> g0((size_t)xs*ys*zs,-1);
    for(const Voxel &v:m.voxels)g0[((size_t)v.x*ys+v.y)*zs+v.z]=v.colour;
    auto occ0=[&](int x,int y,int z) {return (x<0||y<0||z<0||x>=xs||y>=ys||z>=zs)?-1:g0[((size_t)x*ys+y)*zs+z];};
    int64_t mx=std::max({xs,ys,zs})+4;
    auto key=[&](int j,int x,int y,int z) {int64_t k=mx<<j,o=2<<j;return ((x+o)*k+(y+o))*k+(z+o);};
    using Level=std::unordered_map<int64_t,std::array<int,3>>;
    std::vector<Level> fs(1);
    auto has=[&](int j,int x,int y,int z) {
        for(;j>0;--j) {if(fs[j].count(key(j,x,y,z)))return true;x>>=1;y>>=1;z>>=1;}
        return occ0(x,y,z)>=0;
    };
    static const int pairs[12][4]={{0,-1,1,-1},{0,-1,1,1},{0,1,1,-1},{0,1,1,1},{0,-1,2,-1},{0,-1,2,1},{0,1,2,-1},{0,1,2,1},
                                   {1,-1,2,-1},{1,-1,2,1},{1,1,2,-1},{1,1,2,1}};
    for(int j=0;j<L;++j) {
        Level cand;
        if(j==0) {
            for(const Voxel &v:m.voxels)for(int a=0;a<3;++a)for(int sg:{-1,1}) {
                std::array<int,3> c{v.x,v.y,v.z};c[a]+=sg;
                if(occ0(c[0],c[1],c[2])<0)cand[key(0,c[0],c[1],c[2])]=c;
            }
        } else for(auto &entry:fs[j])for(int dx=-1;dx<=1;++dx)for(int dy=-1;dy<=1;++dy)for(int dz=-1;dz<=1;++dz) {
            const std::array<int,3> &f=entry.second;
            std::array<int,3> c{f[0]+dx,f[1]+dy,f[2]+dz};
            int64_t k=key(j,c[0],c[1],c[2]);
            if(!cand.count(k)&&!has(j,c[0],c[1],c[2]))cand[k]=c;
        }
        Level out;
        for(auto &entry:cand)for(const int *p:pairs) {
            const std::array<int,3> &e=entry.second;
            int a=p[0],sa=p[1],b=p[2],sb=p[3];
            std::array<int,3> pa=e,pb=e;pa[a]+=sa;pb[b]+=sb;
            std::array<int,3> pd=pa;pd[b]+=sb;
            if(!has(j,pa[0],pa[1],pa[2])||!has(j,pb[0],pb[1],pb[2])||!has(j,pd[0],pd[1],pd[2]))continue;
            int cx=3-a-b;
            for(int t=0;t<2;++t) {
                std::array<int,3> ch{e[0]*2,e[1]*2,e[2]*2};ch[a]+=sa>0?1:0;ch[b]+=sb>0?1:0;ch[cx]+=t;
                out[key(j+1,ch[0],ch[1],ch[2])]=ch;
            }
        }
        fs.push_back(std::move(out));
    }
    std::vector<std::vector<std::array<int,3>>> levels;
    for(int j=1;j<=L;++j) {levels.emplace_back();for(auto &entry:fs[j])levels.back().push_back(entry.second);}
    return levels;
}

// buildStairs: sub-cubes (1/2 to 1/2^L a voxel) wherever the solid, blurred by reach R, lies over the voxel
// steps; amount A lowers the surface they fill to. Each is X, Y, Z (its middle, in voxels) and its level.
std::vector<float> stairs(const VoxelModel &m,int L,int R,float A) {
    Padded g=padded(m,R+3);
    int nx=g.nx,ny=g.ny,nz=g.nz,pad=g.pad;size_t sx=g.sx,sy=g.sy;
    const std::vector<uint8_t> &reach=g.reach;
    std::vector<uint8_t> sol(g.n,0);
    for(int i=1;i<nx-1;++i)for(int j=1;j<ny-1;++j)for(int k=1;k<nz-1;++k) {
        size_t id=i*sx+j*sy+k;
        if(g.occ[id]||(!reach[id]&&!reach[id-sx]&&!reach[id+sx]&&!reach[id-sy]&&!reach[id+sy]&&!reach[id-1]&&!reach[id+1]))sol[id]=1;
    }
    std::vector<float> f(sol.begin(),sol.end());
    blur3(f,nx,ny,nz,R,2);
    double iso=0.505-0.1*A;
    auto smp=[&](double px,double py,double pz)->double {
        double qx=px-0.5,qy=py-0.5,qz=pz-0.5,fx=std::floor(qx),fy=std::floor(qy),fz=std::floor(qz),tx=qx-fx,ty=qy-fy,tz=qz-fz;
        if(fx<0||fy<0||fz<0||fx>=nx-1||fy>=ny-1||fz>=nz-1)return 0;
        size_t b=(size_t)fx*sx+(size_t)fy*sy+(size_t)fz;
        double c00=f[b]*(1-tz)+f[b+1]*tz,c01=f[b+sy]*(1-tz)+f[b+sy+1]*tz,c10=f[b+sx]*(1-tz)+f[b+sx+1]*tz,c11=f[b+sx+sy]*(1-tz)+f[b+sx+sy+1]*tz;
        return (c00*(1-ty)+c01*ty)*(1-tx)+(c10*(1-ty)+c11*ty)*tx;
    };
    std::vector<float> cpu;
    auto emit=[&](double cx,double cy,double cz,int l) {
        cpu.push_back((float)(cx-pad+g.x0));cpu.push_back((float)(cy-pad+g.y0));cpu.push_back((float)(cz-pad+g.z0));cpu.push_back((float)l);
    };
    auto rec=[&](auto &self,double x,double y,double z,double sz,int l)->void {
        double c=smp(x+sz/2,y+sz/2,z+sz/2);
        bool inAll=c>iso,outAll=c<=iso;
        for(int q=0;q<8;++q) {
            double v=smp(x+(q&1)*sz,y+((q>>1)&1)*sz,z+((q>>2)&1)*sz);
            if(v>iso)outAll=false;else inAll=false;
        }
        if(inAll) {emit(x+sz/2,y+sz/2,z+sz/2,l);return;}
        if(outAll&&l>1)return;
        if(l==L) {if(c>iso)emit(x+sz/2,y+sz/2,z+sz/2,l);return;}
        double h=sz/2;
        for(int q=0;q<8;++q)self(self,x+(q&1)*h,y+((q>>1)&1)*h,z+((q>>2)&1)*h,h,l+1);
    };
    for(int i=1;i<nx-1;++i)for(int j=1;j<ny-1;++j)for(int k=1;k<nz-1;++k) {
        size_t id=i*sx+j*sy+k;
        if(sol[id])continue;
        bool near=false;
        for(int dx=-1;dx<=1&&!near;++dx)for(int dy=-1;dy<=1&&!near;++dy)for(int dz=-1;dz<=1;++dz)
            if(sol[id+dx*(long)sx+dy*(long)sy+dz]) {near=true;break;}
        if(!near)continue;
        for(int q=0;q<8;++q)rec(rec,i+(q&1)*0.5,j+((q>>1)&1)*0.5,k+((q>>2)&1)*0.5,0.5,1);
    }
    return cpu;
}

// buildMesh's mesh, in the lab's world: corners, their smooth normals (aN2) and colours, three corners a
// triangle, and with flat each triangle's own normal (aN), turned outward.
struct Quality { int fill,stairs,sreach;float samt;int taubin; };
struct Mesh { std::vector<V3> pos,smooth,colour;std::vector<int> index;std::vector<V3> face; };
Mesh buildMesh(const VoxelModel &m,int it,bool flatOn,int hullR,const Quality *Q,const byte *pal) {
    int flat=flatOn?(hullR?3:1):0;
    Padded g=padded(m,7);
    int nx=g.nx,ny=g.ny,nz=g.nz,pad=g.pad,x0=g.x0,y0=g.y0,z0=g.z0;size_t sx=g.sx,sy=g.sy,N=g.n;
    const std::vector<uint8_t> &reach=g.reach;
    // solid grid: smooth mode keeps the closing bloat; chamfer mode erodes it back so the original shape is kept
    std::vector<uint8_t> sol(N,0);
    if(flat) {
        for(int i=1;i<nx-1;++i)for(int j=1;j<ny-1;++j)for(int k=1;k<nz-1;++k) {
            size_t id=i*sx+j*sy+k;
            if(!reach[id]&&!reach[id-sx]&&!reach[id+sx]&&!reach[id-sy]&&!reach[id+sy]&&!reach[id-1]&&!reach[id+1])sol[id]=1;
        }
        for(size_t i=0;i<N;++i)if(g.occ[i])sol[i]=1;
    } else for(size_t i=0;i<N;++i)sol[i]=reach[i]?0:1;
    // fill cubes (corner and stairs): a fraction of each cell, so the surface moves into the filled corners and steps
    std::vector<float> fr(N,0);
    if(Q) {
        auto addV=[&](double X,double Y,double Z,double v) {
            long i=(long)std::floor(X-x0+pad),j=(long)std::floor(Y-y0+pad),k=(long)std::floor(Z-z0+pad);
            if(i<0||j<0||k<0||i>=nx||j>=ny||k>=nz)return;
            fr[i*sx+j*sy+k]+=(float)v;
        };
        if(Q->fill) {
            auto levels=fills(m,Q->fill);
            for(int j=1;j<=Q->fill;++j) {
                double h=1.0/(1<<j),v=h*h*h;
                for(auto &e:levels[j-1])addV((e[0]+0.5)*h,(e[1]+0.5)*h,(e[2]+0.5)*h,v);
            }
        }
        if(Q->stairs) {
            std::vector<float> c=stairs(m,Q->stairs,Q->sreach,Q->samt);
            for(size_t q=0;q<c.size();q+=4) {double h=1.0/(1<<(int)c[q+3]);addV(c[q],c[q+1],c[q+2],h*h*h);}
        }
    }
    std::vector<float> base(N);
    for(size_t i=0;i<N;++i)base[i]=sol[i]?1.0f:std::min(1.0f,fr[i]);
    std::vector<float> f(base),f3s;
    blur3(f,nx,ny,nz,1,it);
    const std::vector<float> *f3=&f;
    if(flat) {f3s=base;blur3(f3s,nx,ny,nz,1,3);f3=&f3s;}
    if(flat==3) {   // hull = voxels united with the stairs-fill field (same reach)
        std::vector<float> fb(base);
        blur3(fb,nx,ny,nz,hullR,2);
        for(size_t i=0;i<N;++i)if(fb[i]>f[i])f[i]=fb[i];
        f3s=std::move(fb);f3=&f3s;
    }
    double iso=it==0?0.5:0.45;
    // surface nets
    std::vector<int> vid(N,-1);
    std::vector<double> vp;
    static const int CO[8][3]={{0,0,0},{1,0,0},{0,1,0},{1,1,0},{0,0,1},{1,0,1},{0,1,1},{1,1,1}};
    static const int ED[12][2]={{0,1},{2,3},{4,5},{6,7},{0,2},{1,3},{4,6},{5,7},{0,4},{1,5},{2,6},{3,7}};
    float v[8];
    for(int i=0;i<nx-1;++i)for(int j=0;j<ny-1;++j)for(int k=0;k<nz-1;++k) {
        size_t b=i*sx+j*sy+k;int mask=0;
        v[0]=(float)(f[b]-iso);v[1]=(float)(f[b+sx]-iso);v[2]=(float)(f[b+sy]-iso);v[3]=(float)(f[b+sx+sy]-iso);
        v[4]=(float)(f[b+1]-iso);v[5]=(float)(f[b+sx+1]-iso);v[6]=(float)(f[b+sy+1]-iso);v[7]=(float)(f[b+sx+sy+1]-iso);
        for(int c=0;c<8;++c)if(v[c]>0)mask|=1<<c;
        if(mask==0||mask==255)continue;
        double ax=0,ay=0,az=0;int cnt=0;
        for(const int *e:ED) {
            int a=e[0],bb=e[1];
            if((v[a]>0)!=(v[bb]>0)) {
                double t=(double)v[a]/((double)v[a]-v[bb]);
                ax+=CO[a][0]+t*(CO[bb][0]-CO[a][0]);ay+=CO[a][1]+t*(CO[bb][1]-CO[a][1]);az+=CO[a][2]+t*(CO[bb][2]-CO[a][2]);++cnt;
            }
        }
        vid[b]=(int)(vp.size()/3);vp.push_back(i+ax/cnt);vp.push_back(j+ay/cnt);vp.push_back(k+az/cnt);
    }
    std::vector<int> idx;
    auto quad=[&](int a,int b,int c,int d,bool flip) {
        if(a<0||b<0||c<0||d<0)return;
        if(flip)idx.insert(idx.end(),{a,c,b,a,d,c});else idx.insert(idx.end(),{a,b,c,a,c,d});
    };
    for(int i=1;i<nx-1;++i)for(int j=1;j<ny-1;++j)for(int k=1;k<nz-1;++k) {
        size_t b=i*sx+j*sy+k;bool in0=f[b]>iso;
        if((f[b+sx]>iso)!=in0)quad(vid[b-sy-1],vid[b-1],vid[b],vid[b-sy],in0);
        if((f[b+sy]>iso)!=in0)quad(vid[b-sx-1],vid[b-sx],vid[b],vid[b-1],in0);
        if((f[b+1]>iso)!=in0)quad(vid[b-sx-sy],vid[b-sy],vid[b],vid[b-sx],in0);
    }
    // Taubin smoothing (lambda/mu): removes leftover stair steps on the hull without shrinking it
    int TS=Q?Q->taubin:0;
    size_t nv=vp.size()/3;
    if(TS>0) {
        std::vector<int> deg(nv+1,0),adjS(nv+1,0);
        for(size_t t=0;t<idx.size();t+=3) {deg[idx[t]]+=2;deg[idx[t+1]]+=2;deg[idx[t+2]]+=2;}
        for(size_t q=0;q<nv;++q)adjS[q+1]=adjS[q]+deg[q];
        std::vector<int> adj(adjS[nv]),fillp(adjS.begin(),adjS.end()-1);
        for(size_t t=0;t<idx.size();t+=3) {
            int a=idx[t],b=idx[t+1],c=idx[t+2];
            adj[fillp[a]++]=b;adj[fillp[a]++]=c;adj[fillp[b]++]=a;adj[fillp[b]++]=c;adj[fillp[c]++]=a;adj[fillp[c]++]=b;
        }
        std::vector<double> tmp(vp.size());
        auto pass=[&](double fac) {
            for(size_t q=0;q<nv;++q) {
                int s0=adjS[q],e=adjS[q+1];
                if(e==s0) {tmp[q*3]=vp[q*3];tmp[q*3+1]=vp[q*3+1];tmp[q*3+2]=vp[q*3+2];continue;}
                double ax=0,ay=0,az=0;
                for(int r=s0;r<e;++r) {size_t u=(size_t)adj[r]*3;ax+=vp[u];ay+=vp[u+1];az+=vp[u+2];}
                int n=e-s0;
                tmp[q*3]=vp[q*3]+fac*(ax/n-vp[q*3]);tmp[q*3+1]=vp[q*3+1]+fac*(ay/n-vp[q*3+1]);tmp[q*3+2]=vp[q*3+2]+fac*(az/n-vp[q*3+2]);
            }
            vp=tmp;
        };
        for(int r=0;r<TS;++r) {pass(0.5);pass(-0.53);}
    }
    // vertex attributes
    Mesh out;
    out.pos.resize(nv);out.smooth.resize(nv);out.colour.resize(nv);
    auto F=[&](int i,int j,int k)->double {return (*f3)[i*sx+j*sy+k];};
    for(size_t q=0;q<nv;++q) {
        double px=vp[q*3],py=vp[q*3+1],pz=vp[q*3+2];
        double fx=std::floor(px),fy=std::floor(py),fz=std::floor(pz),tx=px-fx,ty=py-fy,tz=pz-fz;
        double gx=0,gy=0,gz=0;
        for(int c=0;c<8;++c) {
            int dx=c&1,dy=(c>>1)&1,dz=(c>>2)&1;
            double w=(dx?tx:1-tx)*(dy?ty:1-ty)*(dz?tz:1-tz);
            int ci=(int)fx+dx,cj=(int)fy+dy,ck=(int)fz+dz;
            if(ci>0&&cj>0&&ck>0&&ci<nx-1&&cj<ny-1&&ck<nz-1) {
                gx+=(F(ci-1,cj,ck)-F(ci+1,cj,ck))*w;gy+=(F(ci,cj-1,ck)-F(ci,cj+1,ck))*w;gz+=(F(ci,cj,ck-1)-F(ci,cj,ck+1))*w;
            }
        }
        double gl=std::sqrt(gx*gx+gy*gy+gz*gz);
        if(gl==0)gl=1;
        gx/=gl;gy/=gl;gz/=gl;
        // nearest original voxel colour
        long ci=std::lround(px),cj=std::lround(py),ck=std::lround(pz);
        double sr=0,sg=0,sb=0,sw=0;
        for(int dx=-3;dx<=3;++dx)for(int dy=-3;dy<=3;++dy)for(int dz=-3;dz<=3;++dz) {
            long a=ci+dx,b=cj+dy,c=ck+dz;
            if(a<0||b<0||c<0||a>=nx||b>=ny||c>=nz)continue;
            int cc=g.col[a*sx+b*sy+c];
            if(cc<0)continue;
            double d=(a-px)*(a-px)+(b-py)*(b-py)+(c-pz)*(c-pz),w=std::exp(-d*0.5);
            sr+=pal[cc*3]*w;sg+=pal[cc*3+1]*w;sb+=pal[cc*3+2]*w;sw+=w;
        }
        if(sw<1e-6) {sr=sg=sb=128;sw=1;}
        double X=px+x0-pad,Y=py+y0-pad,Z=pz+z0-pad;   // kvx coords
        out.pos[q]={(float)(X+0.5-m.px),(float)(m.pz-(Z+0.5)),(float)(Y+0.5-m.py)};
        out.smooth[q]={(float)gx,(float)-gz,(float)gy};
        out.colour[q]={(float)(sr/sw/255),(float)(sg/sw/255),(float)(sb/sw/255)};
    }
    out.index=std::move(idx);
    if(flat) {   // one flat normal a triangle: planar facets between the voxel edges
        auto TF=[&](double px,double py,double pz)->double {
            double fx=std::floor(px),fy=std::floor(py),fz=std::floor(pz);
            if(fx<0||fy<0||fz<0||fx>=nx-1||fy>=ny-1||fz>=nz-1)return 0;
            double tx=px-fx,ty=py-fy,tz=pz-fz;size_t b=(size_t)fx*sx+(size_t)fy*sy+(size_t)fz;
            double c00=f[b]*(1-tz)+f[b+1]*tz,c01=f[b+sy]*(1-tz)+f[b+sy+1]*tz,c10=f[b+sx]*(1-tz)+f[b+sx+1]*tz,c11=f[b+sx+sy]*(1-tz)+f[b+sx+sy+1]*tz;
            return (c00*(1-ty)+c01*ty)*(1-tx)+(c10*(1-ty)+c11*ty)*tx;
        };
        size_t tris=out.index.size()/3;
        out.face.resize(tris);
        for(size_t t=0;t<tris;++t) {
            size_t a=out.index[t*3],b=out.index[t*3+1],c=out.index[t*3+2];
            double ax=vp[a*3],ay=vp[a*3+1],az=vp[a*3+2];
            double e1[3]={vp[b*3]-ax,vp[b*3+1]-ay,vp[b*3+2]-az},e2[3]={vp[c*3]-ax,vp[c*3+1]-ay,vp[c*3+2]-az};
            double nx_=e1[1]*e2[2]-e1[2]*e2[1],ny_=e1[2]*e2[0]-e1[0]*e2[2],nz_=e1[0]*e2[1]-e1[1]*e2[0];
            double l=std::sqrt(nx_*nx_+ny_*ny_+nz_*nz_);
            if(l<1e-9) {nx_=0;ny_=1;nz_=0;} else {nx_/=l;ny_/=l;nz_/=l;}
            double mx=(ax+vp[b*3]+vp[c*3])/3,my=(ay+vp[b*3+1]+vp[c*3+1])/3,mz=(az+vp[b*3+2]+vp[c*3+2])/3;
            if(TF(mx+nx_*0.6,my+ny_*0.6,mz+nz_*0.6)>TF(mx-nx_*0.6,my-ny_*0.6,mz-nz_*0.6)) {nx_=-nx_;ny_=-ny_;nz_=-nz_;}   // to lower density (outside)
            out.face[t]={(float)nx_,(float)-nz_,(float)ny_};
        }
    }
    return out;
}

// One model's data for one style: the lab's voxel texture, and the cubes' normals, or the mesh as its vertex
// shader leaves it, and the EPX views.
struct Data {
    int xs=0,ys=0,zs=0;float px=0,py=0,pz=0;
    std::vector<uint8_t> tex;               // voxTex: RGBA a voxel, (z*ys+y)*xs+x
    std::vector<V3> cubeN;                  // cubes: each voxel's smoothed normal (buildGPU)
    std::vector<V3> pos,lift,colour;        // mesh corners: displaced, as built (vP), colour (vCol)
    std::vector<int> index;std::vector<V3> cornerN;   // three corners a triangle and vN at each
    int F=0,LW=0,LH=0;std::vector<uint8_t> views;     // EPX views: 6 layers LW x LH, RGBA, alpha depth+1
    size_t bytes() const {
        return tex.size()+views.size()+sizeof(V3)*(cubeN.size()+pos.size()+lift.size()+colour.size()+cornerN.size())+sizeof(int)*index.size();
    }
};
const uint8_t *texel(const Data &d,int x,int y,int z) {return &d.tex[(((size_t)z*d.ys+y)*d.xs+x)*4];}

// the colour of the voxel just under the hull surface (nearest lookup: crisp voxel pixels); at, where it was found
bool hit(const Data &d,V3 p,V3 n,int steps,V3 &c,V3 *at=nullptr) {
    c={};
    for(int i=0;i<8&&i<steps;++i) {
        V3 w=p-n*(0.25f+i*0.3f),k{w.x+d.px,w.z+d.py,d.pz-w.y};
        if(k.x<0||k.y<0||k.z<0||k.x>=d.xs||k.y>=d.ys||k.z>=d.zs)continue;
        const uint8_t *t=texel(d,(int)k.x,(int)k.y,(int)k.z);
        if(t[3]>127) {c={t[0]/255.0f,t[1]/255.0f,t[2]/255.0f};if(at)*at=k;return true;}
    }
    return false;
}
float lumAt(const Data &d,V3 p,V3 n) {V3 c;return hit(d,p,n,8,c)?luma(c):1;}
// texture upscaling kernels (1 Catmull-Rom spline, 2 cubic B-spline, 3 Lanczos-2)
float kern(int filt,float x) {
    x=std::abs(x);
    if(filt==1)return x<1?1.5f*x*x*x-2.5f*x*x+1:(x<2?-0.5f*x*x*x+2.5f*x*x-4*x+2:0);
    if(filt==2)return x<1?(4-6*x*x+3*x*x*x)/6:(x<2?(2-x)*(2-x)*(2-x)/6:0);
    if(x<1e-4f)return 1;
    if(x>=2)return 0;
    float p=3.14159265f*x;
    return 2*std::sin(p)*std::sin(p*0.5f)/(p*p);
}
// 4x4x4 filtered voxel colour around k; empty voxels get no weight. x below 0: none.
V3 filt(const Data &d,int filt,V3 k) {
    float q[3]={k.x-0.5f,k.y-0.5f,k.z-0.5f},b[3],f[3];
    for(int a=0;a<3;++a) {b[a]=std::floor(q[a]);f[a]=q[a]-b[a];}
    V3 acc{};float ws=0;
    for(int i=-1;i<=2;++i) {
        float wx=kern(filt,f[0]-i);
        for(int j=-1;j<=2;++j) {
            float wy=wx*kern(filt,f[1]-j);
            for(int l=-1;l<=2;++l) {
                int cx=(int)b[0]+i,cy=(int)b[1]+j,cz=(int)b[2]+l;
                if(cx<0||cy<0||cz<0||cx>=d.xs||cy>=d.ys||cz>=d.zs)continue;
                const uint8_t *t=texel(d,cx,cy,cz);
                float w=wy*kern(filt,f[2]-l)*(t[3]/255.0f);
                acc=acc+V3{t[0]/255.0f,t[1]/255.0f,t[2]/255.0f}*w;ws+=w;
            }
        }
    }
    if(ws<=0.05f)return {-1,-1,-1};
    acc=acc*(1/ws);
    return {std::clamp(acc.x,0.0f,1.0f),std::clamp(acc.y,0.0f,1.0f),std::clamp(acc.z,0.0f,1.0f)};
}
V3 viewsCol(const Data &d,V3 vP,V3 n) {
    float k[3]={vP.x+d.px,vP.z+d.py,d.pz-vP.y};
    V3 nn=unit(V3{n.x,n.z,-n.y});
    float nk[3]={nn.x,nn.y,nn.z},dim[3]={(float)d.xs,(float)d.ys,(float)d.zs};
    V3 acc{};float ws=0;
    for(int i=0;i<6;++i) {
        int a=i/2;float sg=i%2==0?1:-1,w=sg*nk[a];
        if(w<0.08f)continue;
        w=std::pow(w,6.0f);
        int u=a==0?1:0,v=a==2?1:2;
        float ux=k[u]*d.F,vy=k[v]*d.F;
        if(ux<0||vy<0||ux>=dim[u]*d.F||vy>=dim[v]*d.F)continue;
        const uint8_t *t=&d.views[(((size_t)i*d.LH+(int)vy)*d.LW+(int)ux)*4];
        if(!t[3])continue;
        float dep=t[3]-1.0f;
        if(std::abs(k[a]-(dep+0.5f))>1.7f)continue;   // that view sees another surface here (occluded)
        acc=acc+V3{t[0]/255.0f,t[1]/255.0f,t[2]/255.0f}*w;ws+=w;
    }
    return ws>0?acc*(1/ws):V3{-1,-1,-1};
}
V3 voxCol(const Data &d,const Style &st,V3 vP,V3 n,V3 vCol) {
    if(d.F) {V3 vc=viewsCol(d,vP,n);if(vc.x>=0)return vc;}
    V3 c,at;
    if(hit(d,vP,n,1,c,&at)) {   // hull lies directly on a voxel: crisp voxel pixel
        if(st.filt) {V3 fc=filt(d,st.filt,at);if(fc.x>=0)return fc;}
        return c;
    }
    // hull spans a fill (corner/stairs): blend the voxels it connects
    V3 t1=tangent(n),t2=cross(n,t1),acc{};float ws=0;
    for(int s=0;s<5;++s) {
        V3 o=s==0?V3{}:(s==1?t1:(s==2?t1*-1:(s==3?t2:t2*-1)))*0.7f;
        if(hit(d,vP+o,n,8,c)) {float w=s==0?2:1;acc=acc+c*w;ws+=w;}
    }
    return ws>0?acc*(1/ws):vCol;
}
// meshP's fragment shader (realistic style, no outline, no shadow, no scene lights)
V3 shade(const Data &d,const Style &st,V3 vP,V3 vN,V3 vCol,V3 light,V3 eye) {
    V3 n=unit(vN),C=voxCol(d,st,vP,n,vCol);
    if(st.bump>0) {   // per-pixel bump: brightness = height
        V3 t1=tangent(n),t2=cross(n,t1),c;float L[4];
        for(int s=0;s<4;++s) {
            V3 o=(s==0?t1:(s==1?t1*-1:(s==2?t2:t2*-1)))*0.5f;
            L[s]=hit(d,vP+o,n,8,c)?luma(c):luma(C);
        }
        n=unit(n-(t1*(L[0]-L[1])+t2*(L[2]-L[3]))*st.bump);
    }
    float dl=std::clamp((dot(n,light)+0.2f)/1.2f,0.0f,1.0f),up=n.y*0.5f+0.5f;
    // studio light: sky/ground hemisphere ambient and a warm key light
    V3 amb=st.hemi?mix(V3{0.50f,0.46f,0.44f},V3{1.0f,1.0f,1.06f},up)*st.amb:V3{st.amb,st.amb,st.amb};
    V3 key=st.hemi?V3{1.0f,0.96f,0.90f}:V3{1,1,1};
    V3 sh=amb+key*((1-st.amb)*dl)+V3{1,1,1}*(0.10f*up);
    V3 c=times(C,sh);
    if(st.rim>0)c=c+V3{0.85f,0.92f,1.0f}*(st.rim*std::pow(1-std::max(dot(n,eye),0.0f),3.0f)*0.6f);   // rim light: edges catch light
    return c;
}

// 6 axis views (1 pixel a voxel, alpha = depth+1) upscaled with EPX / Scale2x pixel-art scaling
std::vector<uint8_t> epx(const std::vector<uint8_t> &src,int w,int h,int tol) {
    std::vector<uint8_t> out((size_t)w*h*16,0);
    int W2=w*2;
    auto px=[&](int x,int y)->long {return (x<0||y<0||x>=w||y>=h)?-1:((long)y*w+x)*4;};
    auto eq=[&](long a,long b) {
        if(a<0||b<0)return a==b;
        bool ea=src[a+3]==0,eb=src[b+3]==0;
        if(ea||eb)return ea==eb;
        return std::abs(src[a]-src[b])+std::abs(src[a+1]-src[b+1])+std::abs(src[a+2]-src[b+2])<=tol;
    };
    auto put=[&](int x,int y,long s) {if(s<0)return;size_t o=((size_t)y*W2+x)*4;for(int c=0;c<4;++c)out[o+c]=src[s+c];};
    for(int y=0;y<h;++y)for(int x=0;x<w;++x) {
        long P=px(x,y),A=px(x,y-1),B=px(x+1,y),C=px(x-1,y),D=px(x,y+1);
        put(2*x,2*y,(eq(C,A)&&!eq(C,D)&&!eq(A,B)&&A>=0)?A:P);
        put(2*x+1,2*y,(eq(A,B)&&!eq(A,C)&&!eq(B,D)&&B>=0)?B:P);
        put(2*x,2*y+1,(eq(D,C)&&!eq(D,B)&&!eq(C,A)&&C>=0)?C:P);
        put(2*x+1,2*y+1,(eq(B,D)&&!eq(B,A)&&!eq(D,C)&&D>=0)?D:P);
    }
    return out;
}
void buildViews(Data &d,const VoxelModel &m,int F,int tol,const byte *pal) {
    static const int VAX[6][2]={{1,2},{1,2},{0,2},{0,2},{0,1},{0,1}};
    int D[3]={m.xs,m.ys,m.zs},Lw=0,Lh=0;
    for(int i=0;i<6;++i) {Lw=std::max(Lw,D[VAX[i][0]]);Lh=std::max(Lh,D[VAX[i][1]]);}
    while(F>1&&(Lw*F>2048||Lh*F>2048||(double)Lw*Lh*F*F*24>34e6))F/=2;   // the lab keeps the texture array small
    std::vector<int16_t> g0((size_t)m.xs*m.ys*m.zs,-1);
    for(const Voxel &v:m.voxels)g0[((size_t)v.x*m.ys+v.y)*m.zs+v.z]=v.colour;
    int LW=Lw*F,LH=Lh*F;
    d.views.assign((size_t)LW*LH*6*4,0);
    for(int i=0;i<6;++i) {
        int a=i>>1,sg=(i&1)?-1:1,u=VAX[i][0],v=VAX[i][1],w=D[u],h=D[v];
        std::vector<uint8_t> img((size_t)w*h*4,0);
        for(int pv=0;pv<h;++pv)for(int pu=0;pu<w;++pu) {
            int c[3]={0,0,0};c[u]=pu;c[v]=pv;
            for(int t=0;t<D[a];++t) {
                c[a]=sg>0?D[a]-1-t:t;
                int ci=g0[((size_t)c[0]*m.ys+c[1])*m.zs+c[2]];
                if(ci>=0) {size_t o=((size_t)pv*w+pu)*4;img[o]=pal[ci*3];img[o+1]=pal[ci*3+1];img[o+2]=pal[ci*3+2];img[o+3]=(uint8_t)(c[a]+1);break;}
            }
        }
        int cw=w,ch=h;
        for(int f=1;f<F;f*=2) {img=epx(img,cw,ch,tol);cw*=2;ch*=2;}
        for(int y=0;y<ch;++y)std::copy(img.begin()+(size_t)y*cw*4,img.begin()+(size_t)(y+1)*cw*4,d.views.begin()+((size_t)i*LH+y)*LW*4);
    }
    d.F=F;d.LW=LW;d.LH=LH;
}

std::shared_ptr<const Data> build(const VoxelModel &m,const Style &st,const byte *pal) {
    auto d=std::make_shared<Data>();
    d->xs=m.xs;d->ys=m.ys;d->zs=m.zs;d->px=m.px;d->py=m.py;d->pz=m.pz;
    d->tex.assign((size_t)m.xs*m.ys*m.zs*4,0);
    for(const Voxel &v:m.voxels) {
        size_t o=(((size_t)v.z*m.ys+v.y)*m.xs+v.x)*4;
        d->tex[o]=pal[v.colour*3];d->tex[o+1]=pal[v.colour*3+1];d->tex[o+2]=pal[v.colour*3+2];d->tex[o+3]=255;
    }
    if(!st.surf) {   // buildGPU's normals: away from the occupied neighbours, Gaussian weighted
        static const auto GW=[] {std::array<float,343> a{};for(int x=-3;x<=3;++x)for(int y=-3;y<=3;++y)for(int z=-3;z<=3;++z)a[(x+3)*49+(y+3)*7+z+3]=std::exp(-(x*x+y*y+z*z)/5.0f);return a;}();
        auto occ=[&](int x,int y,int z) {return !(x<0||y<0||z<0||x>=m.xs||y>=m.ys||z>=m.zs)&&d->tex[(((size_t)z*m.ys+y)*m.xs+x)*4+3];};
        d->cubeN.resize(m.voxels.size());
        for(size_t i=0;i<m.voxels.size();++i) {
            int x=m.voxels[i].x,y=m.voxels[i].y,z=m.voxels[i].z;
            float nx=0,ny=0,nz=0;
            for(int dx=-3;dx<=3;++dx)for(int dy=-3;dy<=3;++dy)for(int dz=-3;dz<=3;++dz) {
                if(!dx&&!dy&&!dz)continue;
                if(occ(x+dx,y+dy,z+dz)) {float w=GW[(dx+3)*49+(dy+3)*7+dz+3];nx-=dx*w;ny-=dy*w;nz-=dz*w;}
            }
            float l=std::sqrt(nx*nx+ny*ny+nz*nz);
            if(l<1e-3f) {
                nx=(float)((occ(x+1,y,z)?0:1)-(occ(x-1,y,z)?0:1));ny=(float)((occ(x,y+1,z)?0:1)-(occ(x,y-1,z)?0:1));nz=(float)((occ(x,y,z+1)?0:1)-(occ(x,y,z-1)?0:1));
                l=std::sqrt(nx*nx+ny*ny+nz*nz);
            }
            d->cubeN[i]=l<1e-3f?V3{0,1,0}:V3{nx/l,-nz/l,ny/l};
        }
        return d;
    }
    Quality q{st.fill,st.stairs,st.sreach,st.samt,st.taubin};
    Mesh mesh=st.surf==4?buildMesh(m,st.tight,true,0,&q,pal)
                        :buildMesh(m,st.surf==3?0:st.sm,st.surf>=2,st.surf==3?st.sreach:0,st.surf>=2?&q:nullptr,pal);
    // meshP's vertex shader: the height map (dark voxel pixels push the hull inward), and vN
    d->lift=mesh.pos;d->colour=mesh.colour;d->pos=mesh.pos;
    if(st.disp>0)for(size_t q=0;q<mesh.pos.size();++q) {
        V3 p=mesh.pos[q],nn=unit(mesh.smooth[q]),t1=tangent(nn),t2=cross(nn,t1);
        float L=lumAt(*d,p,nn)*2,W=2;
        for(int s=0;s<8;++s) {float a=s*0.785398f;L+=lumAt(*d,p+(t1*std::cos(a)+t2*std::sin(a))*1.1f,nn);W+=1;}
        d->pos[q]=p-nn*((1-L/W)*st.disp);
    }
    float facet=st.surf==4?0:st.facet;
    d->index=std::move(mesh.index);
    d->cornerN.resize(d->index.size());
    for(size_t c=0;c<d->index.size();++c) {
        int v=d->index[c];
        V3 aN=mesh.face.empty()?mesh.smooth[v]:mesh.face[c/3];
        d->cornerN[c]=unit(mix(mesh.smooth[v],aN,facet));
    }
    if(st.vup>0)buildViews(*d,m,st.vup,st.vtol,pal);
    return d;
}

// Each model's data for the style in use, built once by whoever needs it first (the others wait for it);
// the least used go when all of it passes dataBytesMost, so a level's models (every frame of every monster in
// it) stay built rather than pushing each other out as they animate. Never freed: the card workers may be
// drawing at exit.
struct Entry { std::shared_future<std::shared_ptr<const Data>> data;uint64_t used=0;size_t bytes=0; };
std::mutex &dataLock=*new std::mutex;
auto &dataCache=*new std::map<std::pair<const VoxelModel*,int>,Entry>;
uint64_t dataTick=0;
size_t dataBytes=0;
constexpr size_t dataBytesMost=size_t(1)<<30;   // some 2-3 MB a model

// With dataLock held: the least used (built) ones go until there is room, keep's own aside.
void makeRoom(const std::pair<const VoxelModel*,int> &keep) {
    while(dataBytes>dataBytesMost) {
        auto oldest=dataCache.end();
        for(auto at=dataCache.begin();at!=dataCache.end();++at)
            if(at->first!=keep&&at->second.bytes&&(oldest==dataCache.end()||at->second.used<oldest->second.used))oldest=at;
        if(oldest==dataCache.end())return;
        dataBytes-=oldest->second.bytes;dataCache.erase(oldest);
    }
}

std::shared_ptr<const Data> dataFor(const VoxelModel &m,int style,const byte *pal) {
    std::shared_future<std::shared_ptr<const Data>> found;
    std::promise<std::shared_ptr<const Data>> made;
    bool mine=false;
    std::pair<const VoxelModel*,int> id{&m,style};
    {
        std::lock_guard<std::mutex> hold(dataLock);
        auto it=dataCache.find(id);
        if(it!=dataCache.end()) {it->second.used=++dataTick;found=it->second.data;}
        else {
            found=made.get_future().share();
            dataCache[id]={found,++dataTick,0};
            mine=true;
        }
    }
    if(mine) {
        std::shared_ptr<const Data> built;
        try {built=build(m,styles[style],pal);made.set_value(built);}
        catch(...) {made.set_exception(std::current_exception());}
        std::lock_guard<std::mutex> hold(dataLock);
        auto it=dataCache.find(id);
        if(built&&it!=dataCache.end()&&!it->second.bytes) {   // (unless forgotten since: the style changed)
            it->second.bytes=std::max<size_t>(built->bytes(),1);dataBytes+=it->second.bytes;
            makeRoom(id);
        }
    }
    return found.get();
}

// The nearest PLAYPAL colour, a 6-bit-a-channel table filled as colours come (any thread; a race writes
// the same answer twice).
uint16_t nearest(const byte *pal,V3 c) {
    static std::atomic<uint16_t> *table=[] {auto *t=new std::atomic<uint16_t>[1<<18];for(int i=0;i<(1<<18);++i)t[i].store(0);return t;}();
    int r=std::clamp((int)(c.x*255+0.5f),0,255),g=std::clamp((int)(c.y*255+0.5f),0,255),b=std::clamp((int)(c.z*255+0.5f),0,255);
    int cell=((r>>2)<<12)|((g>>2)<<6)|(b>>2);
    uint16_t known=table[cell].load(std::memory_order_relaxed);
    if(known)return known-1;
    int rr=(r&~3)+2,gg=(g&~3)+2,bb=(b&~3)+2,best=0,bestD=1<<30;
    for(int i=0;i<256;++i) {
        int dr=pal[i*3]-rr,dg=pal[i*3+1]-gg,db=pal[i*3+2]-bb,dd=dr*dr+dg*dg+db*db;
        if(dd<bestD) {bestD=dd;best=i;}
    }
    table[cell].store((uint16_t)(best+1),std::memory_order_relaxed);
    return (uint16_t)best;
}
}

const char *voxelStyleName(int style) {return styles[std::clamp(style,0,voxelStyles-1)].name;}

void voxelStyleForget() {std::lock_guard<std::mutex> hold(dataLock);dataCache.clear();dataBytes=0;}

bool voxelStylePrepare(const VoxelModel &m,int style,const byte *playpal) {
    if(style<1||style>=voxelStyles||m.voxels.empty())return false;
    {
        std::lock_guard<std::mutex> hold(dataLock);
        if(dataCache.count({&m,style}))return true;
        if(dataBytes>dataBytesMost/4*3)return false;   // the rest is built when seen, the models in use kept
    }
    dataFor(m,style,playpal);
    return true;
}

void voxelStyleStats(size_t &models,size_t &bytes) {std::lock_guard<std::mutex> hold(dataLock);models=dataCache.size();bytes=dataBytes;}

bool voxelStyled(const VoxelModel &m,int style,float turn,float pitch,bool mirror,const byte *playpal,Raster &out) {
    if(style<1||style>=voxelStyles||m.voxels.empty())return false;
    const Style &st=styles[style];
    std::shared_ptr<const Data> data=dataFor(m,style,playpal);
    const Data &d=*data;
    if(st.surf&&d.index.empty())return false;
    float s=m.scale>0?m.scale:1;
    float ct=std::cos(turn),stn=std::sin(turn),cp=std::cos(pitch),sp=std::sin(pitch);
    auto view=[&](V3 p) {   // as voxel_card.cpp's raster: model axes (x right, y forward, z up) to right, up, depth
        float a=-p.y,l=p.x;
        float depth=a*ct-l*stn,left=a*stn+l*ct,up=p.z;
        return V3{-left,up*cp+depth*sp,depth*cp-up*sp};
    };
    auto seen=[&](V3 w) {return view(V3{w.x*s,w.z*s,w.y*s});};   // the lab's world to view
    // a direction in view axes in the lab's world (the camera turns only, so back is view's transpose)
    V3 ex=view({1,0,0}),ey=view({0,1,0}),ez=view({0,0,1});
    auto back=[&](V3 v) {return V3{dot(ex,v),dot(ez,v),dot(ey,v)};};
    // the lab's light from the upper left and the camera's side, kept there on a mirrored picture
    V3 light=unit(back(unit(V3{mirror?0.5f:-0.5f,0.75f,-0.55f}))),eye=back({0,0,-1});
    float lo=1e9f,hi=-1e9f,wide=0;
    auto extend=[&](V3 q) {lo=std::min(lo,q.y);hi=std::max(hi,q.y);wide=std::max(wide,std::abs(q.x));};
    auto centre=[&](const Voxel &v) {return V3{(v.x+0.5f-m.px)*s,(v.y+0.5f-m.py)*s,(m.pz-v.z-0.5f)*s};};
    if(st.surf)for(V3 p:d.pos)extend(seen(p));
    else for(const Voxel &v:m.voxels)extend(view(centre(v)));
    float reach=std::max(wide,(hi-lo)/2)+s;
    float k=st.pix>1?retroPixels/s:std::clamp(cardMost/(2*reach),0.5f,hdPixels);
    int size=std::clamp((int)std::ceil(2*reach*k)+2,4,1024);
    float half=size/2.0f;
    out.size=size;out.k=k;out.up=(lo+hi)/2;out.pivotColumn=half;out.pivotRow=half+out.up*k;
    // drawn ss times as fine, then boxed down
    float ss=st.pix>1?1:st.ss,bk=k*ss,bh=half*ss,sx=mirror?-1.0f:1.0f;
    int big=std::max(size,(int)std::ceil(size*ss));
    size_t cells=(size_t)big*big;
    std::vector<float> depth(cells,1e9f);
    std::vector<V3> colour(cells);
    std::vector<uint8_t> covered(cells,0);
    if(st.surf) {
        std::vector<V3> screen(d.pos.size());
        for(size_t i=0;i<d.pos.size();++i) {V3 q=seen(d.pos[i]);screen[i]={bh+sx*q.x*bk,bh-(q.y-out.up)*bk,q.z};}
        std::vector<int> tri(cells,-1);
        std::vector<float> w1s(cells),w2s(cells);
        for(size_t t=0;t*3<d.index.size();++t) {   // both sides drawn (the lab's mesh pass has no culling)
            V3 a=screen[d.index[t*3]],b=screen[d.index[t*3+1]],c=screen[d.index[t*3+2]];
            float area=(b.x-a.x)*(c.y-a.y)-(b.y-a.y)*(c.x-a.x);
            if(std::abs(area)<1e-9f)continue;
            int x0=std::max(0,(int)std::floor(std::min({a.x,b.x,c.x}))),x1=std::min(big-1,(int)std::ceil(std::max({a.x,b.x,c.x})));
            int y0=std::max(0,(int)std::floor(std::min({a.y,b.y,c.y}))),y1=std::min(big-1,(int)std::ceil(std::max({a.y,b.y,c.y})));
            for(int y=y0;y<=y1;++y)for(int x=x0;x<=x1;++x) {
                float px=x+0.5f-a.x,py=y+0.5f-a.y;
                float w1=(px*(c.y-a.y)-py*(c.x-a.x))/area,w2=((b.x-a.x)*py-(b.y-a.y)*px)/area,w0=1-w1-w2;
                if(w0<-1e-5f||w1<-1e-5f||w2<-1e-5f)continue;
                float z=a.z*w0+b.z*w1+c.z*w2;
                size_t at=(size_t)y*big+x;
                if(z<depth[at]) {depth[at]=z;tri[at]=(int)t;w1s[at]=w1;w2s[at]=w2;}
            }
        }
        for(size_t at=0;at<cells;++at) {
            int t=tri[at];
            if(t<0)continue;
            float w1=w1s[at],w2=w2s[at],w0=1-w1-w2;
            int a=d.index[t*3],b=d.index[t*3+1],c=d.index[t*3+2];
            V3 vP=d.lift[a]*w0+d.lift[b]*w1+d.lift[c]*w2;
            V3 vN=d.cornerN[t*3]*w0+d.cornerN[t*3+1]*w1+d.cornerN[t*3+2]*w2;
            V3 vCol=d.colour[a]*w0+d.colour[b]*w1+d.colour[c]*w2;
            colour[at]=shade(d,st,vP,vN,vCol,light,eye);covered[at]=1;
        }
    } else {   // cubeP: each voxel's visible faces, one shade a cube (lit) or a face
        static const V3 normal[6]={{-1,0,0},{1,0,0},{0,-1,0},{0,1,0},{0,0,1},{0,0,-1}};   // FACE_NEG_X .. FACE_POS_Z, model axes
        static const int across[6][2]={{1,2},{1,2},{0,2},{0,2},{0,1},{0,1}};
        auto lit=[&](V3 col,V3 n) {
            float dl=std::max((dot(n,light)+st.wrap)/(1+st.wrap),0.0f);
            return col*(st.amb+(1-st.amb)*dl+0.10f*(n.y*0.5f+0.5f));
        };
        for(size_t i=0;i<m.voxels.size();++i) {
            const Voxel &v=m.voxels[i];
            V3 c=centre(v),col=rgb(playpal,v.colour),cube=lit(col,d.cubeN[i]);
            for(int f=0;f<6;++f) {
                if(!(v.faces&(1<<f)))continue;
                V3 n=view(normal[f]);
                if(n.z>=0)continue;                  // turned away
                V3 e[2];
                for(int q=0;q<2;++q) {V3 axis{};(&axis.x)[across[f][q]]=0.5f*s;e[q]=view(axis);}
                V3 p=view(c+normal[f]*(0.5f*s));
                V3 faceCol=st.lit?cube:lit(col,V3{normal[f].x,normal[f].z,normal[f].y});
                float cx=bh+sx*p.x*bk,cy=bh-(p.y-out.up)*bk;
                float e1x=sx*e[0].x*bk,e1y=-e[0].y*bk,e2x=sx*e[1].x*bk,e2y=-e[1].y*bk;
                float det=e1x*e2y-e2x*e1y;
                if(std::abs(det)<1e-3f)continue;
                float reachX=std::abs(e1x)+std::abs(e2x)+1,reachY=std::abs(e1y)+std::abs(e2y)+1;
                int x0=std::max(0,(int)std::floor(cx-reachX)),x1=std::min(big-1,(int)std::ceil(cx+reachX));
                int y0=std::max(0,(int)std::floor(cy-reachY)),y1=std::min(big-1,(int)std::ceil(cy+reachY));
                for(int j=y0;j<=y1;++j)for(int x=x0;x<=x1;++x) {
                    float dx=x+0.5f-cx,dy=j+0.5f-cy;
                    float a=(dx*e2y-dy*e2x)/det,b=(e1x*dy-e1y*dx)/det;
                    if(std::abs(a)>1.01f||std::abs(b)>1.01f)continue;
                    float dd=p.z+a*e[0].z+b*e[1].z;
                    size_t at=(size_t)j*big+x;
                    if(dd<depth[at]) {depth[at]=dd;colour[at]=faceCol;covered[at]=1;}
                }
            }
        }
    }
    // boxed down to the card: each fine pixel weighs what it overlaps; half covered or more is drawn
    out.pixels.assign((size_t)size*size*2,0);
    std::vector<V3> sum((size_t)size*size);
    std::vector<float> weight((size_t)size*size,0);
    for(int y=0;y<big;++y)for(int x=0;x<big;++x) {
        size_t at=(size_t)y*big+x;
        if(!covered[at])continue;
        V3 c{std::clamp(colour[at].x,0.0f,1.0f),std::clamp(colour[at].y,0.0f,1.0f),std::clamp(colour[at].z,0.0f,1.0f)};
        float fx0=x/ss,fx1=(x+1)/ss,fy0=y/ss,fy1=(y+1)/ss;
        for(int j=(int)fy0;j<size&&j<fy1;++j)for(int i=(int)fx0;i<size&&i<fx1;++i) {
            float w=(std::min(fx1,(float)i+1)-std::max(fx0,(float)i))*(std::min(fy1,(float)j+1)-std::max(fy0,(float)j));
            if(w<=0)continue;
            size_t to=(size_t)j*size+i;
            sum[to]=sum[to]+c*w;weight[to]+=w;
        }
    }
    for(size_t i=0;i<(size_t)size*size;++i) {
        if(weight[i]<0.5f)continue;
        out.pixels[i*2]=(byte)nearest(playpal,sum[i]*(1/weight[i]));out.pixels[i*2+1]=255;
    }
    return true;
}
}
