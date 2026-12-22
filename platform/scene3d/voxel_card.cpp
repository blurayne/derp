/* Voxel cards: a voxel model (voxels.h) drawn into a square picture by an orthographic camera, one pixel per
   map unit (two when the model is 64 units across or less), each visible face of each surface voxel a
   parallelogram with its own depth, nearest winning, shaded through COLORMAP by which way it faces (top
   lightest, bottom darkest) so it stays in the palette. The picture gets sprite normals and is uploaded like
   a ragdoll's card (ragdoll.cpp ragdollCard), so the thing is lit, shadowed and mirrored as a sprite is.
   Shared cards are drawn once per (model, 32nd of a turn, pitch step, mirror) and kept; a posed model
   (falls, ragdolls) has a card of its own, drawn again each call. */
#include "voxel_card.h"
#include <tuple>

namespace doom3d {
constexpr int keyBase=-0x60000000;          // image keys clear of walls, lumps, blood and ragdoll cards (-0x50000000)
constexpr int ownBase=keyBase-0x10000000;   // the cards callers name themselves
constexpr int turnSteps=32,pitchMost=30,pitchStep=5,cardsMost=512;
static int sharedSerial=0,ownSerial=0;

// A picture drawn: size square, two bytes a pixel (colour, alpha), the card's centre at up (from the pivot),
// the row of the pivot's own height.
struct Raster { int size=0,k=1;float up=0,pivotRow=0,pivotColumn=0;std::vector<byte> pixels; };

// Model axes: x right, y forward (as KVX has them), z up; the model's front is its -y side (the one a viewer sees
// from the front of the KVX), and it faces the thing's angle turned by turn (radians, counter-clockwise from
// above). View axes: right, up, depth (away from the camera).
static void raster(const VoxelModel &m,const VoxelPose *pose,float turn,float pitch,bool mirror,const byte *colormap,Raster &out) {
    float s=m.scale>0?m.scale:1;
    bool posed=pose&&pose->positions.size()==m.voxels.size();
    out.k=std::max({m.xs,m.ys,m.zs})*s<=64?2:1;
    int k=out.k;
    float ct=std::cos(turn),st=std::sin(turn),cp=std::cos(pitch),sp=std::sin(pitch);
    auto view=[&](V3 p) {
        float a=-p.y,l=p.x;     // forward, left of the model
        float depth=a*ct-l*st,left=a*st+l*ct,up=p.z;
        return V3{-left,up*cp+depth*sp,depth*cp-up*sp};   // right, up, depth
    };
    float sx=mirror?-1.0f:1.0f;
    auto centre=[&](size_t i) {
        if(posed)return pose->positions[i];
        const Voxel &v=m.voxels[i];
        return V3{(v.x+0.5f-m.px)*s,(v.y+0.5f-m.py)*s,(m.pz-v.z-0.5f)*s};
    };
    float lo=1e9f,hi=-1e9f,wide=0;
    for(size_t i=0;i<m.voxels.size();++i) {V3 q=view(centre(i));lo=std::min(lo,q.y);hi=std::max(hi,q.y);wide=std::max(wide,std::abs(q.x));}
    if(m.voxels.empty()){lo=hi=wide=0;}
    float reach=std::max(wide,(hi-lo)/2)+s;
    int size=std::clamp((int)std::ceil(2*reach*k)+2,4,1024);
    float half=size/2.0f;
    out.size=size;out.up=(lo+hi)/2;out.pivotColumn=half;out.pivotRow=half+out.up*k;
    out.pixels.assign((size_t)size*size*2,0);
    std::vector<float> depth((size_t)size*size,1e9f);
    // The light, toward it in view axes: from the upper left and the camera's side.
    V3 light{mirror?0.35f:-0.35f,0.8f,-0.5f};light=unit(light);
    static const V3 normal[6]={{-1,0,0},{1,0,0},{0,-1,0},{0,1,0},{0,0,1},{0,0,-1}};   // FACE_NEG_X .. FACE_POS_Z, model axes (-z is up)
    static const int across[6][2]={{1,2},{1,2},{0,2},{0,2},{0,1},{0,1}};               // the two axes in a face's plane
    for(size_t i=0;i<m.voxels.size();++i) {
        const Voxel &v=m.voxels[i];
        V3 c=centre(i);
        for(int f=0;f<6;++f) {
            if(!(v.faces&(1<<f)))continue;
            V3 n=view(normal[f]);
            if(n.z>=0)continue;                  // turned away
            V3 e[2];
            for(int q=0;q<2;++q) {V3 axis{};(&axis.x)[across[f][q]]=0.5f*s;e[q]=view(axis);}
            V3 p=view(c+normal[f]*(0.5f*s));
            int level=std::clamp((int)std::lround(10-8*dot(n,light)),1,22);
            byte colour=colormap[level*256+v.colour];
            float cx=half+sx*p.x*k,cy=half-(p.y-out.up)*k;
            float e1x=sx*e[0].x*k,e1y=-e[0].y*k,e2x=sx*e[1].x*k,e2y=-e[1].y*k;
            float det=e1x*e2y-e2x*e1y;
            if(std::abs(det)<1e-3f)continue;
            float reachX=std::abs(e1x)+std::abs(e2x)+1,reachY=std::abs(e1y)+std::abs(e2y)+1;
            int x0=std::max(0,(int)std::floor(cx-reachX)),x1=std::min(size-1,(int)std::ceil(cx+reachX));
            int y0=std::max(0,(int)std::floor(cy-reachY)),y1=std::min(size-1,(int)std::ceil(cy+reachY));
            for(int j=y0;j<=y1;++j)for(int x=x0;x<=x1;++x) {
                float dx=x+0.5f-cx,dy=j+0.5f-cy;
                float a=(dx*e2y-dy*e2x)/det,b=(e1x*dy-e1y*dx)/det;
                if(std::abs(a)>1.1f||std::abs(b)>1.1f)continue;   // a little wide: neighbours' edges meet without holes
                float d=p.z+a*e[0].z+b*e[1].z;
                size_t at=(size_t)j*size+x;
                if(d<depth[at]) {depth[at]=d;out.pixels[at*2]=colour;out.pixels[at*2+1]=255;}
            }
        }
    }
}

static const byte *colormapLump() {
    static const byte *colormap=nullptr;
    if(!colormap)colormap=(const byte*)W_CacheLumpName((char*)"COLORMAP",PU_STATIC);
    return colormap;
}
static void dropImage(int key) {
    images.erase(key);
    for(auto *group:{&batches,&mirrorBatches,&shadowBatches,&decalBatches})group->erase(key);
    // Shadow batches use the inverse image key, just as they do for WAD sprites.
    shadowBatches.erase(-1-key);decalBatches.erase(-1-key);
}
// The picture's image under key: made, or drawn over (the same size or not) when it is there.
static void store(int key,Raster &r) {
    int size=r.size;
    std::vector<byte> normals=spriteNormals(size,size,r.pixels.data());
    auto found=images.find(key);
    if(found!=images.end()&&found->second.width!=size)dropImage(key),found=images.end();
    if(found==images.end())images.emplace(key,upload(size,size,r.pixels.data(),0,0,nullptr,normals.data()));
    else {
        std::vector<byte> packed((size_t)size*size*4);
        for(size_t i=0;i<(size_t)size*size;++i) {packed[4*i]=r.pixels[2*i];packed[4*i+1]=r.pixels[2*i+1];packed[4*i+2]=normals[2*i];packed[4*i+3]=normals[2*i+1];}
        gpuUpdateTexture(found->second.texture,GpuFormat::RGBA8,{{0,0,size,size}},packed.data(),size*4);
        found->second.pixels=std::move(r.pixels);
    }
}
static RagdollCard place(int key,const Raster &r,const std::vector<byte> &pixels) {
    int size=r.size,left=size,right=0,first=size,bottom=-1;
    for(int j=0;j<size;++j)for(int i=0;i<size;++i)if(pixels[((size_t)j*size+i)*2+1]) {
        left=std::min(left,i);right=std::max(right,i+1);first=std::min(first,j);bottom=j;
    }
    if(bottom<0){left=0;right=size;first=0;bottom=size-1;}
    RagdollCard card{};
    card.key=key;card.size=size;card.world=(float)size/r.k;card.half=card.world/2;
    card.x=card.y=0;card.top=r.up+card.half;
    card.u0=left;card.v0=first;card.u1=right;card.v1=bottom+1;
    return card;
}

struct Cached { RagdollCard card;uint64_t used; };
static std::map<std::tuple<const VoxelModel*,int,int,int>,Cached> cache;
static uint64_t cacheTick=0;

int voxelNewKey() {return ownBase+(++ownSerial&0x0fffffff);}
void voxelDropKey(int key) {if(key)dropImage(key);}

RagdollCard voxelCard(const VoxelModel &model,angle_t facing,float pitch,bool mirror,const VoxelPose *pose,int ownKey) {
    int tilt=(int)std::lround(std::clamp(pitch,0.0f,(float)pitchMost)/pitchStep);
    int step=(int)(((facing+(1u<<26))>>27)&(turnSteps-1));
    float turn=step*2*doomPi/turnSteps+model.angleOffset*doomPi/180,tipped=tilt*pitchStep*doomPi/180;
    if(pose&&ownKey) {
        Raster r;raster(model,pose,turn,tipped,mirror,colormapLump(),r);
        RagdollCard card=place(ownKey,r,r.pixels);
        store(ownKey,r);
        return card;
    }
    auto id=std::make_tuple(&model,step,tilt,(int)mirror);
    auto found=cache.find(id);
    if(found!=cache.end()&&images.count(found->second.card.key)) {found->second.used=++cacheTick;return found->second.card;}
    int key=found!=cache.end()?found->second.card.key:keyBase+(++sharedSerial&0x0fffffff);
    if(found==cache.end()&&(int)cache.size()>=cardsMost) {   // the card not used for longest goes
        auto oldest=cache.begin();
        for(auto it=cache.begin();it!=cache.end();++it)if(it->second.used<oldest->second.used)oldest=it;
        dropImage(oldest->second.card.key);cache.erase(oldest);
    }
    Raster r;raster(model,nullptr,turn,tipped,mirror,colormapLump(),r);
    RagdollCard card=place(key,r,r.pixels);
    store(key,r);
    cache[id]={card,++cacheTick};
    return card;
}

// -voxeltest: each model (once, however many frames it serves) a row of 8 facings, the pivot marked
// (magenta cross), so the front, the pivot and the scale can be checked by eye.
void voxelTest() {
    static bool done=false;
    if(done||!M_CheckParm((char*)"-voxeltest"))return;
    done=true;
    int lump=W_CheckNumForName((char*)"PLAYPAL");
    if(lump<0||W_LumpLength(lump)<768)return;
    const byte *palette=(const byte*)W_CacheLumpNum(lump,PU_CACHE),*colormap=colormapLump();
    std::vector<const VoxelModel*> models;
    for(int sprite=0;sprite<numsprites;++sprite)for(int frame=0;frame<32;++frame) {
        const VoxelModel *m=voxelFor(sprite,frame);
        if(m&&std::find(models.begin(),models.end(),m)==models.end())models.push_back(m);
    }
    if(models.empty()) {fprintf(stderr,"voxeltest: no voxel models loaded.\n");return;}
    // Each row's model, top down (the sheet has no lettering).
    if(FILE *names=fopen("voxeltest.txt","w")) {
        for(size_t row=0;row<models.size();++row)fprintf(names,"%zu %s\n",row,models[row]->name.c_str());
        fclose(names);
    }
    // One pixel a unit (every k-th of a two-a-unit picture), so a Cyberdemon stands whole in its cell.
    const int cell=120,floorRow=114,gap=2;
    SDL_Surface *sheet=SDL_CreateSurface(8*(cell+gap)+gap,(int)models.size()*(cell+gap)+gap,SDL_PIXELFORMAT_RGBA32);
    if(!sheet)return;
    SDL_FillSurfaceRect(sheet,nullptr,SDL_MapSurfaceRGB(sheet,24,24,28));
    auto plot=[&](int x,int y,int r,int g,int b) {
        if(x<0||y<0||x>=sheet->w||y>=sheet->h)return;
        ((uint32_t*)((byte*)sheet->pixels+y*sheet->pitch))[x]=SDL_MapSurfaceRGB(sheet,r,g,b);
    };
    for(size_t row=0;row<models.size();++row)for(int n=0;n<8;++n) {
        Raster r;raster(*models[row],nullptr,n*doomPi/4+models[row]->angleOffset*doomPi/180,0,false,colormap,r);
        int ox=gap+n*(cell+gap)+cell/2-(int)(r.pivotColumn/r.k),oy=gap+(int)row*(cell+gap)+floorRow-(int)std::lround(r.pivotRow/r.k);
        int minX=gap+n*(cell+gap),minY=gap+(int)row*(cell+gap);
        for(int j=0;j<r.size;j+=r.k)for(int i=0;i<r.size;i+=r.k) {
            size_t at=((size_t)j*r.size+i)*2;
            int x=ox+i/r.k,y=oy+j/r.k;
            if(!r.pixels[at+1]||x<minX||x>=minX+cell||y<minY||y>=minY+cell)continue;
            const byte *c=palette+r.pixels[at]*3;
            plot(x,y,c[0],c[1],c[2]);
        }
        int px=minX+cell/2,py=minY+floorRow;
        for(int d=-3;d<=3;++d) {plot(px+d,py,255,0,255);plot(px,py+d,255,0,255);}
    }
    bool saved=SDL_SavePNG(sheet,"voxeltest.png");SDL_DestroySurface(sheet);
    fprintf(stderr,"voxeltest: %d models, 8 facings each: %s (%s), rows named in voxeltest.txt.\n",(int)models.size(),"voxeltest.png",saved?"saved":"failed");
}
}
