/* Voxel cards: a voxel model (voxels.h) drawn into a square picture by an orthographic camera, one pixel per
   map unit (two when the model is 64 units across or less), each visible face of each surface voxel a
   parallelogram with its own depth, nearest winning, shaded through COLORMAP by which way it faces (top
   lightest, bottom darkest) so it stays in the palette. The picture gets sprite normals and is uploaded like
   a ragdoll's card (ragdoll.cpp ragdollCard), so the thing is lit, shadowed and mirrored as a sprite is.
   Shared cards are drawn once per (model, 1024th of a turn, degree of pitch, mirror) and kept; a posed model
   (falls, ragdolls) has a card of its own, drawn again each call.
   F4's Voxel style (voxel_style.h) draws the shared cards in one of the voxel lab's presets instead. Those
   take a while, so worker threads draw them; until one is there the thing shows the nearest facing already
   drawn in the style, or the original card. Posed cards stay original. */
#include "voxel_card.h"
#include "voxel_style.h"
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <deque>
#include <thread>
#include <tuple>

namespace doom3d {
constexpr int keyBase=-0x60000000;          // image keys clear of walls, lumps, blood and ragdoll cards (-0x50000000)
constexpr int ownBase=keyBase-0x10000000;   // the cards callers name themselves
constexpr int turnSteps=32,fineSteps=1024,pitchMost=30,pitchStep=5,cardsMost=512;
extern unsigned batchGeneration;   // geometry.cpp: one more each frame
constexpr size_t pixelsMost=24u<<20;        // the shared cards' pixels kept, all told (styled cards are large)
static int sharedSerial=0,ownSerial=0;

// Model axes: x right, y forward (as KVX has them), z up; the model's front is its -y side (the one a viewer sees
// from the front of the KVX), and it faces the thing's angle turned by turn (radians, counter-clockwise from
// above). View axes: right, up, depth (away from the camera).
static void raster(const VoxelModel &m,const VoxelPose *pose,float turn,float pitch,bool mirror,const byte *colormap,Raster &out) {
    float s=m.scale>0?m.scale:1;
    bool posed=pose&&pose->positions.size()==m.voxels.size();
    int k=std::max({m.xs,m.ys,m.zs})*s<=64?2:1;
    out.k=k;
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
    float lo=1e9f,hi=-1e9f,wide=0,round=0,below=1e9f,above=-1e9f;
    for(size_t i=0;i<m.voxels.size();++i) {
        V3 c=centre(i),q=view(c);
        lo=std::min(lo,q.y);hi=std::max(hi,q.y);wide=std::max(wide,std::abs(q.x));
        round=std::max(round,std::hypot(c.x,c.y));below=std::min(below,c.z);above=std::max(above,c.z);
    }
    if(m.voxels.empty()){lo=hi=wide=round=below=above=0;}
    // Unposed, the square is the same size at every facing and tilt (whatever its round from above and its height,
    // tipped up to pitchMost, can reach), so a card let go is drawn over in place for the next.
    if(!posed) {
        float tip=std::sin(pitchMost*doomPi/180);
        wide=round;lo=std::min(below,below*std::cos(pitchMost*doomPi/180))-round*tip;hi=std::max(above,above*std::cos(pitchMost*doomPi/180))+round*tip;
    }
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

// Shared cards by (model, facing step, tilt, mirror, style).
using CardId=std::tuple<const VoxelModel*,int,int,int,int>;
struct Cached { RagdollCard card;uint64_t used;unsigned frame; };   // frame: the batchGeneration it was last drawn in
static std::map<CardId,Cached> cache;
static uint64_t cacheTick=0;
static size_t cachedPixels=0;

int voxelNewKey() {return ownBase+(++ownSerial&0x0fffffff);}
void voxelDropKey(int key) {if(key)dropImage(key);}

// The picture kept as the card for id: the cards used longest ago make room (by count and pixels). One of this
// size not drawn this frame gives up its image, drawn over in place, so turning about makes no new textures.
static RagdollCard keep(const CardId &id,Raster &r) {
    auto found=cache.find(id);
    int key=found!=cache.end()?found->second.card.key:0;
    if(found!=cache.end())cachedPixels-=(size_t)found->second.card.size*found->second.card.size,cache.erase(found);
    size_t pixels=(size_t)r.size*r.size;
    while(!cache.empty()&&((int)cache.size()>=cardsMost||cachedPixels+pixels>pixelsMost)) {
        auto oldest=cache.begin();
        for(auto it=cache.begin();it!=cache.end();++it)if(it->second.used<oldest->second.used)oldest=it;
        cachedPixels-=(size_t)oldest->second.card.size*oldest->second.card.size;
        if(!key&&oldest->second.card.size==r.size&&oldest->second.frame!=batchGeneration&&images.count(oldest->second.card.key))key=oldest->second.card.key;
        else dropImage(oldest->second.card.key);
        cache.erase(oldest);
    }
    if(!key)key=keyBase+(++sharedSerial&0x0fffffff);
    RagdollCard card=place(key,r,r.pixels);
    store(key,r);
    cache[id]={card,++cacheTick,batchGeneration};cachedPixels+=pixels;
    return card;
}

// A styled card asked for: drawn by a worker (state 0 waiting, 1 drawing, 2 drawn, 3 given up).
struct Wish { const VoxelModel *model;int style;float turn,pitch;bool mirror;unsigned generation;Raster raster;std::atomic<int> state{0}; };
// The workers and their queue, newest wish first. Never freed: the threads may still be drawing at exit.
struct Workers { std::mutex lock;std::condition_variable wake;std::deque<std::shared_ptr<Wish>> queue;std::atomic<unsigned> generation{0};int threads=0;byte palette[768]; };
static Workers *workers=nullptr;
static std::map<CardId,std::shared_ptr<Wish>> wishes;
static int cardStyle=0;
constexpr size_t queueMost=96;

static void work(Workers *w) {
    for(;;) {
        std::shared_ptr<Wish> wish;
        {
            std::unique_lock<std::mutex> hold(w->lock);
            w->wake.wait(hold,[&] {return !w->queue.empty();});
            wish=w->queue.back();w->queue.pop_back();
        }
        if(wish->generation!=w->generation.load()) {wish->state=3;continue;}   // the style changed since
        wish->state=1;
        bool drawn=false;
        try {drawn=voxelStyled(*wish->model,wish->style,wish->turn,wish->pitch,wish->mirror,w->palette,wish->raster);}
        catch(...) {}
        wish->state=drawn?2:3;
    }
}
static Workers *startWorkers() {
    if(workers)return workers;
    int lump=W_CheckNumForName((char*)"PLAYPAL");
    if(lump<0||W_LumpLength(lump)<768)return nullptr;
    workers=new Workers;
    memcpy(workers->palette,W_CacheLumpNum(lump,PU_CACHE),768);
    unsigned n=std::clamp(std::thread::hardware_concurrency()/4,1u,3u);
    for(unsigned i=0;i<n;++i) {
        try {std::thread(work,workers).detach();++workers->threads;}
        catch(...) {}
    }
    return workers;
}
// F4's style changed: the old style's cards, wishes and model data go.
static void restyle(int style) {
    for(auto it=cache.begin();it!=cache.end();) {
        if(std::get<4>(it->first)==cardStyle&&cardStyle) {
            cachedPixels-=(size_t)it->second.card.size*it->second.card.size;
            dropImage(it->second.card.key);it=cache.erase(it);
        } else ++it;
    }
    wishes.clear();
    if(workers) {
        ++workers->generation;
        std::lock_guard<std::mutex> hold(workers->lock);
        for(auto &wish:workers->queue)wish->state=3;
        workers->queue.clear();
    }
    voxelStyleForget();
    cardStyle=style;
}

RagdollCard voxelCard(const VoxelModel &model,angle_t facing,float pitch,bool mirror,const VoxelPose *pose,int ownKey) {
    pitch=std::clamp(pitch,0.0f,(float)pitchMost);
    // Plain cards at a 1024th of a turn and a degree of tilt, so the model turns smoothly before the eye rather
    // than in a sprite's steps; the styled ones (slow, drawn by the workers) at a 32nd and pitchStep.
    int fine=(int)(((facing+(1u<<21))>>22)&(fineSteps-1)),fineTilt=(int)std::lround(pitch);
    int tilt=(int)std::lround(pitch/pitchStep);
    int step=(int)(((facing+(1u<<26))>>27)&(turnSteps-1));
    float offset=model.angleOffset*doomPi/180;
    float turn=step*2*doomPi/turnSteps+offset,tipped=tilt*pitchStep*doomPi/180;
    float fineTurn=fine*2*doomPi/fineSteps+offset,fineTipped=fineTilt*doomPi/180;
    if(pose&&ownKey) {
        Raster r;raster(model,pose,fineTurn,fineTipped,mirror,colormapLump(),r);
        RagdollCard card=place(ownKey,r,r.pixels);
        store(ownKey,r);
        return card;
    }
    int style=std::clamp(settings.voxelStyle,0,voxelStyles-1);
    if(style!=cardStyle)restyle(style);
    CardId plain(&model,fine,fineTilt,(int)mirror,0);
    auto found=cache.find(style?CardId(&model,step,tilt,(int)mirror,style):plain);
    if(found!=cache.end()&&images.count(found->second.card.key)) {
        found->second.used=++cacheTick;found->second.frame=batchGeneration;
        return found->second.card;
    }
    Workers *w=style?startWorkers():nullptr;
    if(w&&w->threads) {
        CardId id(&model,step,tilt,(int)mirror,style);
        auto wish=wishes.find(id);
        if(wish!=wishes.end()&&wish->second->state==2) {
            RagdollCard card=keep(id,wish->second->raster);
            wishes.erase(wish);
            return card;
        }
        if(wish==wishes.end()||wish->second->state==3) {
            if(wishes.size()>4*queueMost)   // forget the wishes done with or dropped; the ones still wanted come back
                for(auto it=wishes.begin();it!=wishes.end();)it=it->second->state>=2?wishes.erase(it):std::next(it);
            auto made=std::make_shared<Wish>();
            made->model=&model;made->style=style;made->turn=turn;made->pitch=tipped;made->mirror=mirror;made->generation=w->generation;
            {
                std::lock_guard<std::mutex> hold(w->lock);
                w->queue.push_back(made);
                if(w->queue.size()>queueMost) {w->queue.front()->state=3;w->queue.pop_front();}
            }
            w->wake.notify_one();
            wishes[id]=made;
        }
        // meanwhile the nearest facing drawn in the style
        for(int d=1;d<=turnSteps/2;++d)for(int sg:{-1,1}) {
            auto near=cache.find(CardId(&model,(step+sg*d)&(turnSteps-1),tilt,(int)mirror,style));
            if(near!=cache.end()&&images.count(near->second.card.key)) {
                near->second.used=++cacheTick;near->second.frame=batchGeneration;
                return near->second.card;
            }
        }
        style=0;
        found=cache.find(plain);
        if(found!=cache.end()&&images.count(found->second.card.key)) {
            found->second.used=++cacheTick;found->second.frame=batchGeneration;
            return found->second.card;
        }
    }
    if(style&&w) {   // no worker threads: drawn here
        Raster r;
        bool drawn=false;
        try {drawn=voxelStyled(model,style,turn,tipped,mirror,w->palette,r);}
        catch(...) {}
        if(drawn)return keep(CardId(&model,step,tilt,(int)mirror,style),r);
    }
    Raster r;raster(model,nullptr,fineTurn,fineTipped,mirror,colormapLump(),r);
    return keep(plain,r);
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
    // A card into a cell, pixels a map unit, its pivot at the cell's (px, py).
    auto paste=[&](const Raster &r,float pixels,int minX,int minY,int w,int h,int px,int py) {
        for(int y=minY;y<minY+h;++y)for(int x=minX;x<minX+w;++x) {
            int i=(int)std::floor(r.pivotColumn+(x+0.5f-px)/pixels*r.k),j=(int)std::floor(r.pivotRow+(y+0.5f-py)/pixels*r.k);
            if(i<0||j<0||i>=r.size||j>=r.size)continue;
            size_t at=((size_t)j*r.size+i)*2;
            if(!r.pixels[at+1])continue;
            const byte *c=palette+r.pixels[at]*3;
            plot(x,y,c[0],c[1],c[2]);
        }
    };
    for(size_t row=0;row<models.size();++row)for(int n=0;n<8;++n) {
        Raster r;raster(*models[row],nullptr,n*doomPi/4+models[row]->angleOffset*doomPi/180,0,false,colormap,r);
        int minX=gap+n*(cell+gap),minY=gap+(int)row*(cell+gap),px=minX+cell/2,py=minY+floorRow;
        paste(r,1,minX,minY,cell,cell,px,py);
        for(int d=-3;d<=3;++d) {plot(px+d,py,255,0,255);plot(px,py+d,255,0,255);}
    }
    bool saved=SDL_SavePNG(sheet,"voxeltest.png");SDL_DestroySurface(sheet);
    fprintf(stderr,"voxeltest: %d models, 8 facings each: %s (%s), rows named in voxeltest.txt.\n",(int)models.size(),"voxeltest.png",saved?"saved":"failed");
    // voxelstyles.png: a few models (an imp, a zombieman, a demon, a Cyberdemon, else the first ones) in every
    // Voxel style, left to right in F4's order, at four pixels a map unit, a three-quarter view.
    std::vector<const VoxelModel*> picked;
    for(const char *want:{"trooa","possa","sarga","cybra"})for(const VoxelModel *m:models) {
        std::string name=m->name;
        std::transform(name.begin(),name.end(),name.begin(),[](unsigned char c) {return (char)std::tolower(c);});
        if(name.rfind(want,0)==0) {picked.push_back(m);break;}
    }
    for(size_t i=0;i<models.size()&&picked.size()<4;++i)
        if(std::find(picked.begin(),picked.end(),models[i])==picked.end())picked.push_back(models[i]);
    int rows=(int)picked.size();
    std::vector<Raster> drawn((size_t)rows*voxelStyles);
    std::vector<double> took((size_t)rows*voxelStyles,0);
    parallelFor(rows*voxelStyles,[&](int c) {
        const VoxelModel &m=*picked[c/voxelStyles];
        int style=c%voxelStyles;
        float turn=1.5f*doomPi/4+m.angleOffset*doomPi/180,tipped=10*doomPi/180;
        auto start=std::chrono::steady_clock::now();
        if(!style||!voxelStyled(m,style,turn,tipped,false,palette,drawn[c]))raster(m,nullptr,turn,tipped,false,colormap,drawn[c]);
        took[c]=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
    },4);
    const float unitPixels=4;
    int wide=0,tall=0;
    for(const Raster &r:drawn) {wide=std::max(wide,(int)std::ceil(r.size/r.k*unitPixels));tall=wide;}
    wide=std::min(wide,520);tall=std::min(tall,520);
    SDL_Surface *styles=SDL_CreateSurface(voxelStyles*(wide+gap)+gap,rows*(tall+gap)+gap,SDL_PIXELFORMAT_RGBA32);
    if(!styles)return;
    sheet=styles;
    SDL_FillSurfaceRect(sheet,nullptr,SDL_MapSurfaceRGB(sheet,24,24,28));
    for(int c=0;c<rows*voxelStyles;++c) {
        const Raster &r=drawn[c];
        int minX=gap+(c%voxelStyles)*(wide+gap),minY=gap+(c/voxelStyles)*(tall+gap);
        // the card's middle in the cell's
        paste(r,unitPixels,minX,minY,wide,tall,minX+wide/2,minY+tall/2+(int)std::lround((r.pivotRow-r.size/2.0f)/r.k*unitPixels));
    }
    saved=SDL_SavePNG(sheet,"voxelstyles.png");SDL_DestroySurface(sheet);
    fprintf(stderr,"voxelstyles: %d models x %d styles: voxelstyles.png (%s)\n",rows,voxelStyles,saved?"saved":"failed");
    for(int style=0;style<voxelStyles;++style) {
        double ms=0;int px=0;
        for(int row=0;row<rows;++row)ms+=took[row*voxelStyles+style],px=std::max(px,drawn[row*voxelStyles+style].size);
        fprintf(stderr,"  %-20s %8.1f ms the %d (cards up to %d px)\n",voxelStyleName(style),ms,rows,px);
    }
}
}
