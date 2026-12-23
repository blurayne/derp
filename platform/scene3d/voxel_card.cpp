/* Voxel cards: a voxel model (voxels.h) drawn into a square picture by an orthographic camera, one pixel per
   map unit (two when the model is 64 units across or less), each visible face of each surface voxel a
   parallelogram with its own depth, nearest winning, shaded through COLORMAP by which way it faces (top
   lightest, bottom darkest) so it stays in the palette. The picture gets sprite normals and is uploaded like
   a ragdoll's card (ragdoll.cpp ragdollCard), so the thing is lit, shadowed and mirrored as a sprite is.
   Shared cards are drawn once per (model, 1024th of a turn, degree of pitch, mirror) and kept; a posed model
   (falls, ragdolls) has a card of its own, drawn again each call.
   F4's Voxel style (voxel_style.h) draws the shared cards in one of the voxel lab's presets instead. The slow
   part is each model's style data, built once; worker threads build it ahead for every model the level's
   things show (voxelPrepareLevel), and draw the cards, at a 256th of a turn and two degrees. Until one is there
   the thing shows the nearest facing already drawn in the style, or the original card. Posed cards stay
   original. */
#include "voxel_card.h"
#include "voxel_style.h"
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <deque>
#include <set>
#include <thread>
#include <tuple>

namespace doom3d {
constexpr int keyBase=-0x60000000;          // image keys clear of walls, lumps, blood and ragdoll cards (-0x50000000)
constexpr int ownBase=keyBase-0x10000000;   // the cards callers name themselves
// Plain cards at a 1024th of a turn and a degree; styled ones (a worker's 2-45 ms each, once the model's style
// data is built) at a 256th and two degrees, too fine for the step to show.
constexpr int fineSteps=1024,styleSteps=256,pitchMost=30,styleTilt=2,cardsMost=512;
extern unsigned batchGeneration;   // geometry.cpp: one more each frame
constexpr size_t pixelsMost=48u<<20;        // the shared cards' pixels kept, all told (styled cards are large: some 450 square)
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

// Shared cards by (model, style, mirror, tilt, facing step): a tilt's facings side by side, for the nearest.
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
// A model whose style data (the slow part of its first card) a worker builds ahead, while no card is wanted.
struct Build { const VoxelModel *model;int style;unsigned generation; };
// The workers and their queues: cards, newest first, before builds. Never freed: the threads may still be
// drawing at exit.
struct Workers {
    std::mutex lock;std::condition_variable wake;std::deque<std::shared_ptr<Wish>> queue;std::deque<Build> builds;
    std::atomic<unsigned> generation{0};std::atomic<int> buildsLeft{0};std::chrono::steady_clock::time_point buildsFrom;
    int threads=0;byte palette[768];
};
static Workers *workers=nullptr;
static std::map<CardId,std::shared_ptr<Wish>> wishes;
static int cardStyle=0;
static std::vector<const VoxelModel*> levelModels;   // voxelPrepareLevel's: what the level's things show
constexpr size_t queueMost=96;
constexpr int harvestMost=6;    // drawn cards taken in (uploaded) a frame, besides the one asked for

static void work(Workers *w) {
    for(;;) {
        std::shared_ptr<Wish> wish;
        Build build{};
        {
            std::unique_lock<std::mutex> hold(w->lock);
            w->wake.wait(hold,[&] {return !w->queue.empty()||!w->builds.empty();});
            if(!w->queue.empty()) {wish=w->queue.back();w->queue.pop_back();}
            else {build=w->builds.front();w->builds.pop_front();}
        }
        if(!wish) {
            if(build.generation!=w->generation.load())continue;
            try {voxelStylePrepare(*build.model,build.style,w->palette);}
            catch(...) {}
            if(--w->buildsLeft==0&&build.generation==w->generation.load()) {
                size_t built=0,bytes=0;voxelStyleStats(built,bytes);
                fprintf(stderr,"voxels: built ahead in %.1f s (%zu models' style data kept, %.0f MB)\n",
                    std::chrono::duration<double>(std::chrono::steady_clock::now()-w->buildsFrom).count(),built,bytes/1048576.0);
            }
            continue;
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
    unsigned n=std::clamp(std::thread::hardware_concurrency()/3,1u,6u);
    for(unsigned i=0;i<n;++i) {
        try {std::thread(work,workers).detach();++workers->threads;}
        catch(...) {}
    }
    return workers;
}
// The level's models to the workers' builds, for style (none for the original look).
static void prepare(int style) {
    Workers *w=style&&!levelModels.empty()?startWorkers():nullptr;
    if(!w||!w->threads)return;
    {
        std::lock_guard<std::mutex> hold(w->lock);
        w->builds.clear();
        ++w->generation;   // the last level's builds still being done count no more (its cards come back if wanted)
        for(const VoxelModel *m:levelModels)w->builds.push_back({m,style,w->generation.load()});
        w->buildsLeft=(int)levelModels.size();w->buildsFrom=std::chrono::steady_clock::now();
    }
    w->wake.notify_all();
    fprintf(stderr,"voxels: %zu of the level's models built ahead in %s\n",levelModels.size(),voxelStyleName(style));
}
// F4's style changed: the old style's cards, wishes and model data go, and the level's models are built anew.
static void restyle(int style) {
    for(auto it=cache.begin();it!=cache.end();) {
        if(std::get<1>(it->first)==cardStyle&&cardStyle) {
            cachedPixels-=(size_t)it->second.card.size*it->second.card.size;
            dropImage(it->second.card.key);it=cache.erase(it);
        } else ++it;
    }
    wishes.clear();
    if(workers) {
        ++workers->generation;
        std::lock_guard<std::mutex> hold(workers->lock);
        for(auto &wish:workers->queue)wish->state=3;
        workers->queue.clear();workers->builds.clear();
    }
    voxelStyleForget();
    cardStyle=style;
    prepare(style);
}

void voxelPrepareLevel() {
    // Each thing's frame as it stands first, then every other frame of the same sprites.
    levelModels.clear();
    std::set<const VoxelModel*> seen;
    std::vector<int> sprites;
    auto add=[&](const VoxelModel *m) {if(m&&seen.insert(m).second)levelModels.push_back(m);};
    for(int i=0;i<numsectors;++i)for(mobj_t *thing=sectors[i].thinglist;thing;thing=thing->snext) {
        add(voxelFor(thing->sprite,thing->frame&FF_FRAMEMASK));
        if(std::find(sprites.begin(),sprites.end(),(int)thing->sprite)==sprites.end())sprites.push_back(thing->sprite);
    }
    for(int sprite:sprites)for(int frame=0;frame<32;++frame)add(voxelFor(sprite,frame));
    int style=std::clamp(settings.voxelStyle,0,voxelStyles-1);
    if(!settings.voxels)return;
    if(style!=cardStyle)restyle(style);
    else prepare(style);
}

// The cards the workers have drawn, taken in (a few a frame: each is an upload), so they are there to be the
// nearest facing even once the thing has turned past the one asked for.
static void harvest() {
    static unsigned harvested=~0u;
    if(harvested==batchGeneration)return;
    harvested=batchGeneration;
    int taken=0;
    for(auto it=wishes.begin();it!=wishes.end()&&taken<harvestMost;) {
        if(it->second->state==2) {keep(it->first,it->second->raster);it=wishes.erase(it);++taken;}
        else ++it;
    }
}

// The drawn card of model in style nearest (facing step, tilt): the turn's distance and the tilt's in degrees
// added. Null when the style has none of it yet.
static Cached *nearest(const VoxelModel &model,int style,int mirror,int tilt,int step) {
    Cached *best=nullptr;
    float bestFar=1e9f;
    for(int t=0;t*styleTilt<=pitchMost;++t) {
        float tiltFar=(float)std::abs(t-tilt)*styleTilt;
        if(tiltFar>=bestFar)continue;
        auto first=cache.lower_bound(CardId(&model,style,mirror,t,0)),end=cache.lower_bound(CardId(&model,style,mirror,t+1,0));
        if(first==end)continue;
        auto at=cache.lower_bound(CardId(&model,style,mirror,t,step));
        // either side of step, and round past the ends of the turn
        for(auto it:{at,at==first?end:std::prev(at),first,std::prev(end)}) {
            if(it==end||!images.count(it->second.card.key))continue;
            int d=std::abs(std::get<4>(it->first)-step);d=std::min(d,styleSteps-d);
            float far=tiltFar+d*360.0f/styleSteps;
            if(far<bestFar) {bestFar=far;best=&it->second;}
        }
    }
    return best;
}

RagdollCard voxelCard(const VoxelModel &model,angle_t facing,float pitch,bool mirror,const VoxelPose *pose,int ownKey) {
    pitch=std::clamp(pitch,0.0f,(float)pitchMost);
    int fine=(int)(((facing+(1u<<21))>>22)&(fineSteps-1)),fineTilt=(int)std::lround(pitch);
    int step=(int)(((facing+(1u<<23))>>24)&(styleSteps-1)),tilt=(int)std::lround(pitch/styleTilt);
    float offset=model.angleOffset*doomPi/180;
    float turn=step*2*doomPi/styleSteps+offset,tipped=tilt*styleTilt*doomPi/180;
    float fineTurn=fine*2*doomPi/fineSteps+offset,fineTipped=fineTilt*doomPi/180;
    if(pose&&ownKey) {
        Raster r;raster(model,pose,fineTurn,fineTipped,mirror,colormapLump(),r);
        RagdollCard card=place(ownKey,r,r.pixels);
        store(ownKey,r);
        return card;
    }
    int style=std::clamp(settings.voxelStyle,0,voxelStyles-1);
    if(style!=cardStyle)restyle(style);
    CardId plain(&model,0,(int)mirror,fineTilt,fine),id(&model,style,(int)mirror,tilt,step);
    auto use=[](Cached &c) {c.used=++cacheTick;c.frame=batchGeneration;return c.card;};
    if(style)harvest();
    auto found=cache.find(style?id:plain);
    if(found!=cache.end()&&images.count(found->second.card.key))return use(found->second);
    Workers *w=style?startWorkers():nullptr;
    if(w&&w->threads) {
        auto wish=wishes.find(id);
        if(wish!=wishes.end()&&wish->second->state==2) {
            RagdollCard card=keep(id,wish->second->raster);
            wishes.erase(wish);
            return card;
        }
        if(wish==wishes.end()||wish->second->state==3) {
            if(wishes.size()>4*queueMost)   // forget the wishes dropped; the ones still wanted come back
                for(auto it=wishes.begin();it!=wishes.end();)it=it->second->state==3?wishes.erase(it):std::next(it);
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
        // meanwhile the nearest facing drawn in the style, else the original card
        if(Cached *near=nearest(model,style,(int)mirror,tilt,step))return use(*near);
        style=0;
        found=cache.find(plain);
        if(found!=cache.end()&&images.count(found->second.card.key))return use(found->second);
    }
    if(style&&w) {   // no worker threads: drawn here
        Raster r;
        bool drawn=false;
        try {drawn=voxelStyled(model,style,turn,tipped,mirror,w->palette,r);}
        catch(...) {}
        if(drawn)return keep(id,r);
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
    std::vector<double> took((size_t)rows*voxelStyles,0),view((size_t)rows*voxelStyles,0);
    parallelFor(rows*voxelStyles,[&](int c) {
        const VoxelModel &m=*picked[c/voxelStyles];
        int style=c%voxelStyles;
        float turn=1.5f*doomPi/4+m.angleOffset*doomPi/180,tipped=10*doomPi/180;
        auto start=std::chrono::steady_clock::now();
        if(!style||!voxelStyled(m,style,turn,tipped,false,palette,drawn[c]))raster(m,nullptr,turn,tipped,false,colormap,drawn[c]);
        auto built=std::chrono::steady_clock::now();
        Raster again;   // a second facing, the model's style data built: what each further card costs
        if(!style||!voxelStyled(m,style,turn+0.1f,tipped,false,palette,again))raster(m,nullptr,turn+0.1f,tipped,false,colormap,again);
        took[c]=std::chrono::duration<double,std::milli>(built-start).count();
        view[c]=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-built).count();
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
        double ms=0,again=0;int px=0;
        for(int row=0;row<rows;++row)ms+=took[row*voxelStyles+style],again+=view[row*voxelStyles+style],px=std::max(px,drawn[row*voxelStyles+style].size);
        fprintf(stderr,"  %-20s %8.1f ms the %d, %7.1f ms a further facing each (cards up to %d px)\n",voxelStyleName(style),ms,rows,again/rows,px);
    }
    size_t built=0,bytes=0;voxelStyleStats(built,bytes);
    fprintf(stderr,"  style data kept: %zu models, %.1f MB\n",built,bytes/1048576.0);
    voxelStyleForget();
}
}
