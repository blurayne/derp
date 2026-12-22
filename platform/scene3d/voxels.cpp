/* Voxel models: the KVX reader, the VOXELDEF reader, and the table of which
   model draws which sprite frame (voxels.h). KVX: header (byte count, x/y/z
   size, pivot in 1/256 units), a column offset per x, a slab offset per (x,y),
   then per column slabs of (top, length, cull flags, colours); z runs down;
   the last 768 bytes are a 6-bit palette. From the lab: tests/voxel_reference.py. */
#ifndef VOXELS_PARSE_ONLY
#include "internal.h"
#endif
#include "voxels.h"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <unordered_map>

namespace doom3d {
static uint32_t rd32(const uint8_t *p) {return p[0]|p[1]<<8|p[2]<<16|(uint32_t)p[3]<<24;}
static uint32_t rd16(const uint8_t *p) {return p[0]|p[1]<<8;}

bool parseKvx(const uint8_t *data,size_t size,const uint8_t playpal[768],VoxelModel &out,bool overridePalette) {
    if(size<28+768)return false;
    int xs=(int)rd32(data+4),ys=(int)rd32(data+8),zs=(int)rd32(data+12);
    if(xs<1||ys<1||zs<1||xs>256||ys>256||zs>256)return false;
    size_t table=28+(size_t)(xs+1)*4+(size_t)xs*(ys+1)*2,limit=size-768;  // the slabs run from the end of the offset tables
    if(table>limit)return false;
    VoxelModel m;
    m.xs=xs;m.ys=ys;m.zs=zs;
    m.px=(int32_t)rd32(data+16)/256.0f;m.py=(int32_t)rd32(data+20)/256.0f;m.pz=(int32_t)rd32(data+24)/256.0f;
    uint8_t remap[256];
    const uint8_t *kvxPal=data+size-768;
    bool same=true;
    for(int i=0;i<768;++i)if((kvxPal[i]&63)!=(playpal[i]>>2))same=false;
    for(int i=0;i<256;++i) {
        if(overridePalette||same){remap[i]=(uint8_t)i;continue;}
        int r=std::min(255,kvxPal[i*3]*4),g=std::min(255,kvxPal[i*3+1]*4),b=std::min(255,kvxPal[i*3+2]*4),best=0,bestD=INT32_MAX;
        for(int j=0;j<256;++j) {
            int dr=r-playpal[j*3],dg=g-playpal[j*3+1],db=b-playpal[j*3+2],d=dr*dr+dg*dg+db*db;
            if(d<bestD){bestD=d;best=j;}
        }
        remap[i]=(uint8_t)best;
    }
    for(int x=0;x<xs;++x) {
        size_t column=28+rd32(data+28+(size_t)x*4);
        for(int y=0;y<ys;++y) {
            const uint8_t *offsets=data+28+(size_t)(xs+1)*4+((size_t)x*(ys+1)+y)*2;
            size_t pos=column+rd16(offsets),end=column+rd16(offsets+2);
            if(pos>end||end>limit)return false;
            while(pos<end) {
                if(pos+3>end)return false;
                int top=data[pos],length=data[pos+1],faces=data[pos+2];
                if(pos+3+length>end||top+length>zs)return false;
                for(int k=0;k<length;++k) {   // a slab's top and bottom faces are its end voxels' own
                    int own=faces&~((k>0?FACE_NEG_Z:0)|(k<length-1?FACE_POS_Z:0));
                    m.voxels.push_back({(uint8_t)x,(uint8_t)y,(uint8_t)(top+k),remap[data[pos+3+k]],(uint8_t)own});
                }
                pos+=3+length;
            }
        }
    }
    float scale=out.scale,angle=out.angleOffset;int spin=out.spin,placed=out.placedSpin,dropped=out.droppedSpin;std::string name=out.name;  // what the caller set beforehand
    out=std::move(m);
    out.scale=scale;out.angleOffset=angle;out.spin=spin;out.placedSpin=placed;out.droppedSpin=dropped;out.name=name;
    return true;
}

// VOXELDEF tokens: words (names, numbers), quoted strings, and the single characters = , { }. // and /* */ comments;
// semicolons separate like spaces (some packs end each property with one, others don't).
static bool nextToken(const char *&p,std::string &tok,bool &quoted) {
    for(;;) {
        while(*p&&(isspace((unsigned char)*p)||*p==';'))++p;
        if(p[0]=='/'&&p[1]=='/'){while(*p&&*p!='\n')++p;continue;}
        if(p[0]=='/'&&p[1]=='*'){p+=2;while(*p&&!(p[0]=='*'&&p[1]=='/'))++p;if(*p)p+=2;continue;}
        break;
    }
    tok.clear();quoted=false;
    if(!*p)return false;
    if(*p=='"'){quoted=true;++p;while(*p&&*p!='"')tok+=*p++;if(*p)++p;return true;}
    if(strchr("=,{}",*p)){tok=*p++;return true;}
    while(*p&&!isspace((unsigned char)*p)&&!strchr("=,{};\"",*p))tok+=*p++;
    return true;
}
static std::string upper(std::string s) {for(char &c:s)c=(char)toupper((unsigned char)c);return s;}
static std::string lower(std::string s) {for(char &c:s)c=(char)tolower((unsigned char)c);return s;}

bool parseVoxeldef(const char *text,std::vector<VoxelDef> &out) {
    std::string tok;bool quoted;const char *p=text;
    bool ok=true;
    while(nextToken(p,tok,quoted)) {
        std::vector<std::string> sprites;
        while(!(tok=="="&&!quoted)) {  // SPRITE[,SPRITE...] up to the =
            if(!quoted&&tok!=","&&tok!="{"&&tok!="}")sprites.push_back(upper(tok));
            if(!nextToken(p,tok,quoted))return false;
        }
        std::string file;
        if(!nextToken(p,file,quoted)||!quoted){ok=false;continue;}
        // The file as installed (scripts/install-voxels.py flattens to lower-case names): "voxels/Mega_Shell.kvx" and
        // GZDoom's extensionless "possa" both name possa.kvx-style files in the voxel folder.
        size_t slash=file.find_last_of("/\\");
        if(slash!=std::string::npos)file.erase(0,slash+1);
        file=lower(file);
        if(file.find('.')==std::string::npos)file+=".kvx";
        VoxelDef def;def.file=file;
        const char *save=p;
        if(nextToken(p,tok,quoted)&&tok=="{"&&!quoted) {
            while(nextToken(p,tok,quoted)&&!(tok=="}"&&!quoted)) {
                std::string key=lower(tok);
                if(key=="overridepalette"){def.overridePalette=true;continue;}
                const char *before=p;
                if(!nextToken(p,tok,quoted)||tok!="="){p=before;continue;}   // a bare flag (UseActorPitch, UseActorRoll): Doom's things neither pitch nor roll
                if(!nextToken(p,tok,quoted)){ok=false;break;}
                float v=(float)atof(tok.c_str());
                if(key=="scale")def.scale=v;
                else if(key=="angleoffset")def.angleOffset=v;
                else if(key=="spin")def.spin=(int)v;
                else if(key=="placedspin")def.placedSpin=(int)v;
                else if(key=="droppedspin")def.droppedSpin=(int)v;
            }
        } else p=save;
        for(const std::string &s:sprites) {
            if(s.size()<4)continue;
            def.sprite=s;out.push_back(def);
        }
    }
    return ok;
}
}

#ifndef VOXELS_PARSE_ONLY
namespace doom3d {
extern "C" const char *I_ProgramFile(const char *name);  // Heretic's i_system.h lacks it; platform/i_portable_system.c has it
static std::vector<VoxelModel> models;
static std::unordered_map<int,int> table;  // sprite*32+frame -> model
static std::unordered_map<int,int> anyFrame;  // sprite -> model for all its frames
static bool voxelsLoaded=false;

static int spriteNumber(const std::string &name) {
    for(int i=0;i<numsprites&&sprnames[i];++i)if(!strncasecmp(sprnames[i],name.c_str(),4))return i;
    return -1;
}
struct Listing { std::vector<std::string> files; };
static SDL_EnumerationResult SDLCALL collect(void *user,const char *dir,const char *name) {
    (void)dir;((Listing*)user)->files.push_back(name);return SDL_ENUM_CONTINUE;
}
static bool readFile(const std::string &path,std::vector<uint8_t> &bytes) {
    FILE *f=fopen(path.c_str(),"rb");
    if(!f)return false;
    fseek(f,0,SEEK_END);long n=ftell(f);fseek(f,0,SEEK_SET);
    bytes.resize(n>0?(size_t)n:0);
    bool ok=n>0&&fread(bytes.data(),1,bytes.size(),f)==bytes.size();
    fclose(f);return ok;
}
// Models by file and settings, so one file shared by many frames is read once.
static int addModel(const std::string &dir,const std::string &file,const VoxelDef &def,const uint8_t *playpal,std::map<std::string,int> &made,std::map<std::string,std::string> &onDisk) {
    char key[512];
    snprintf(key,sizeof key,"%s|%g|%g|%d|%d|%d|%d",lower(file).c_str(),def.scale,def.angleOffset,def.spin,def.placedSpin,def.droppedSpin,(int)def.overridePalette);
    auto have=made.find(key);
    if(have!=made.end())return have->second;
    auto disk=onDisk.find(lower(file));
    if(disk==onDisk.end())return -1;
    std::vector<uint8_t> bytes;
    // The packs' models face their +y side (Cheello's, checked with -voxeltest), half a turn from the -y front the cards
    // and the ragdoll skins take: the half turn goes on with the definition's own offset.
    VoxelModel m;m.scale=def.scale;m.angleOffset=def.angleOffset+180;m.spin=def.spin;m.placedSpin=def.placedSpin;m.droppedSpin=def.droppedSpin;m.name=disk->second;
    if(!readFile(dir+"/"+disk->second,bytes)||!parseKvx(bytes.data(),bytes.size(),playpal,m,def.overridePalette)) {
        fprintf(stderr,"voxels: cannot read %s\n",disk->second.c_str());
        return made[key]=-1;
    }
    // KVX's x runs the other way from the cards' right (the Cyberdemon's rocket arm, its left, came out on its right):
    // mirrored across once here, faces and pivot with it, so every user of the model sees it the right way round.
    for(Voxel &v:m.voxels) {
        v.x=(uint8_t)(m.xs-1-v.x);
        uint8_t sides=v.faces&(FACE_NEG_X|FACE_POS_X);
        v.faces=(uint8_t)((v.faces&~(FACE_NEG_X|FACE_POS_X))|((sides&FACE_NEG_X)?FACE_POS_X:0)|((sides&FACE_POS_X)?FACE_NEG_X:0));
    }
    m.px=m.xs-m.px;
    models.push_back(std::move(m));
    return made[key]=(int)models.size()-1;
}
static bool loadFrom(const std::string &dir,const uint8_t *playpal) {
    Listing list;
    if(!SDL_EnumerateDirectory(dir.c_str(),collect,&list))return false;
    std::map<std::string,std::string> onDisk;  // lower-case name -> real name
    std::vector<std::string> defs;
    for(const std::string &f:list.files) {
        std::string l=lower(f);
        if(l.size()>4&&l.compare(l.size()-4,4,".kvx")==0)onDisk[l]=f;
        else if(l.compare(0,8,"voxeldef")==0)defs.push_back(f);
    }
    if(onDisk.empty())return false;
    std::sort(defs.begin(),defs.end());
    std::map<std::string,int> made;
    models.clear();table.clear();anyFrame.clear();
    std::vector<VoxelDef> all;
    for(const std::string &f:defs) {
        std::vector<uint8_t> bytes;
        if(!readFile(dir+"/"+f,bytes))continue;
        bytes.push_back(0);
        if(!parseVoxeldef((const char*)bytes.data(),all))fprintf(stderr,"voxels: mistakes in %s\n",f.c_str());
    }
    for(const VoxelDef &def:all) {  // later definitions win, as in GZDoom
        int sprite=spriteNumber(def.sprite);
        if(sprite<0)continue;
        int model=addModel(dir,def.file,def,playpal,made,onDisk);
        if(model<0)continue;
        if(def.sprite.size()==4)anyFrame[sprite]=model;
        for(size_t i=4;i<def.sprite.size();++i) {
            int frame=def.sprite[i]-'A';
            if(frame>=0&&frame<32)table[sprite*32+frame]=model;
        }
    }
    for(const auto &entry:onDisk) {  // the names' own: <spr>.kvx for all frames, <spr><frame>.kvx for one; a definition wins
        std::string stem=entry.first.substr(0,entry.first.size()-4);
        if(stem.size()!=4&&stem.size()!=5)continue;
        int sprite=spriteNumber(stem);
        if(sprite<0)continue;
        int frame=stem.size()==5?stem[4]-'a':-1;
        if(stem.size()==5&&(frame<0||frame>=32))continue;
        if(frame<0?anyFrame.count(sprite):table.count(sprite*32+frame))continue;
        VoxelDef def;
        int model=addModel(dir,entry.first,def,playpal,made,onDisk);
        if(model<0)continue;
        if(frame<0)anyFrame[sprite]=model;else table[sprite*32+frame]=model;
    }
    return !models.empty();
}
void loadVoxels() {
    if(voxelsLoaded)return;
    voxelsLoaded=true;
    int lump=W_CheckNumForName((char*)"PLAYPAL");
    if(lump<0||W_LumpLength(lump)<768)return;
    const uint8_t *playpal=(const uint8_t*)W_CacheLumpNum(lump,PU_CACHE);
    std::vector<std::string> dirs;
    int option=M_CheckParm((char*)"-voxels");
    if(option&&option+1<myargc)dirs.push_back(myargv[option+1]);
    dirs.push_back("voxels");
#if !defined(_WIN32)&&!defined(__APPLE__)
    // The shared folder outside any one game's saves, derp/voxels in the XDG data dir. A Flatpak moves XDG_DATA_HOME
    // into its sandbox and leaves the real one in HOST_XDG_DATA_HOME; the manifest lets it read derp/voxels there.
    for(const char *name:{"HOST_XDG_DATA_HOME","XDG_DATA_HOME"})
        if(const char *data=getenv(name))if(*data)dirs.push_back(std::string(data)+"/derp/voxels");
    if(const char *home=getenv("HOME"))if(*home)dirs.push_back(std::string(home)+"/.local/share/derp/voxels");
#endif
    if(const char *program=I_ProgramFile("voxels"))dirs.push_back(program);
    for(std::string dir:dirs) {
        while(dir.size()>1&&(dir.back()=='/'||dir.back()=='\\'))dir.pop_back();
        if(loadFrom(dir,playpal)){fprintf(stderr,"voxels: %d models from %s\n",(int)models.size(),dir.c_str());return;}
    }
}
const VoxelModel *voxelFor(int sprite,int frame) {
    frame&=FF_FRAMEMASK;
    if(frame<0||frame>=32)return nullptr;
    auto one=table.find(sprite*32+frame);
    if(one!=table.end())return &models[one->second];
    auto all=anyFrame.find(sprite);
    return all!=anyFrame.end()?&models[all->second]:nullptr;
}
int voxelCount() {return (int)models.size();}
}
#endif
