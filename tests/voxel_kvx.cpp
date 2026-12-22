/* Checks the KVX and VOXELDEF readers (platform/scene3d/voxels.cpp) on a tiny model built in memory. */
#define VOXELS_PARSE_ONLY
#include "../platform/scene3d/voxels.cpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>

using namespace doom3d;

static void check(bool condition,const char *message) {
    if(!condition) {std::fprintf(stderr,"%s\n",message);std::exit(1);}
}
static void put16(std::vector<uint8_t> &b,size_t at,uint32_t v) {b[at]=v&255;b[at+1]=(v>>8)&255;}
static void put32(std::vector<uint8_t> &b,size_t at,uint32_t v) {for(int i=0;i<4;++i)b[at+i]=(v>>(8*i))&255;}

// A column of voxels: from top down, colours are KVX palette indices.
struct Slab {int top;std::vector<uint8_t> colours;int faces;};
typedef std::vector<Slab> Cell;

// Lays out a KVX as the format describes: 28-byte header, column offsets, cell offsets, then each column's slabs and the 768-byte palette.
static std::vector<uint8_t> makeKvx(int xs,int ys,int zs,const std::vector<std::vector<Cell>> &cells,const uint8_t palette[768]) {
    std::vector<uint8_t> b(52,0);
    put32(b,4,xs);put32(b,8,ys);put32(b,12,zs);
    put32(b,16,256);put32(b,20,512);put32(b,24,384);  // pivot 1.0, 2.0, 1.5 voxels
    for(int x=0;x<xs;++x) {
        put32(b,28+x*4,(uint32_t)(b.size()-28));
        std::vector<uint8_t> col;
        std::vector<size_t> starts;
        for(int y=0;y<ys;++y) {
            starts.push_back(col.size());
            for(const Slab &s:cells[x][y]) {
                col.push_back((uint8_t)s.top);col.push_back((uint8_t)s.colours.size());col.push_back((uint8_t)s.faces);
                col.insert(col.end(),s.colours.begin(),s.colours.end());
            }
        }
        starts.push_back(col.size());
        for(int y=0;y<=ys;++y)put16(b,40+((size_t)x*(ys+1)+y)*2,(uint32_t)starts[y]);
        b.insert(b.end(),col.begin(),col.end());
    }
    b.insert(b.end(),palette,palette+768);
    put32(b,0,(uint32_t)(b.size()-4));
    return b;
}

int main() {
    // A 256-entry palette whose entries are all distinct and multiples of 4, so 6-bit round trips are exact.
    uint8_t playpal[768];
    for(int j=0;j<256;++j) {playpal[j*3]=(uint8_t)((j&7)*32);playpal[j*3+1]=(uint8_t)(((j>>3)&7)*32);playpal[j*3+2]=(uint8_t)(((j>>6)&3)*84);}
    // The KVX palette is the PLAYPAL in 6 bits, except indices 1-5 point at other PLAYPAL entries: 1->10, 2->77, 3->200, 4->0, 5->255.
    uint8_t kvxPal[768];
    for(int i=0;i<768;++i)kvxPal[i]=playpal[i]>>2;
    const int target[6]={0,10,77,200,0,255};
    for(int i=1;i<=5;++i)for(int c=0;c<3;++c)kvxPal[i*3+c]=playpal[target[i]*3+c]>>2;

    // 2x2x3: cell (0,0) two voxels, (0,1) one, (1,0) empty, (1,1) two in separate slabs.
    std::vector<std::vector<Cell>> cells(2,std::vector<Cell>(2));
    cells[0][0]={{0,{1,2},FACE_NEG_X|FACE_NEG_Y|FACE_NEG_Z|FACE_POS_Z}};
    cells[0][1]={{1,{3},0x3F}};
    cells[1][1]={{0,{4},FACE_NEG_Z},{2,{5},FACE_POS_Z}};
    std::vector<uint8_t> kvx=makeKvx(2,2,3,cells,kvxPal);

    // Dimensions, pivot, voxel count, remapped colours and cull flags.
    VoxelModel m;
    m.scale=2;m.angleOffset=45;m.spin=7;m.placedSpin=8;m.droppedSpin=9;m.name="keep.kvx";
    check(parseKvx(kvx.data(),kvx.size(),playpal,m),"A well-formed KVX must parse");
    check(m.xs==2&&m.ys==2&&m.zs==3,"Dimensions must come from the header");
    check(std::fabs(m.px-1.0f)<1e-6f&&std::fabs(m.py-2.0f)<1e-6f&&std::fabs(m.pz-1.5f)<1e-6f,"Pivot must be the header values over 256");
    check(m.voxels.size()==5,"Five surface voxels must be stored");
    const Voxel expect[5]={
        {0,0,0,10,FACE_NEG_X|FACE_NEG_Y|FACE_NEG_Z},   // a slab's top face is its first voxel's, its bottom its last's
        {0,0,1,77,FACE_NEG_X|FACE_NEG_Y|FACE_POS_Z},
        {0,1,1,200,0x3F},
        {1,1,0,0,FACE_NEG_Z},
        {1,1,2,255,FACE_POS_Z}};
    for(int i=0;i<5;++i) {
        const Voxel &v=m.voxels[i];
        check(v.x==expect[i].x&&v.y==expect[i].y&&v.z==expect[i].z,"Voxel position must follow the slabs");
        check(v.colour==expect[i].colour,"Colours must be remapped to PLAYPAL");
        check(v.faces==expect[i].faces,"Cull flags must be kept");
    }
    check(m.scale==2&&m.angleOffset==45&&m.spin==7&&m.placedSpin==8&&m.droppedSpin==9&&m.name=="keep.kvx","Caller-set fields must survive parsing");

    // overridePalette keeps the raw indices.
    VoxelModel raw;
    check(parseKvx(kvx.data(),kvx.size(),playpal,raw,true),"overridePalette must still parse");
    check(raw.voxels[0].colour==1&&raw.voxels[1].colour==2&&raw.voxels[2].colour==3&&raw.voxels[3].colour==4&&raw.voxels[4].colour==5,"overridePalette must keep the KVX indices");

    // A palette that matches PLAYPAL leaves colours alone.
    uint8_t same[768];
    for(int i=0;i<768;++i)same[i]=playpal[i]>>2;
    std::vector<uint8_t> identity=makeKvx(2,2,3,cells,same);
    VoxelModel id;
    check(parseKvx(identity.data(),identity.size(),playpal,id),"A KVX with matching palette must parse");
    check(id.voxels[0].colour==1&&id.voxels[4].colour==5,"Matching palettes must not remap colours");

    // Malformed input fails: too short for a header and palette, and zero size.
    VoxelModel bad;
    check(!parseKvx(kvx.data(),100,playpal,bad),"Data shorter than header and palette must fail");
    std::vector<uint8_t> zero=kvx;
    put32(zero,12,0);
    check(!parseKvx(zero.data(),zero.size(),playpal,bad),"A zero dimension must fail");

    // VOXELDEF: comments, all-frames and per-frame sprites, keys in any case, bare OverridePalette.
    const char *def=R"VD(
// a sample pack entry
TROO = "troo.kvx" { Scale = 0.5 AngleOffset = -90 Spin = 4 }
/* per-frame entry */
TROOA, TROOB = "imp.kvx" {
    scale = 2.0
    PlacedSpin = 3
    DroppedSpin=-5
    OverridePalette
}
)VD";
    std::vector<VoxelDef> defs;
    check(parseVoxeldef(def,defs),"A well-formed VOXELDEF must parse");
    check(defs.size()==3,"Each sprite in the list must get an entry");
    check(defs[0].sprite=="TROO"&&defs[0].file=="troo.kvx","An all-frames sprite must keep its name and file");
    check(defs[0].scale==0.5f&&defs[0].angleOffset==-90&&defs[0].spin==4&&defs[0].placedSpin==0&&defs[0].droppedSpin==0&&!defs[0].overridePalette,"All-frames entry keys must parse");
    check(defs[1].sprite=="TROOA"&&defs[1].file=="imp.kvx"&&defs[2].sprite=="TROOB"&&defs[2].file=="imp.kvx","Sprite names must be upper case, one entry each");
    check(defs[1].scale==2.0f&&defs[1].placedSpin==3&&defs[1].droppedSpin==-5&&defs[1].overridePalette,"Per-frame entry keys must parse");
    check(defs[2].scale==2.0f&&defs[2].overridePalette,"Second sprite must share the block");

    // Cheello's pack: extensionless and folder-prefixed files, and semicolon-ended properties from other packs.
    const char *cheello=R"VD(
possa = "possa" {}
megae = "voxels/Mega_Shell.kvx" { PlacedSpin = 15; AngleOffset = 270; }
)VD";
    std::vector<VoxelDef> more;
    check(parseVoxeldef(cheello,more),"Cheello's VOXELDEF must parse");
    check(more.size()==2&&more[0].sprite=="POSSA"&&more[0].file=="possa.kvx","An extensionless file must name its .kvx");
    check(more[1].file=="mega_shell.kvx"&&more[1].placedSpin==15&&more[1].angleOffset==270,"A folder-prefixed file and semicolons must parse");

    std::printf("voxel-kvx-loader: ok\n");
    return 0;
}
