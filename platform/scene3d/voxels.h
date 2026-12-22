/* Voxel models (KVX, Ken Silverman's Build format) the player has installed
   beside the game (scripts/install-voxels.py), found by sprite and frame.
   Optional at runtime: with no models, voxelFor() is always null.

   Orientation (GZDoom's, which the packs are made for): KVX x is right, y
   forward (away from a viewer facing the model), z down; the pivot is in
   voxels (the file's 1/256 units, already divided); one voxel is one map unit
   times the model's scale. angleOffset is VOXELDEF's AngleOffset in degrees,
   as written; the renderer adds the engine's base turn to it (checked with
   -voxeltest) so that the model faces the thing's angle (0 is east).
   Colours are PLAYPAL indices. A voxel's faces are the sides that can be
   seen (KVX's cull flags): FACE_* below. Only surface voxels are stored.

   parseKvx and parseVoxeldef are pure (no engine state), so tests may
   include this file's source with VOXELS_PARSE_ONLY defined. */
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace doom3d {
enum { FACE_NEG_X=1,FACE_POS_X=2,FACE_NEG_Y=4,FACE_POS_Y=8,FACE_NEG_Z=16,FACE_POS_Z=32 };  // KVX's cull bits: -x left, +x right, -y front, +y back, -z top (up), +z bottom
struct Voxel { uint8_t x,y,z,colour,faces; };
struct VoxelModel {
    int xs=0,ys=0,zs=0;
    float px=0,py=0,pz=0;            // the pivot, in voxels from the model's corner
    std::vector<Voxel> voxels;
    float scale=1,angleOffset=0;     // VOXELDEF's Scale and AngleOffset
    int spin=0,placedSpin=0,droppedSpin=0;  // degrees a tic about the vertical axis (VOXELDEF's), 0 still
    std::string name;                // the file it came from, without folder
};
struct VoxelDef {
    std::string sprite,file;         // "TROOA" (one frame), "TROO" (all), or "TROOABC" (several); upper case
    float scale=1,angleOffset=0;
    int spin=0,placedSpin=0,droppedSpin=0;
    bool overridePalette=false;      // the model's colours are PLAYPAL indices already
};
// playpal: 768 bytes (8-bit RGB). overridePalette skips the remap. False on a malformed file.
bool parseKvx(const uint8_t *data,size_t size,const uint8_t playpal[768],VoxelModel &out,bool overridePalette=false);
// GZDoom's VOXELDEF: SPRITE[FRAMES] [, ...] = "file.kvx" { Scale = f AngleOffset = n Spin = n PlacedSpin = n DroppedSpin = n OverridePalette }
bool parseVoxeldef(const char *text,std::vector<VoxelDef> &out);
void loadVoxels();                                  // once after WAD init; later calls do nothing
const VoxelModel *voxelFor(int sprite,int frame);   // by the engine's sprite number and frame (no rotation); null if none
int voxelCount();
}
