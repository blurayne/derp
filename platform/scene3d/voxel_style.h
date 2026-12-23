/* Voxel styles: the presets of the voxel lab (tests/voxel_styles.html, its "Raw voxels" tab), drawn on the CPU
   into a voxel card with the lab's own algorithms (voxel_style.cpp). Style 0 is the card's original look
   (voxel_card.cpp raster, COLORMAP shading); 1 on are the lab's presets in its order, its own defaults first. */
#pragma once
#include "voxel_card.h"

namespace doom3d {
// A picture drawn: size square, two bytes a pixel (colour, alpha), k pixels a map unit, the card's centre at up
// (from the pivot), the row and column of the pivot.
struct Raster { int size=0;float k=1,up=0,pivotRow=0,pivotColumn=0;std::vector<byte> pixels; };

constexpr int voxelStyles=11;
const char *voxelStyleName(int style);
// The model in a style (1 on), facing turned by turn and seen from pitch (radians) as voxel_card.cpp's raster
// sees it, the picture mirrored when mirror. playpal: 768 bytes kept for the whole run. Safe on any thread: the
// model's style data (mesh, fills, views) is built by the first caller and shared. False for an empty model.
bool voxelStyled(const VoxelModel &m,int style,float turn,float pitch,bool mirror,const byte *playpal,Raster &out);
void voxelStyleForget();    // drop every model's style data (the style changed); drawing in progress keeps its own
// Build the model's style data now (the slow part of its first card; each further facing is quick), unless the
// data kept is three quarters of its room already. True if it is built.
bool voxelStylePrepare(const VoxelModel &m,int style,const byte *playpal);
void voxelStyleStats(size_t &models,size_t &bytes);   // the models' style data kept, and its size
}
