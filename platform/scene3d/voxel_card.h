/* Voxel cards: a voxel model drawn into a square palette picture by an orthographic camera (voxel_card.cpp), the
   way a ragdoll is (ragdollCard), so addThing draws it as an upright card with everything a sprite gets.
   The card's x and y are 0 and top is measured from the model's pivot on the floor (z 0): the caller adds the
   thing's origin and floor. world is the square's side in map units (size pixels, 1 or 2 a unit): the quad is
   world wide (half either side of the middle) and world tall, top down to top-world. */
#pragma once
#include "ragdoll.h"
#include "voxels.h"

namespace doom3d {
// A pose for a model's voxels: where each one's middle is (index as VoxelModel::voxels), in map units from the
// pivot, in the model's own axes (x right, y forward as KVX has them, z UP), turned by the card's facing as the
// whole model is. Used by falls and ragdolls, which move the voxels about.
struct VoxelPose { std::vector<V3> positions; };
// facing: the thing's angle minus the view's. pitch: degrees the camera looks down, 0-30.
// pose null: a shared card, drawn once per (model, 1024th of a turn, degree of pitch, mirror) and kept (LRU, 512;
// F4's Voxel styles at a 256th of a turn and 2 degrees).
// pose set: ownKey (from voxelNewKey) names the thing's own card, drawn again each call; voxelDropKey frees it.
RagdollCard voxelCard(const VoxelModel &model,angle_t facing,float pitch,bool mirror,const VoxelPose *pose=nullptr,int ownKey=0);
// At level load, after loadVoxels: every model the level's things show (each frame of their sprites), so the
// workers build their Voxel style data ahead of the first card.
void voxelPrepareLevel();
int voxelNewKey();
void voxelDropKey(int key);
void voxelTest();    // -voxeltest: a contact sheet of every loaded model at 8 facings, voxeltest.png
}
