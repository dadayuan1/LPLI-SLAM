#pragma once
namespace lidar_guided_orb {
inline bool shouldSaveVisualSample(bool enabled,bool class_ok,int frame,int last_frame,
                                   int count,int max_count,int min_gap){
  return enabled && class_ok && count<max_count && (frame-last_frame)>=min_gap;
}
} // namespace lidar_guided_orb
