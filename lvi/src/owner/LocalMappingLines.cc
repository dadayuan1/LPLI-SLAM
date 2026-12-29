#include "LviLocalMappingLines.h"
#include "LviKfTiming.h"
#include <mutex>
#include <condition_variable>
#include <map>
#include <set>
#include <fstream>
#include <cstdlib>
#include <stdexcept>
#include <sys/syscall.h>
#include <unistd.h>
namespace lvi_local_mapping {
namespace {
struct Key {ORB_SLAM3::Map* map;uint64_t revision;int64_t stamp;
 bool operator<(const Key& b)const{return std::tie(map,revision,stamp)<std::tie(b.map,b.revision,b.stamp);}};
std::mutex mu,log_mu;std::condition_variable cv;
std::map<Key,LinePacket> pending;std::set<Key> consumed;
std::map<ORB_SLAM3::Map*,uint64_t> generation;
}
bool enabled(){const auto* p=std::getenv("LVI_LOCAL_MAPPING_LINES");return p && std::string(p)=="1";}
bool publish(ORB_SLAM3::Map* map,uint64_t revision,ORB_SLAM3::LviLineFrame frame){
 const Key key{map,revision,std::llround(frame.timestamp*1e9)};
 std::lock_guard<std::mutex> lock(mu);
 for(const auto& k:consumed)if(k.map==map && k.revision==revision && std::llabs(k.stamp-key.stamp)<=2000)return false;
 for(const auto& p:pending)if(p.first.map==map && p.first.revision==revision && std::llabs(p.first.stamp-key.stamp)<=2000)return false;
 if(pending.size()>=256)throw std::runtime_error("LOCAL_MAPPING_LINE_QUEUE_OVERFLOW");
 const auto matches=frame.matches.size(),seeds=frame.seeds.size();
 LinePacket packet;packet.revision=revision;packet.frame=std::move(frame);packet.enqueue_ns=lvi_kf_detail::now();packet.matches=matches;packet.seeds=seeds;
 pending.emplace(key,std::move(packet));cv.notify_all();return true;
}
LinePacket take(ORB_SLAM3::Map* map,uint64_t revision,int64_t stamp){
 std::unique_lock<std::mutex> lock(mu);const auto epoch=generation[map];
 auto find=[&]{auto it=pending.lower_bound({map,revision,stamp-2000});
  return it!=pending.end() && it->first.map==map && it->first.revision==revision && std::llabs(it->first.stamp-stamp)<=2000?it:pending.end();};
 if(!cv.wait_for(lock,std::chrono::seconds(2),[&]{return generation[map]!=epoch || find()!=pending.end();}))
  throw std::runtime_error("LOCAL_MAPPING_LINE_PACKET_TIMEOUT stamp="+std::to_string(stamp));
 if(generation[map]!=epoch)throw std::runtime_error("LOCAL_MAPPING_LINE_MAP_CANCELLED");
 auto it=find();auto packet=std::move(it->second);const auto key=it->first;pending.erase(it);consumed.insert(key);
 // Keep a bounded duplicate guard; no queued KF result is silently dropped.
 while(consumed.size()>512)consumed.erase(consumed.begin());
 return packet;
}
void cancel(ORB_SLAM3::Map* map){
 std::lock_guard<std::mutex> lock(mu);++generation[map];
 for(auto it=pending.begin();it!=pending.end();)if(it->first.map==map)it=pending.erase(it);else ++it;
 for(auto it=consumed.begin();it!=consumed.end();)if(it->map==map)it=consumed.erase(it);else ++it;
 cv.notify_all();
}
void record(uint64_t kf,int64_t stamp,const LinePacket& packet,int64_t wait_begin,int64_t wait_end,int64_t commit_begin,int64_t commit_end){
 const auto* dir=std::getenv("LVI_BA_EXPORT_DIR");if(!dir)return;
 std::lock_guard<std::mutex> lock(log_mu);static std::ofstream out(std::string(dir)+"/local_mapping_point_line.csv");static bool head=false;
 if(!head){out<<"kf_id,stamp_ns,thread_id,profile_kf_id,line_enqueue_ns,wait_begin_ns,wait_end_ns,line_commit_begin_ns,line_commit_end_ns,line_matches,line_seeds,profile_active\n";head=true;}
 const auto& p=lvi_kf_detail::current;
 out<<kf<<','<<stamp<<','<<syscall(SYS_gettid)<<','<<p.id<<','<<packet.enqueue_ns<<','<<wait_begin<<','<<wait_end<<','<<commit_begin<<','<<commit_end<<','<<packet.matches<<','<<packet.seeds<<','<<p.active<<'\n'<<std::flush;
}
}
