// Pin a joint view per exposure. Only committed keyframes are published.
// This plug-in leaves the map's own lifetime, revision and retirement checks intact.
#include "JointMap.h"
#include "KeyFrame.h"
#include <dlfcn.h>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <cstdlib>
#include <algorithm>
namespace joint {
namespace {
template<class F> F original(const char* name){
    auto p=dlsym(RTLD_NEXT,name);
    if(!p) throw std::runtime_error(name);
    return reinterpret_cast<F>(p);
}
using View=std::shared_ptr<const Snapshot>;
using Reader=View(*)(uint64_t,int64_t);
View latest(uint64_t id){
    static auto fn=original<Reader>("_ZN5joint4readEml");
    return fn(id,-1);
}
thread_local int64_t frameStamp=0;
struct Views {
    std::map<int,View> committed, pinned;
    int first=-1;
};
struct Registry {
    std::vector<int64_t> stamps;
    std::mutex mutex;
    std::map<uint64_t,Views> maps;
    std::ofstream log;
    Registry(){
        std::ifstream in(std::getenv("N29_STAMPS"));
        int64_t s;
        while(in>>s) stamps.push_back(s);
        if(stamps.empty()||!std::is_sorted(stamps.begin(),stamps.end()))throw std::runtime_error("invalid camera schedule");
        log.open(std::string(std::getenv("LVI_BA_EXPORT_DIR"))+"/snapshot_activation.csv");
        log<<"kind,map,raw,source,sequence,latest\n";
    }
    int raw(int64_t s)const{
        auto it=std::lower_bound(stamps.begin(),stamps.end(),s-2000);
        return it==stamps.end()||*it>s+2000?-1:int(it-stamps.begin());
    }
};
Registry& registry(){static Registry r;return r;}
}
void exposure(int64_t s){
    static auto fn=original<decltype(&exposure)>("_ZN5joint8exposureEl");
    frameStamp=s;
    fn(s);
}
void reset(uint64_t id){
    static auto fn=original<decltype(&reset)>("_ZN5joint5resetEm");
    fn(id);
    auto& r=registry();std::lock_guard<std::mutex> l(r.mutex);r.maps.erase(id);
}
void publish(Map* m,KeyFrame* k,LviMapLineStore& store,const std::set<KeyFrame*>& live,int change,bool fuse){
    static auto fn=original<decltype(&publish)>("_ZN5joint7publishEPN9ORB_SLAM33MapEPNS0_8KeyFrameERNS0_15LviMapLineStoreERKSt3setIS4_St4lessIS4_ESaIS4_EEib");
    fn(m,k,store,live,change,fuse);
    auto id=m->GetId();auto snap=latest(id);
    auto& r=registry();int raw=r.raw(std::llround(k->mTimeStamp*1e9));
    if(!snap||raw<1)throw std::runtime_error("unregistered keyframe exposure");
    std::lock_guard<std::mutex> l(r.mutex);
    auto& v=r.maps[id];
    if(v.first<0)v.first=raw;
    v.committed[raw]=snap;
    while(v.committed.size()>12)v.committed.erase(v.committed.begin());
    r.log<<"publish,"<<id<<','<<raw<<','<<raw<<','<<snap->sequence<<','<<snap->sequence<<std::endl;
}
View read(uint64_t id,int64_t s){
    if(!s)s=frameStamp;
    if(s<=0)return latest(id);
    auto& r=registry();int raw=r.raw(s);
    if(raw<1)throw std::runtime_error("unregistered frame exposure");
    std::lock_guard<std::mutex> l(r.mutex);
    auto& v=r.maps[id];auto old=v.pinned.find(raw);
    if(old!=v.pinned.end())return old->second;
    auto p=v.committed.upper_bound(raw-2);
    View chosen;int source=0;
    if(p!=v.committed.begin()){
        --p;source=p->first;chosen=p->second;
    }else if(raw==v.first+1 && v.committed.count(v.first)){
        source=v.first;chosen=v.committed.at(source);
    }
    v.pinned.emplace(raw,chosen);
    while(v.pinned.size()>32)v.pinned.erase(v.pinned.begin());
    r.log<<"read,"<<id<<','<<raw<<','<<source<<','<<(chosen?chosen->sequence:0)<<','<<(v.committed.empty()?0:v.committed.rbegin()->second->sequence)<<std::endl;
    return chosen;
}
}
