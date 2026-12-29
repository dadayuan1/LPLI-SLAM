#pragma once
#include <cstdint>
#include <map>
#include <set>
#include <stdexcept>
namespace ORB_SLAM3 { class KeyFrame; }
namespace joint {
// Single writer under the owning Map mutex. Keep this outside the serialized
// line store: the existing ORB library owns and allocates Map objects.
struct LineIndex {
    using Ids=std::set<uint64_t>;
    std::map<uint64_t,Ids> byFrame;
    std::map<uint64_t,ORB_SLAM3::KeyFrame*> frames;
    // Includes erased IDs until the next snapshot commits their retirement.
    Ids dirty;
    bool initialized=false;
    uint64_t epoch=0;
    const Ids& ids(uint64_t k) const {
        static const Ids empty;
        auto it=byFrame.find(k);
        return it==byFrame.end()?empty:it->second;
    }
    void add(uint64_t k,uint64_t id){
        if(!byFrame[k].insert(id).second)throw std::logic_error("duplicate reverse line observation");
        dirty.insert(id);
    }
    void drop(uint64_t k,uint64_t id){
        auto it=byFrame.find(k);
        if(it==byFrame.end() || it->second.erase(id)!=1)throw std::logic_error("missing reverse line observation");
        if(it->second.empty())byFrame.erase(it);
        dirty.insert(id);
    }
    template<class Lines> void sync(uint64_t revision,const Lines& lines){
        if(initialized && epoch==revision)return;
        // Re-enter here only after reload, clear or an all-map geometry update.
        byFrame.clear();dirty.clear();
        for(const auto& l:lines){
            for(const auto& obs:l.second.observations)add(obs.first,l.first);
        }
        initialized=true;epoch=revision;
    }
};
LineIndex& lineIndex(const void* owner);
}
