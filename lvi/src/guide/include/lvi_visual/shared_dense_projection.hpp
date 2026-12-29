#pragma once

#include "LviDenseDepthBridge.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>

namespace lvi_visual {
// Keeps projected maps only long enough for the two asynchronous consumers.
// The maps are immutable after publication; cv::Mat copies share their storage.
class SharedDenseProjection {
    struct Entry {
        lvi_depth::LviDenseQuery query;
        lvi_depth::LviDenseReply reply;
        bool done=false, success=false;
    };
    std::mutex mutex_;
    std::condition_variable ready_;
    std::deque<std::shared_ptr<Entry>> entries_;
    static bool same_mat(const cv::Mat& a,const cv::Mat& b) {
        if(a.empty() || b.empty()) return a.empty() && b.empty();
        return a.size()==b.size() && a.type()==b.type() && cv::norm(a,b,cv::NORM_INF)<=1e-9;
    }
    static bool same_projection(const lvi_depth::LviDenseQuery& a,const lvi_depth::LviDenseQuery& b) {
        return std::abs(a.stamp-b.stamp)<=0.5e-6 && std::abs(a.readyStamp-b.readyStamp)<=0.5e-6 &&
            a.width==b.width && a.height==b.height && a.margin==b.margin &&
            a.minZ==b.minZ && a.maxZ==b.maxZ && same_mat(a.K,b.K) && same_mat(a.D,b.D) &&
            same_mat(a.Rwc,b.Rwc) && same_mat(a.twc,b.twc);
    }
public:
    template<typename Fetch>
    bool read(const lvi_depth::LviDenseQuery& query,lvi_depth::LviDenseReply& reply,
              std::chrono::milliseconds timeout,Fetch&& fetch,bool& reused) {
        reused=false;
        std::shared_ptr<Entry> entry;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            auto existing=std::find_if(entries_.begin(),entries_.end(),
                [&](const auto& item){return same_projection(item->query,query);});
            if(existing!=entries_.end()) {
                entry=*existing;
                reused=true;
                if(!ready_.wait_for(lock,timeout,[&]{return entry->done;})) return false;
                if(entry->success) reply=entry->reply;
                return entry->success;
            }
            entry=std::make_shared<Entry>();
            entry->query=query;
            entries_.push_back(entry);
        }
        const auto finish=[&](bool success) {
            {
                std::lock_guard<std::mutex> lock(mutex_);
                entry->success=success;
                entry->done=true;
                if(success) {
                    entry->reply=reply;
                } else {
                    entries_.erase(std::remove(entries_.begin(),entries_.end(),entry),entries_.end());
                }
                while(entries_.size()>6) {
                    auto oldest=std::find_if(entries_.begin(),entries_.end(),
                        [](const auto& item){return item->done;});
                    if(oldest==entries_.end()) break;
                    entries_.erase(oldest);
                }
            }
            ready_.notify_all();
        };
        bool success;
        try {
            success=fetch(query,reply,timeout);
        } catch(...) {
            finish(false);
            throw;
        }
        finish(success);
        return success;
    }
};
}
