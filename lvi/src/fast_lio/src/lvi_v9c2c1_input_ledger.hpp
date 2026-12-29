#pragma once
// V9-C2C1: original, timestamped measurement retention and provenance checks.
// This ledger NEVER updates the production ESIKF or ikd-Tree.
// Type-erased shared_ptrs retain immutable raw ROS messages, processed pre-deskew
// clouds, calibrated IMU messages, and full visual payloads without ROS dependencies.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace lvi_v9c2c1 {
struct Scan {
    int64_t begin=0,end=0;
    uint64_t raw_points=0, pre_points=0, scan_id=0;
    size_t payload_bytes=0;
    const void* pre_identity=nullptr;
    std::shared_ptr<const void> raw, predskew;
    bool synced=false, committed=false, claimed=false;
};
struct Imu {
    int64_t stamp=0;
    std::shared_ptr<const void> payload;
};
struct Visual {
    int64_t stamp=0;
    uint64_t frame=0;
    std::string world_frame;
    std::shared_ptr<const void> payload;
};
struct Audit {
    bool found=false, has_payload=false, synced=false, committed=false;
    bool imu_bracket=false, imu_gap_ok=false;
    uint64_t scan_id=0, raw_points=0, pre_points=0;
    size_t imu_in_window=0, buffered_scans=0, buffered_imu=0, buffered_visual=0;
    int64_t max_imu_gap_ns=0;
    const char* gate="MISSING";
};
struct Stats {
    uint64_t lidar_rx=0, visual_rx=0, imu_rx=0, lidar_evicted=0,
             visual_evicted=0, imu_evicted=0, clocks_reset=0,
             sync_miss=0, commit_miss=0, duplicate_lidar=0,
             bytes_evicted=0, out_of_order_visual=0;
    size_t scans=0, imu=0, visual=0, bytes=0;
};
class Ledger {
public:
    static constexpr size_t kMaxScans=16;
    static constexpr size_t kMaxBytes=64u*1024u*1024u;
    static constexpr size_t kMaxImu=1400;
    static constexpr size_t kMaxVisual=48;
    static constexpr int64_t kMaxAgeNs=2'000'000'000LL; // 2s; C0 watermark is 300ms
    // Original ROS2 CustomMsg is a deep copy; the pre-deskew cloud is shared
    // with FAST-LIO2's existing callback/sync_packages buffer.
    bool onLidar(int64_t begin, uint64_t raw_points, uint64_t pre_points,
                 size_t bytes, std::shared_ptr<const void> raw,
                 std::shared_ptr<const void> predskew, const void* pre_id) {
        std::lock_guard<std::mutex> lk(mu_);
        if(begin<=0 || !raw || !predskew || !pre_id)return false;
        if(!scans_.empty() && begin<=scans_.back().begin) {
            if(begin==scans_.back().begin){++st_.duplicate_lidar;return false;}
            resetLocked(); ++st_.clocks_reset;
        }
        Scan s; s.begin=begin;s.raw_points=raw_points;s.pre_points=pre_points;
        s.payload_bytes=bytes;s.raw=std::move(raw);s.predskew=std::move(predskew);
        s.pre_identity=pre_id;
        scans_.push_back(std::move(s));st_.bytes+=bytes;++st_.lidar_rx;
        while(scans_.size()>kMaxScans || st_.bytes>kMaxBytes ||
              (scans_.size()>1 && begin-scans_.front().begin>kMaxAgeNs)) evictScan();
        return true;
    }
    bool onImu(int64_t stamp, std::shared_ptr<const void> raw) {
        std::lock_guard<std::mutex> lk(mu_);
        if(stamp<=0 || !raw)return false;
        if(!imu_.empty() && stamp<imu_.back().stamp) {
            imu_.clear();++st_.clocks_reset;
        }
        if(!imu_.empty() && stamp==imu_.back().stamp) return false;
        imu_.push_back(Imu{stamp,std::move(raw)});++st_.imu_rx;
        while(imu_.size()>kMaxImu ||
              (imu_.size()>1 && stamp-imu_.front().stamp>8*kMaxAgeNs)) {
            imu_.pop_front();++st_.imu_evicted;
        }
        return true;
    }
    bool onVisual(int64_t stamp, uint64_t frame, const std::string& world,
                  std::shared_ptr<const void> payload) {
        std::lock_guard<std::mutex> lk(mu_);
        if(stamp<=0 || !payload)return false;
        if(!visuals_.empty() && stamp<visuals_.back().stamp)
            ++st_.out_of_order_visual; // callbacks may arrive out of order
        visuals_.push_back(Visual{stamp,frame,world,std::move(payload)});
        ++st_.visual_rx;
        while(visuals_.size()>kMaxVisual ||
              (visuals_.size()>1 && stamp-visuals_.front().stamp>4*kMaxAgeNs)) {
            visuals_.pop_front();++st_.visual_evicted;
        }
        return true;
    }
    // Called after sync_packages() returns true, BEFORE p_imu->Process().
    bool onSynced(int64_t begin,int64_t end,const void* pre_id) {
        std::lock_guard<std::mutex> lk(mu_);
        for(auto &s:scans_)if(s.begin==begin && s.pre_identity==pre_id){
            if(s.synced && s.end!=end){++st_.sync_miss;return false;}
            s.end=end;s.synced=true;return true;
        }
        ++st_.sync_miss;return false;
    }
    // Called AFTER C2C0 has acknowledged the REAL map commit.
    bool onCommitted(int64_t end,uint64_t scan_id) {
        std::lock_guard<std::mutex> lk(mu_);
        for(auto &s:scans_)if(s.synced && s.end==end){
            if(s.committed){++st_.commit_miss;return false;}
            s.committed=true;s.scan_id=scan_id;return true;
        }
        ++st_.commit_miss;return false;
    }
    Audit inspectLidar(int64_t end)const {
        std::lock_guard<std::mutex> lk(mu_);
        Audit a=baseLocked();
        for(const auto& s:scans_)if(s.synced && s.end==end){
            a.found=true;a.has_payload=bool(s.raw)&&bool(s.predskew);
            a.synced=s.synced;a.committed=s.committed;
            a.scan_id=s.scan_id;a.raw_points=s.raw_points;a.pre_points=s.pre_points;
            imuCheckLocked(s.begin,s.end,a);
            a.gate=!a.has_payload?"NO_RAW":!a.committed?"NOT_COMMITTED":
                   !a.imu_bracket?"NO_IMU_BRACKET":!a.imu_gap_ok?"IMU_GAP":"INPUT_READY";
            return a;
        }
        a.gate="NO_LIDAR_INPUT";return a;
    }
    Audit inspectVisual(int64_t stamp,uint64_t frame)const {
        std::lock_guard<std::mutex> lk(mu_);
        Audit a=baseLocked();
        for(const auto &v:visuals_)if(v.stamp==stamp && v.frame==frame){
            a.found=true;a.has_payload=bool(v.payload);
            // Check the actual scan interval and its nearest boundary samples,
            // not an artificial +/-10ms extension around the exposure.
            int64_t begin=stamp;
            for(const auto& scan:scans_)if(scan.synced && scan.end==stamp){begin=scan.begin;break;}
            imuCheckLocked(begin,stamp,a);
            a.gate=!a.has_payload?"NO_VIS_PAYLOAD":!a.imu_bracket?"NO_IMU_BRACKET":
                   !a.imu_gap_ok?"IMU_GAP": "INPUT_READY_UNVERIFIED_FRAME";
            return a;
        }
        a.gate="NO_VIS_INPUT";return a;
    }

    // C2C2: atomic pre-update ownership claim; unlike fetchLidar(), this
    // intentionally requires NOT committed.  The pointer identity is the
    // exact predskew cloud that sync_packages handed to FAST-LIO2.
    bool acquireForUpdate(int64_t begin,int64_t end,const void* pre_id,Scan &out){
        std::lock_guard<std::mutex> lk(mu_);
        for(auto &s:scans_)if(s.begin==begin && s.end==end && s.pre_identity==pre_id){
            if(!s.synced || s.committed || s.claimed || !s.raw || !s.predskew)return false;
            s.claimed=true;out=s;return true;
        }
        return false;
    }
    // Immutable original payload access for the next-stage single time-owner.
    // Returned shared_ptrs preserve lifetime even if the bounded queue evicts.
    bool fetchLidar(int64_t end, Scan &out)const {
        std::lock_guard<std::mutex> lk(mu_);
        for(const auto &s:scans_)if(s.synced && s.end==end && s.committed){
            out=s;return bool(out.raw) && bool(out.predskew);
        }
        return false;
    }
    bool fetchVisual(int64_t stamp,uint64_t frame,Visual &out)const {
        std::lock_guard<std::mutex> lk(mu_);
        for(const auto &v:visuals_)if(v.stamp==stamp && v.frame==frame){
            out=v;return bool(out.payload);
        }
        return false;
    }
    bool fetchImuWindow(int64_t begin,int64_t end,std::vector<Imu> &out)const {
        std::lock_guard<std::mutex> lk(mu_);
        out.clear();
        if(begin<=0 || end<begin || imu_.empty())return false;
        Imu left;bool have_left=false,have_right=false;
        for(const auto &v:imu_)if(v.stamp<=begin){left=v;have_left=true;}
        if(!have_left || begin-left.stamp>30'000'000LL)return false;
        out.push_back(left);
        for(const auto &v:imu_)if(v.stamp>begin && v.stamp<=end)out.push_back(v);
        for(const auto &v:imu_)if(v.stamp>=end){
            if(out.back().stamp!=v.stamp)out.push_back(v);
            have_right=true;break;
        }
        if(!have_right || out.back().stamp-end>30'000'000LL){out.clear();return false;}
        for(size_t i=1;i<out.size();++i)if(out[i].stamp-out[i-1].stamp>30'000'000LL){
            out.clear();return false;
        }
        return true;
    }
    Stats stats()const {
        std::lock_guard<std::mutex> lk(mu_);
        auto r=st_;r.scans=scans_.size();r.imu=imu_.size();r.visual=visuals_.size();return r;
    }
private:
    void imuCheckLocked(int64_t begin,int64_t end,Audit &a)const {
        if(begin<=0 || end<begin || imu_.empty())return;
        int64_t prev=0,left=0,right=0,max_gap=0;
        for(const auto& x:imu_) {
            const auto t=x.stamp;
            if(t<=begin)left=t;
            if(t>=end && !right)right=t;
            if(t>=begin && t<=end){
                ++a.imu_in_window;
                if(prev>0)max_gap=std::max(max_gap,t-prev);
                prev=t;
            }
        }
        a.imu_bracket=left>0 && right>0 && begin-left<=30'000'000LL && right-end<=30'000'000LL;
        a.max_imu_gap_ns=max_gap;
        // Boundary gaps are also checked; a coincident sample is okay.
        if(a.imu_bracket){
            int64_t prev_t=left;
            for(const auto& x:imu_)if(x.stamp>left && x.stamp<=right){
                max_gap=std::max(max_gap,x.stamp-prev_t);prev_t=x.stamp;
            }
            a.max_imu_gap_ns=max_gap;
            a.imu_gap_ok=max_gap<=30'000'000LL;
        }
    }
    Audit baseLocked()const {Audit a;a.buffered_scans=scans_.size();
        a.buffered_imu=imu_.size();a.buffered_visual=visuals_.size();return a;}
    void evictScan(){
        st_.bytes-=std::min(st_.bytes,scans_.front().payload_bytes);
        st_.bytes_evicted+=scans_.front().payload_bytes;
        scans_.pop_front();++st_.lidar_evicted;
    }
    void resetLocked(){
        scans_.clear();visuals_.clear();st_.bytes=0;
    }
    mutable std::mutex mu_;
    std::deque<Scan> scans_;
    std::deque<Imu> imu_;
    std::deque<Visual> visuals_;
    Stats st_;
};
}  // namespace lvi_v9c2c1
