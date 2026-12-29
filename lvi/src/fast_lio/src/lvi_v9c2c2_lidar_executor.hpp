#pragma once
// V9-C2C2: one-owner, LiDAR-only packet scheduler.  No second ESIKF.
// The queue does not create an independent state: the original FAST-LIO2
// IMU_Processing, LiDAR measurement update, and ikd-Tree all remain in one call.
#include <cstdint>
#include <deque>
#include <functional>
#include <utility>

namespace lvi_v9c2c2 {
template<class Packet> class Scheduler {
public:
    static constexpr std::size_t kMaxPending=16;
    bool enqueue(Packet&& packet, std::int64_t begin_ns, std::int64_t end_ns) {
        if(begin_ns<=0 || end_ns<=begin_ns || end_ns<=last_ingested_ns_ ||
           pending_.size()>=kMaxPending)return false;
        Entry e; e.packet=std::move(packet);e.begin_ns=begin_ns;e.end_ns=end_ns;
        e.ticket=++tickets_; pending_.push_back(std::move(e));last_ingested_ns_=end_ns;
        return true;
    }
    bool pop(Packet& out,std::int64_t& begin,std::int64_t& end,std::uint64_t& ticket) {
        if(pending_.empty())return false;
        Entry e=std::move(pending_.front());pending_.pop_front();
        if(e.end_ns<=last_processed_ns_)return false;
        out=std::move(e.packet);begin=e.begin_ns;end=e.end_ns;ticket=e.ticket;
        last_processed_ns_=end;return true;
    }
    // Watermark-safe pop; no claim/processing occurs until IMU has passed t+lag.
    bool popReady(std::int64_t watermark,Packet& out,std::int64_t& begin,
                  std::int64_t& end,std::uint64_t& ticket){
        if(pending_.empty() || pending_.front().end_ns>watermark)return false;
        return pop(out,begin,end,ticket);
    }
    std::int64_t oldestEndNs()const{return pending_.empty()?0:pending_.front().end_ns;}
    std::size_t pending()const{return pending_.size();}
    std::uint64_t ingested()const{return tickets_;}
    std::int64_t lastProcessedNs()const{return last_processed_ns_;}
private:
    struct Entry {Packet packet{};std::int64_t begin_ns=0,end_ns=0;
                  std::uint64_t ticket=0;};
    std::deque<Entry> pending_;
    std::int64_t last_ingested_ns_=0,last_processed_ns_=0;
    std::uint64_t tickets_=0;
};
class ScopeExit {
public:
    explicit ScopeExit(std::function<void()> fn):fn_(std::move(fn)){}
    ScopeExit(const ScopeExit&)=delete;ScopeExit& operator=(const ScopeExit&)=delete;
    ScopeExit(ScopeExit&& other) noexcept:fn_(std::move(other.fn_)){other.fn_=nullptr;}
    ~ScopeExit(){if(fn_)fn_();}
private:std::function<void()> fn_;
};
template<class F> ScopeExit atExit(F fn){return ScopeExit(std::function<void()>(std::move(fn)));}
} // namespace lvi_v9c2c2
