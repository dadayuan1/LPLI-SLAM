#pragma once
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <thread>
#include <utility>

namespace lvi_visual {
// One producer (ROS subscription), one worker (image preparation + backend
// submission). Drop OLDEST pending frames to avoid unbounded camera latency.
// Does not change internal ORB-SLAM3 queues; instrument those separately.
template <typename Task>
class LatestFrameWorker {
public:
  using Consume=std::function<void(Task&&)>;
  LatestFrameWorker(size_t capacity,Consume consume)
    : capacity_(capacity?capacity:1),consume_(std::move(consume)),
      thread_([this](){run();}) {}
  LatestFrameWorker(const LatestFrameWorker&)=delete;
  LatestFrameWorker& operator=(const LatestFrameWorker&)=delete;
  ~LatestFrameWorker(){stop();}
  bool submit(Task&& task){
    {
      std::lock_guard<std::mutex> lk(m_);
      if(stop_) return false;
      if(q_.size()>=capacity_){q_.pop_front(); ++dropped_;}
      q_.emplace_back(std::move(task));
    }
    cv_.notify_one();
    return true;
  }
  uint64_t dropped() const {std::lock_guard<std::mutex> lk(m_); return dropped_;}
  size_t pending() const {std::lock_guard<std::mutex> lk(m_); return q_.size();}
  void stop(){
    {
      std::lock_guard<std::mutex> lk(m_);
      stop_=true;
      q_.clear();
    }
    cv_.notify_all();
    if(thread_.joinable())thread_.join();
  }
private:
  void run(){
    for(;;){
      Task task;
      {
        std::unique_lock<std::mutex> lk(m_);
        cv_.wait(lk,[this](){return stop_||!q_.empty();});
        if(stop_)return;
        task=std::move(q_.front());q_.pop_front();
      }
      consume_(std::move(task));
    }
  }
  const size_t capacity_;
  Consume consume_;
  mutable std::mutex m_;
  std::condition_variable cv_;
  std::deque<Task> q_;
  bool stop_=false;
  uint64_t dropped_=0;
  std::thread thread_;
};
} // namespace lvi_visual
