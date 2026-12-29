#pragma once

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include "LviDenseDepthBridge.hpp"
#include "LviMapLine.h"
#include <opencv2/core.hpp>
#include <fstream>
#include <map>
#include <memory>
#include "lvi_visual/latest_frame_worker.hpp"

namespace upm { class ELSED; }
namespace cv { namespace line_descriptor { class BinaryDescriptor; } }

namespace lvi_visual {
class LineFrontend {
public:
    using Image = sensor_msgs::msg::Image;
    struct Pose { cv::Matx33d rotation; cv::Vec3d translation; };
    struct Observation {
        ORB_SLAM3::LviMapLineView landmark;
        cv::Vec4d image;
    };
    using Observe=std::function<void(int64_t,uint64_t,std::vector<Observation>)>;
    using ReadMap=std::function<ORB_SLAM3::LviLineMapSnapshot()>;
    using SubmitFrame=std::function<void(const ORB_SLAM3::LviLineMapSnapshot&,ORB_SLAM3::LviLineFrame)>;
    LineFrontend(rclcpp::Node& node, bool mask, std::chrono::milliseconds wait,
                 lvi_depth::LviDenseQueryFn query, ReadMap read_map, SubmitFrame submit, Observe observe);
    ~LineFrontend();
    void image(Image::ConstSharedPtr image);
    void keyframe(double stamp,uint64_t id,uint64_t map);
    void mask(Image::ConstSharedPtr mask);
    void pose(int64_t stamp, const cv::Mat& rotation, const cv::Mat& translation, bool preview);
    void lio_ready(int64_t stamp);
    void camera(const cv::Mat& k, const cv::Mat& d);
private:
    using Clock = std::chrono::steady_clock;
    struct Task {
        Image::ConstSharedPtr image;
        Clock::time_point deadline;
        bool is_keyframe=false;
        uint64_t keyframe_id=0,map_id=0;
    };
    struct Mask { Image::ConstSharedPtr image; Clock::time_point arrival; };
    void process(Task&& task);
    struct Quality { ORB_SLAM3::LviLineMapSnapshot map; ORB_SLAM3::LviLineFrame frame; cv::Mat k,d; };
    void quality(Quality data,const Pose& pose);
    std::map<int64_t,Quality> pending_quality_;
    struct CachedExtraction {
        int64_t ready_stamp=0;
        ORB_SLAM3::LviLineMapSnapshot map;
        std::vector<cv::Vec4f> lines;
        std::vector<double> salience;
        std::vector<ORB_SLAM3::LineDescriptor> descriptors;
        std::vector<bool> used;
        ORB_SLAM3::LviLineFrame associations;
    };
    std::map<int64_t,std::shared_ptr<const CachedExtraction>> extraction_cache_;

    bool mask_enabled_;
    std::chrono::milliseconds mask_wait_;
    lvi_depth::LviDenseQueryFn query_;
    ReadMap read_map_;
    SubmitFrame submit_;
    Observe observe_;
    rclcpp::Logger logger_;
    rclcpp::Publisher<Image>::SharedPtr overlay_;
    std::mutex mutex_,process_mutex_;
    std::map<int64_t,Image::ConstSharedPtr> images_;
    std::condition_variable ready_;
    std::map<int64_t, Mask> masks_;
    std::map<int64_t, Pose> posterior_, preview_;
    int64_t ready_stamp_=0, map_ready_stamp_=0, last_query_stamp_=0;
    uint64_t query_id_=0;
    cv::Mat k_, d_;
    cv::Mat rectification_k_, rectification_d_, rectify_map1_, rectify_map2_;
    std::ofstream frames_, tracks_;
    std::unique_ptr<upm::ELSED> detector_;
    cv::Ptr<cv::line_descriptor::BinaryDescriptor> lbd_;
    const int lbd_max_hamming_;
    const double search_window_px_;
    const double depth_support_half_width_px_;
    const double keyframe_min_length_px_;
    const size_t initial_keyframe_max_new_lines_;
    const size_t keyframe_max_new_lines_;
    LatestFrameWorker<Task> worker_;
    LatestFrameWorker<Task> keyframe_worker_;
};
}
