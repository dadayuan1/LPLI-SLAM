#ifndef HIKROBOT_CAMERA_H
#define HIKROBOT_CAMERA_H

#include <chrono>
#include <cstdint>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

struct FrameMeta
{
    std::uint64_t frame_number = 0;
    int width = 0;
    int height = 0;
    double timestamp_sec = 0.0;
};

class HikrobotCamera
{
public:
    HikrobotCamera();
    ~HikrobotCamera();

    HikrobotCamera(const HikrobotCamera&) = delete;
    HikrobotCamera& operator=(const HikrobotCamera&) = delete;

    bool open();
    bool start();

    bool grabBgrGray(
        cv::Mat& bgr,
        cv::Mat& gray,
        FrameMeta& meta,
        unsigned int timeout_ms = 1000);

    bool grabGray(
        cv::Mat& gray,
        FrameMeta& meta,
        unsigned int timeout_ms = 1000);

    void stop();
    void close();

    bool isOpen() const;
    bool isGrabbing() const;
    const std::string& lastError() const;

private:
    bool verifyConfiguration();
    bool fail(const std::string& where, int code);
    bool failMessage(const std::string& message);

    bool readInt(const char* key, std::int64_t& value);
    bool readFloat(const char* key, float& value);
    bool readEnum(const char* key, unsigned int& value);

    void* handle_ = nullptr;
    bool opened_ = false;
    bool grabbing_ = false;

    std::string last_error_;
    std::vector<unsigned char> bgr_buffer_;

    std::chrono::steady_clock::time_point time_origin_;
};

#endif
