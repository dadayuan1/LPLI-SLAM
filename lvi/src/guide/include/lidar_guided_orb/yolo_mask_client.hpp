#ifndef YOLO_MASK_CLIENT_H
#define YOLO_MASK_CLIENT_H

#include <cstdint>
#include <string>

#include <opencv2/core.hpp>

namespace lidar_guided_orb
{

class YoloMaskClient
{
public:
    YoloMaskClient(
        const std::string& host,
        uint16_t port,
        int timeoutSeconds);

    ~YoloMaskClient();

    YoloMaskClient(const YoloMaskClient&) = delete;
    YoloMaskClient& operator=(const YoloMaskClient&) = delete;

    void Connect();
    bool IsConnected() const;

    cv::Mat RequestPersonMask(
        uint64_t frameId,
        double timestampSeconds,
        const cv::Mat& bgrImage);

private:
    void Close();

    std::string mHost;
    uint16_t mPort;
    int mTimeoutSeconds;
    int mSocket;
};

} // namespace lidar_guided_orb

#endif // YOLO_MASK_CLIENT_H
