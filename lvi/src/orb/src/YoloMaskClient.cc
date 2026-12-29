#include "YoloMaskClient.h"

#include <algorithm>
#include <arpa/inet.h>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
#include <vector>

#include <opencv2/imgcodecs.hpp>

namespace
{

const unsigned char kMagic[4] = {'Y', 'M', 'S', 'K'};
const uint32_t kVersion = 1;
const size_t kResponseHeaderSize = 32;
const uint32_t kMaxMaskDimension = 4096;
const uint32_t kMaxErrorPayload = 1024 * 1024;
const size_t kMaxJpegPayload = 16 * 1024 * 1024;

void AppendU32(std::vector<unsigned char>& out, uint32_t value)
{
    out.push_back(static_cast<unsigned char>((value >> 24) & 0xff));
    out.push_back(static_cast<unsigned char>((value >> 16) & 0xff));
    out.push_back(static_cast<unsigned char>((value >> 8) & 0xff));
    out.push_back(static_cast<unsigned char>(value & 0xff));
}

void AppendU64(std::vector<unsigned char>& out, uint64_t value)
{
    for(int shift = 56; shift >= 0; shift -= 8)
    {
        out.push_back(
            static_cast<unsigned char>((value >> shift) & 0xff));
    }
}

uint32_t ReadU32(const unsigned char* data)
{
    return
        (static_cast<uint32_t>(data[0]) << 24) |
        (static_cast<uint32_t>(data[1]) << 16) |
        (static_cast<uint32_t>(data[2]) << 8) |
        static_cast<uint32_t>(data[3]);
}

uint64_t ReadU64(const unsigned char* data)
{
    uint64_t value = 0;
    for(int i = 0; i < 8; ++i)
    {
        value = (value << 8) | static_cast<uint64_t>(data[i]);
    }
    return value;
}

std::runtime_error SocketError(const std::string& operation)
{
    return std::runtime_error(
        operation + " failed: " + std::strerror(errno));
}

void SendExact(
    int socketFd,
    const unsigned char* data,
    size_t size)
{
    size_t sent = 0;
    while(sent < size)
    {
        const ssize_t result = ::send(
            socketFd,
            data + sent,
            size - sent,
            MSG_NOSIGNAL);

        if(result < 0)
        {
            if(errno == EINTR)
                continue;
            throw SocketError("send");
        }

        if(result == 0)
            throw std::runtime_error("send returned zero bytes");

        sent += static_cast<size_t>(result);
    }
}

void ReceiveExact(
    int socketFd,
    unsigned char* data,
    size_t size)
{
    size_t received = 0;
    while(received < size)
    {
        const ssize_t result = ::recv(
            socketFd,
            data + received,
            size - received,
            0);

        if(result < 0)
        {
            if(errno == EINTR)
                continue;
            throw SocketError("recv");
        }

        if(result == 0)
        {
            throw std::runtime_error(
                "YOLO mask server closed the connection");
        }

        received += static_cast<size_t>(result);
    }
}

void ValidateBinaryMask(const cv::Mat& mask)
{
    if(mask.type() != CV_8UC1)
        throw std::runtime_error("received mask is not CV_8UC1");

    if(!mask.isContinuous())
        throw std::runtime_error("received mask is not continuous");

    const size_t count = mask.total();
    const unsigned char* data = mask.ptr<unsigned char>(0);

    for(size_t i = 0; i < count; ++i)
    {
        if(data[i] != 0 && data[i] != 255)
        {
            throw std::runtime_error(
                "received mask contains non-binary values");
        }
    }
}

} // namespace

namespace ORB_SLAM3
{

YoloMaskClient::YoloMaskClient(
    const std::string& host,
    uint16_t port,
    int timeoutSeconds)
    : mHost(host),
      mPort(port),
      mTimeoutSeconds(timeoutSeconds),
      mSocket(-1)
{
    if(mHost.empty())
        throw std::invalid_argument("YOLO server host is empty");
    if(mPort == 0)
        throw std::invalid_argument("YOLO server port must be nonzero");
    if(mTimeoutSeconds <= 0)
        throw std::invalid_argument(
            "YOLO server timeout must be positive");
}

YoloMaskClient::~YoloMaskClient()
{
    Close();
}

void YoloMaskClient::Connect()
{
    if(IsConnected())
        return;

    mSocket = ::socket(AF_INET, SOCK_STREAM, 0);
    if(mSocket < 0)
        throw SocketError("socket");

    try
    {
        timeval timeout;
        timeout.tv_sec = mTimeoutSeconds;
        timeout.tv_usec = 0;

        if(::setsockopt(
               mSocket,
               SOL_SOCKET,
               SO_RCVTIMEO,
               &timeout,
               sizeof(timeout)) < 0)
        {
            throw SocketError("setsockopt SO_RCVTIMEO");
        }

        if(::setsockopt(
               mSocket,
               SOL_SOCKET,
               SO_SNDTIMEO,
               &timeout,
               sizeof(timeout)) < 0)
        {
            throw SocketError("setsockopt SO_SNDTIMEO");
        }

        sockaddr_in address;
        std::memset(&address, 0, sizeof(address));
        address.sin_family = AF_INET;
        address.sin_port = htons(mPort);

        const int parsed = ::inet_pton(
            AF_INET,
            mHost.c_str(),
            &address.sin_addr);

        if(parsed != 1)
        {
            throw std::runtime_error(
                "invalid IPv4 YOLO server address: " + mHost);
        }

        if(::connect(
               mSocket,
               reinterpret_cast<sockaddr*>(&address),
               sizeof(address)) < 0)
        {
            throw SocketError("connect");
        }
    }
    catch(...)
    {
        Close();
        throw;
    }
}

bool YoloMaskClient::IsConnected() const
{
    return mSocket >= 0;
}

cv::Mat YoloMaskClient::RequestPersonMask(
    uint64_t frameId,
    double timestampSeconds,
    const cv::Mat& bgrImage)
{
    if(!IsConnected())
        throw std::runtime_error("YOLO mask client is not connected");

    if(bgrImage.empty())
        throw std::invalid_argument("cannot send an empty RGB image");

    if(!std::isfinite(timestampSeconds) || timestampSeconds < 0.0)
        throw std::invalid_argument("timestamp must be finite and nonnegative");

    std::vector<unsigned char> jpeg;
    const std::vector<int> parameters = {
        cv::IMWRITE_JPEG_QUALITY,
        90
    };

    if(!cv::imencode(".jpg", bgrImage, jpeg, parameters))
        throw std::runtime_error("failed to encode RGB image as JPEG");

    if(jpeg.empty() || jpeg.size() > kMaxJpegPayload)
        throw std::runtime_error("encoded JPEG size is invalid");

    if(jpeg.size() > std::numeric_limits<uint32_t>::max())
        throw std::runtime_error("encoded JPEG exceeds protocol limit");

    const long double timestampNanoseconds =
        static_cast<long double>(timestampSeconds) * 1000000000.0L;

    if(timestampNanoseconds >
       static_cast<long double>(
           std::numeric_limits<uint64_t>::max()))
    {
        throw std::invalid_argument(
            "timestamp exceeds protocol range");
    }

    const uint64_t timestampNs =
        static_cast<uint64_t>(
            std::llround(timestampNanoseconds));

    std::vector<unsigned char> request;
    request.reserve(28 + jpeg.size());
    request.insert(request.end(), kMagic, kMagic + 4);
    AppendU32(request, kVersion);
    AppendU64(request, frameId);
    AppendU64(request, timestampNs);
    AppendU32(
        request,
        static_cast<uint32_t>(jpeg.size()));
    request.insert(request.end(), jpeg.begin(), jpeg.end());

    SendExact(mSocket, request.data(), request.size());

    std::vector<unsigned char> header(kResponseHeaderSize);
    ReceiveExact(mSocket, header.data(), header.size());

    if(!std::equal(
           header.begin(),
           header.begin() + 4,
           kMagic))
    {
        throw std::runtime_error(
            "invalid YOLO mask response magic");
    }

    const uint32_t version = ReadU32(header.data() + 4);
    const uint32_t status = ReadU32(header.data() + 8);
    const uint64_t responseFrameId = ReadU64(header.data() + 12);
    const uint32_t width = ReadU32(header.data() + 20);
    const uint32_t height = ReadU32(header.data() + 24);
    const uint32_t payloadLength = ReadU32(header.data() + 28);

    if(version != kVersion)
        throw std::runtime_error(
            "unsupported YOLO mask response version");

    if(responseFrameId != frameId)
        throw std::runtime_error(
            "YOLO mask response frame ID mismatch");

    if(status != 0)
    {
        if(payloadLength > kMaxErrorPayload)
        {
            throw std::runtime_error(
                "YOLO mask server returned oversized error");
        }

        std::vector<unsigned char> errorPayload(payloadLength);
        if(payloadLength > 0)
        {
            ReceiveExact(
                mSocket,
                errorPayload.data(),
                errorPayload.size());
        }

        throw std::runtime_error(
            "YOLO mask server error: " +
            std::string(
                errorPayload.begin(),
                errorPayload.end()));
    }

    if(width == 0 || height == 0 ||
       width > kMaxMaskDimension ||
       height > kMaxMaskDimension)
    {
        throw std::runtime_error(
            "YOLO mask response dimensions are invalid");
    }

    if(width != static_cast<uint32_t>(bgrImage.cols) ||
       height != static_cast<uint32_t>(bgrImage.rows))
    {
        throw std::runtime_error(
            "YOLO mask response dimensions do not match RGB image");
    }

    const uint64_t expectedLength =
        static_cast<uint64_t>(width) *
        static_cast<uint64_t>(height);

    if(payloadLength != expectedLength)
        throw std::runtime_error(
            "YOLO mask response payload length is invalid");

    std::vector<unsigned char> payload(payloadLength);
    ReceiveExact(mSocket, payload.data(), payload.size());

    cv::Mat mask(
        static_cast<int>(height),
        static_cast<int>(width),
        CV_8UC1,
        payload.data());

    cv::Mat ownedMask = mask.clone();
    ValidateBinaryMask(ownedMask);
    return ownedMask;
}

void YoloMaskClient::Close()
{
    if(mSocket >= 0)
    {
        ::close(mSocket);
        mSocket = -1;
    }
}

} // namespace ORB_SLAM3
