#include <lvi_unified/CloudDecode.hpp>
#include <stdexcept>
#include <string>

namespace {
void require(bool ok, const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}
}

int main() {
    using lvi_ingress::Msg;
    rclcpp::Serialization<Msg> ros;
    for (size_t length : {0u, 1u, 3u, 5u, 7u, 8u, 15u, 16u, 31u}) {
        Msg input;
        input.header.frame_id.assign(length, 'L');
        input.header.stamp.sec = 1670000000;
        input.header.stamp.nanosec = 900000001;
        input.timebase = 1670000000800000001ULL;
        input.lidar_id = 7;
        input.rsvd = {{1, 2, 3}};
        input.point_num = 1 + length;
        for (uint32_t i = 0; i < input.point_num; ++i) {
            lvi_ingress::Point p;
            p.x = float(i) - 0.75f;
            p.y = 1.25f;
            p.z = -2.5f;
            p.reflectivity = 220 - i;
            p.tag = i % 2 ? 0x10 : 0;
            p.line = i;
            p.offset_time = i * 100000;
            input.points.push_back(p);
        }
        rclcpp::SerializedMessage data;
        ros.serialize_message(&input, &data);
        Msg reference;
        ros.deserialize_message(&data, &reference);
        bool fast = false;
        const auto result = lvi_ingress::unpack(data, fast);
        require(*result == reference && *result == input, "point cloud differs from ROS");
        auto& wire = data.get_rcl_serialized_message();
        const auto full = wire.buffer_length;
        const size_t base = 4 + ((12 + length + 1 + 7) & ~size_t{7});
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
        if (wire.buffer[0] == 0 && wire.buffer[1] == 1 &&
            full == base + 20 + input.points.size() * 20 - 1) {
            require(fast, "canonical CDR1 payload missed the fast path");
            wire.buffer[base + 16] ^= 1;
            require(!lvi_ingress::decode(data, reference), "inconsistent count accepted");
            wire.buffer[base + 16] ^= 1;
            wire.buffer[16 + length] = 'X';
            require(!lvi_ingress::decode(data, reference), "unterminated name accepted");
            wire.buffer[16 + length] = 0;
        }
#endif
        for (size_t n : {size_t{0}, size_t{15}, size_t{39}, full - 2}) {
            wire.buffer_length = n;
            require(!lvi_ingress::decode(data, reference), "truncated packet accepted");
        }
        wire.buffer_length = full;

        // A legal ROS message can carry a count mismatch. Leave it intact
        // for the existing typed ingestion checks to reject.
        ++input.point_num;
        rclcpp::SerializedMessage mismatch;
        ros.serialize_message(&input, &mismatch);
        const auto fallback = lvi_ingress::unpack(mismatch, fast);
        require(!fast && *fallback == input, "ROS fallback changed point count");
    }
}
