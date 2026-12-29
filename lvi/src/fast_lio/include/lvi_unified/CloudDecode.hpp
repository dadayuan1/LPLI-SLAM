#pragma once
#include <livox_ros_driver2/msg/custom_msg.hpp>
#include <rclcpp/serialized_message.hpp>
#include <rclcpp/serialization.hpp>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <type_traits>
namespace lvi_ingress {
using Msg = livox_ros_driver2::msg::CustomMsg;
using Point = livox_ros_driver2::msg::CustomPoint;
template<class T> inline T read(const uint8_t* p) {
    T result;
    std::memcpy(&result,p,sizeof result);
    return result;
}
// ROS 2 CDR1 little endian for the existing CustomMsg. The final point
// has no alignment byte on the wire. Any other representation goes to ROS.
inline bool decode(const rclcpp::SerializedMessage& packet, Msg& msg) {
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
    static_assert(std::is_trivially_copyable<Point>::value && std::is_standard_layout<Point>::value);
    static_assert(sizeof(Point)==20 && offsetof(Point,offset_time)==0 && offsetof(Point,x)==4 &&
        offsetof(Point,y)==8 && offsetof(Point,z)==12 && offsetof(Point,reflectivity)==16 &&
        offsetof(Point,tag)==17 && offsetof(Point,line)==18 && std::numeric_limits<float>::is_iec559);
    const auto& buf=packet.get_rcl_serialized_message();
    const size_t size=buf.buffer_length;
    const uint8_t* b=buf.buffer;
    if(!b || size>buf.buffer_capacity || size<40 || b[0]!=0 || b[1]!=1 || b[2]!=0 || b[3]>3)return false;
    const size_t len=read<uint32_t>(b+12);
    // The frame name must include its terminating zero and leave at least
    // the 20-byte fixed cloud header. Bound the alignment addition as well.
    if(!len || len>size-36 || b[15+len]!=0)return false;
    const size_t t=4+((12+len+7)&~size_t(7));
    if(t>size-20)return false;
    const size_t n=read<uint32_t>(b+t+16);
    const size_t bytes=size-(t+20);
    if(!n || n>static_cast<size_t>(std::numeric_limits<int>::max()) ||
       n!=read<uint32_t>(b+t+8) || bytes%20!=19 || n!=bytes/20+1)return false;
    msg.header.stamp.sec=read<int32_t>(b+4);
    msg.header.stamp.nanosec=read<uint32_t>(b+8);
    msg.header.frame_id.assign(reinterpret_cast<const char*>(b+16),len-1);
    msg.timebase=read<uint64_t>(b+t);
    msg.point_num=static_cast<uint32_t>(n);
    msg.lidar_id=b[t+12];
    std::memcpy(msg.rsvd.data(),b+t+13,3);
    msg.points.resize(n);
    std::memcpy(static_cast<void*>(msg.points.data()),b+t+20,bytes);
    return true;
#else
    return false;
#endif
}
inline Msg::UniquePtr unpack(const rclcpp::SerializedMessage& packet,bool& fast) {
    const auto& buf=packet.get_rcl_serialized_message();
    if(!buf.buffer || !buf.buffer_length || buf.buffer_length>buf.buffer_capacity)
        throw std::invalid_argument("Invalid serialized Livox buffer");
    auto msg=std::make_unique<Msg>();
    fast=decode(packet,*msg);
    if(!fast) {
        static thread_local rclcpp::Serialization<Msg> ros;
        ros.deserialize_message(&packet,msg.get());
    }
    return msg;
}
}
