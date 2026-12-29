cmake_minimum_required(VERSION 3.8)
project(lvi_interfaces)
find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(std_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(livox_ros_driver2 REQUIRED)
rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/ExposureEvent.msg"
  "msg/ExposurePointCloud.msg"
  "msg/VisualTrack.msg"
  "msg/VisualLine.msg"
  "msg/VisualTrackArray.msg"
  "srv/QueryDenseDepth.srv"
  DEPENDENCIES std_msgs geometry_msgs livox_ros_driver2)
ament_export_dependencies(rosidl_default_runtime)
install(FILES LICENSE DESTINATION share/${PROJECT_NAME})
ament_package()
