# Modified for LVI localization, 2026-12-29. See docs/changes.md.
cmake_minimum_required(VERSION 3.8)
project(fast_lio)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
add_definitions(-DROOT_DIR=\"./\")
message("Current CPU archtecture: ${CMAKE_SYSTEM_PROCESSOR}")

if(CMAKE_SYSTEM_PROCESSOR MATCHES "(x86)|(X86)|(amd64)|(AMD64)")
  include(ProcessorCount)
  ProcessorCount(N)
  message("Processer number:  ${N}")

  if(N GREATER 4)
    add_definitions(-DMP_EN)
    add_definitions(-DMP_PROC_NUM=3)
    message("core for MP: 3")
  elseif(N GREATER 3)
    add_definitions(-DMP_EN)
    add_definitions(-DMP_PROC_NUM=2)
    message("core for MP: 2")
  else()
    add_definitions(-DMP_PROC_NUM=1)
  endif()
else()
  add_definitions(-DMP_PROC_NUM=1)
endif()

find_package(OpenMP QUIET)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${OpenMP_CXX_FLAGS}")
set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS}   ${OpenMP_C_FLAGS}")




# ROS dependencies
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_components REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(std_srvs REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(pcl_ros REQUIRED)
find_package(pcl_conversions REQUIRED)
find_package(livox_ros_driver2 REQUIRED)
find_package(lvi_interfaces REQUIRED) # LVI_M1C_READ_ONLY_V1
find_package(rosidl_default_generators REQUIRED)

set(dependencies
  rclcpp
  rclcpp_components
  geometry_msgs
  nav_msgs
  sensor_msgs
  std_msgs
  std_srvs
  visualization_msgs
  pcl_ros
  pcl_conversions
  livox_ros_driver2
  lvi_interfaces # LVI_M1C_READ_ONLY_V1
)

# Thirdparty libraries
find_package(Eigen3 REQUIRED)
find_package(PCL REQUIRED COMPONENTS common io)

message(Eigen: ${EIGEN3_INCLUDE_DIR})
message(STATUS "PCL: ${PCL_INCLUDE_DIRS}")

set(msg_files
  "msg/Pose6D.msg"
)

rosidl_generate_interfaces(${PROJECT_NAME}
  ${msg_files}
)
ament_export_dependencies(rosidl_default_runtime)

set(port "${CMAKE_CURRENT_SOURCE_DIR}/../../loop/adapters")
foreach(mapping IN ITEMS fastlio_mapping fastlio_mapping_loop)
  # Both modes use the same exact search and batched insertions. Only the loop target
  # links the loop interface. Keep the toolchain's normal Release flags.
  add_executable(${mapping} src/laserMapping.cpp src/preprocess.cpp mapping_tree/include/ikd-Tree/ikd_Tree.cpp)
  target_include_directories(${mapping} BEFORE PRIVATE mapping_tree/include)
  if(mapping STREQUAL "fastlio_mapping_loop")
    target_sources(${mapping} PRIVATE "${port}/tree_port.cpp")
    target_include_directories(${mapping} BEFORE PRIVATE "${port}" "${port}/../native")
    target_compile_definitions(${mapping} PRIVATE LVI_ENABLE_LOOP)
  endif()
  target_include_directories(${mapping} PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
    ${PCL_INCLUDE_DIRS}
  )
  target_link_libraries(${mapping} ${PCL_LIBRARIES}  Eigen3::Eigen)
  set(LVI_TRANSPORT "${CMAKE_CURRENT_SOURCE_DIR}/../transport" CACHE PATH "LVI transport headers")
  target_include_directories(${mapping} PRIVATE  ${LVI_TRANSPORT})

  list(APPEND EOL_LIST "foxy" "galactic" "eloquent" "dashing" "crystal")

  if($ENV{ROS_DISTRO} IN_LIST EOL_LIST)
    # Custommsg to support foxy & galactic
    rosidl_target_interfaces(${mapping}
      ${PROJECT_NAME} "rosidl_typesupport_cpp")
  else()
    rosidl_get_typesupport_target(cpp_typesupport_target
      ${PROJECT_NAME} "rosidl_typesupport_cpp")
    target_link_libraries(${mapping} ${cpp_typesupport_target})
  endif()

  ament_target_dependencies(${mapping} ${dependencies})

endforeach()
# ---------------- Install --------------- #
install(TARGETS fastlio_mapping fastlio_mapping_loop
  DESTINATION lib/${PROJECT_NAME}
)

install(
  DIRECTORY msg
  DESTINATION share/${PROJECT_NAME}
)

install(FILES LICENSE DESTINATION share/${PROJECT_NAME})
install(FILES mapping_tree/include/ikd-Tree/LICENSE DESTINATION share/${PROJECT_NAME}/ikd-Tree)
ament_package()
