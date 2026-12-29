// FAST-LIO depth response writer. Modified for LPLI-SLAM, 2026-12-29.
#pragma once
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <cstdint>
#include <cstring>
#include <string>
#include <deque>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <vector>
namespace depth_transport {
struct Pixel {uint32_t index;float depth,wx,wy,wz;};
static_assert(sizeof(Pixel)==20,"depth wire pixel size");
struct Header {uint64_t magic,request,stamp,count;uint32_t width,height,version,reserved;};
static_assert(sizeof(Header)==48,"depth wire header size");
static constexpr uint64_t magic=0x4c56494445505448ULL;
inline bool enabled(){const auto* p=std::getenv("LVI_DEPTH_MMAP");return p && std::string(p)=="1";}
template<class T> std::string write(uint64_t request,int64_t stamp,uint32_t width,uint32_t height,const std::vector<T>& pixels){
 static_assert(sizeof(T)==sizeof(Pixel),"wire format mismatch");
 static std::atomic<uint64_t> sequence{0};
 const auto path=std::string("/tmp/lvi-depth-")+std::to_string(getpid())+"-"+std::to_string(++sequence)+".bin";
 const size_t bytes=sizeof(Header)+pixels.size()*sizeof(Pixel);
 const int fd=open(path.c_str(),O_CREAT|O_EXCL|O_RDWR|O_CLOEXEC,0600);if(fd<0)return {};
 if(ftruncate(fd,bytes)){close(fd);unlink(path.c_str());return {};}
 void* p=mmap(nullptr,bytes,PROT_READ|PROT_WRITE,MAP_SHARED,fd,0);close(fd);
 if(p==MAP_FAILED){unlink(path.c_str());return {};}
 Header h{magic,request,static_cast<uint64_t>(stamp),pixels.size(),width,height,1,0};
 std::memcpy(p,&h,sizeof(h));std::memcpy(static_cast<char*>(p)+sizeof(h),pixels.data(),pixels.size()*sizeof(Pixel));
 munmap(p,bytes);
 // Lost/timed-out responses retain at most16 sparse files in namespace-private tmpfs.
 static std::deque<std::string> recent;recent.push_back(path);
 while(recent.size()>16){unlink(recent.front().c_str());recent.pop_front();}
 return path;
}
} // namespace depth_transport
