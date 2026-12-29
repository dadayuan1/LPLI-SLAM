// Visual front-end depth response reader. Modified for LPLI-SLAM, 2026-12-29.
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
template<class Consume> bool read(const std::string& path,uint64_t request,int64_t stamp,uint32_t width,uint32_t height,Consume consume){
 if(path.compare(0,15,"/tmp/lvi-depth-")!=0 || path.find('/',5)!=std::string::npos)return false;
 int fd=open(path.c_str(),O_RDONLY|O_CLOEXEC|O_NOFOLLOW);if(fd<0)return false;
 struct stat st{};if(fstat(fd,&st)||!S_ISREG(st.st_mode)||st.st_size<static_cast<off_t>(sizeof(Header))){close(fd);return false;}
 const size_t bytes=st.st_size;void* p=mmap(nullptr,bytes,PROT_READ,MAP_SHARED,fd,0);close(fd);unlink(path.c_str());
 if(p==MAP_FAILED)return false;
 Header h;std::memcpy(&h,p,sizeof(h));
 bool ok=h.magic==magic && h.version==1 && h.request==request && h.stamp==static_cast<uint64_t>(stamp) && h.width==width && h.height==height && h.count<=uint64_t(width)*height && bytes==sizeof(h)+h.count*sizeof(Pixel);
 if(ok)ok=consume(static_cast<const Pixel*>(static_cast<const void*>(static_cast<const char*>(p)+sizeof(h))),static_cast<size_t>(h.count));
 munmap(p,bytes);return ok;
}
}
