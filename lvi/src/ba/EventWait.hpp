#pragma once
#include <sys/inotify.h>
#include <poll.h>
#include <unistd.h>
#include <cstdlib>
#include <stdexcept>
struct EventWait {
 int fd=-1;
 explicit EventWait(const std::string& directory){
  fd=inotify_init1(IN_NONBLOCK|IN_CLOEXEC);
  if(fd<0 || inotify_add_watch(fd,directory.c_str(),IN_MOVED_TO|IN_CLOSE_WRITE|IN_CREATE)<0)throw std::runtime_error("control_watch_failed");
 }
 ~EventWait(){if(fd>=0)close(fd);}
 void wait(){pollfd p{fd,POLLIN,0};poll(&p,1,50);char b[8192];while(read(fd,b,sizeof(b))>0){}}
};
inline bool experimentFlag(const char* name){const char* v=std::getenv(name);return v&&std::string(v)=="1";}
