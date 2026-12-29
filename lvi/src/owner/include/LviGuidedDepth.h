#pragma once
// Masked local-linear guided completion, not a claim of exact edge alignment.
// Only real measurements enter the regression. Completed pixels never become
// support measurements. Measured anchors are filtered with the same support gates.
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <string>
#include <algorithm>
#include <memory>
#include <unordered_map>
#include <vector>
namespace ORB_SLAM3 { namespace LviGuidedDepth {
inline bool enabled(){const char* p=std::getenv("LVI_ORB_DEPTH_METHOD");return p && std::string(p)=="guided";}
struct Config {int radius=4,minSupport=3;float epsilon=.001f,maxSpan=.35f,maxDistance=4.f;bool preserveAnchors=false;};
struct FullCompletion {
 cv::Mat depth,counts,spans,original;Config cfg;
 int inputPixels=0,filledPixels=0,queries=0,exact=0,completed=0,rejected=0;
 double elapsedMs=0;int64_t stamp=0;std::string stage;
 FullCompletion()=default;
 FullCompletion(const cv::Mat& gray,const cv::Mat& sparse,int64_t ns,const char* label,Config config=Config()):cfg(config),stamp(ns),stage(label){
  const auto start=std::chrono::steady_clock::now();
  if(gray.empty()||gray.type()!=CV_8UC1||sparse.type()!=CV_32FC1||gray.size()!=sparse.size())throw std::invalid_argument("guided_depth_image_mismatch");
  original=sparse;cv::Mat I;gray.convertTo(I,CV_32F,1./255.);
  cv::Mat mask=cv::Mat::zeros(sparse.size(),CV_32F),Z=mask.clone(),low(sparse.size(),CV_32F,cv::Scalar(1e6)),high(sparse.size(),CV_32F,cv::Scalar(-1e6));
  for(int y=0;y<sparse.rows;++y)for(int x=0;x<sparse.cols;++x){float z=sparse.at<float>(y,x);if(std::isfinite(z)&&z>=.3f&&z<=30.f){mask.at<float>(y,x)=1;Z.at<float>(y,x)=z;low.at<float>(y,x)=high.at<float>(y,x)=z;++inputPixels;}}
  const cv::Size size(2*cfg.radius+1,2*cfg.radius+1);
  auto sum=[&](const cv::Mat& m){cv::Mat r;cv::boxFilter(m,r,CV_32F,size,cv::Point(-1,-1),false,cv::BORDER_CONSTANT);return r;};
  counts=sum(mask);cv::Mat denom;cv::max(counts,1.f,denom);
  cv::Mat muI=sum(I.mul(mask))/denom,muZ=sum(Z)/denom;
  cv::Mat varI=sum(I.mul(I).mul(mask))/denom-muI.mul(muI);cv::max(varI,0,varI);
  cv::Mat cov=sum(I.mul(Z))/denom-muI.mul(muZ);
  cv::Mat a=cov/(varI+cfg.epsilon),b=muZ-a.mul(muI);
  cv::Mat kernel=cv::getStructuringElement(cv::MORPH_RECT,size),minimum,maximum;
  cv::erode(low,minimum,kernel,cv::Point(-1,-1),1,cv::BORDER_CONSTANT,cv::Scalar(1e6));
  cv::dilate(high,maximum,kernel,cv::Point(-1,-1),1,cv::BORDER_CONSTANT,cv::Scalar(-1e6));
  spans=maximum-minimum;
  cv::Mat valid=(counts>=cfg.minSupport)&(spans<=cfg.maxSpan)&(spans>=0),weight;valid.convertTo(weight,CV_32F,1./255.);weight=weight.mul(counts);
  cv::Mat support=sum(weight),safe;cv::max(support,1.f,safe);
  cv::Mat estimate=(sum(a.mul(weight)).mul(I)+sum(b.mul(weight)))/safe;
  cv::Mat missing=(mask==0),distance;cv::distanceTransform(missing,distance,cv::DIST_L2,cv::DIST_MASK_PRECISE);
  depth=cv::Mat(sparse.size(),CV_32F,cv::Scalar(std::numeric_limits<float>::quiet_NaN()));
  for(int y=0;y<sparse.rows;++y)for(int x=0;x<sparse.cols;++x){
   if(cfg.preserveAnchors&&mask.at<float>(y,x)>0){depth.at<float>(y,x)=Z.at<float>(y,x);continue;}
   float z=estimate.at<float>(y,x);
   if(valid.at<unsigned char>(y,x)&&support.at<float>(y,x)>0&&distance.at<float>(y,x)<=cfg.maxDistance&&std::isfinite(z)&&z>=.3f&&z<=30.f&&z>=minimum.at<float>(y,x)-.001f&&z<=maximum.at<float>(y,x)+.001f){depth.at<float>(y,x)=z;if(mask.at<float>(y,x)==0)++filledPixels;}
  }
  elapsedMs=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
  if(const char* directory=std::getenv("LVI_GUIDED_DEPTH_DIR")){
   static int serial=0;const int n=serial++;
   if(n<2||n%50==0){cv::FileStorage f(std::string(directory)+"/depth_"+std::to_string(stamp)+".yml.gz",cv::FileStorage::WRITE);f<<"gray"<<gray<<"sparse"<<sparse<<"guided"<<depth;}
  }
 }
 bool sample(const cv::Point2f& p,float& z,int* mode=nullptr,int* neighbors=nullptr,float* nearest=nullptr,float* span=nullptr,const cv::Mat* world=nullptr,cv::Point3f* source=nullptr){
  ++queries;const float nan=std::numeric_limits<float>::quiet_NaN();if(source)*source=cv::Point3f(nan,nan,nan);
  int u=std::lround(p.x),v=std::lround(p.y);if(u<0||v<0||u>=depth.cols||v>=depth.rows||!std::isfinite(depth.at<float>(v,u))){++rejected;return false;}
  z=depth.at<float>(v,u);const float raw=original.at<float>(v,u);bool anchor=std::isfinite(raw)&&raw>=.3f&&raw<=30.f;
  int best=100000,bu=-1,bv=-1;
  for(int dy=-cfg.radius;dy<=cfg.radius;++dy)for(int dx=-cfg.radius;dx<=cfg.radius;++dx){int x=u+dx,y=v+dy;if(x<0||y<0||x>=depth.cols||y>=depth.rows)continue;float q=original.at<float>(y,x);if(std::isfinite(q)&&q>=.3f&&q<=30.f&&dx*dx+dy*dy<best){best=dx*dx+dy*dy;bu=x;bv=y;}}
  if(mode)*mode=anchor?(cfg.preserveAnchors?1:8):7; // 8 = GUIDED_SMOOTHED_ANCHOR; 7 = GUIDED_COMPLETED.
  if(neighbors)*neighbors=(anchor&&cfg.preserveAnchors)?1:std::lround(counts.at<float>(v,u));
  if(nearest)*nearest=std::sqrt(float(best));if(span)*span=(anchor&&cfg.preserveAnchors)?0:spans.at<float>(v,u);
  if(source&&world&&!world->empty()&&world->type()==CV_32FC3&&world->size()==depth.size()&&bu>=0){auto w=world->at<cv::Vec3f>(bv,bu);*source=cv::Point3f(w[0],w[1],w[2]);}
  if(anchor)++exact;else ++completed;return true;
 }
 ~FullCompletion(){if(depth.empty())return;if(const char* dir=std::getenv("LVI_GUIDED_DEPTH_DIR")){
  const auto path=std::string(dir)+"/completion.csv";std::ifstream check(path);bool fresh=!check.good();check.close();std::ofstream f(path,std::ios::app);
  if(fresh)f<<"stamp_ns,stage,input_pixels,filled_pixels,compute_ms,queries,exact,completed,rejected\n";
  f<<stamp<<','<<stage<<','<<inputPixels<<','<<filledPixels<<','<<elapsedMs<<','<<queries<<','<<exact<<','<<completed<<','<<rejected<<'\n';
 }}
};
// Lazy separable statistics. A query needs coefficient centres within +/-r;
// each coefficient depends on raw samples within +/-r of its centre. Thus the
// full dependency halo is +/-2r. No new measurements or different gates.
struct LocalCompletion {
 struct Stats {int n=0;double i=0,z=0,ii=0,iz=0;float low=1e6f,high=-1e6f;};
 struct Model {int n=0;float a=0,b=0,low=1e6f,high=-1e6f;bool valid=false;};
 struct Result {bool valid=false,anchor=false;float z=0,span=0,nearest=0;int n=0,sx=-1,sy=-1;};
 cv::Mat gray,original;Config cfg;int width=0,height=0;
 std::vector<int> rowIndex,modelIndex;std::vector<Stats> rows;std::vector<Model> models;
 std::unordered_map<int,Result> results;
 int64_t stamp=0;std::string stage;double initMs=0,queryMs=0;
 // exact counts accepted queries at measured pixels, including mode 8 smoothing.
 int queries=0,exact=0,completed=0,rejected=0;
 LocalCompletion(const cv::Mat& g,const cv::Mat& d,int64_t ns,const char* label,Config c=Config()):gray(g),original(d),cfg(c),stamp(ns),stage(label){
  auto start=std::chrono::steady_clock::now();
  if(g.empty()||g.type()!=CV_8UC1||d.type()!=CV_32FC1||g.size()!=d.size())throw std::invalid_argument("guided_depth_image_mismatch");
  if(c.radius<1||c.radius>32||c.maxDistance>c.radius)throw std::invalid_argument("guided_local_unsupported_config");
  width=d.cols;height=d.rows;rowIndex.assign(size_t(width)*height,0);modelIndex.assign(size_t(width)*height,0);
  rows.reserve(65536);models.reserve(32768);results.reserve(1024);
  initMs=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
 }
 static bool measured(float z){return std::isfinite(z)&&z>=.3f&&z<=30.f;}
 float intensity(int x,int y)const{return float(gray.at<unsigned char>(y,x))*float(1./255.);}
 Stats row(int x,int y){
  const int index=y*width+x;const int cached=rowIndex[index];if(cached)return rows[cached-1];
  Stats s;const auto* zr=original.ptr<float>(y);const auto* ir=gray.ptr<unsigned char>(y);
  for(int u=std::max(0,x-cfg.radius);u<=std::min(width-1,x+cfg.radius);++u){const float z=zr[u];if(!measured(z))continue;
   const float i=float(ir[u])*float(1./255.);++s.n;s.i+=i;s.z+=z;s.ii+=float(i*i);s.iz+=float(i*z);s.low=std::min(s.low,z);s.high=std::max(s.high,z);
  }
  rows.push_back(s);rowIndex[index]=int(rows.size());return s;
 }
 Model model(int x,int y){
  const int index=y*width+x;const int cached=modelIndex[index];if(cached)return models[cached-1];
  Stats s;for(int v=std::max(0,y-cfg.radius);v<=std::min(height-1,y+cfg.radius);++v){const auto r=row(x,v);s.n+=r.n;s.i+=r.i;s.z+=r.z;s.ii+=r.ii;s.iz+=r.iz;s.low=std::min(s.low,r.low);s.high=std::max(s.high,r.high);}
  Model m;m.n=s.n;m.low=s.low;m.high=s.high;
  m.valid=m.n>=cfg.minSupport&&(m.high-m.low)<=cfg.maxSpan&&(m.high-m.low)>=0;
  if(m.valid){
   const float muI=float(s.i)/m.n,muZ=float(s.z)/m.n;
   const float var=std::max(0.f,float(s.ii)/m.n-muI*muI),cov=float(s.iz)/m.n-muI*muZ;
   m.a=cov/(var+cfg.epsilon);m.b=muZ-m.a*muI;
  }
  models.push_back(m);modelIndex[index]=int(models.size());return m;
 }
 Result evaluate(int u,int v){
  Result out;const float raw=original.at<float>(v,u);
  out.anchor=measured(raw);
  if(out.anchor&&cfg.preserveAnchors){out.valid=true;out.z=raw;out.n=1;out.sx=u;out.sy=v;return out;}
  const auto centre=model(u,v);if(!centre.valid)return out;
  int best=100000;
  for(int y=std::max(0,v-cfg.radius);y<=std::min(height-1,v+cfg.radius);++y)for(int x=std::max(0,u-cfg.radius);x<=std::min(width-1,u+cfg.radius);++x){
   const int d2=(x-u)*(x-u)+(y-v)*(y-v);
   if(d2<best&&measured(original.at<float>(y,x))){best=d2;out.sx=x;out.sy=y;}
  }
  if(best>cfg.maxDistance*cfg.maxDistance)return out;
  double sa=0,sb=0,sw=0;
  for(int y=std::max(0,v-cfg.radius);y<=std::min(height-1,v+cfg.radius);++y)for(int x=std::max(0,u-cfg.radius);x<=std::min(width-1,u+cfg.radius);++x){const auto m=model(x,y);if(m.valid){sa+=float(m.a*m.n);sb+=float(m.b*m.n);sw+=m.n;}}
  if(sw<=0)return out;
  const float z=(float(sa)*intensity(u,v)+float(sb))/float(sw);
  if(!std::isfinite(z)||z<.3f||z>30.f||z<centre.low-.001f||z>centre.high+.001f)return out;
  out.valid=true;out.z=z;out.n=centre.n;out.span=centre.high-centre.low;out.nearest=std::sqrt(float(best));return out;
 }
 bool sample(const cv::Point2f& p,float& z,int* mode=nullptr,int* neighbors=nullptr,float* nearest=nullptr,float* span=nullptr,const cv::Mat* world=nullptr,cv::Point3f* source=nullptr){
  const auto start=std::chrono::steady_clock::now();++queries;
  const float nan=std::numeric_limits<float>::quiet_NaN();if(source)*source=cv::Point3f(nan,nan,nan);
  const int u=std::lround(p.x),v=std::lround(p.y);Result r;
  if(u>=0&&v>=0&&u<width&&v<height){const int key=v*width+u;auto found=results.find(key);if(found==results.end())found=results.emplace(key,evaluate(u,v)).first;r=found->second;}
  if(r.valid){z=r.z;if(mode)*mode=r.anchor?(cfg.preserveAnchors?1:8):7;if(neighbors)*neighbors=r.n;if(nearest)*nearest=r.nearest;if(span)*span=r.span;
   if(source&&world&&!world->empty()&&world->type()==CV_32FC3&&world->size()==original.size()&&r.sx>=0){const auto w=world->at<cv::Vec3f>(r.sy,r.sx);*source=cv::Point3f(w[0],w[1],w[2]);}
   if(r.anchor)++exact;else ++completed;
  }else ++rejected;
  queryMs+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();return r.valid;
 }
 ~LocalCompletion(){if(const char* dir=std::getenv("LVI_GUIDED_DEPTH_DIR")){
  const auto path=std::string(dir)+"/completion_local.csv";std::ifstream check(path);const bool fresh=!check.good();check.close();std::ofstream f(path,std::ios::app);
  if(fresh)f<<"stamp_ns,stage,init_ms,query_ms,total_ms,queries,exact,completed,rejected,unique_pixels,row_stats,linear_models\n";
  f<<stamp<<','<<stage<<','<<initMs<<','<<queryMs<<','<<initMs+queryMs<<','<<queries<<','<<exact<<','<<completed<<','<<rejected<<','<<results.size()<<','<<rows.size()<<','<<models.size()<<'\n';
 }}
};
// Retain the full-image implementation as a selectable reference.
struct Completion {
 std::unique_ptr<FullCompletion> full;std::unique_ptr<LocalCompletion> local;
 Completion(const cv::Mat& gray,const cv::Mat& depth,int64_t ns,const char* stage,Config cfg=Config()){
  const char* scope=std::getenv("LVI_GUIDED_DEPTH_SCOPE");
  if(scope&&std::string(scope)=="full")full.reset(new FullCompletion(gray,depth,ns,stage,cfg));
  else local.reset(new LocalCompletion(gray,depth,ns,stage,cfg));
 }
 bool sample(const cv::Point2f& p,float& z,int* mode=nullptr,int* neighbors=nullptr,float* nearest=nullptr,float* span=nullptr,const cv::Mat* world=nullptr,cv::Point3f* source=nullptr){
  return full?full->sample(p,z,mode,neighbors,nearest,span,world,source):local->sample(p,z,mode,neighbors,nearest,span,world,source);
 }
};
}}
