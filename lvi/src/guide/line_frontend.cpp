#include "JointPolicy.h"
#include <cstring>
#include <unordered_map>
#include "lvi_visual/line_frontend.hpp"
#include "ELSED.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <thread>
#include <filesystem>
#include <iomanip>
#include <opencv2/imgcodecs.hpp>
#include <limits>
#include <numeric>
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/line_descriptor/descriptor.hpp>
#include <random>
#include <stdexcept>
#include <tuple>
#include <cv_bridge/cv_bridge.h>

namespace lvi_visual {
namespace {
constexpr int64_t second=1000000000;
constexpr double initial_geometry_gate_px=4.;
using Segment=cv::Vec4f;
using Point=cv::Vec3d;

std::unique_ptr<upm::ELSED> makeDetector(rclcpp::Node& node) {
    upm::ELSEDParams params;
    rcl_interfaces::msg::ParameterDescriptor startup_only;
    startup_only.read_only=true;
    const auto gradient=node.declare_parameter<int>(
        "visual.elsed.gradient_threshold",static_cast<int>(params.gradientThreshold),startup_only);
    const auto angle=node.declare_parameter<double>(
        "visual.elsed.validation_threshold_rad",params.validationTh,startup_only);
    if(gradient<0 || gradient>2040)
        throw std::invalid_argument("visual.elsed.gradient_threshold must be 0..2040");
    if(!std::isfinite(angle) || angle<=0 || angle>CV_PI/2)
        throw std::invalid_argument("visual.elsed.validation_threshold_rad must be in (0, pi/2]");
    params.gradientThreshold=static_cast<float>(gradient);
    params.validationTh=angle;
    RCLCPP_INFO(node.get_logger(),
        "[LINE-FRONTEND] detector=ELSED gradient_threshold=%d validation_threshold_rad=%.6f",
        static_cast<int>(gradient),angle);
    return std::make_unique<upm::ELSED>(params);
}

int lbdThreshold(rclcpp::Node& node) {
    rcl_interfaces::msg::ParameterDescriptor startup_only;
    startup_only.read_only=true;
    const auto threshold=node.declare_parameter<int>(
        "visual.lbd.max_hamming",ORB_SLAM3::DefaultLineLbdMaxHamming,startup_only);
    if(threshold<0 || threshold>256)
        throw std::invalid_argument("visual.lbd.max_hamming must be 0..256");
    const int max_hamming=static_cast<int>(threshold);
    RCLCPP_INFO(node.get_logger(),"[LINE-FRONTEND] descriptor=LBD bits=256 max_hamming=%d",max_hamming);
    return max_hamming;
}

double searchWindow(rclcpp::Node& node) {
    rcl_interfaces::msg::ParameterDescriptor startup_only;
    startup_only.read_only=true;
    const auto width=node.declare_parameter<double>("visual.line.search_window_px",8.,startup_only);
    if(!std::isfinite(width) || width<initial_geometry_gate_px)
        throw std::invalid_argument("visual.line.search_window_px must be finite and at least 4");
    RCLCPP_INFO(node.get_logger(),"[LINE-FRONTEND] projection_search_window_px=%.2f",width);
    return width;
}

double keyframeMinLength(rclcpp::Node& node) {
    rcl_interfaces::msg::ParameterDescriptor startup_only;
    startup_only.read_only=true;
    const double length=node.declare_parameter<double>("visual.line.keyframe_min_length_px",35.,startup_only);
    if(!std::isfinite(length) || length<1)
        throw std::invalid_argument("visual.line.keyframe_min_length_px must be finite and at least 1");
    return length;
}

double depthSupportHalfWidth(rclcpp::Node& node) {
    rcl_interfaces::msg::ParameterDescriptor startup_only;
    startup_only.read_only=true;
    const double width=node.declare_parameter<double>("visual.line.depth_support_half_width_px",2.,startup_only);
    if(!std::isfinite(width) || width<=0)
        throw std::invalid_argument("visual.line.depth_support_half_width_px must be finite and positive");
    RCLCPP_INFO(node.get_logger(),"[LINE-FRONTEND] depth_support_half_width_px=%.2f",width);
    return width;
}

size_t keyframeLineLimit(rclcpp::Node& node,const char* name,int default_limit) {
    rcl_interfaces::msg::ParameterDescriptor startup_only;
    startup_only.read_only=true;
    const auto seeds=node.declare_parameter<int>(name,default_limit,startup_only);
    if(seeds<1)throw std::invalid_argument(std::string(name)+" must be positive");
    return static_cast<size_t>(seeds);
}

int64_t ns(const builtin_interfaces::msg::Time& stamp) {
    return rclcpp::Time(stamp).nanoseconds();
}
int64_t system_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
}
template<typename Map>
void trim(Map& map, size_t max) {
    while(map.size()>max) map.erase(map.begin());
}
LineFrontend::Pose make_pose(const cv::Mat& r,const cv::Mat& t) {
    return {cv::Matx33d(r),cv::Vec3d(t)};
}
cv::Point2d start(const Segment& s) { return {s[0],s[1]}; }
cv::Point2d end(const Segment& s) { return {s[2],s[3]}; }

// Intersect the parameter range of a segment with one axis of a window.
bool clipAxis(double a,double b,double lo,double hi,double& enter,double& leave) {
    const double delta=b-a;
    if(delta==0)return a>=lo && a<=hi;
    double first=(lo-a)/delta,last=(hi-a)/delta;
    if(first>last)std::swap(first,last);
    enter=std::max(enter,first);
    leave=std::min(leave,last);
    return enter<=leave;
}

struct WindowTiming {
    int64_t warp_ns=0, elsed_ns=0;
};

std::vector<Segment> detectInWindow(const cv::Mat& gray,const cv::Point2d& a,const cv::Point2d& b,
                                    double width,upm::ELSED& detector,WindowTiming& timing) {
    const auto delta=b-a;
    const double length=cv::norm(delta);
    if(length<1)return {};
    const auto u=delta*(1/length);
    const cv::Point2d n(-u.y,u.x);
    const auto first=a-u*width,last=b+u*width;
    double enter=0,leave=1;
    // Bound long, partially visible projections before allocating the rotated crop.
    if(!clipAxis(first.x,last.x,-width,gray.cols-1+width,enter,leave) ||
       !clipAxis(first.y,last.y,-width,gray.rows-1+width,enter,leave))return {};
    const int cols=static_cast<int>((leave-enter)*(length+2*width))+1;
    const int rows=static_cast<int>(2*width)+1;
    if(cols<5 || rows<5)return {};
    const auto origin=first+(last-first)*enter-n*width;
    const cv::Matx23d local_to_image(u.x,n.x,origin.x,u.y,n.y,origin.y);
    cv::Mat roi;
    const auto warp_begin=system_ns();
    cv::warpAffine(gray,roi,local_to_image,cv::Size(cols,rows),
                   cv::INTER_LINEAR|cv::WARP_INVERSE_MAP,cv::BORDER_REPLICATE);
    const auto elsed_begin=system_ns();
    const auto detected=detector.detect(roi);
    timing.warp_ns+=elsed_begin-warp_begin;
    timing.elsed_ns+=system_ns()-elsed_begin;
    std::vector<Segment> result;
    for(const auto& line:detected){
        const auto p=start(line),q=end(line);
        double lo=0,hi=1;
        if(!clipAxis(p.x,q.x,0,cols-1,lo,hi) || !clipAxis(p.y,q.y,0,rows-1,lo,hi))continue;
        const auto to_image=[&](const cv::Point2d& r){return origin+u*r.x+n*r.y;};
        const auto x=to_image(p+(q-p)*lo),y=to_image(p+(q-p)*hi);
        lo=0;hi=1;
        if(!clipAxis(x.x,y.x,0,gray.cols-1,lo,hi) || !clipAxis(x.y,y.y,0,gray.rows-1,lo,hi))continue;
        const auto s=x+(y-x)*lo,t=x+(y-x)*hi;
        if(cv::norm(t-s)>=1)result.emplace_back(s.x,s.y,t.x,t.y);
    }
    return result;
}

class LineCandidateGrid {
public:
    LineCandidateGrid(cv::Size size,const std::vector<Segment>& lines)
        : lines_(lines),cols_((size.width+cell_size-1)/cell_size),
          rows_((size.height+cell_size-1)/cell_size),cells_(cols_*rows_) {
        for(size_t i=0;i<lines_.size();++i){
            const auto& line=lines_[i];
            if(!std::all_of(line.val,line.val+4,[](float x){return std::isfinite(x);}))continue;
            visit(start(line),end(line),0,[&](size_t cell){cells_[cell].push_back(i);});
        }
    }

    std::vector<size_t> nearby(const cv::Point2d& a,const cv::Point2d& b,double width) const {
        std::vector<size_t> result;
        const auto delta=b-a;
        const double length=cv::norm(delta);
        if(length<1)return result;
        const auto direction=delta*(1/length);
        const cv::Point2d normal(-direction.y,direction.x);
        std::vector<bool> seen(lines_.size(),false);
        // The expanded grid corridor encloses the rotated window, including its corners.
        visit(a,b,std::sqrt(2.)*width,[&](size_t cell){
            for(size_t i:cells_[cell]){
                if(seen[i])continue;
                seen[i]=true;
                const auto first=start(lines_[i])-a,last=end(lines_[i])-a;
                double enter=0,leave=1;
                if(clipAxis(first.dot(direction),last.dot(direction),-width,length+width,enter,leave) &&
                   clipAxis(first.dot(normal),last.dot(normal),-width,width,enter,leave))
                    result.push_back(i);
            }
        });
        // Retain the original candidate order for geometric and descriptor ties.
        std::sort(result.begin(),result.end());
        return result;
    }

private:
    static constexpr int cell_size=16;
    static int cellFor(double coordinate,int count) {
        // Edge cells include detections whose fitted endpoints extend past the image.
        return static_cast<int>(std::clamp(coordinate/cell_size,0.,double(count-1)));
    }
    template<typename Visit>
    void visit(const cv::Point2d& a,const cv::Point2d& b,double padding,Visit callback) const {
        const int top=cellFor(std::min(a.y,b.y)-padding,rows_);
        const int bottom=cellFor(std::max(a.y,b.y)+padding,rows_);
        const double infinity=std::numeric_limits<double>::infinity();
        for(int row=top;row<=bottom;++row){
            const double lo=row==0?-infinity:row*cell_size-padding;
            const double hi=row==rows_-1?infinity:(row+1)*cell_size+padding;
            double enter=0,leave=1;
            if(!clipAxis(a.y,b.y,lo,hi,enter,leave))continue;
            const double x1=a.x+(b.x-a.x)*enter,x2=a.x+(b.x-a.x)*leave;
            const int left=cellFor(std::min(x1,x2)-padding,cols_);
            const int right=cellFor(std::max(x1,x2)+padding,cols_);
            for(int col=left;col<=right;++col)callback(row*cols_+col);
        }
    }

    const std::vector<Segment>& lines_;
    const int cols_,rows_;
    std::vector<std::vector<size_t>> cells_;
};

std::vector<ORB_SLAM3::LineDescriptor> describeLines(
    const cv::Mat& gray,const std::vector<Segment>& segments,const std::vector<size_t>& selected,
    bool bidirectional,
    const cv::line_descriptor::BinaryDescriptor& lbd,int64_t& compute_ns) {
    std::vector<ORB_SLAM3::LineDescriptor> result(segments.size());
    std::vector<cv::line_descriptor::KeyLine> keys;
    std::vector<size_t> segment_indices;
    bidirectional=false; // One canonical LBD for every detected segment.
    const size_t directions=1;
    keys.reserve(directions*selected.size());
    for(const size_t i:selected){
        auto a=start(segments[i]),b=end(segments[i]);
        const auto delta=b-a;
        if(std::abs(delta.x)>=std::abs(delta.y) ? delta.x<0 : delta.y<0)std::swap(a,b);
        const auto length=cv::norm(b-a);
        if(!std::isfinite(length) || length<1)continue;
        segment_indices.push_back(i);
        for(size_t direction=0;direction<directions;++direction){
            cv::line_descriptor::KeyLine key{};
            key.class_id=static_cast<int>(keys.size());
            key.octave=0;
            key.startPointX=key.sPointInOctaveX=a.x;
            key.startPointY=key.sPointInOctaveY=a.y;
            key.endPointX=key.ePointInOctaveX=b.x;
            key.endPointY=key.ePointInOctaveY=b.y;
            key.angle=std::atan2(b.y-a.y,b.x-a.x);
            key.lineLength=length;
            key.numOfPixels=cvRound(length)+1;
            key.pt=(a+b)*.5;
            key.size=std::abs((b.x-a.x)*(b.y-a.y));
            key.response=length/std::max(gray.rows,gray.cols);
            keys.push_back(key);
            std::swap(a,b);
        }
    }
    if(keys.empty())return result;
    cv::Mat binary;
    const auto compute_begin=system_ns();
    lbd.compute(gray,keys,binary);
    compute_ns=system_ns()-compute_begin;
    if(binary.type()!=CV_8UC1 || binary.cols!=32 || binary.rows!=static_cast<int>(directions*segment_indices.size()))
        throw std::runtime_error("OpenCV returned an unexpected LBD descriptor matrix");
    for(size_t i=0;i<segment_indices.size();++i){
        auto& descriptor=result[segment_indices[i]];
        for(size_t direction=0;direction<directions;++direction)
            std::copy_n(binary.ptr<uint8_t>(static_cast<int>(directions*i+direction)),
                        descriptor.directions[direction].size(),descriptor.directions[direction].begin());
        if(!bidirectional)descriptor.directions[1]=descriptor.directions[0];
        descriptor.valid=true;
    }
    return result;
}

bool clear(const Segment& segment,const cv::Mat& mask) {
    if(mask.empty()) return true;
    cv::LineIterator it(mask,start(segment),end(segment),8);
    for(int i=0;i<it.count;++i,++it) if(**it) return false;
    return true;
}
std::vector<cv::Point2d> project(const std::vector<Point>& points,const cv::Mat& k,const cv::Mat& d) {
    std::vector<cv::Point2d> out;
    if(!points.empty()) cv::projectPoints(points,Point{},Point{},k,d,out);
    return out;
}
enum TrackGate { Length, Direction, Distance, Overlap, LbdMissing, LbdDistance, Eligible, Occupied, GateCount };
constexpr const char* track_gate_codes[]={
    "OLD_PROJECTED_LENGTH","OLD_DIRECTION","OLD_ENDPOINT_DISTANCE","OLD_OVERLAP",
    "LBD_UNAVAILABLE","LBD_DISTANCE","OTHER_CANDIDATE_SELECTED","MEASUREMENT_ALREADY_USED"
};
struct TrackAudit {
    std::array<size_t,GateCount> counts{};
    uint64_t line_id=0;
    int hamming=-1;
};

bool geometry(const Segment& segment,const cv::Point2d& a,const cv::Point2d& b,double gate,double& score,
              TrackGate* reason=nullptr) {
    const auto reject=[&](TrackGate code){if(reason)*reason=code;return false;};
    if(std::getenv("LVI_AB_INFINITE_LINE_SEARCH")){
        const auto projected=b-a;
        const double plen=cv::norm(projected);
            const auto delta=end(segment)-start(segment);const double length=cv::norm(delta);
        if(plen<1. || length<1.)return reject(Length);
        const auto tangent=projected*(1./plen);
        if(std::abs(tangent.dot(delta))<.97*length)return reject(Direction);
        const cv::Point2d normal(-tangent.y,tangent.x);
        score=std::max(std::abs(normal.dot(start(segment)-a)),std::abs(normal.dot(end(segment)-a)));
        if(score>gate)return reject(Distance);
        return true;
    }
    const auto delta=end(segment)-start(segment);
    const auto projected=b-a;
    const double length=cv::norm(delta), projected_length=cv::norm(projected);
    if(length<1 || projected_length<1) return reject(Length);
    const auto u=delta*(1/length);
    if(std::abs(u.dot(projected))<0.97*projected_length) return reject(Direction);
    const cv::Point2d n(-u.y,u.x);
    const double ea=std::abs(n.dot(a-start(segment))),eb=std::abs(n.dot(b-start(segment)));
    const double sa=u.dot(a-start(segment)),sb=u.dot(b-start(segment));
    const double overlap=std::min(length,std::max(sa,sb))-std::max(0.,std::min(sa,sb));
    score=std::max(ea,eb);
    if(!(score<=gate))return reject(Distance);
    if(!(overlap>=.30*std::min(length,projected_length)))return reject(Overlap);
    return true;
}
// Two perpendicular endpoint residuals, unit pixel variance, 2-DoF chi-square gate.
bool posteriorInlier(const Segment& segment,const cv::Point2d& a,const cv::Point2d& b,
                     const char** reason=nullptr) {
    double score;
    TrackGate gate;
    if(!geometry(segment,a,b,std::sqrt(5.991),score,reason?&gate:nullptr)){
        if(reason)*reason=track_gate_codes[gate];
        return false;
    }
    if(std::getenv("LVI_AB_INFINITE_LINE_SEARCH")){
        const auto projected=b-a;const double length=cv::norm(projected);
        const cv::Point2d normal(-projected.y/length,projected.x/length);
        const double ea=normal.dot(start(segment)-a),eb=normal.dot(end(segment)-a);
        if(ea*ea+eb*eb<=5.991)return true;
        if(reason)*reason="OLD_ENDPOINT_CHI2";
        return false;
    }
    const auto delta=end(segment)-start(segment);const double length=cv::norm(delta);
    const cv::Point2d n(-delta.y/length,delta.x/length);
    const double ea=n.dot(a-start(segment)),eb=n.dot(b-start(segment));
    if(ea*ea+eb*eb<=5.991)return true;
    if(reason)*reason="OLD_ENDPOINT_CHI2";
    return false;
}
struct FitAudit {
    const char* reason="PASS";
    size_t candidates=0, inliers=0, support=0;
    unsigned bins=0;
    double span=0;
    double baRms=0; // Diagnostic export only; no influence on fit admission.
};
struct CandidateAudit {
    const char* reason=nullptr;
    FitAudit fit;
    bool fit_checked=false;
    int seed_index=-1;
    uint64_t old_line=0;
    int lbd_hamming=-1;
    size_t lbd_rejections=0;
};

struct FittedSeed {
    size_t detection;
    FitAudit fit;
    ORB_SLAM3::LviLineSeed seed;
};

std::vector<size_t> rankSeeds(const std::vector<FittedSeed>& seeds,
                             const std::vector<Segment>& lines,const std::vector<double>& salience,
                             cv::Size image) {
    constexpr int columns=4, rows=3, orientations=4;
    std::array<std::vector<size_t>,columns*rows*orientations> groups;
    const auto better=[&](size_t left,size_t right){
        const auto& a=seeds[left];
        const auto& b=seeds[right];
        return std::tie(a.fit.bins,salience[a.detection],a.fit.span,a.fit.support)>
               std::tie(b.fit.bins,salience[b.detection],b.fit.span,b.fit.support);
    };
    for(size_t i=0;i<seeds.size();++i){
        const auto& line=lines[seeds[i].detection];
        const auto midpoint=(start(line)+end(line))*.5;
        const auto direction=end(line)-start(line);
        const double angle=std::fmod(std::atan2(direction.y,direction.x)+CV_PI,CV_PI);
        const int x=std::clamp(static_cast<int>(columns*midpoint.x/image.width),0,columns-1);
        const int y=std::clamp(static_cast<int>(rows*midpoint.y/image.height),0,rows-1);
        const int orientation=std::clamp(static_cast<int>(orientations*angle/CV_PI),0,orientations-1);
        groups[(y*columns+x)*orientations+orientation].push_back(i);
    }
    return joint::coverageOrder(groups,better);
}

bool fit(const Segment& segment,const std::vector<Point>& points,
         const std::vector<cv::Point2d>& pixels,const cv::Mat& k,const cv::Mat& d,
         double support_half_width,Point& a,Point& b,FitAudit& audit) {
    const auto reject=[&](const char* reason){audit.reason=reason; return false;};
    const auto delta=end(segment)-start(segment);
    const double length=cv::norm(delta);
    const auto u=delta*(1/length);
    const cv::Point2d normal(-u.y,u.x);
    std::vector<size_t> candidates;
    std::vector<double> along;
    for(size_t i=0;i<pixels.size();++i) {
        const auto v=pixels[i]-start(segment);
        const double s=u.dot(v);
        if(s<0 || s>length || std::abs(normal.dot(v))>support_half_width) continue;
        candidates.push_back(i); along.push_back(s);
    }
    audit.candidates=candidates.size();
    if(candidates.size()<6) return reject("CANDIDATES_LT_6");
    std::mt19937 rng(23);
    std::uniform_int_distribution<size_t> choose(0,candidates.size()-1);
    std::vector<size_t> best;
    unsigned best_bins=0;
    bool ambiguous=false;
    for(int trial=0;trial<40;++trial) {
        const auto& origin=points[candidates[choose(rng)]];
        auto axis=points[candidates[choose(rng)]]-origin;
        const auto norm=cv::norm(axis);
        if(norm<.10) continue;
        axis*=1/norm;
        std::vector<size_t> inliers;
        bool bins[6]{};
        for(size_t i=0;i<candidates.size();++i) {
            if(cv::norm((points[candidates[i]]-origin).cross(axis))>.025) continue;
            inliers.push_back(i);
            bins[std::min(5,static_cast<int>(along[i]/length*6))]=true;
        }
        const unsigned occupied=std::count(std::begin(bins),std::end(bins),true);
        if(occupied<3 || inliers.size()<6) continue;
        if(occupied>best_bins || (occupied==best_bins && inliers.size()>best.size())) {
            std::vector<size_t> overlap;
            std::set_intersection(best.begin(),best.end(),inliers.begin(),inliers.end(),std::back_inserter(overlap));
            ambiguous=!best.empty() && occupied==best_bins &&
                best.size()>=.8*inliers.size() && overlap.size()<=.2*best.size();
            best_bins=occupied;
            best=std::move(inliers);
        } else if(occupied==best_bins && inliers.size()>=.8*best.size()) {
            std::vector<size_t> overlap;
            std::set_intersection(best.begin(),best.end(),inliers.begin(),inliers.end(),std::back_inserter(overlap));
            ambiguous=ambiguous || overlap.size()<=.2*inliers.size();
        }
    }
    audit.inliers=best.size(); audit.bins=best_bins;
    if(best.empty()) return reject("NO_MODEL_WITH_6_INLIERS_AND_3_BINS");
    if(ambiguous) return reject("AMBIGUOUS_MODELS");
    cv::Mat data(static_cast<int>(best.size()),3,CV_64F);
    double lo=length,hi=0;
    for(size_t j=0;j<best.size();++j) {
        const size_t i=best[j];
        const auto& p=points[candidates[i]];
        for(int c=0;c<3;++c) data.at<double>(static_cast<int>(j),c)=p[c];
        lo=std::min(lo,along[i]); hi=std::max(hi,along[i]);
    }
    audit.span=(hi-lo)/length;
    if(hi-lo<.45*length) return reject("SPAN_LT_45_PERCENT");
    const cv::PCA pca(data,cv::Mat(),cv::PCA::DATA_AS_ROW,1);
    const Point origin(pca.mean.at<double>(0),pca.mean.at<double>(1),pca.mean.at<double>(2));
    const Point axis(pca.eigenvectors.at<double>(0),pca.eigenvectors.at<double>(1),pca.eigenvectors.at<double>(2));
    lo=std::numeric_limits<double>::infinity(); hi=-lo;
    size_t support=0;double baSquaredError=0.;
    for(const auto i:best) {
        const auto offset=points[candidates[i]]-origin;
        const double perpendicular=cv::norm(offset.cross(axis));
        if(perpendicular>.025) continue;
        baSquaredError+=perpendicular*perpendicular;
        const double p=offset.dot(axis);
        lo=std::min(lo,p); hi=std::max(hi,p);
        ++support;
    }
    audit.support=support;
    if(support) audit.baRms=std::sqrt(baSquaredError/support);
    if(support<6) return reject("PCA_SUPPORT_LT_6");
    if(hi-lo<.10) return reject("LENGTH_3D_LT_10CM");
    a=origin+lo*axis; b=origin+hi*axis;
    // Experimental extent: intersect each detected endpoint ray with the
    // fitted line in the least-distance sense. The ray and noisy fitted line
    // need not intersect; the returned endpoint always lies ON the 3D line.
    if(std::getenv("LVI_LINE_IMAGE_ENDPOINT_EXTENT")) {
        std::vector<cv::Point2d> rays;
        cv::undistortPoints(std::vector<cv::Point2d>{start(segment),end(segment)},rays,k,d);
        const auto endpoint=[&](const cv::Point2d& uv,Point& out) {
            Point ray(uv.x,uv.y,1.);ray*=1./cv::norm(ray);
            const double cosine=axis.dot(ray),denom=1.-cosine*cosine;
            if(!std::isfinite(denom) || denom<1e-6)return false;
            const double extent=(cosine*origin.dot(ray)-origin.dot(axis))/denom;
            out=origin+extent*axis;
            return std::isfinite(extent) && out.dot(ray)>0.;
        };
        if(rays.size()!=2 || !endpoint(rays[0],a) || !endpoint(rays[1],b))
            return reject("IMAGE_ENDPOINT_RAY_DEGENERATE");
        if(cv::norm(b-a)<.10)return reject("IMAGE_ENDPOINT_LENGTH_3D_LT_10CM");
    }
    if(a[2]<=0.2 || b[2]<=0.2) return reject("ENDPOINT_BEHIND_NEAR_PLANE");
    const auto uv=project({a,b},k,d);
    double score;
    const bool pass=geometry(segment,uv[0],uv[1],3,score);
    if(!pass) {
        const auto v=uv[1]-uv[0]; const double pl=cv::norm(v);
        if(pl<1) return reject("REPROJECTED_LENGTH_LT_1PX");
        if(std::abs(u.dot(v))<.97*pl) return reject("REPROJECTION_DIRECTION");
        const double ea=std::abs(normal.dot(uv[0]-start(segment)));
        const double eb=std::abs(normal.dot(uv[1]-start(segment)));
        if(std::max(ea,eb)>3) return reject("REPROJECTION_DISTANCE_GT_3PX");
        return reject("REPROJECTION_OVERLAP_LT_30_PERCENT");
    }
    if(delta.dot(uv[1]-uv[0])<0.)std::swap(a,b);
    return true;
}
}

LineFrontend::LineFrontend(rclcpp::Node& node,bool mask,std::chrono::milliseconds wait,
                           lvi_depth::LviDenseQueryFn query,ReadMap read_map,SubmitFrame submit,Observe observe)
    : mask_enabled_(mask),mask_wait_(wait),query_(std::move(query)),
      read_map_(std::move(read_map)),submit_(std::move(submit)),observe_(std::move(observe)),
      logger_(node.get_logger()),frames_("/tmp/lvi_guide_lines.csv"),
      tracks_("/tmp/lvi_guide_line_tracks.csv"),
      detector_(makeDetector(node)),
      lbd_(cv::line_descriptor::BinaryDescriptor::createBinaryDescriptor()),
      lbd_max_hamming_(lbdThreshold(node)),
      search_window_px_(searchWindow(node)),
      depth_support_half_width_px_(depthSupportHalfWidth(node)),
      keyframe_min_length_px_(keyframeMinLength(node)),
      initial_keyframe_max_new_lines_(keyframeLineLimit(node,"visual.line.initial_keyframe_max_new_lines",60)),
      keyframe_max_new_lines_(keyframeLineLimit(node,"visual.line.keyframe_max_seeds",50)),
      worker_(2,[this](Task&& task){process(std::move(task));}),
      keyframe_worker_(32,[this](Task&& task){process(std::move(task));}) {
    RCLCPP_INFO(logger_,"[LINE-FRONTEND] keyframe=FULL_ELSED min_length_px=%.1f first_max_new=%zu max_new=%zu ordinary=FULL_ELSED_ONCE_SINGLE_LBD keyframe=REUSE_EXTRACTION_AND_ASSOCIATIONS",
                keyframe_min_length_px_,initial_keyframe_max_new_lines_,keyframe_max_new_lines_);
    frames_<<"stamp_ns,extract_begin_ns,extract_end_ns,detected,kept,matched,born,map_size,gate,dense_scans,dense_pixels,map_id,map_revision,keyframe_id,map_obs1,map_obs2,matched_obs1,matched_obs2,observation_count,observation_ready_ns,observation_handoff_ns,"
           <<"worker_start_ns,worker_lock_ns,visible_lines,window_ns,window_warp_ns,window_elsed_ns,lbd_start_ns,lbd_end_ns,lbd_compute_ns,pack_ns,track_log_ns,lbd_segments,lbd_directions,full_detect_begin_ns,full_detect_end_ns,full_detect_ns,geometry_filter_ns,detection_reused,cached_associations,descriptor_reused\n";
    tracks_<<"stamp_ns,line_id,observations,u1,v1,u2,v2,x1,y1,z1,x2,y2,z2,map_id,map_revision,gate,keyframe_id,lbd_hamming\n";
    overlay_=node.create_publisher<Image>("/lvi/line_fit/masked_overlay",2);
}
LineFrontend::~LineFrontend(){worker_.stop();keyframe_worker_.stop();}
void LineFrontend::image(Image::ConstSharedPtr image) {
    {std::lock_guard<std::mutex> lock(mutex_);
     images_.insert_or_assign(ns(image->header.stamp),image);trim(images_,40);}
    worker_.submit({std::move(image),Clock::now()+mask_wait_});
}
void LineFrontend::keyframe(double stamp,uint64_t id,uint64_t map) {
    Image::ConstSharedPtr image;
    const auto target=static_cast<int64_t>(std::llround(stamp*1e9));
    {
        std::lock_guard<std::mutex> lock(mutex_);
        const auto it=images_.lower_bound(target-2000);
        if(it!=images_.end() && std::llabs(it->first-target)<=2000)image=it->second;
    }
    if(!image){RCLCPP_WARN(logger_,"[LINE-KF-SKIP] kf=%lu stamp=%.6f reason=IMAGE_EXPIRED",id,stamp);return;}
    const auto dropped=keyframe_worker_.dropped();
    keyframe_worker_.submit({std::move(image),Clock::now()+std::chrono::milliseconds(450),true,id,map});
    if(keyframe_worker_.dropped()!=dropped)
        RCLCPP_ERROR(logger_,"[LINE-KF-SKIP] reason=KEYFRAME_QUEUE_OVERFLOW");
}
void LineFrontend::mask(Image::ConstSharedPtr mask) {
    const auto stamp=ns(mask->header.stamp);
    std::lock_guard<std::mutex> lock(mutex_);
    masks_.try_emplace(stamp,Mask{std::move(mask),Clock::now()});
    trim(masks_,24); ready_.notify_all();
}
void LineFrontend::pose(int64_t stamp,const cv::Mat& r,const cv::Mat& t,bool preview) {
    if(const char* dir=std::getenv("LVI_PIXEL_MATCH_DIR")) {
        if(!preview) {
            std::filesystem::create_directories(dir);
            cv::FileStorage fs(std::string(dir)+"/"+std::to_string(stamp)+"-lio.yml.gz",cv::FileStorage::WRITE);
            fs<<"Rwc"<<r<<"twc"<<t;fs.release();
        }
    }

    Quality data;bool have=false;
    const auto pose=make_pose(r,t);
    {
        std::lock_guard<std::mutex> lock(mutex_);
        auto& poses=preview?preview_:posterior_;
        poses.insert_or_assign(stamp,pose);
        trim(poses,preview?200:60); ready_.notify_all();
        auto it=pending_quality_.find(stamp);
        if(!preview && it!=pending_quality_.end()){data=std::move(it->second);pending_quality_.erase(it);have=true;}
    }
    if(have)quality(std::move(data),pose);
}
// Shared by ordinary-frame tracking statistics and persistent keyframe observations.
template<class Landmark,class Match,class CameraPose>
static const char* reviewLine(const Landmark& line,const Match& match,
                              const CameraPose& pose,const cv::Mat& k,const cv::Mat& d) {
    const auto inverse=pose.rotation.t();
    const Point a=inverse*(Point(line.a.data())-pose.translation);
    const Point b=inverse*(Point(line.b.data())-pose.translation);
    if(a[2]<=.20 || b[2]<=.20)return "OLD_ENDPOINT_DEPTH";
    const auto uv=project({a,b},k,d);
    for(const auto& endpoint:uv)
        if(!std::isfinite(endpoint.x)||!std::isfinite(endpoint.y))return "INVALID_PROJECTION";
    const Segment measured(match.pixels[0],match.pixels[1],match.pixels[2],match.pixels[3]);
    const char* reason="INLIER";
    return posteriorInlier(measured,uv[0],uv[1],&reason)?"INLIER":reason;
}

static void coverage(const ORB_SLAM3::LviLineFrame& frame,const cv::Mat& k,bool confirmed,joint::LineSupport& stats){
    std::set<uint64_t> ids(frame.inliers.begin(),frame.inliers.end());
    std::set<int> cells,directions;
    for(const auto& m:frame.matches)if(!confirmed || ids.count(m.id)){
        const auto& p=m.pixels;
        const double w=std::max(1.,2.*k.at<double>(0,2)),h=std::max(1.,2.*k.at<double>(1,2));
        const int x=std::max(0,std::min(3,int(2.*(p[0]+p[2])/w)));
        const int y=std::max(0,std::min(2,int(1.5*(p[1]+p[3])/h)));
        cells.insert(4*y+x);
        const double angle=std::atan2(p[3]-p[1],p[2]-p[0])+CV_PI;
        directions.insert(int(angle*4./CV_PI)%4);
    }
    stats.cells=cells.size();stats.directions=directions.size();
}
void LineFrontend::quality(Quality data,const Pose& pose) {
    data.frame.trackingOnly=true;
    data.frame.seeds.clear();data.frame.inliers.clear();
    const bool audit=std::getenv("LVI_LINE_TRACK_AUDIT_DIR")!=nullptr;
    for(const auto& match:data.frame.matches){
        const auto record=[&](const char* reason){
            if(audit)RCLCPP_INFO(logger_,"[LINE-POSTERIOR-AUDIT] stamp=%.9f line=%lu result=%s",
                data.frame.timestamp,match.id,reason);
        };
        auto landmark=joint::resolve(data.map.mapId,true,match.id);
        const char* reason=landmark.state==joint::LandmarkState::Invalid?"OLD_LINE_UNAVAILABLE":
            reviewLine(landmark,match,pose,data.k,data.d);
        joint::review(std::llround(data.frame.timestamp*1e9),true,match.id,reason,[&]{data.frame.inliers.push_back(match.id);});
        record(reason);
    }
    if(std::getenv("LVI_LINE_LIFECYCLE_AUDIT"))RCLCPP_INFO(logger_,"[LINE-QUALITY] stamp=%.9f visible=%zu candidates=%zu inliers=%zu",data.frame.timestamp,data.frame.visible.size(),data.frame.matches.size(),data.frame.inliers.size());
    joint::LineSupport stats;
    stats.matches=data.frame.matches.size();stats.confirmed=data.frame.inliers.size();stats.visible=data.frame.visible.size();
    joint::endReview(std::llround(data.frame.timestamp*1e9),true,stats.confirmed);
    coverage(data.frame,data.k,true,stats);
    joint::lineSupport(data.map.mapId,std::llround(data.frame.timestamp*1e9),stats);
    submit_(data.map,std::move(data.frame));
}
void LineFrontend::lio_ready(int64_t stamp) {
    std::lock_guard<std::mutex> lock(mutex_);
    if(stamp==ready_stamp_) return;
    ready_stamp_=stamp;
    pending_quality_.clear();
    posterior_.clear();
    preview_.clear();
    ready_.notify_all();
}
void LineFrontend::camera(const cv::Mat& k,const cv::Mat& d) {
    std::lock_guard<std::mutex> lock(mutex_);
    k_=k; d_=d;
}

void LineFrontend::process(Task&& task) {
    const auto worker_start_ns=system_ns();
    std::lock_guard<std::mutex> processing(process_mutex_);
    const auto worker_lock_ns=system_ns();
    const auto stamp=ns(task.image->header.stamp);
    bool reported=task.is_keyframe;
    struct OnExit{std::function<void()> fn;~OnExit(){fn();}};
    OnExit failed{[&]{if(!reported)observe_(stamp,UINT64_MAX,{});}};
    try {
        const auto image=cv_bridge::toCvShare(task.image,"mono8");
        const char* overlay_dir=task.is_keyframe?std::getenv("LVI_LINE_KF_OVERLAY_DIR"):nullptr;
        const char* tracking_dir=task.is_keyframe?nullptr:std::getenv("LVI_LINE_TRACK_AUDIT_DIR");
        cv::Mat mask,k,d;
        Image::ConstSharedPtr source_mask;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            if(mask_enabled_) {
                const bool available=ready_.wait_until(lock,task.deadline,[&]{
                    const auto it=masks_.find(stamp);
                    return it!=masks_.end() && it->second.arrival<=task.deadline;
                });
                if(!available) {
                    const auto skipped=system_ns();
                    frames_<<stamp<<','<<skipped<<','<<skipped<<",0,0,0,0,"
                           <<"0,MASK_TIMEOUT,0,0,0,0,-1,0,0,0,0,0,0,0,"
                           <<worker_start_ns<<','<<worker_lock_ns<<",0,0,0,0,0,0,0,0,0,0,0\n"<<std::flush;
                    return;
                }
                source_mask=masks_.at(stamp).image;
            }
            k=k_; d=d_;
        }
        if(source_mask) {
            if(source_mask->header.frame_id!=task.image->header.frame_id ||
               uint64_t(source_mask->width)*task.image->height!=uint64_t(source_mask->height)*task.image->width) return;
            cv::resize(cv_bridge::toCvShare(source_mask,"mono8")->image,mask,image->image.size(),0,0,cv::INTER_NEAREST);
        }
        std::shared_ptr<const CachedExtraction> cached;
        std::vector<Segment> ordinary_detections;
        std::vector<double> ordinary_salience;
        const auto full_detect_begin_ns=system_ns();
        if(task.is_keyframe){
            std::lock_guard<std::mutex> lock(mutex_);
            const auto it=extraction_cache_.lower_bound(stamp-2000);
            if(it!=extraction_cache_.end() && std::abs(it->first-stamp)<=2000)cached=it->second;
            if(!cached)throw std::runtime_error("KF_EXTRACTION_CACHE_MISS: refusing duplicate ELSED");
        }else{
            // ELSED produces segments and salience in the same detection pass/order.
            const auto full=detector_->detectSalient(image->image);
            for(const auto& feature:full)if(clear(feature.segment,mask)){
                ordinary_detections.push_back(feature.segment);ordinary_salience.push_back(feature.salience);
            }
            auto initial=std::make_shared<CachedExtraction>();
            initial->lines=ordinary_detections;initial->salience=ordinary_salience;
            initial->descriptors.resize(initial->lines.size());initial->used.assign(initial->lines.size(),false);
            {std::lock_guard<std::mutex> lock(mutex_);initial->ready_stamp=ready_stamp_;
             extraction_cache_.insert_or_assign(stamp,initial);trim(extraction_cache_,40);}
        }
        const auto full_detect_end_ns=system_ns();
        const int64_t full_detect_ns=task.is_keyframe?0:full_detect_end_ns-full_detect_begin_ns;
        Pose prediction,posterior;
        bool predicted=false,authoritative=false;
        int64_t ready_stamp=0;
        int64_t prediction_stamp=0;
        const char* prediction_source="UNAVAILABLE";
        {
            std::unique_lock<std::mutex> lock(mutex_);
            // Ordinary frames only use the same-exposure prediction. Wait here,
            // before projection/window extraction, independently of ORB extraction.
            auto exact=[&]{auto it=preview_.lower_bound(stamp-2000);return it!=preview_.end() && std::abs(it->first-stamp)<=2000;};
            if(!task.is_keyframe && ready_stamp_ && !exact())
                ready_.wait_for(lock,std::chrono::milliseconds(40),exact);
            if(exact()) {
                const auto it=preview_.lower_bound(stamp-2000);
                prediction=it->second;predicted=true;prediction_stamp=it->first;
                prediction_source="EXACT_IMU_PREVIEW";
            } else if(task.is_keyframe) {
                const auto past=posterior_.lower_bound(stamp);
                if(past!=posterior_.begin() && stamp-std::prev(past)->first<=150000000) {
                    prediction=std::prev(past)->second;predicted=true;
                    prediction_stamp=std::prev(past)->first;prediction_source="PREVIOUS_POSTERIOR";
                }
            }
            if(task.is_keyframe && posterior_.count(stamp)){
                prediction=posterior_.at(stamp);predicted=true;
            }
            ready_stamp=ready_stamp_;
        }
        if(map_ready_stamp_!=ready_stamp) {
            map_ready_stamp_=ready_stamp;
            last_query_stamp_=0;
        }
        joint::exposure(stamp);
        const auto map=read_map_();
        if(!task.is_keyframe)joint::count(stamp,true,"commit_sequence",joint::identity(map.mapId,stamp).sequence);
        if(task.is_keyframe && map.mapId!=task.map_id)return;
        if(!map.valid || (map.lidarReadyNs && map.lidarReadyNs!=ready_stamp)) return;
        ORB_SLAM3::LviLineFrame line_frame;
        line_frame.timestamp=rclcpp::Time(stamp).seconds();
        line_frame.lidarReadyNs=ready_stamp;
        line_frame.maxLbdHamming=lbd_max_hamming_;
        line_frame.initialMaxNewLines=joint::budgets().initialLines;
        line_frame.maxNewLines=joint::budgets().lines;
        std::vector<Segment> lines,all_detections;
        std::vector<double> salience;
        size_t detected=0;
        const auto begin=task.is_keyframe?system_ns():full_detect_begin_ns;
        if(task.is_keyframe){
            lines=cached->lines;salience=cached->salience;detected=lines.size();
            if(overlay_dir)all_detections=lines;
        }else{lines=ordinary_detections;salience=ordinary_salience;detected=lines.size();}
        struct Search {
            const ORB_SLAM3::LviMapLineView* landmark;
            cv::Point2d a,b;
            std::vector<size_t> candidates;
            size_t detected=0;
            size_t chosen=0;
            std::vector<double> geometry_scores; // Pair-specific: one candidate can serve multiple windows.
        };
        std::vector<Search> searches;
        int64_t window_ns=0;
        WindowTiming window_timing;
        if(!task.is_keyframe && predicted && !k.empty() && !map.lines.empty()) {
            const auto inverse=prediction.rotation.t();
            for(const auto& landmark:map.lines) {
                if(!joint::inView(map.mapId,landmark.id,{{prediction.translation[0],prediction.translation[1],prediction.translation[2]}},std::numeric_limits<double>::infinity()))continue;
                const Point a=inverse*(Point(landmark.a.data())-prediction.translation);
                const Point b=inverse*(Point(landmark.b.data())-prediction.translation);
                if(a[2]<=.20 || b[2]<=.20) continue;
                const auto uv=project({a,b},k,d);
                if(!std::isfinite(uv[0].x)||!std::isfinite(uv[0].y)||!std::isfinite(uv[1].x)||!std::isfinite(uv[1].y))continue;
                auto windowA=uv[0],windowB=uv[1];
                if(std::getenv("LVI_AB_INFINITE_LINE_SEARCH")){
                    auto tangent=windowB-windowA;const double length=cv::norm(tangent);
                    if(length<1e-6)continue;tangent*=1./length;
                    const cv::Point2d center(.5*(image->image.cols-1),.5*(image->image.rows-1));
                    const auto foot=windowA+tangent*tangent.dot(center-windowA);
                    const double span=std::hypot(image->image.cols,image->image.rows);
                    windowA=foot-span*tangent;windowB=foot+span*tangent;
                }
                cv::Point clippedA(cvRound(windowA.x),cvRound(windowA.y)),clippedB(cvRound(windowB.x),cvRound(windowB.y));
                if(!cv::clipLine(cv::Size(image->image.cols,image->image.rows),clippedA,clippedB))continue;
                if(cv::norm(clippedB-clippedA)<16.)continue;
                line_frame.visible.push_back(landmark.id);
                searches.push_back({&landmark,
                    std::getenv("LVI_AB_INFINITE_LINE_SEARCH")?cv::Point2d(clippedA):uv[0],
                    std::getenv("LVI_AB_INFINITE_LINE_SEARCH")?cv::Point2d(clippedB):uv[1],{}});
            }
            // Spatial grid searches a narrow corridor; no per-map-line image detection.
            const auto search_begin=system_ns();
            const LineCandidateGrid grid(image->image.size(),lines);
            for(auto& search:searches){
                search.candidates=grid.nearby(search.a,search.b,search_window_px_);
                search.detected=search.candidates.size();
            }
            window_ns=system_ns()-search_begin;
        }

        const auto finish=system_ns();
        const auto kept=lines.size();
        const cv::Mat overlay_detections=overlay_dir?cv::Mat(all_detections,true):cv::Mat{};
        if(!task.is_keyframe && overlay_->get_subscription_count()) {
            cv::Mat bgr;
            cv::cvtColor(image->image,bgr,cv::COLOR_GRAY2BGR);
            for(const auto& line:lines)cv::line(bgr,start(line),end(line),{0,255,0},2,cv::LINE_AA);
            overlay_->publish(*cv_bridge::CvImage(task.image->header,"bgr8",bgr).toImageMsg());
        }
        std::vector<TrackAudit> tracking_audit(tracking_dir?lines.size():0);
        std::vector<size_t> lbd_segments;
        lbd_segments.reserve(lines.size());
        const auto geometry_begin_ns=system_ns();
        if(task.is_keyframe){
            for(size_t i=0;i<lines.size();++i)
                if(!cached->used[i] && cv::norm(end(lines[i])-start(lines[i]))>=keyframe_min_length_px_ && !cached->descriptors[i].valid)
                    lbd_segments.push_back(i);
        }else{
            std::vector<bool> selected(lines.size(),false);
            for(auto& search:searches){
                search.geometry_scores.assign(search.candidates.size(),std::numeric_limits<double>::infinity());
                for(size_t j=0;j<search.candidates.size();++j){
                    const size_t i=search.candidates[j];
                    double score;TrackGate rejected;
                    if(!geometry(lines[i],search.a,search.b,initial_geometry_gate_px,score,
                                 tracking_dir?&rejected:nullptr)){
                        if(tracking_dir)++tracking_audit[i].counts[rejected];
                        continue;
                    }
                    search.geometry_scores[j]=score;
                    if(!selected[i]){selected[i]=true;lbd_segments.push_back(i);}
                }
            }
        }
        const int64_t geometry_filter_ns=system_ns()-geometry_begin_ns;
        int64_t lbd_compute_ns=0,pack_ns=0,track_log_ns=0;
        const auto lbd_start_ns=system_ns();
        auto computed=describeLines(image->image,lines,lbd_segments,false,*lbd_,lbd_compute_ns);
        auto descriptors=task.is_keyframe?cached->descriptors:std::vector<ORB_SLAM3::LineDescriptor>(lines.size());
        for(size_t i=0;i<computed.size();++i)if(computed[i].valid)descriptors[i]=computed[i];
        const auto lbd_end_ns=system_ns();
        std::vector<CandidateAudit> candidate_audit(overlay_dir?lines.size():0);
        std::map<uint64_t,size_t> audit_matches;
        std::vector<bool> used=task.is_keyframe?cached->used:std::vector<bool>(lines.size(),false);
        std::vector<size_t> selected_measurements;
        size_t matched=0,born=0,matched1=0;
        const size_t map1=std::count_if(map.lines.begin(),map.lines.end(),[](const auto& l){return l.observationCount==1;});
        std::vector<Observation> observations;
        if(task.is_keyframe && cached->ready_stamp==ready_stamp &&
           (!cached->map.valid || cached->map.mapId==map.mapId)){
            line_frame.matches=cached->associations.matches;
            matched=line_frame.matches.size();
            for(auto& match:line_frame.matches){
                const auto it=std::find_if(map.lines.begin(),map.lines.end(),[&](const auto& l){return l.id==match.id;});
                if(it!=map.lines.end())matched1+=it->observationCount==1;
                if(ORB_SLAM3::LviBaExport::requested()){
                    std::vector<cv::Point2f> raw{{match.pixels[0],match.pixels[1]},{match.pixels[2],match.pixels[3]}},undistorted;
                    cv::undistortPoints(raw,undistorted,k,d,cv::noArray(),k);
                    match.baPixelsValid=undistorted.size()==2;
                    if(match.baPixelsValid)match.baPixels={{undistorted[0].x,undistorted[0].y,undistorted[1].x,undistorted[1].y}};
                }
            }
        }
        for(auto& search:searches) {
            const auto& landmark=*search.landmark;
            double best=initial_geometry_gate_px;
            int best_hamming=257;
            size_t index=lines.size();
            for(size_t candidate=0;candidate<search.candidates.size();++candidate) {
                const size_t i=search.candidates[candidate];
                if(used[i])continue;
                double score;
                if(task.is_keyframe){
                    if(!geometry(lines[i],search.a,search.b,initial_geometry_gate_px,score))continue;
                }else{
                    score=search.geometry_scores[candidate];
                    if(!std::isfinite(score))continue;
                }
                if(!task.is_keyframe && std::any_of(selected_measurements.begin(),selected_measurements.end(),[&](size_t j){
                    // Neighboring windows can extract the same image edge with different endpoints.
                    double distance;
                    return geometry(lines[i],start(lines[j]),end(lines[j]),1.,distance) &&
                           geometry(lines[j],start(lines[i]),end(lines[i]),1.,distance);
                })){
                    if(tracking_dir)++tracking_audit[i].counts[Occupied];
                    continue;
                }
                const auto& descriptor=descriptors[i];
                if(!task.is_keyframe && (!descriptor.valid || !landmark.descriptor.valid)){
                    if(tracking_dir)++tracking_audit[i].counts[LbdMissing];
                    continue;
                }
                int hamming=-1;
                if(landmark.descriptor.valid){
                    hamming=257;
                    if(descriptor.valid)
                        hamming=task.is_keyframe ? landmark.descriptor.distance(descriptor)
                                                  : landmark.descriptor.distanceTo(descriptor.directions[0]);
                }
                if(hamming>lbd_max_hamming_){
                    if(overlay_dir)++candidate_audit[i].lbd_rejections;
                    if(tracking_dir)++tracking_audit[i].counts[descriptor.valid?LbdDistance:LbdMissing];
                    continue;
                }
                if(tracking_dir)++tracking_audit[i].counts[Eligible];
                if(hamming<best_hamming || (hamming==best_hamming && score<=best)){
                    best_hamming=hamming;best=score;index=i;
                }
            }
            if(index==lines.size()) continue;
            used[index]=true; ++matched; matched1+=landmark.observationCount==1;
            search.chosen=index+1;
            if(!task.is_keyframe)selected_measurements.push_back(index);
            if(tracking_dir){
                tracking_audit[index].line_id=landmark.id;
                tracking_audit[index].hamming=best_hamming;
            }
            if(overlay_dir){
                candidate_audit[index].old_line=landmark.id;
                candidate_audit[index].lbd_hamming=best_hamming;
                audit_matches.emplace(landmark.id,index);
            }
            auto line=lines[index];
            auto descriptor=descriptors[index];
            if(task.is_keyframe && (end(line)-start(line)).dot(search.b-search.a)<0.){
                line=Segment(line[2],line[3],line[0],line[1]);
                std::swap(descriptor.directions[0],descriptor.directions[1]);
            }
            { // Export every matched line; residual gates decide admission.
                const auto pack_begin=system_ns();
                const std::vector<cv::Point2d> measured{start(line),end(line)};
                std::vector<cv::Point2d> undistorted;
                cv::undistortPoints(measured,undistorted,k,d,cv::noArray(),k);
                observations.push_back({landmark,{undistorted[0].x,undistorted[0].y,
                                                  undistorted[1].x,undistorted[1].y}});
                pack_ns+=system_ns()-pack_begin;
            }
            line_frame.matches.push_back({landmark.id,{{line[0],line[1],line[2],line[3]}},descriptor});
            if(task.is_keyframe && ORB_SLAM3::LviBaExport::requested()){
                std::vector<cv::Point2f> raw{{line[0],line[1]},{line[2],line[3]}}, undistorted;
                cv::undistortPoints(raw,undistorted,k,d,cv::noArray(),k);
                auto& record=line_frame.matches.back();
                record.baPixelsValid=undistorted.size()==2;
                if(record.baPixelsValid) record.baPixels={{undistorted[0].x,undistorted[0].y,undistorted[1].x,undistorted[1].y}};
            }
            const auto track_log_begin=system_ns();
            tracks_<<stamp<<','<<landmark.id<<','<<landmark.observationCount;
            for(const auto v:line.val) tracks_<<','<<v;
            for(const auto v:landmark.a) tracks_<<','<<v;
            for(const auto v:landmark.b) tracks_<<','<<v;
            tracks_<<','<<map.mapId<<','<<map.revision<<','<<(task.is_keyframe?"KEYFRAME":"TRACK_ONLY")<<','<<(task.is_keyframe?std::to_string(task.keyframe_id):"-1")<<','<<best_hamming<<'\n';
            track_log_ns+=system_ns()-track_log_begin;
        }
        const size_t observation_count=task.is_keyframe ? 0 : observations.size();
        const int64_t observation_ready_ns=observation_count ? system_ns() : 0;
        int64_t observation_handoff_ns=0;
        if(!task.is_keyframe){
            auto saved=std::make_shared<CachedExtraction>();saved->ready_stamp=ready_stamp;saved->map=map;
            saved->lines=lines;saved->salience=salience;saved->descriptors=descriptors;saved->used=used;
            saved->associations=line_frame;
            {std::lock_guard<std::mutex> lock(mutex_);extraction_cache_.insert_or_assign(stamp,saved);trim(extraction_cache_,40);}
            // Register before publishing constraints: a posterior may arrive immediately.
            Quality data{map,line_frame,k.clone(),d.clone()};Pose post;bool have=false;
            {std::lock_guard<std::mutex> lock(mutex_);
                auto it=posterior_.find(stamp);have=it!=posterior_.end();
                if(have)post=it->second;
                else {pending_quality_.insert_or_assign(stamp,std::move(data));trim(pending_quality_,60);}
            }
            size_t candidates=0;
            for(const auto& search:searches)candidates+=!search.candidates.empty();
            joint::count(stamp,true,"visible",line_frame.visible.size());
            joint::count(stamp,true,"with_window_candidate",candidates);
            joint::count(stamp,true,"matched",observations.size());
            joint::LineSupport previewSupport;
            previewSupport.matches=line_frame.matches.size();previewSupport.visible=line_frame.visible.size();
            previewSupport.detected=lines.size();previewSupport.confirmed=-1;
            coverage(line_frame,k,false,previewSupport);
            joint::lineSupport(map.mapId,stamp,previewSupport);
            reported=true;observe_(stamp,map.mapId,std::move(observations));
            if(observation_count)observation_handoff_ns=system_ns();
            if(have)quality(std::move(data),post);
        }
        size_t dense_scans=0,dense_pixels=0;
        cv::Mat overlay_points;
        cv::Mat overlay_seeds;
        const int64_t depth_warmup=0; // Local depth has no history warmup.
        const bool can_birth=task.is_keyframe && ready_stamp>0 && stamp>=ready_stamp+depth_warmup &&
            !k.empty() &&
            std::find(used.begin(),used.end(),false)!=used.end();
        const char* capture_dir=std::getenv("LVI_LINE_CAPTURE_DIR");
        const bool capture_frame=task.is_keyframe && capture_dir && ready_stamp>0 &&
            stamp>=ready_stamp+5*second && stamp<=ready_stamp+9*second && !k.empty();
        if(can_birth || capture_frame || !line_frame.matches.empty()) {
            std::unique_lock<std::mutex> lock(mutex_);
            ready_.wait_until(lock,capture_frame ? Clock::now()+std::chrono::milliseconds(350) : task.deadline+std::chrono::milliseconds(25),[&]{
                return ready_stamp_!=ready_stamp || posterior_.count(stamp);
            });
            if(ready_stamp_==ready_stamp && posterior_.count(stamp)) {
                authoritative=true;
                posterior=posterior_.at(stamp);
            }
        }
        if(authoritative && (can_birth || capture_frame)) {
            if(can_birth) last_query_stamp_=stamp;
            lvi_depth::LviDenseQuery request;
            request.id=++query_id_;
            request.stamp=rclcpp::Time(stamp).seconds();
            request.readyStamp=rclcpp::Time(ready_stamp).seconds();
            request.width=image->image.cols;
            request.height=image->image.rows;
            request.K=k;
            request.D=d;
            request.Rwc=cv::Mat(posterior.rotation);
            request.twc=cv::Mat(posterior.translation);
            const char* audit_stamp=std::getenv("LVI_LINE_AUDIT_STAMP_NS");
            const bool audit_frame=audit_stamp && std::to_string(stamp)==audit_stamp;
            lvi_depth::LviDenseReply result;
            if(query_(request,result)) {
                dense_scans=result.scans;
                dense_pixels=result.pixels;
            }
            // Retry only the explicit diagnostic frame with its original timestamp/pose.
            // A delayed result is inspection-only and must not introduce late seeds.
            const bool delayed_audit=(audit_frame || capture_frame) && !dense_pixels;
            if(delayed_audit) {
                for(int retry=0;retry<10 && !dense_pixels;++retry) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(25));
                    if(query_(request,result)) {dense_scans=result.scans; dense_pixels=result.pixels;}
                }
                RCLCPP_INFO(logger_,"LINE-AUDIT-RETRY stamp=%ld pixels=%zu inspection_only=1",stamp,dense_pixels);
            }
            if(capture_frame && dense_pixels) {
                std::filesystem::create_directories(capture_dir);
                const auto prefix=std::string(capture_dir)+"/"+std::to_string(stamp);
                cv::Mat valid=result.depth==result.depth;
                cv::imwrite(prefix+"-depth.png",valid);
                cv::FileStorage fs(prefix+"-depth.yml.gz",cv::FileStorage::WRITE);
                fs<<"depth"<<result.depth; fs.release();
                cv::imwrite(prefix+"-image.png",image->image);
                RCLCPP_INFO(logger_,"DEPTH-CAPTURE stamp=%ld scans=%zu pixels=%zu",stamp,dense_scans,dense_pixels);
            }
            std::vector<Point> visible;
            std::vector<cv::Point2d> pixels;
            if(dense_pixels) {
                visible.reserve(dense_pixels); pixels.reserve(dense_pixels);
                for(int y=0;y<result.sourceWorld.rows;++y) {
                    const auto* row=result.sourceWorld.ptr<cv::Vec3f>(y);
                    const auto* allowed=mask.empty()?nullptr:mask.ptr<uint8_t>(y);
                    for(int x=0;x<result.sourceWorld.cols;++x) {
                        if(!std::isfinite(row[x][0]) || (allowed && allowed[x])) continue;
                        const Point world(row[x][0],row[x][1],row[x][2]);
                        visible.push_back(posterior.rotation.t()*(world-posterior.translation));
                        pixels.emplace_back(x,y);
                    }
                }
            }
            if(overlay_dir && !delayed_audit && !pixels.empty()){
                overlay_points=cv::Mat::zeros(image->image.size(),CV_8UC1);
                for(const auto& pixel:pixels)
                    overlay_points.at<uint8_t>(static_cast<int>(pixel.y),static_cast<int>(pixel.x))=255;
            }
            if(audit_frame) RCLCPP_INFO(logger_,"LINE-AUDIT-DEPTH stamp=%ld scans=%zu pixels=%zu",stamp,dense_scans,dense_pixels);
            std::vector<FittedSeed> fitted;
            for(size_t i=0;i<lines.size();++i) {
                if(used[i] || cv::norm(end(lines[i])-start(lines[i]))<keyframe_min_length_px_)continue;
                Point a,b;
                FitAudit audit;
                const bool described=descriptors[i].valid;
                const bool pass=fit(lines[i],visible,pixels,k,d,depth_support_half_width_px_,a,b,audit) && described;
                if(!dense_pixels) audit.reason="DEPTH_UNAVAILABLE";
                else if(!described) audit.reason="LBD_UNAVAILABLE";
                if(overlay_dir){
                    auto& entry=candidate_audit[i];
                    entry.reason=audit.reason;
                    entry.fit=audit;
                    entry.fit_checked=dense_pixels>0;
                }
                if(audit_frame) RCLCPP_INFO(logger_,
                    "LINE-AUDIT stamp=%ld rank=%zu pass=%d admitted=%d reason=%s candidates=%zu inliers=%zu bins=%u span=%.6f support=%zu u1=%.4f v1=%.4f u2=%.4f v2=%.4f",
                        stamp,i+1,int(pass),int(pass && !delayed_audit && can_birth),audit.reason,audit.candidates,audit.inliers,audit.bins,audit.span,audit.support,
                    lines[i][0],lines[i][1],lines[i][2],lines[i][3]);
                if(!pass || delayed_audit || !can_birth)continue;
                const Point wa=posterior.rotation*a+posterior.translation;
                const Point wb=posterior.rotation*b+posterior.translation;
                const auto& line=lines[i];
                fitted.push_back({i,audit,{{wa[0],wa[1],wa[2]},{wb[0],wb[1],wb[2]},
                                            {line[0],line[1],line[2],line[3]},descriptors[i]}});
                fitted.back().seed.baRms=audit.baRms;fitted.back().seed.baSupport=audit.support;
                if(ORB_SLAM3::LviBaExport::requested()){
                    std::vector<cv::Point2f> raw{{line[0],line[1]},{line[2],line[3]}}, undistorted;
                    cv::undistortPoints(raw,undistorted,k,d,cv::noArray(),k);
                    auto& seed=fitted.back().seed;seed.baDepthValid=undistorted.size()==2;
                    if(seed.baDepthValid){
                        seed.baCameraA={{a[0],a[1],a[2]}};seed.baCameraB={{b[0],b[1],b[2]}};
                        seed.baPixels={{undistorted[0].x,undistorted[0].y,undistorted[1].x,undistorted[1].y}};
                        seed.baDetection=i;seed.baScans=dense_scans;seed.baSupport=audit.support;
                        seed.baCandidates=audit.candidates;seed.baInliers=audit.inliers;
                        seed.baSpan=audit.span;seed.baRms=audit.baRms;
                    }
                }
            }
            for(const size_t index:rankSeeds(fitted,lines,salience,image->image.size())){
                auto& candidate=fitted[index];
                if(overlay_dir){
                    candidate_audit[candidate.detection].reason="SEED_SUBMITTED";
                    candidate_audit[candidate.detection].seed_index=static_cast<int>(line_frame.seeds.size());
                }
                line_frame.seeds.push_back(std::move(candidate.seed));
            }
            born=line_frame.seeds.size();
        }
        if(task.is_keyframe){
            if(overlay_dir){
                overlay_seeds=cv::Mat(static_cast<int>(line_frame.seeds.size()),10,CV_64FC1);
                for(size_t i=0;i<line_frame.seeds.size();++i){
                    const auto& seed=line_frame.seeds[i];
                    auto* values=overlay_seeds.ptr<double>(static_cast<int>(i));
                    values=std::copy(seed.a.begin(),seed.a.end(),values);
                    values=std::copy(seed.b.begin(),seed.b.end(),values);
                    std::copy(seed.pixels.begin(),seed.pixels.end(),values);
                }
            }
            // Keep the original occupied detection slots to avoid rebirth after rejection.
            const auto proposed=line_frame.matches.size();
            matched1=0;
            auto& matches=line_frame.matches;
            std::set<uint64_t> confirmedIds;
            matches.erase(std::remove_if(matches.begin(),matches.end(),[&](auto& match){
                auto target=joint::resolve(map.mapId,true,match.id);
                const char* reason=!authoritative?"NO_POSTERIOR":
                    cached->map.revision!=map.revision?"MAP_REVISION_CHANGED":
                    target.state==joint::LandmarkState::Invalid?"OLD_LINE_UNAVAILABLE":
                    reviewLine(target,match,posterior,k,d);
                if(std::strcmp(reason,"INLIER")==0){
                    match.id=target.id;
                    if(!confirmedIds.insert(target.id).second)reason="DUPLICATE_LANDMARK";
                }
                const bool rejected=std::strcmp(reason,"INLIER")!=0;
                if(rejected && std::getenv("LVI_LINE_TRACK_AUDIT_DIR"))
                    RCLCPP_INFO(logger_,"[LINE-KF-REJECT] kf=%lu line=%lu reason=%s",task.keyframe_id,match.id,reason);
                if(!rejected && target.observations==1)++matched1;
                return rejected;
            }),matches.end());
            matched=matches.size();
            RCLCPP_INFO(logger_,"[LINE-KF-REVIEW] kf=%lu proposed=%zu confirmed=%zu",task.keyframe_id,proposed,matched);
            submit_(map,std::move(line_frame));
            RCLCPP_INFO(logger_,"[LINE-KF-SUBMIT] kf=%lu stamp=%ld seeds=%zu matched=%zu scans=%zu pixels=%zu",task.keyframe_id,stamp,born,matched,dense_scans,dense_pixels);
        }
        frames_<<stamp<<','<<begin<<','<<finish<<','<<detected<<','<<kept<<','<<matched<<','
               <<born<<','<<map.lines.size()<<','<<(task.is_keyframe?"KEYFRAME":"TRACK_ONLY")<<','<<dense_scans<<','<<dense_pixels
               <<','<<map.mapId<<','<<map.revision<<','<<(task.is_keyframe?std::to_string(task.keyframe_id):"-1")<<','<<map1<<','<<map.lines.size()-map1<<','<<matched1<<','<<matched-matched1
               <<','<<observation_count<<','<<observation_ready_ns<<','<<observation_handoff_ns
               <<','<<worker_start_ns<<','<<worker_lock_ns<<','<<searches.size()<<','<<window_ns<<','<<window_timing.warp_ns<<','<<window_timing.elsed_ns
               <<','<<lbd_start_ns<<','<<lbd_end_ns<<','<<lbd_compute_ns<<','<<pack_ns<<','<<track_log_ns
               <<','<<lbd_segments.size()<<','<<1<<','<<full_detect_begin_ns<<','<<full_detect_end_ns<<','<<full_detect_ns<<','<<geometry_filter_ns<<','<<int(task.is_keyframe)<<','<<(task.is_keyframe?cached->associations.matches.size():0)<<','<<(task.is_keyframe?std::count_if(cached->descriptors.begin(),cached->descriptors.end(),[](const auto& d){return d.valid;}):0)<<'\n'<<std::flush;
        tracks_.flush();
        if(tracking_dir){
            std::filesystem::create_directories(tracking_dir);
            if(predicted && !k.empty()){
                const auto path=std::filesystem::path(tracking_dir)/(std::to_string(stamp)+"-prediction.yml");
                cv::FileStorage file(path.string(),cv::FileStorage::WRITE);
                file<<"source"<<prediction_source<<"pose_stamp_ns"<<std::to_string(prediction_stamp)
                    <<"Rwc"<<cv::Mat(prediction.rotation)<<"twc"<<cv::Mat(prediction.translation)
                    <<"K"<<k<<"D"<<d;
            }
            const auto prefix=std::filesystem::path(tracking_dir)/std::to_string(stamp);
            std::ofstream windows(prefix.string()+"-windows.csv");
            windows<<"map_line,u1,v1,u2,v2,detected,kept,selected_rank,result\n"<<std::setprecision(9);
            for(const auto& search:searches){
                const char* result=search.chosen?"MATCHED":!search.detected?"NO_LOCAL_LINE":
                    search.candidates.empty()?"LOCAL_LINES_MASKED":"NO_MATCH";
                windows<<search.landmark->id<<','<<search.a.x<<','<<search.a.y<<','<<search.b.x<<','<<search.b.y
                       <<','<<search.detected<<','<<search.candidates.size()<<','<<search.chosen<<','<<result<<'\n';
            }
            std::ofstream audit(prefix.string()+"-tracking.csv");
            audit<<"rank,u1,v1,u2,v2,map_line,lbd_hamming,result";
            for(const auto* code:track_gate_codes)audit<<','<<code;
            audit<<'\n'<<std::setprecision(9);
            const char* idle=!predicted?"NO_PREDICTED_POSE":k.empty()?"INTRINSICS_UNAVAILABLE":
                map.lines.empty()?"NO_MAP_LINES":line_frame.visible.empty()?"NO_VISIBLE_MAP_LINES":
                "OUTSIDE_PROJECTION_WINDOW";
            for(size_t i=0;i<lines.size();++i){
                const auto& entry=tracking_audit[i];
                const char* reason=idle;
                for(size_t gate=0;gate<entry.counts.size();++gate)
                    if(entry.counts[gate])reason=track_gate_codes[gate];
                audit<<i+1;
                for(float coord:lines[i].val)audit<<','<<coord;
                audit<<','<<entry.line_id<<','<<entry.hamming<<','<<(used[i]?"MATCHED":reason);
                for(auto count:entry.counts)audit<<','<<count;
                audit<<'\n';
            }
        }
        if(overlay_dir){
            std::filesystem::create_directories(overlay_dir);
            const auto prefix=std::string(overlay_dir)+"/"+std::to_string(stamp);
            std::ofstream audit(prefix+"-candidates.csv");
            audit<<"rank,reason,old_line,seed_index,length_px,u1,v1,u2,v2,fit_checked,points,inliers,bins,span,support,lbd_hamming,lbd_rejections,salience\n"
                 <<std::setprecision(9);
            const char* untested=k.empty()?"INTRINSICS_UNAVAILABLE":
                (ready_stamp<=0 || stamp<ready_stamp?"LIO_NOT_READY":
                 (!authoritative?"POSTERIOR_UNAVAILABLE":"DEPTH_UNAVAILABLE"));
            for(size_t i=0;i<lines.size();++i){
                const auto& entry=candidate_audit[i];
                audit<<i+1<<','<<(entry.reason?entry.reason:untested)<<','<<entry.old_line
                     <<','<<entry.seed_index<<','<<cv::norm(end(lines[i])-start(lines[i]));
                for(float coord:lines[i].val)audit<<','<<coord;
                audit<<','<<entry.fit_checked<<','<<entry.fit.candidates<<','<<entry.fit.inliers
                     <<','<<entry.fit.bins<<','<<entry.fit.span<<','<<entry.fit.support
                     <<','<<entry.lbd_hamming<<','<<entry.lbd_rejections<<','<<salience[i]<<'\n';
            }
            cv::FileStorage camera(prefix+"-camera.yml",cv::FileStorage::WRITE);
            camera<<"detections"<<overlay_detections<<"seeds"<<overlay_seeds;
            if(!overlay_points.empty()){
                cv::imwrite(prefix+"-lidar.png",overlay_points);
                camera<<"K"<<k<<"D"<<d<<"Rwc"<<cv::Mat(posterior.rotation)<<"twc"<<cv::Mat(posterior.translation);
            }
        }
    } catch(const std::exception& e) {

        RCLCPP_WARN(logger_,"Line frontend skipped frame: %s",e.what());
    }
}
}
