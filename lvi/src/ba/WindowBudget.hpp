#pragma once
#include <ceres/ceres.h>
#include <chrono>
#include <algorithm>
#include <stdexcept>
struct PhaseTime {
  double& milliseconds;
  std::chrono::steady_clock::time_point begin=std::chrono::steady_clock::now();
  explicit PhaseTime(double& value):milliseconds(value){}
  ~PhaseTime(){milliseconds+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();}
};
struct WindowBudget {
  int limit=0,used=0,calls=0;
  explicit WindowBudget(int total):limit(total){if(total<0)throw std::invalid_argument("negative_BA_iteration_budget");}
  int allowance(int perSolve)const{return limit?std::min(perSolve,std::max(0,limit-used)):perSolve;}
  bool exhausted()const{return limit>0&&used>=limit;}
  void charge(const ceres::Solver::Summary& summary,int granted){
    int actual=0;
    // Ceres stores iteration 0 (initial evaluation). It is not an update.
    for(const auto& iteration:summary.iterations)if(iteration.iteration>0)++actual;
    if(actual>granted)throw std::runtime_error("Ceres_exceeded_granted_iteration_budget");
    used+=actual;++calls;
    if(limit&&used>limit)throw std::runtime_error("BA_total_iteration_budget_exceeded");
  }
};
