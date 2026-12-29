#include "WindowBudget.hpp"
#include <iostream>
struct Residual {template<class T>bool operator()(const T* x,T* r)const{r[0]=x[0]*x[0]-T(2);return true;}};
int main(){
 WindowBudget budget(6);
 for(int retry=0;retry<3;++retry){
  double x=10.;ceres::Problem problem;problem.AddResidualBlock(new ceres::AutoDiffCostFunction<Residual,1,1>(new Residual),nullptr,&x);
  ceres::Solver::Options options;options.max_num_iterations=budget.allowance(2);options.linear_solver_type=ceres::DENSE_QR;
  options.function_tolerance=0;options.gradient_tolerance=0;options.parameter_tolerance=0;
  ceres::Solver::Summary summary;ceres::Solve(options,&problem,&summary);budget.charge(summary,options.max_num_iterations);
  if(budget.used!=2*(retry+1))throw std::runtime_error("unexpected actual iteration accounting");
 }
 if(!budget.exhausted()||budget.allowance(6)!=0||budget.calls!=3)throw std::runtime_error("budget reset across retries");
 WindowBudget zero(6);ceres::Solver::Summary initial;ceres::IterationSummary entry;entry.iteration=0;initial.iterations.push_back(entry);zero.charge(initial,6);
 if(zero.used!=0)throw std::runtime_error("initial evaluation counted as iteration");
 bool caught=false;try{budget.charge(initial,0);entry.iteration=1;initial.iterations.push_back(entry);budget.charge(initial,0);}catch(const std::exception&){caught=true;}
 if(!caught)throw std::runtime_error("overspend not rejected");
 std::cout<<"PASS: real Ceres solves share total six iterations across three retries; initial evaluation excluded; overspend rejected\n";
}
