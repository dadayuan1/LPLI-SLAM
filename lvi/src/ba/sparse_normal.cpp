#include <Eigen/SparseCholesky>

#include <algorithm>
#include <cmath>
#include <vector>

extern "C" int solve_revisit_normal(int size, int base_nonzeros,
                                    const int* base_columns, const int* base_rows, const double* base_values,
                                    int count, int visual_nonzeros, const int* visual_rows,
                                    const int* visual_columns, const double* visual_values,
                                    const double* target_values, const int* groups, int group_count,
                                    double robust_norm, double* result) {
  using SparseMatrix = Eigen::SparseMatrix<double, Eigen::ColMajor, int>;
  using RowMatrix = Eigen::SparseMatrix<double, Eigen::RowMajor, int>;
  const Eigen::Map<const SparseMatrix> base(size, size, base_nonzeros, base_columns, base_rows, base_values);
  const Eigen::Map<const RowMatrix> visual(count, size, visual_nonzeros, visual_rows, visual_columns,
                                           visual_values);
  const Eigen::Map<const Eigen::VectorXd> target(target_values, count);
  Eigen::Map<Eigen::VectorXd> output(result, size);
  Eigen::SimplicialLDLT<SparseMatrix> decomposition;
  std::vector<int> column_pattern, row_pattern;
  RowMatrix weighted(visual);
  std::vector<double> score(group_count);
  Eigen::VectorXd weighted_target(count);
  for (int iteration = 0; iteration < 3; ++iteration) {
    const Eigen::VectorXd residual = visual * output - target;
    std::fill(score.begin(), score.end(), 0.);
    for (int i = 0; i < count; ++i) score[groups[i]] += residual[i] * residual[i];
    for (int i = 0; i < count; ++i) {
      const double weight = std::sqrt(std::clamp(robust_norm / std::max(std::sqrt(score[groups[i]]), 1e-10),
                                                 .05, 1.));
      for (int j = visual_rows[i]; j < visual_rows[i + 1]; ++j) weighted.valuePtr()[j] = weight * visual_values[j];
      weighted_target[i] = weight * target[i];
    }
    SparseMatrix normal = weighted.transpose() * weighted;
    normal += base;
    normal.makeCompressed();
    if (row_pattern.size() != static_cast<size_t>(normal.nonZeros()) ||
        !std::equal(column_pattern.begin(), column_pattern.end(), normal.outerIndexPtr()) ||
        !std::equal(row_pattern.begin(), row_pattern.end(), normal.innerIndexPtr())) {
      decomposition.analyzePattern(normal);
      column_pattern.assign(normal.outerIndexPtr(), normal.outerIndexPtr() + size + 1);
      row_pattern.assign(normal.innerIndexPtr(), normal.innerIndexPtr() + normal.nonZeros());
    }
    decomposition.factorize(normal);
    if (decomposition.info() != Eigen::Success || decomposition.vectorD().minCoeff() <= 0) return -1;
    output = decomposition.solve(weighted.transpose() * weighted_target);
    if (!output.allFinite()) return -1;
  }
  return 0;
}
