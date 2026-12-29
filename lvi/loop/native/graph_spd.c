// The anchor is fixed and the original damping is applied before this solve.
// The symmetric upper triangle references SciPy's existing CSC buffers.
#include <cholmod.h>
#include <string.h>
int solve_spd(int n, int *ptr, int *ind, double *data, double *rhs, double *out, int chain) {
  cholmod_common c;
  if (!cholmod_start(&c))
    return 0;
  c.print = 0;
  c.nmethods = 1;
  c.method[0].ordering = chain ? CHOLMOD_NATURAL : CHOLMOD_AMD;
  c.postorder = chain ? 0 : 1;
  c.supernodal = CHOLMOD_SIMPLICIAL;
  cholmod_sparse A = {0};
  A.nrow = A.ncol = n;
  A.nzmax = ptr[n];
  A.p = ptr;
  A.i = ind;
  A.x = data;
  A.stype = 1;
  A.itype = CHOLMOD_INT;
  A.xtype = CHOLMOD_REAL;
  A.dtype = CHOLMOD_DOUBLE;
  A.sorted = A.packed = 1;
  cholmod_dense b = {0};
  b.nrow = b.nzmax = b.d = n;
  b.ncol = 1;
  b.x = rhs;
  b.xtype = CHOLMOD_REAL;
  b.dtype = CHOLMOD_DOUBLE;
  cholmod_factor *L = cholmod_analyze(&A, &c);
  cholmod_dense *x = NULL;
  if (L && cholmod_factorize(&A, L, &c) && c.status == CHOLMOD_OK && L->minor == (size_t)n)
    x = cholmod_solve(CHOLMOD_A, L, &b, &c);
  int ok = x && c.status == CHOLMOD_OK;
  if (ok)
    memcpy(out, x->x, sizeof(double) * n);
  if (x)
    cholmod_free_dense(&x, &c);
  if (L)
    cholmod_free_factor(&L, &c);
  cholmod_finish(&c);
  return ok;
}
