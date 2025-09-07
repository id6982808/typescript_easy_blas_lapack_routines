
import { Vector, Matrix, UPLO, TRANSPOSE, DIAG, SIDE } from '../types';

/**
 * Throws an error if a condition is not met.
 * @param condition The condition to check.
 * @param message The error message.
 */
function assert(condition: boolean, message: string): void {
  if (!condition) {
    throw new Error(`BLAS Error: ${message}`);
  }
}

/**
 * Transposes a matrix.
 * @param A The matrix to transpose.
 * @returns The transposed matrix.
 */
function transpose(A: Matrix): Matrix {
    const M = A.length;
    const N = A[0]?.length || 0;
    const B: Matrix = Array(N).fill(0).map(() => Array(M).fill(0));
    for (let i = 0; i < M; i++) {
        for (let j = 0; j < N; j++) {
            B[j][i] = A[i][j];
        }
    }
    return B;
}


/**
 * =================================================================================================
 * BLAS Level 1: Vector-Vector Operations
 * =================================================================================================
 */

/**
 * Swaps vector x and vector y.
 * @param x Vector 'x'
 * @param y Vector 'y'
 */
export function swap(x: Vector, y: Vector): void {
  assert(x.length === y.length, 'Vectors must have the same length for SWAP.');
  for (let i = 0; i < x.length; i++) {
    const temp = x[i];
    x[i] = y[i];
    y[i] = temp;
  }
}

/**
 * Scales a vector by a constant. x = a*x
 * @param a Scalar 'a'
 * @param x Vector 'x'
 * @returns The resulting vector 'x'.
 */
export function scal(a: number, x: Vector): Vector {
  return x.map(val => a * val);
}

/**
 * Copies vector x into vector y. y = x
 * @param x Vector 'x'
 * @param y Vector 'y'
 * @returns The resulting vector 'y'.
 */
export function copy(x: Vector, y: Vector): Vector {
  assert(x.length === y.length, 'Vectors must have the same length for COPY.');
  return x.slice();
}


/**
 * Computes y = a*x + y
 * @param a Scalar 'a'
 * @param x Vector 'x'
 * @param y Vector 'y'
 * @returns The resulting vector 'y'.
 */
export function axpy(a: number, x: Vector, y: Vector): Vector {
  assert(x.length === y.length, 'Vectors x and y must have the same length for AXPY.');
  return y.map((val, i) => a * x[i] + val);
}

/**
 * Computes the dot product of two vectors.
 * @param x Vector 'x'
 * @param y Vector 'y'
 * @returns The dot product.
 */
export function dot(x: Vector, y: Vector): number {
  assert(x.length === y.length, 'Vectors must have the same length for DOT product.');
  return x.reduce((sum, val, i) => sum + val * y[i], 0);
}

/**
 * Computes the Euclidean norm (L2 norm) of a vector.
 * @param x Vector 'x'
 * @returns The Euclidean norm.
 */
export function nrm2(x: Vector): number {
  return Math.sqrt(dot(x, x));
}

/**
 * Computes the sum of the absolute values of the elements of a vector.
 * @param x Vector 'x'
 * @returns The sum of absolute values.
 */
export function asum(x: Vector): number {
  return x.reduce((sum, val) => sum + Math.abs(val), 0);
}

/**
 * Finds the index of the element with the maximum absolute value.
 * @param x Vector 'x'
 * @returns The index of the first element with maximum absolute value.
 */
export function iamax(x: Vector): number {
  assert(x.length > 0, 'Cannot find max value in an empty vector.');
  let max = -1;
  let maxIdx = -1;
  for (let i = 0; i < x.length; i++) {
    const absVal = Math.abs(x[i]);
    if (absVal > max) {
      max = absVal;
      maxIdx = i;
    }
  }
  return maxIdx;
}


/**
 * =================================================================================================
 * BLAS Level 2: Matrix-Vector Operations
 * =================================================================================================
 */

/**
 * Computes y = alpha*A*x + beta*y for a general matrix A.
 * @param alpha Scalar 'alpha'
 * @param A Matrix 'A'
 * @param x Vector 'x'
 * @param beta Scalar 'beta'
 * @param y Vector 'y'
 * @returns The resulting vector 'y'.
 */
export function gemv(alpha: number, A: Matrix, x: Vector, beta: number, y: Vector): Vector {
  const M = A.length;
  const N = A[0]?.length || 0;

  assert(N === x.length, 'Matrix column count and vector x length must match for GEMV.');
  assert(M === y.length, 'Matrix row count and vector y length must match for GEMV.');
  assert(M > 0 && N > 0, 'Matrix A cannot be empty for GEMV.');

  const result = y.map(val => beta * val);
  for (let i = 0; i < M; i++) {
    let sum = 0;
    for (let j = 0; j < N; j++) {
      sum += A[i][j] * x[j];
    }
    result[i] += alpha * sum;
  }
  return result;
}

/**
 * Computes y = alpha*A*x + beta*y for a symmetric matrix A.
 * @param alpha Scalar 'alpha'
 * @param A Symmetric Matrix 'A'
 * @param x Vector 'x'
 * @param beta Scalar 'beta'
 * @param y Vector 'y'
 * @param uplo Specifies if the upper or lower triangle of A is stored.
 * @returns The resulting vector 'y'.
 */
export function symv(alpha: number, A: Matrix, x: Vector, beta: number, y: Vector, uplo: UPLO): Vector {
    const N = A.length;
    assert(N === (A[0]?.length || 0), 'Symmetric matrix A must be square for SYMV.');
    assert(N === x.length, 'Matrix dimensions and vector x length must match for SYMV.');
    assert(N === y.length, 'Matrix dimensions and vector y length must match for SYMV.');

    const result = y.map(val => beta * val);
    
    if (uplo === UPLO.Upper) {
        for (let i = 0; i < N; i++) {
            let temp1 = alpha * x[i];
            let temp2 = 0;
            for (let j = i + 1; j < N; j++) {
                result[j] += temp1 * A[i][j];
                temp2 += A[i][j] * x[j];
            }
            result[i] += temp1 * A[i][i] + alpha * temp2;
        }
    } else { // Lower
        for (let i = 0; i < N; i++) {
            let temp1 = alpha * x[i];
            let temp2 = 0;
            for (let j = 0; j < i; j++) {
                result[j] += temp1 * A[i][j];
                temp2 += A[i][j] * x[j];
            }
            result[i] += temp1 * A[i][i] + alpha * temp2;
        }
    }
    return result;
}

/**
 * Performs a rank-1 update: A = alpha*x*y' + A.
 * @param alpha Scalar 'alpha'
 * @param x Vector 'x'
 * @param y Vector 'y'
 * @param A Matrix 'A'
 * @returns The resulting matrix 'A'.
 */
export function ger(alpha: number, x: Vector, y: Vector, A: Matrix): Matrix {
    const M = A.length;
    const N = A[0]?.length || 0;
    assert(M === x.length, 'Matrix row count and vector x length must match for GER.');
    assert(N === y.length, 'Matrix column count and vector y length must match for GER.');

    const result = A.map(row => row.slice());
    for (let i = 0; i < M; i++) {
        for (let j = 0; j < N; j++) {
            result[i][j] += alpha * x[i] * y[j];
        }
    }
    return result;
}

/**
 * Performs a symmetric rank-1 update: A = alpha*x*x' + A.
 * @param alpha Scalar 'alpha'
 * @param x Vector 'x'
 * @param A Symmetric Matrix 'A'
 * @param uplo Specifies if the upper or lower triangle of A is stored.
 * @returns The resulting matrix 'A'.
 */
export function syr(alpha: number, x: Vector, A: Matrix, uplo: UPLO): Matrix {
    const N = A.length;
    assert(N === (A[0]?.length || 0), 'Symmetric matrix A must be square for SYR.');
    assert(N === x.length, 'Matrix dimensions and vector x length must match for SYR.');

    const result = A.map(row => row.slice());
    if (uplo === UPLO.Upper) {
        for (let i = 0; i < N; i++) {
            for (let j = i; j < N; j++) {
                result[i][j] += alpha * x[i] * x[j];
            }
        }
    } else { // Lower
        for (let i = 0; i < N; i++) {
            for (let j = 0; j <= i; j++) {
                result[i][j] += alpha * x[i] * x[j];
            }
        }
    }
    return result;
}

/**
 * Computes x = op(A)*x for a triangular matrix A.
 * @param A Triangular matrix 'A'
 * @param x Vector 'x'
 * @param uplo Specifies if A is upper or lower triangular.
 * @param trans Specifies the operation op(A).
 * @param diag Specifies if A is unit triangular.
 * @returns The resulting vector 'x'.
 */
export function trmv(A: Matrix, x: Vector, uplo: UPLO, trans: TRANSPOSE, diag: DIAG): Vector {
    const N = A.length;
    assert(N === (A[0]?.length || 0), 'Triangular matrix A must be square for TRMV.');
    assert(N === x.length, 'Matrix dimensions and vector x length must match for TRMV.');

    const result = Array(N).fill(0);
    const isNoTrans = trans === TRANSPOSE.NoTrans;
    const isUnit = diag === DIAG.Unit;

    if (isNoTrans) {
        if (uplo === UPLO.Upper) {
            for (let i = 0; i < N; i++) {
                let sum = isUnit ? x[i] : A[i][i] * x[i];
                for (let j = i + 1; j < N; j++) {
                    sum += A[i][j] * x[j];
                }
                result[i] = sum;
            }
        } else { // Lower
            for (let i = 0; i < N; i++) {
                let sum = isUnit ? x[i] : A[i][i] * x[i];
                for (let j = 0; j < i; j++) {
                    sum += A[i][j] * x[j];
                }
                result[i] = sum;
            }
        }
    } else { // Transpose
        if (uplo === UPLO.Upper) {
            for (let i = N - 1; i >= 0; i--) {
                let sum = isUnit ? x[i] : A[i][i] * x[i];
                for (let j = 0; j < i; j++) {
                    sum += A[j][i] * x[j];
                }
                result[i] = sum;
            }
        } else { // Lower
            for (let i = N - 1; i >= 0; i--) {
                let sum = isUnit ? x[i] : A[i][i] * x[i];
                for (let j = i + 1; j < N; j++) {
                    sum += A[j][i] * x[j];
                }
                result[i] = sum;
            }
        }
    }
    return result;
}

/**
 * Solves op(A)*x = b for a triangular matrix A.
 * @param A Triangular matrix 'A'
 * @param b Vector 'b' (the right-hand side)
 * @param uplo Specifies if A is upper or lower triangular.
 * @param trans Specifies the operation op(A).
 * @param diag Specifies if A is unit triangular.
 * @returns The solution vector 'x'.
 */
export function trsv(A: Matrix, b: Vector, uplo: UPLO, trans: TRANSPOSE, diag: DIAG): Vector {
    const N = A.length;
    assert(N === (A[0]?.length || 0), 'Triangular matrix A must be square for TRSV.');
    assert(N === b.length, 'Matrix dimensions and vector b length must match for TRSV.');
    
    const x = b.slice();
    const isNoTrans = trans === TRANSPOSE.NoTrans;
    const isUnit = diag === DIAG.Unit;

    if (isNoTrans) {
        if (uplo === UPLO.Lower) { // Forward substitution
            for (let i = 0; i < N; i++) {
                let sum = 0;
                for (let j = 0; j < i; j++) {
                    sum += A[i][j] * x[j];
                }
                // FIX: Corrected typo `constaii` to `const aii`
                const aii = isUnit ? 1 : A[i][i];
                assert(aii !== 0, 'Matrix is singular.');
                x[i] = (x[i] - sum) / aii;
            }
        } else { // Upper, Backward substitution
            for (let i = N - 1; i >= 0; i--) {
                let sum = 0;
                for (let j = i + 1; j < N; j++) {
                    sum += A[i][j] * x[j];
                }
                const aii = isUnit ? 1 : A[i][i];
                assert(aii !== 0, 'Matrix is singular.');
                x[i] = (x[i] - sum) / aii;
            }
        }
    } else { // Transpose
        if (uplo === UPLO.Upper) { // Transposed Upper is Lower, Forward substitution
            for (let i = 0; i < N; i++) {
                let sum = 0;
                for (let j = 0; j < i; j++) {
                    sum += A[j][i] * x[j];
                }
                const aii = isUnit ? 1 : A[i][i];
                assert(aii !== 0, 'Matrix is singular.');
                x[i] = (x[i] - sum) / aii;
            }
        } else { // Transposed Lower is Upper, Backward substitution
            for (let i = N - 1; i >= 0; i--) {
                let sum = 0;
                for (let j = i + 1; j < N; j++) {
                    sum += A[j][i] * x[j];
                }
                const aii = isUnit ? 1 : A[i][i];
                assert(aii !== 0, 'Matrix is singular.');
                x[i] = (x[i] - sum) / aii;
            }
        }
    }
    return x;
}

/**
 * =================================================================================================
 * BLAS Level 3: Matrix-Matrix Operations
 * =================================================================================================
 */

/**
 * Computes C = alpha*A*B + beta*C for a general matrix A and B.
 * @param alpha Scalar 'alpha'
 * @param A Matrix 'A'
 * @param B Matrix 'B'
 * @param beta Scalar 'beta'
 * @param C Matrix 'C'
 * @returns The resulting matrix 'C'.
 */
export function gemm(alpha: number, A: Matrix, B: Matrix, beta: number, C: Matrix): Matrix {
  const M = A.length;
  const K = A[0]?.length || 0;
  const N = B[0]?.length || 0;

  assert(K === B.length, 'Inner dimensions of matrices A and B must match for GEMM (A.cols === B.rows).');
  assert(M === C.length, 'Row dimensions of matrices A and C must match for GEMM.');
  assert(N === (C[0]?.length || 0), 'Column dimensions of matrices B and C must match for GEMM.');
  assert(M > 0 && K > 0 && N > 0, 'Matrices cannot be empty for GEMM.');

  const result = C.map(row => row.map(val => beta * val));

  for (let i = 0; i < M; i++) {
    for (let j = 0; j < N; j++) {
      let sum = 0;
      for (let p = 0; p < K; p++) {
        sum += A[i][p] * B[p][j];
      }
      result[i][j] += alpha * sum;
    }
  }
  return result;
}

/**
 * Computes C = alpha*A*B + beta*C (side=Left) or C = alpha*B*A + beta*C (side=Right) for a symmetric matrix A.
 * @param side Specifies if A is on the left or right of B.
 * @param uplo Specifies if the upper or lower triangle of A is stored.
 * @param alpha Scalar 'alpha'
 * @param A Symmetric matrix 'A'
 * @param B Matrix 'B'
 * @param beta Scalar 'beta'
 * @param C Matrix 'C'
 * @returns The resulting matrix 'C'.
 */
export function symm(side: SIDE, uplo: UPLO, alpha: number, A: Matrix, B: Matrix, beta: number, C: Matrix): Matrix {
    const M = B.length;
    const N = B[0]?.length || 0;
    const K = (side === SIDE.Left) ? M : N;

    assert(K === A.length && K === (A[0]?.length || 0), 'Symmetric matrix A must be square and match dimensions.');
    assert(M === C.length && N === (C[0]?.length || 0), 'Matrices B and C must have the same dimensions.');

    const result = C.map(row => row.map(val => beta * val));

    if (side === SIDE.Left) {
        for (let i = 0; i < M; i++) {
            for (let j = 0; j < N; j++) {
                let sum = 0;
                if (uplo === UPLO.Upper) {
                    for (let p = 0; p < M; p++) {
                        sum += (i <= p ? A[i][p] : A[p][i]) * B[p][j];
                    }
                } else {
                    for (let p = 0; p < M; p++) {
                        sum += (i >= p ? A[i][p] : A[p][i]) * B[p][j];
                    }
                }
                result[i][j] += alpha * sum;
            }
        }
    } else { // Right
        for (let i = 0; i < M; i++) {
            for (let j = 0; j < N; j++) {
                let sum = 0;
                if (uplo === UPLO.Upper) {
                    for (let p = 0; p < N; p++) {
                        sum += B[i][p] * (j <= p ? A[j][p] : A[p][j]);
                    }
                } else {
                    for (let p = 0; p < N; p++) {
                        sum += B[i][p] * (j >= p ? A[j][p] : A[p][j]);
                    }
                }
                result[i][j] += alpha * sum;
            }
        }
    }
    return result;
}

/**
 * Performs a symmetric rank-k update: C = alpha*A*A' + beta*C or C = alpha*A'*A + beta*C.
 * @param uplo Specifies if the upper or lower triangle of C is stored.
 * @param trans Specifies the operation.
 * @param alpha Scalar 'alpha'
 * @param A Matrix 'A'
 * @param beta Scalar 'beta'
 * @param C Symmetric matrix 'C'
 * @returns The resulting matrix 'C'.
 */
export function syrk(uplo: UPLO, trans: TRANSPOSE, alpha: number, A: Matrix, beta: number, C: Matrix): Matrix {
    const N = trans === TRANSPOSE.NoTrans ? A.length : (A[0]?.length || 0);
    const K = trans === TRANSPOSE.NoTrans ? (A[0]?.length || 0) : A.length;
    
    assert(N === C.length && N === (C[0]?.length || 0), 'Matrix C must be square and dimensions must match.');

    const result = C.map(row => row.map(val => beta * val));
    const At = trans !== TRANSPOSE.NoTrans ? A : transpose(A);

    if (uplo === UPLO.Upper) {
        for (let i = 0; i < N; i++) {
            for (let j = i; j < N; j++) {
                let sum = 0;
                for (let p = 0; p < K; p++) {
                    sum += At[i][p] * At[j][p];
                }
                result[i][j] += alpha * sum;
            }
        }
    } else { // Lower
        for (let i = 0; i < N; i++) {
            for (let j = 0; j <= i; j++) {
                let sum = 0;
                for (let p = 0; p < K; p++) {
                    sum += At[i][p] * At[j][p];
                }
                result[i][j] += alpha * sum;
            }
        }
    }
    return result;
}

/**
 * Computes B = alpha*op(A)*B or B = alpha*B*op(A) for a triangular matrix A.
 * @param side Specifies if A is on the left or right of B.
 * @param uplo Specifies if A is upper or lower triangular.
 * @param transA Specifies the operation on A.
 * @param diag Specifies if A is unit triangular.
 * @param alpha Scalar 'alpha'
 * @param A Triangular matrix 'A'
 * @param B Matrix 'B'
 * @returns The resulting matrix 'B'.
 */
export function trmm(side: SIDE, uplo: UPLO, transA: TRANSPOSE, diag: DIAG, alpha: number, A: Matrix, B: Matrix): Matrix {
    const M = B.length;
    const N = B[0]?.length || 0;
    const K = (side === SIDE.Left) ? M : N;
    assert(K === A.length && K === (A[0]?.length || 0), 'Triangular matrix A must be square and match dimensions.');

    const result = B.map(row => row.slice());
    // In-place update is tricky for JS arrays, so we use a temp copy.
    const tempB = B.map(row => row.slice());

    if (side === SIDE.Left) {
        for (let i = 0; i < M; i++) {
            for (let j = 0; j < N; j++) {
                let sum = 0;
                if (transA === TRANSPOSE.NoTrans) {
                     if (uplo === UPLO.Upper) {
                        for(let p = i; p < M; p++) sum += A[i][p] * tempB[p][j];
                        if (diag === DIAG.Unit) sum += tempB[i][j] - A[i][i] * tempB[i][j];
                     } else {
                        for(let p = 0; p <= i; p++) sum += A[i][p] * tempB[p][j];
                        if (diag === DIAG.Unit) sum += tempB[i][j] - A[i][i] * tempB[i][j];
                     }
                } else { // Transpose
                    if (uplo === UPLO.Upper) {
                        for(let p = 0; p <= i; p++) sum += A[p][i] * tempB[p][j];
                        if (diag === DIAG.Unit) sum += tempB[i][j] - A[i][i] * tempB[i][j];
                    } else {
                        for(let p = i; p < M; p++) sum += A[p][i] * tempB[p][j];
                        if (diag === DIAG.Unit) sum += tempB[i][j] - A[i][i] * tempB[i][j];
                    }
                }
                result[i][j] = alpha * sum;
            }
        }
    } else { // Right
        for (let i = 0; i < M; i++) {
            for (let j = 0; j < N; j++) {
                let sum = 0;
                 if (transA === TRANSPOSE.NoTrans) {
                     if (uplo === UPLO.Upper) {
                        for(let p = 0; p <= j; p++) sum += tempB[i][p] * A[p][j];
                        if (diag === DIAG.Unit) sum += tempB[i][j] - tempB[i][j] * A[j][j];
                     } else {
                        for(let p = j; p < N; p++) sum += tempB[i][p] * A[p][j];
                        if (diag === DIAG.Unit) sum += tempB[i][j] - tempB[i][j] * A[j][j];
                     }
                 } else { // Transpose
                    if (uplo === UPLO.Upper) {
                        for(let p = j; p < N; p++) sum += tempB[i][p] * A[j][p];
                        if (diag === DIAG.Unit) sum += tempB[i][j] - tempB[i][j] * A[j][j];
                    } else {
                        for(let p = 0; p <= j; p++) sum += tempB[i][p] * A[j][p];
                        if (diag === DIAG.Unit) sum += tempB[i][j] - tempB[i][j] * A[j][j];
                    }
                 }
                result[i][j] = alpha * sum;
            }
        }
    }
    return result;
}

/**
 * Solves op(A)*X = alpha*B or X*op(A) = alpha*B for a triangular matrix A.
 * @param side Specifies if A is on the left or right of X.
 * @param uplo Specifies if A is upper or lower triangular.
 * @param transA Specifies the operation on A.
 * @param diag Specifies if A is unit triangular.
 * @param alpha Scalar 'alpha'
 * @param A Triangular matrix 'A'
 * @param B Matrix 'B' (the right-hand side)
 * @returns The solution matrix 'X'.
 */
export function trsm(side: SIDE, uplo: UPLO, transA: TRANSPOSE, diag: DIAG, alpha: number, A: Matrix, B: Matrix): Matrix {
    const M = B.length;
    const N = B[0]?.length || 0;
    const K = (side === SIDE.Left) ? M : N;
    assert(K === A.length && K === (A[0]?.length || 0), 'Triangular matrix A must be square and match dimensions.');

    const X = B.map(row => row.map(val => alpha * val));

    if (side === SIDE.Left) {
        for (let j = 0; j < N; j++) {
            const bCol = X.map(row => row[j]);
            const xCol = trsv(A, bCol, uplo, transA, diag);
            for (let i = 0; i < M; i++) {
                X[i][j] = xCol[i];
            }
        }
    } else { // Right
        const At = transpose(A);
        const effectiveTrans = (transA === TRANSPOSE.NoTrans) ? TRANSPOSE.Trans : TRANSPOSE.NoTrans;
        const effectiveUplo = (uplo === UPLO.Upper) ? UPLO.Lower : UPLO.Upper;

        for (let i = 0; i < M; i++) {
            const bRow = X[i].slice();
            // Solves X[i,:] * op(A) = B[i,:] which is op(A)' * X[i,:]' = B[i,:]'
            const xRow = trsv(At, bRow, effectiveUplo, effectiveTrans, diag);
            X[i] = xRow;
        }
    }
    return X;
}