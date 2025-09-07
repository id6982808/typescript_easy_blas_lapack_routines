
import { Vector, Matrix, TRANSPOSE, UPLO, DIAG, SIDE } from '../types';
import * as blas from './blas';

/**
 * Throws an error if a condition is not met.
 * @param condition The condition to check.
 * @param message The error message.
 */
function assert(condition: boolean, message: string): void {
  if (!condition) {
    throw new Error(`LAPACK Error: ${message}`);
  }
}

/**
 * =================================================================================================
 * LAPACK Auxiliary Routines
 * =================================================================================================
 */

/**
 * Computes the LU factorization of a general M-by-N matrix A using partial pivoting with row interchanges.
 * The factorization is A = P * L * U, where P is a permutation matrix, L is lower triangular with unit
 * diagonal elements (not explicitly stored), and U is upper triangular.
 *
 * The unit diagonal elements of L are not stored. The factorization is stored in place in A.
 *
 * @param A The M-by-N matrix to be factored. The matrix is modified in place.
 * @returns An object containing:
 *          - A: The factored matrix. The lower triangular part (excluding diagonal) contains L, and the upper triangular part contains U.
 *          - ipiv: An array of pivot indices. `ipiv[i]` is the row that was interchanged with row `i`.
 *          - info: 0 if successful, >0 if U(i,i) is exactly zero, indicating a singular matrix.
 */
function getrf(A: Matrix): { A: Matrix, ipiv: number[], info: number } {
    const m = A.length;
    const n = A[0]?.length || 0;
    const ipiv: number[] = Array(Math.min(m, n)).fill(0);
    let info = 0;

    for (let j = 0; j < Math.min(m, n); j++) {
        // Find pivot
        let maxVal = 0;
        let pivotRow = j;
        for (let i = j; i < m; i++) {
            if (Math.abs(A[i][j]) > maxVal) {
                maxVal = Math.abs(A[i][j]);
                pivotRow = i;
            }
        }
        ipiv[j] = pivotRow;

        // Swap rows if necessary
        if (pivotRow !== j) {
            [A[j], A[pivotRow]] = [A[pivotRow], A[j]];
        }

        // Check for singularity
        if (A[j][j] === 0) {
            if (info === 0) {
                info = j + 1;
            }
        } else {
            // Compute elements j+1:m of j-th column
            for (let i = j + 1; i < m; i++) {
                A[i][j] /= A[j][j];
            }
        }

        // Update trailing submatrix
        if (j < n) {
            for (let i = j + 1; i < m; i++) {
                for (let k = j + 1; k < n; k++) {
                    A[i][k] -= A[i][j] * A[j][k];
                }
            }
        }
    }

    return { A, ipiv, info };
}


/**
 * Solves a system of linear equations A*X = B or A'*X = B with a general N-by-N matrix A using the LU factorization computed by getrf.
 * @param A The LU-factored matrix from getrf.
 * @param ipiv The pivot indices from getrf.
 * @param B The right-hand side matrix B.
 * @param trans Specifies the form of the system of equations.
 * @returns The solution matrix X.
 */
function getrs(A: Matrix, ipiv: number[], B: Matrix, trans: TRANSPOSE): Matrix {
    const n = A.length;
    assert(n === (A[0]?.length || 0), "Matrix A must be square for GETRS.");
    assert(n === B.length, "Matrix dimensions of A and B must match for GETRS.");

    let X = B.map(row => row.slice());
    const nrhs = X[0]?.length || 0;

    if (trans === TRANSPOSE.NoTrans) {
        // Apply row interchanges to B
        for (let i = 0; i < n; i++) {
            if (ipiv[i] !== i) {
                [X[i], X[ipiv[i]]] = [X[ipiv[i]], X[i]];
            }
        }

        // Solve L*Y = B (forward substitution)
        X = blas.trsm(SIDE.Left, UPLO.Lower, TRANSPOSE.NoTrans, DIAG.Unit, 1.0, A, X);

        // Solve U*X = Y (backward substitution)
        X = blas.trsm(SIDE.Left, UPLO.Upper, TRANSPOSE.NoTrans, DIAG.NonUnit, 1.0, A, X);

    } else { // Transpose
        // Solve U'*Y = B (forward substitution)
        X = blas.trsm(SIDE.Left, UPLO.Upper, TRANSPOSE.Trans, DIAG.NonUnit, 1.0, A, X);

        // Solve L'*X = Y (backward substitution)
        X = blas.trsm(SIDE.Left, UPLO.Lower, TRANSPOSE.Trans, DIAG.Unit, 1.0, A, X);

        // Apply inverse row interchanges to X
        for (let i = n - 1; i >= 0; i--) {
            if (ipiv[i] !== i) {
                [X[i], X[ipiv[i]]] = [X[ipiv[i]], X[i]];
            }
        }
    }
    return X;
}

/**
 * Computes the Cholesky factorization of a real symmetric positive definite matrix A.
 * The factorization has the form A = U'*U, if UPLO = 'U', or A = L*L', if UPLO = 'L'.
 *
 * @param A The symmetric N-by-N matrix. On exit, if info = 0, the triangular factor U or L.
 * @param uplo Specifies whether the upper or lower triangular part of A is stored.
 * @returns An object containing:
 *          - A: The triangular factor U or L.
 *          - info: 0 if successful, >0 if the leading minor of order i is not positive definite.
 */
function potrf(A: Matrix, uplo: UPLO): { A: Matrix, info: number } {
    const n = A.length;
    assert(n === (A[0]?.length || 0), "Matrix A must be square for POTRF.");
    let info = 0;

    for (let j = 0; j < n; j++) {
        let s = 0;
        if (uplo === UPLO.Upper) {
            for (let k = 0; k < j; k++) {
                s += A[k][j] * A[k][j];
            }
            const d = A[j][j] - s;
            if (d <= 0) {
                if (info === 0) info = j + 1;
                A[j][j] = d;
                continue; // Continue to find first non-positive definite minor
            }
            A[j][j] = Math.sqrt(d);
            for (let i = j + 1; i < n; i++) {
                let s_ij = 0;
                for (let k = 0; k < j; k++) {
                    s_ij += A[k][i] * A[k][j];
                }
                A[j][i] = (A[j][i] - s_ij) / A[j][j];
            }
        } else { // Lower
            for (let k = 0; k < j; k++) {
                s += A[j][k] * A[j][k];
            }
            const d = A[j][j] - s;
            if (d <= 0) {
                 if (info === 0) info = j + 1;
                 A[j][j] = d;
                 continue;
            }
            A[j][j] = Math.sqrt(d);
            for (let i = j + 1; i < n; i++) {
                let s_ij = 0;
                for (let k = 0; k < j; k++) {
                    s_ij += A[i][k] * A[j][k];
                }
                A[i][j] = (A[i][j] - s_ij) / A[j][j];
            }
        }
    }
    return { A, info };
}


/**
 * Solves a system of linear equations A*X = B with a symmetric positive definite matrix A using the Cholesky factorization computed by potrf.
 * @param A The Cholesky-factored matrix from potrf.
 * @param uplo Specifies whether the upper or lower triangular factor was stored.
 * @param B The right-hand side matrix B.
 * @returns The solution matrix X.
 */
function potrs(A: Matrix, uplo: UPLO, B: Matrix): Matrix {
    const n = A.length;
    assert(n === (A[0]?.length || 0), "Matrix A must be square for POTRS.");
    assert(n === B.length, "Matrix dimensions of A and B must match for POTRS.");

    let X = B.map(row => row.slice());

    if (uplo === UPLO.Upper) {
        // Solve U'*Y = B
        X = blas.trsm(SIDE.Left, UPLO.Upper, TRANSPOSE.Trans, DIAG.NonUnit, 1.0, A, X);
        // Solve U*X = Y
        X = blas.trsm(SIDE.Left, UPLO.Upper, TRANSPOSE.NoTrans, DIAG.NonUnit, 1.0, A, X);
    } else { // Lower
        // Solve L*Y = B
        X = blas.trsm(SIDE.Left, UPLO.Lower, TRANSPOSE.NoTrans, DIAG.NonUnit, 1.0, A, X);
        // Solve L'*X = Y
        X = blas.trsm(SIDE.Left, UPLO.Lower, TRANSPOSE.Trans, DIAG.NonUnit, 1.0, A, X);
    }
    return X;
}

/**
 * =================================================================================================
 * LAPACK Driver Routines
 * =================================================================================================
 */

/**
 * Solves a system of linear equations A*X = B for a general N-by-N matrix A.
 * This is a driver routine that calls getrf and getrs.
 * The input matrices A and B are not modified.
 *
 * @param A The N-by-N coefficient matrix.
 * @param B The N-by-NRHS right-hand side matrix.
 * @returns An object containing:
 *          - X: The N-by-NRHS solution matrix.
 *          - info: 0 if successful, >0 if U(i,i) is zero, indicating singularity.
 */
export function gesv(A: Matrix, B: Matrix): { X: Matrix, info: number } {
    const n = A.length;
    assert(n > 0 && n === (A[0]?.length || 0), "Matrix A must be square for GESV.");
    assert(n === B.length, "Matrix dimensions of A and B must match for GESV.");
    
    const A_copy = A.map(row => row.slice());
    const B_copy = B.map(row => row.slice());

    const { A: factoredA, ipiv, info } = getrf(A_copy);

    if (info !== 0) {
        return { X: B_copy, info }; // Return original B on failure
    }

    const X = getrs(factoredA, ipiv, B_copy, TRANSPOSE.NoTrans);
    return { X, info };
}


/**
 * Solves a system of linear equations A*X = B for a symmetric positive definite matrix A.
 * This is a driver routine that calls potrf and potrs.
 * The input matrices A and B are not modified.
 *
 * @param A The symmetric N-by-N coefficient matrix.
 * @param B The N-by-NRHS right-hand side matrix.
 * @param uplo Specifies whether the upper or lower triangular part of A is used.
 * @returns An object containing:
 *          - X: The N-by-NRHS solution matrix.
 *          - info: 0 if successful, >0 if the matrix is not positive definite.
 */
export function posv(A: Matrix, B: Matrix, uplo: UPLO): { X: Matrix, info: number } {
    const n = A.length;
    assert(n > 0 && n === (A[0]?.length || 0), "Matrix A must be square for POSV.");
    assert(n === B.length, "Matrix dimensions of A and B must match for POSV.");

    const A_copy = A.map(row => row.slice());
    const B_copy = B.map(row => row.slice());

    const { A: factoredA, info } = potrf(A_copy, uplo);
    
    if (info !== 0) {
        return { X: B_copy, info }; // Return original B on failure
    }
    
    const X = potrs(factoredA, uplo, B_copy);
    return { X, info };
}


/**
 * Computes the inverse of a matrix using the LU factorization computed by getrf.
 *
 * @param A The N-by-N matrix to be inverted.
 * @returns An object containing:
 *          - A_inv: The inverse of the matrix A.
 *          - info: 0 if successful, >0 if U(i,i) is zero, indicating singularity.
 */
export function getri(A: Matrix): { A_inv: Matrix, info: number } {
    const n = A.length;
    assert(n > 0 && n === (A[0]?.length || 0), "Matrix A must be square for GETRI.");
    
    const A_copy = A.map(row => row.slice());
    
    const { A: factoredA, ipiv, info } = getrf(A_copy);

    if (info !== 0) {
        return { A_inv: A, info }; // Return original A on failure
    }

    // Create identity matrix to be transformed into the inverse
    const I: Matrix = Array(n).fill(0).map((_, i) => 
        Array(n).fill(0).map((__, j) => (i === j ? 1 : 0))
    );

    // This is not the most efficient way. A true GETRI works in-place.
    // We use GETRS as a simpler substitute here.
    const A_inv = getrs(factoredA, ipiv, I, TRANSPOSE.NoTrans);
    
    return { A_inv, info: 0 };
}
