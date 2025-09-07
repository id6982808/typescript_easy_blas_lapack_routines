
export type Vector = number[];
export type Matrix = number[][];

/** Specifies whether the upper or lower triangular part of a matrix is used. */
export enum UPLO {
  Upper = 'U',
  Lower = 'L',
}

/** Specifies whether a matrix is transposed or not. */
export enum TRANSPOSE {
  NoTrans = 'N',
  Trans = 'T',
  // Note: Conjugate transpose is the same as transpose for real matrices.
  ConjTrans = 'C',
}

/** Specifies whether a triangular matrix is unit triangular. */
export enum DIAG {
  NonUnit = 'N',
  Unit = 'U',
}

/** Specifies whether a matrix A operates from the left or right. */
export enum SIDE {
  Left = 'L',
  Right = 'R',
}
