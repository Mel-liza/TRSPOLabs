#include <iostream>
#include <vector>
#include <random>
#include <iomanip>
#include <fstream>
#include <cmath>
#include <omp.h>
#include <string>

using namespace std;

using Vec = vector<double>;
using Mat = vector<vector<double>>;

// Вивід
template<typename T>
void printVec(const std::vector<T>& v, const std::string& name, std::ostream& os = std::cout, int width = 10)
{
    os << name << " = [";
    for (size_t i = 0; i < v.size(); ++i) os << (i ? ", " : "") << std::fixed << std::setprecision(6) << v[i];
    os << "]\n";
}
void printMat(const Mat& M, const string& name, ostream& os = cout, int width = 12) {
    os << name << " =\n";
    for (const auto& r : M) {
        for (double x : r) os << setw(width) << fixed << setprecision(6) << x << " ";
        os << "\n";
    }
}

// Ввід/генерація цілих > 0 
Mat readOrRandMatInt(int n, bool fromKb, int lo = 1, int hi = 9) {
    Mat A(n, vector<double>(n));
    if (fromKb) {
        for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) {
            long long t; cin >> t; if (t <= 0) t = 1; A[i][j] = (double)t;
        }
    }
    else {
#pragma omp parallel
        {
            std::mt19937_64 rng(1234 + 97 * omp_get_thread_num());
            std::uniform_int_distribution<int> dist(lo, hi);
#pragma omp for collapse(2)
            for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) A[i][j] = dist(rng);
        }
    }
    return A;
}
Vec readOrRandVecInt(int n, bool fromKb, int lo = 1, int hi = 9) {
    Vec v(n);
    if (fromKb) {
        for (int i = 0; i < n; ++i) { long long t; cin >> t; if (t <= 0) t = 1; v[i] = (double)t; }
    }
    else {
#pragma omp parallel
        {
            std::mt19937_64 rng(2025 + 101 * omp_get_thread_num());
            std::uniform_int_distribution<int> dist(lo, hi);
#pragma omp for
            for (int i = 0; i < n; ++i) v[i] = dist(rng);
        }
    }
    return v;
}

// Індивідуальний варіант
Vec build_b(int n) {
    Vec b(n);
#pragma omp parallel for
    for (int i = 1; i <= n; ++i) {
        if (i % 2 == 0) b[i - 1] = 3.0 / (i * 1.0 * i + 3.0);
        else        b[i - 1] = 3.0 / (i * 1.0);
    }
    return b;
}
Mat build_C2(int n) {
    Mat C(n, vector<double>(n));
#pragma omp parallel for collapse(2)
    for (int i = 1; i <= n; ++i)
        for (int j = 1; j <= n; ++j)
            C[i - 1][j - 1] = 1.0 / ((i + j) * (i + j));
    return C;
}

Mat transpose(const Mat& A) {
    int n = A.size(), m = A[0].size();
    Mat T(m, vector<double>(n));
#pragma omp parallel for collapse(2)
    for (int i = 0; i < n; ++i) for (int j = 0; j < m; ++j) T[j][i] = A[i][j];
    return T;
}
Vec matVec(const Mat& A, const Vec& x) {
    int n = A.size(), m = A[0].size(); (void)m;
    Vec y(n, 0.0);
#pragma omp parallel for
    for (int i = 0; i < n; ++i) {
        double s = 0; for (int j = 0; j < n; ++j) s += A[i][j] * x[j]; y[i] = s;
    }
    return y;
}
Mat matMat(const Mat& A, const Mat& B) {
    int n = A.size(), k = A[0].size(), m = B[0].size();
    Mat C(n, vector<double>(m, 0.0));
#pragma omp parallel for collapse(2) schedule(static)
    for (int i = 0; i < n; ++i) for (int j = 0; j < m; ++j) {
        double s = 0; for (int t = 0; t < k; ++t) s += A[i][t] * B[t][j]; C[i][j] = s;
    }
    return C;
}
Mat outer(const Vec& a, const Vec& b) {
    int n = a.size(), m = b.size();
    Mat M(n, vector<double>(m));
#pragma omp parallel for collapse(2)
    for (int i = 0; i < n; ++i) for (int j = 0; j < m; ++j) M[i][j] = a[i] * b[j];
    return M;
}
Mat addMat(const Mat& A, const Mat& B) {
    int n = A.size(), m = A[0].size();
    Mat C(n, vector<double>(m));
#pragma omp parallel for collapse(2)
    for (int i = 0; i < n; ++i) for (int j = 0; j < m; ++j) C[i][j] = A[i][j] + B[i][j];
    return C;
}
Mat scaleMat(const Mat& A, double s) {
    int n = A.size(), m = A[0].size();
    Mat C(n, vector<double>(m));
#pragma omp parallel for collapse(2)
    for (int i = 0; i < n; ++i) for (int j = 0; j < m; ++j) C[i][j] = A[i][j] * s;
    return C;
}
double maxAbs(const Mat& A) {
    double M = 0; for (const auto& r : A) for (double x : r) M = max(M, fabs(x)); return M;
}
double normalizationScale(const Mat& A) { // робимо max|X| у [1,10)
    double M = maxAbs(A);
    if (M == 0) return 1.0;
    double e = floor(log10(M));
    return pow(10.0, -e);
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    int n; cout << "n (>0): "; cin >> n; if (n <= 0) { cout << "n must be > 0\n"; return 0; }
    int mode; cout << "Input mode: 1=keyboard, 2=random: "; cin >> mode;
    bool fromKb = (mode == 1);
    bool wantPrint; { int t; cout << "Print intermediates? 1=yes 0=no: "; cin >> t; wantPrint = t; }
    bool toFile; { int t; cout << "Save to file output.txt? 1=yes 0=no: "; cin >> t; toFile = t; }
    ofstream fout; if (toFile) fout.open("output.txt");

    // Ввід/генерація цілих > 0
    cout << "Enter/Gen A:\n";   Mat A = readOrRandMatInt(n, fromKb);
    cout << "Enter/Gen A1:\n";  Mat A1 = readOrRandMatInt(n, fromKb);
    cout << "Enter/Gen A2:\n";  Mat A2 = readOrRandMatInt(n, fromKb);
    cout << "Enter/Gen B2:\n";  Mat B2 = readOrRandMatInt(n, fromKb);
    cout << "Enter/Gen b1:\n";  Vec b1 = readOrRandVecInt(n, fromKb);
    cout << "Enter/Gen c1:\n";  Vec c1 = readOrRandVecInt(n, fromKb);

    // Рівень 1: b, C2  (незалежні)
    double t0 = omp_get_wtime();
    Vec b; Mat C2;
#pragma omp parallel sections
    {
#pragma omp section
        { b = build_b(n); }
#pragma omp section
        { C2 = build_C2(n); }
    }

    // Рівень 2: y1, y2, Y3  (незалежні)
    Vec y1, y2; Mat Y3;
#pragma omp parallel sections
    {
#pragma omp section
        { y1 = matVec(A, b); }
#pragma omp section
        {
            Vec tmp(n);
#pragma omp parallel for
            for (int i = 0; i < n; ++i) tmp[i] = 3.0 * b1[i] + c1[i];
            y2 = matVec(A1, tmp);
        }
#pragma omp section
        {
            Mat D(n, vector<double>(n));
#pragma omp parallel for collapse(2)
            for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) D[i][j] = B2[i][j] - C2[i][j];
            Y3 = matMat(A2, D);
        }
    }

    // Рівень 3: підсумковий вираз — три незалежні доданки
    Mat X1, X2, X3;
#pragma omp parallel sections
    {
#pragma omp section
        {
            Mat y2y2T = outer(y2, y2);
            X1 = matMat(Y3, y2y2T);
        }
#pragma omp section
        {
            Mat Y3T = transpose(Y3);
            Mat M = matMat(Y3, Y3T);
            Mat y1y1T = outer(y1, y1);
            X2 = matMat(M, y1y1T);
        }
#pragma omp section
        {
            Mat Y3sq = matMat(Y3, Y3);
            Mat y1y1T = outer(y1, y1);
            X3 = matMat(Y3sq, y1y1T);
        }
    }
    Mat X = addMat(addMat(X1, X2), X3);
    double t1 = omp_get_wtime();

    // Нормалізація порядку результату
    double s = normalizationScale(X);        // робимо max|X| у [1,10)
    Mat Xn = scaleMat(X, s);

    cout << "\nTime: " << (t1 - t0) << " s\n";
    cout << "Normalization scale s = " << fixed << setprecision(6) << s << "  (X_norm = s * X)\n";

    if (wantPrint) {
        printVec(b, "b");                     if (toFile) printVec(b, "b", fout);
        printVec(y1, "y1");                   if (toFile) printVec(y1, "y1", fout);
        printVec(y2, "y2");                   if (toFile) printVec(y2, "y2", fout);
        printMat(C2, "C2");                   if (toFile) printMat(C2, "C2", fout);
        printMat(Y3, "Y3");                   if (toFile) printMat(Y3, "Y3", fout);
        printMat(X1, "X1 = Y3 * (y2*y2^T)");  if (toFile) printMat(X1, "X1", fout);
        printMat(X2, "X2 = (Y3*Y3^T) * (y1*y1^T)"); if (toFile) printMat(X2, "X2", fout);
        printMat(X3, "X3 = (Y3^2) * (y1*y1^T)");    if (toFile) printMat(X3, "X3", fout);
    }
    printMat(X, "X  (raw)");
    printMat(Xn, "Xn = s * X  (normalized)"); if (toFile) { printMat(X, "X", fout); printMat(Xn, "Xn", fout); }

    if (toFile) cout << "Saved to output.txt\n";
    return 0;
}
