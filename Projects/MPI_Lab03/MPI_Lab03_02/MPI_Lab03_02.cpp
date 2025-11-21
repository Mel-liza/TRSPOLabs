#include <iostream>
#include <cmath>
#include <omp.h>
#include <windows.h>
using namespace std;

// інтегрована функція: (e^x - 1)^4 * e^x
inline double f(double x) {
    double ex = exp(x);
    double t = ex - 1.0;
    return (t * t * t * t) * ex; // (e^x - 1)^4 * e^x
}

int main() {
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);

    int    threads = 0;   
    long   n;             // кількість прямокутників
    double a = 0.0, b = 1.0;

    cout << u8"Кількість розбиттів (n): ";
    cin >> n;
    cout << u8"Кількість потоків (0 = авто): ";
    cin >> threads;

    if (threads > 0) omp_set_num_threads(threads);

    double h = (b - a) / static_cast<double>(n);
    double sum = 0.0;

    double t0 = omp_get_wtime();

#pragma omp parallel for reduction(+:sum) schedule(static)
    for (long i = 0; i < n; ++i) {
        double x = a + (i + 0.5) * h;   // метод середніх прямокутників
        sum += f(x);
    }

    double I = sum * h;
    double t1 = omp_get_wtime();

    
    cout.setf(std::ios::fixed); cout.precision(10);
    cout << u8"Чисельний інтеграл  = " << I << "\n";
    cout << u8"Час, с              = " << (t1 - t0) << "\n";
    return 0;
}
